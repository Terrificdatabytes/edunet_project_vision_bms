from collections import deque
from pathlib import Path
from typing import Dict, List
import torch
import torch.nn as nn


class DualHeadBatteryFusionNet(nn.Module):
    def __init__(self, in_features: int = 9, hidden_dim: int = 64):
        super().__init__()
        self.tcn = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.stress_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
        self.range_factor_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor):
        h = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(h)
        last = out[:, -1, :]
        return self.stress_head(last) * 100.0, 0.68 + self.range_factor_head(last) * 0.55


class RealtimeOnlineFusionTrainer:
    def __init__(self, weights_path: str = "models/fusion_model.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.weights_path = Path(weights_path)
        self.model = DualHeadBatteryFusionNet().to(self.device)
        if self.weights_path.exists():
            try:
                self.model.load_state_dict(torch.load(self.weights_path, map_location=self.device))
            except Exception:
                pass

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-3, weight_decay=1e-4)
        self.loss_fn = nn.SmoothL1Loss()
        self.window: List[List[float]] = []

        self.train_steps = 0
        self.test_steps = 0
        self.eval_steps = 0
        self.train_loss_ema = None
        self.test_errs = deque(maxlen=120)
        self.eval_errs = deque(maxlen=120)

    def step_realtime(
        self,
        feat_vec: List[float],
        raw_stress_target: float,
        ecu_mitigation_pts: float,
        soc_pct: float,
        split: str = "train",
        live_train_enabled: bool = True,
        fixed_wh_km: float = 172.0,
    ):
        self.window.append(feat_vec)
        if len(self.window) > 15:
            self.window.pop(0)
        seq = self.window if len(self.window) == 15 else ([self.window[0]] * (15 - len(self.window)) + self.window)
        x = torch.tensor([seq], dtype=torch.float32, device=self.device)
        target_mult = max(0.70, min(1.20, 1.14 - (raw_stress_target / 260.0)))

        if split == "train" and live_train_enabled:
            self.model.train()
            self.optimizer.zero_grad()
            pred_s, pred_m = self.model(x)
            ys = torch.tensor([[raw_stress_target]], dtype=torch.float32, device=self.device)
            ym = torch.tensor([[target_mult]], dtype=torch.float32, device=self.device)
            loss = self.loss_fn(pred_s, ys) + 25.0 * self.loss_fn(pred_m, ym)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            self.optimizer.step()

            lv = float(loss.item())
            self.train_loss_ema = lv if self.train_loss_ema is None else (0.90 * self.train_loss_ema + 0.10 * lv)
            self.train_steps += 1
            if self.train_steps % 60 == 0:
                self.weights_path.parent.mkdir(exist_ok=True)
                torch.save(self.model.state_dict(), self.weights_path)
            nn_stress = float(pred_s.detach().item())
            nn_mult = float(pred_m.detach().item())
        else:
            self.model.eval()
            with torch.no_grad():
                pred_s, pred_m = self.model(x)
                nn_stress = float(pred_s.item())
                nn_mult = float(pred_m.item())
            err = abs(nn_stress - raw_stress_target)
            if split == "test":
                self.test_errs.append(err)
                self.test_steps += 1
            elif split == "eval":
                self.eval_errs.append(err)
                self.eval_steps += 1

        w_nn = min(0.80, 0.25 + (self.train_steps / 120.0) * 0.55)
        unmitigated = float(w_nn * nn_stress + (1.0 - w_nn) * raw_stress_target)
        optimized_stress = max(8.0, min(98.0, unmitigated - ecu_mitigation_pts))
        static_km = (soc_pct / 100.0) * 75.0 * (1000.0 / fixed_wh_km)
        recovery_boost = ecu_mitigation_pts * 0.0085
        dynamic_km = static_km * float(0.45 * nn_mult + 0.55 * (1.10 - (optimized_stress / 270.0) + recovery_boost))

        return round(unmitigated, 1), round(optimized_stress, 1), round(dynamic_km, 1), round(static_km, 1)

    def get_metrics(self) -> Dict:
        test_mae = (sum(self.test_errs) / len(self.test_errs)) if self.test_errs else None
        eval_mae = (sum(self.eval_errs) / len(self.eval_errs)) if self.eval_errs else None
        eval_acc = max(0.0, min(99.9, 100.0 - eval_mae)) if eval_mae is not None else None
        return {
            "train_steps": self.train_steps,
            "test_steps": self.test_steps,
            "eval_steps": self.eval_steps,
            "train_loss": round(self.train_loss_ema, 3) if self.train_loss_ema is not None else None,
            "test_mae": round(test_mae, 2) if test_mae is not None else None,
            "eval_accuracy": round(eval_acc, 1) if eval_acc is not None else None,
        }
