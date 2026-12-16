from datetime import datetime
from typing import Dict, List, Tuple
import can


class AutonomousEcuCanController:
    ARB_IDS = {
        "bms_stress": 0x18F,
        "vision_ctx": 0x21C,
        "eco_mode": 0x1A4,
        "regen_boost": 0x2B0,
        "hvac_throttle": 0x31F,
        "torque_cap": 0x4C2,
    }

    MITIGATION_PTS = {
        "eco_mode": 6.5,
        "regen_boost": 5.5,
        "hvac_throttle": 4.5,
        "torque_cap": 8.0,
    }

    def __init__(self):
        self.bus = can.Bus(interface="virtual", channel="vcan0")
        self.ecu_state: Dict[str, bool] = {
            "eco_mode": False,
            "regen_boost": False,
            "hvac_throttle": False,
            "torque_cap": False,
        }
        self.manual_locks: Dict[str, bool] = {}

    def total_mitigation_pts(self) -> float:
        return sum(self.MITIGATION_PTS[k] for k, on in self.ecu_state.items() if on)

    def toggle_manual(self, action_id: str) -> Tuple[List[Dict], List[Dict]]:
        if action_id not in self.ecu_state:
            return [], []
        self.ecu_state[action_id] = not self.ecu_state[action_id]
        self.manual_locks[action_id] = self.ecu_state[action_id]
        on = self.ecu_state[action_id]
        frame = self._emit_ecu_cmd(action_id, on, "MANUAL")
        ev = [{
            "action": f"Operator {'engaged' if on else 'released'} {action_id.replace('_', ' ')}",
            "reasoning": "Manual override applied from diagnostics console",
            "severity": "safe" if on else "signal",
        }]
        return [frame], ev

    def clear_manual_locks(self):
        self.manual_locks.clear()

    def optimize_realtime(
        self, raw_stress: float, braking_g: float, incline_deg: float, traffic_density: int
    ) -> Tuple[List[Dict], List[Dict]]:
        desired = {
            "eco_mode": (raw_stress >= 46.0) or (traffic_density >= 55),
            "regen_boost": (braking_g >= 0.34) or (incline_deg <= -1.0) or (raw_stress >= 58.0),
            "hvac_throttle": (raw_stress >= 66.0) or (incline_deg >= 4.5),
            "torque_cap": (raw_stress >= 72.0) or (braking_g >= 0.55) or (incline_deg >= 6.0),
        }

        reasons = {
            "eco_mode": f"Auto-ECU: Traffic density {traffic_density}% & stress {raw_stress:.0f} -> smoothed inverter torque map",
            "regen_boost": f"Auto-ECU: Optical flow {braking_g:.2f}g / grade {incline_deg:+.1f} deg -> pre-emptive +12% regen ramp",
            "hvac_throttle": f"Auto-ECU: Sustained climb ({incline_deg:+.1f} deg) & load -> capped HVAC compressor at 1.4 kW",
            "torque_cap": f"Auto-ECU: Peak stress {raw_stress:.0f} -> clamped discharge below 2.1C without waiting for driver throttle lift",
        }
        labels = {
            "eco_mode": "Auto: Eco-mode engaged",
            "regen_boost": "Auto: Regen bias +12%",
            "hvac_throttle": "Auto: HVAC throttled (-25%)",
            "torque_cap": "Auto: Throttle cap 78% (C-rate clamp)",
        }

        frames: List[Dict] = []
        events: List[Dict] = []

        for key, want_on in desired.items():
            if key in self.manual_locks:
                continue
            if self.ecu_state[key] != want_on:
                self.ecu_state[key] = want_on
                frames.append(self._emit_ecu_cmd(key, want_on, "AUTO"))
                if want_on:
                    events.append({
                        "action": labels[key],
                        "reasoning": reasons[key],
                        "severity": "critical" if key == "torque_cap" else "safe",
                    })
                else:
                    events.append({
                        "action": f"Auto: {key.replace('_', ' ')} released",
                        "reasoning": f"Stress returned to safe envelope ({raw_stress:.0f}); restored nominal map",
                        "severity": "signal",
                    })
        return frames, events

    def _emit_ecu_cmd(self, action_id: str, engaged: bool, mode: str) -> Dict:
        arb = self.ARB_IDS.get(action_id, 0x1A4)
        payload = [0x01 if engaged else 0x00, 0xAA if mode == "AUTO" else 0x02, 0x1E, 0x00, 0x4A, 0x00, 0x00, 0xFF]
        return self.emit_frame(arb, payload, f"{mode}_ECU {action_id.upper()}={'ON' if engaged else 'OFF'}", "ecu")

    def emit_bms_and_vision_frames(self, stress: float, elec: float, soc: float, eff: int, braking_g: float, incline: float) -> List[Dict]:
        bms_payload = [
            int(max(0, min(255, round(stress)))),
            int(max(0, min(255, round(elec)))),
            int(max(0, min(255, round(soc * 2)))),
            int(max(0, min(255, eff))),
            0x1C, 0x00, 0xA2, 0x7F,
        ]
        vis_payload = [
            int(max(0, min(255, round(braking_g * 100)))),
            int(max(0, min(255, round((incline + 15) * 8)))),
            0x01 if braking_g >= 0.5 else 0x00,
            0x1A, 0x08, 0x00, 0x11, 0x04,
        ]
        f1 = self.emit_frame(self.ARB_IDS["bms_stress"], bms_payload, f"STRESS={int(stress)} ELEC={int(elec)} SOC={soc:.1f}%", "critical" if stress >= 72 else "info")
        f2 = self.emit_frame(self.ARB_IDS["vision_ctx"], vis_payload, f"VIS_CTX G={braking_g:.2f}g INC={incline:+.1f} deg", "critical" if braking_g >= 0.55 else "info")
        return [f1, f2]

    def emit_frame(self, arb_id: int, data: List[int], signal: str, severity: str) -> Dict:
        msg = can.Message(arbitration_id=arb_id, data=bytearray(data[:8]), is_extended_id=False)
        self.bus.send(msg)
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        return {
            "ts": ts,
            "arbId": f"0x{arb_id:03X}",
            "dlc": len(data[:8]),
            "payload": " ".join(f"{b:02X}" for b in data[:8]),
            "signal": signal,
            "severity": severity,
        }
