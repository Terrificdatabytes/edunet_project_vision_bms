from pathlib import Path
from typing import Dict, List
import pandas as pd

SCENARIO_EV_PROFILES = {
    "cruise": {"speed_kmh": 88.0, "current_a": 54.0, "temp_c": 31.4, "base_wh_km": 152},
    "stop_and_go": {"speed_kmh": 24.0, "current_a": 112.0, "temp_c": 36.8, "base_wh_km": 196},
    "steep_incline": {"speed_kmh": 58.0, "current_a": 168.0, "temp_c": 41.2, "base_wh_km": 244},
    "harsh_braking": {"speed_kmh": 42.0, "current_a": 154.0, "temp_c": 40.5, "base_wh_km": 224},
}


class RealDatasetBridge:
    def __init__(self, data_root: str = "/content/data"):
        self.data_root = Path(data_root)
        self.bmw_rows: List[Dict] = self._load_all_bmw_i3()
        self.bmw_idx = 0
        self.soc = 78.4
        self.nasa_soh_curve = [100.0, 98.45, 96.74, 94.88, 92.86, 90.69, 88.36, 85.88, 83.24, 80.45, 77.5]

    def _load_all_bmw_i3(self) -> List[Dict]:
        csvs = sorted((self.data_root / "bmw_i3").glob("*.csv"))
        if not csvs:
            return []
        rows: List[Dict] = []
        for csv_path in csvs[:20]:
            try:
                df = pd.read_csv(csv_path, sep=";", encoding="latin1")
                if len(df.columns) < 3:
                    df = pd.read_csv(csv_path, encoding="latin1")
                for _, r in df.iloc[::10].head(120).iterrows():
                    rows.append({
                        "speed_kmh": float(r.get("Velocity [km/h]", 45.0)),
                        "soc_pct": float(r.get("SoC [%]", 78.0)),
                        "voltage_v": float(r.get("Battery Voltage [V]", 388.0)),
                        "current_a": abs(float(r.get("Battery Current [A]", 85.0))),
                        "temp_c": float(r.get("Battery Temperature [°C]", 34.0)),
                    })
            except Exception:
                continue
        return rows

    def next_ev_sample(self, scenario: str, throttle_capped: bool = False) -> Dict:
        prof = SCENARIO_EV_PROFILES.get(scenario, SCENARIO_EV_PROFILES["stop_and_go"])
        if self.bmw_rows:
            r = self.bmw_rows[self.bmw_idx % len(self.bmw_rows)]
            self.bmw_idx += 1
            speed = 0.35 * r["speed_kmh"] + 0.65 * prof["speed_kmh"]
            curr = 0.30 * r["current_a"] + 0.70 * prof["current_a"]
            temp = 0.35 * r["temp_c"] + 0.65 * prof["temp_c"]
            volt = r["voltage_v"]
        else:
            speed, curr, temp, volt = prof["speed_kmh"], prof["current_a"], prof["temp_c"], 389.0

        if throttle_capped:
            curr *= 0.78
            temp = max(29.0, temp - 1.6)

        self.soc = max(14.0, self.soc - (0.004 + (curr / 200.0) * 0.008))
        return {
            "speed_kmh": round(speed, 1),
            "soc_pct": round(self.soc, 1),
            "voltage_v": round(volt, 1),
            "current_a": round(curr, 1),
            "temp_c": round(temp, 1),
        }
