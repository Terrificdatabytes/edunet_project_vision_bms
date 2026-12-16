# V-BMS: Vision-Assisted Predictive Battery Management

A research demo that asks whether a car's camera can anticipate battery stress. It streams dashcam clips, estimates traffic, braking and road pitch, combines them with EV telemetry, and shows simulated ECU responses on a live dashboard.

## Features

- YOLOv8n vehicle detection, Farneback optical flow and Hough-line pitch estimate
- Non-overlapping clips from all 6 nuScenes cameras and any local videos, split about 60/30/10 (train/test/eval) by scene
- CNN + LSTM model with stress and range heads, trained online on train clips only
- Rule-based ECU actions (eco mode, regen boost, HVAC throttle, torque cap) sent as frames on a virtual CAN bus
- FastAPI + WebSocket dashboard with playback controls and manual overrides

## Quick start (Google Colab)

1. Upload `notebooks/vbms_colab.ipynb` to [Colab](https://colab.research.google.com).
2. Select a T4 GPU runtime.
3. Run all cells and open one of the printed links.

A previous run on a T4 produced 660 clips (392 train, 202 test, 66 eval).

The notebook is self-contained: it writes its own copy of `backend/`. If you change the code in `backend/`, copy the change into the matching notebook cell too.

## Running outside Colab

```bash
pip install -r requirements.txt
uvicorn backend.main:app --port 8000
```

The server reads data from `/content/data` (set in `backend/main.py`). Change that path and download the datasets as in step 2 of the notebook.

## Project layout

```
backend/
  main.py              API and WebSocket loop
  vision_pipeline.py   clip slicing and vision features
  dataset_loaders.py   EV telemetry
  fusion_model.py      model and online trainer
  ecu_can.py           ECU rules and CAN frames
  static/index.html    dashboard
notebooks/vbms_colab.ipynb
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Dashboard |
| `GET /api/health` | GPU, clip counts, model status |
| `GET /api/clips` | Clip catalog and training metrics |
| `WS /ws/telemetry` | Live frames, telemetry and commands |

## Limitations

- The stress target is a hand-written formula, so the model learns to imitate that formula. "Test MAE" and "eval accuracy" (100 minus MAE) measure agreement with it, not real battery behaviour.
- Scenario labels come from keywords in scene descriptions, with a rotating fallback. Fixed per-scenario values are blended into braking, incline and traffic estimates.
- Telemetry is mostly per-scenario constants, blended with BMW i3 samples when available.
- The nuScenes CAN bus and NASA datasets are downloaded but not used by the backend. The battery health curve is hard-coded.
- ECU mitigation effects are fixed point values. No real vehicle hardware is involved.
- The server has no authentication and allows all origins.

## Data and third-party terms

Datasets are downloaded at run time and are not included. Check the terms for [nuScenes](https://www.nuscenes.org/terms-of-use) (non-commercial by default), the Kaggle BMW i3 dataset `atechnohazard/battery-and-heating-data-in-real-driving-cycles`, the NASA battery mirror `bnarms/NASA-Battery-Dataset`, and [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
