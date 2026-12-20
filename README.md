# Vision-Assisted Predictive Battery Health & Range Extension System (V-BMS)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Terrificdatabytes/edunet_project_vision_bms/blob/main/notebooks/vbms_colab.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-TCN--LSTM-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-0B23A8)](https://docs.ultralytics.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSockets-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![CAN Bus](https://img.shields.io/badge/python--can-vcan0%20SIL-B91C1C)](https://python-can.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Aim:** Develop a proactive, vision-assisted Battery Management System (BMS) and dynamic range extender designed for **in-vehicle Electric Vehicle (EV) ECUs**—fusing forward road context with electrical telemetry to mitigate battery stress *before* thermal or high-C-rate spikes hit the pack.
>
> **Hardware-Free SIL Validation:** Google Colab and Linux virtual CAN (`vcan0`) are used strictly as a zero-hardware **Software-in-the-Loop (SIL) testing and refinement bench**, enabling end-to-end validation of the AI fusion model and ECU actuation rules without requiring a physical EV ECU or dedicated local GPU.

---

## Project Presentation & Deck

- **PDF Slides:** [VBMSCapstonePresentation.pdf](VBMSCapstonePresentation.pdf)
- **Editable PowerPoint:** [VBMS_Capstone_Presentation.pptx](VBMS_Capstone_Presentation.pptx)
- **Interactive SIL Notebook:** [notebooks/vbms_colab.ipynb](notebooks/vbms_colab.ipynb)

---

## Live Prototype Preview

### Full-Screen Vision-BMS Diagnostic Cockpit
![Vision-BMS Full Cockpit](docs/screenshots/01_full_cockpit.jpg)

| Live YOLOv8n + Optical Flow + Pitch | Real-Time 60/30/10 Online Training & Weights |
| :---: | :---: |
| ![Annotated Dashcam Overlay](docs/screenshots/02_vision_overlay.png) | ![Live 60/30/10 Training Controls](docs/screenshots/03_live_training_60_30_10.png) |
| **Detects vehicles, optical-flow deceleration, horizon pitch, and Min TTC directly on real nuScenes EV camera streams.** | **Streams 660 unique multi-camera clips (`392 Train / 202 Test / 66 Eval`) at real driving speed (`0.5×–2.0×`) with live feature stress weights.** |

| Fusion Stress Score, Dynamic Range & 1,000-Cycle SoH | Autonomous ECU Log & Virtual CAN Bus (`vcan0`) |
| :---: | :---: |
| ![Battery Stress, Dynamic Range & SoH](docs/screenshots/04_stress_range_soh.png) | ![Autonomous ECU & vcan0 CAN Bus](docs/screenshots/05_ecu_can_bus.png) |
| **Compares multimodal fusion stress against an electrical-only baseline, tracks dynamic range divergence, and projects 1,000-cycle NASA SoH fade.** | **Autonomously triggers Eco-Mode, Regen Boost, HVAC Throttle, and Torque Capping over standard CAN frames (`0x18F`–`0x4C2`) without waiting for driver throttle lift.** |

---

## Why Vision-Assisted BMS?

Conventional EV Battery Management Systems are **purely reactive**—they monitor pack voltage, current, and cell temperature *after* steep inclines, dense stop-and-go congestion, or harsh braking have already caused high-C-rate discharge spikes. Similarly, standard dashboard range estimates rely on static `SoC × fixed Wh/km` assumptions that miss upcoming road grade and traffic conditions.

**V-BMS bridges existing EV cameras with powertrain battery protection:**
1. **Sees road load ahead** using `YOLOv8n` vehicle detection, OpenCV Farneback optical flow, and Canny/Hough horizon pitch estimation.
2. **Fuses vision + electrical telemetry** inside a **Dual-Head Temporal CNN + LSTM (`DualHeadBatteryFusionNet`)** to forecast Battery Stress (`0–100`) and Dynamic Range Factor (`0.68–1.23×`) seconds before thermal stress peaks.
3. **Protects the pack autonomously** by issuing standard automotive CAN arbitration frames (`0x1A4`, `0x2B0`, `0x31F`, `0x4C2`) to smooth inverter torque, boost regenerative braking, and throttle HVAC draw—clamping HV current to `0.78×` without requiring driver intervention.

---

## System Architecture & Closed-Loop Flow

```mermaid
flowchart LR
    subgraph S1["1. Sensor Inputs"]
        A["6-Cam EV Surround<br/>(nuScenes · 660 Unique Clips)"]
        B["EV CAN / OBD-II Telemetry<br/>(Speed, SoC, V, I, Temp)"]
    end

    subgraph S2["2. Vision & Temporal Fusion"]
        C["YOLOv8n + OpenCV<br/>(Density, Optical Flow, Pitch)"]
        D["15-Step Sliding Window<br/>Tensor: (1 × 15 × 9)"]
    end

    subgraph S3["3. Dual-Head TCN-LSTM"]
        E["2× Conv1d(64, k=3) + ReLU<br/>+ 1-Layer LSTM(64)"]
        F["Head A: Stress (0–100)"]
        G["Head B: Range (0.68–1.23×)"]
    end

    subgraph S4["4. Autonomous EV ECU & Cockpit"]
        H["Autonomous ECU (vcan0)<br/>0x1A4 · 0x2B0 · 0x31F · 0x4C2"]
        I["FastAPI WebSocket Cockpit<br/>(Live Video, Charts & CAN Log)"]
    end

    A --> C --> D
    B --> D --> E
    E --> F --> H
    E --> G --> H
    H --> I
    H -. "Closed-Loop Feedback<br/>(0.78× HV Current Cap & -24.5 pt Relief)" .-> B
```

---

## Technical Specifications

### 1. Multimodal Fusion Model (`backend/fusion_model.py`)
- **Architecture (`DualHeadBatteryFusionNet`):**
  - **Input Tensor:** `(batch=1, seq_len=15, features=9)` combining 4 real-time visual cues (vehicle density, braking optical flow, road pitch, stop-and-go frequency) with 5 EV electrical signals (speed, SoC, voltage, current, cell temperature).
  - **Temporal Backbone:** Two `Conv1d(hidden_dim=64, kernel_size=3)` layers with ReLU activations followed by a 1-layer `LSTM(64)`.
  - **Dual Output Heads:**
    - **Stress Head:** `Linear(64 → 32) → ReLU → Linear(32 → 1) → Sigmoid × 100` (`0–100` stress index).
    - **Range Factor Head:** `Linear(64 → 32) → ReLU → Linear(32 → 1)` mapped to `0.68–1.23×` dynamic range multiplier.
  - **Online Refinement:** `AdamW(lr=3e-3)` + `SmoothL1Loss` updated exclusively on `Train` clips (`60%`) while evaluating rolling MAE and accuracy on unseen `Test` (`30%`) and `Eval` (`10%`) scenes.

### 2. Synchronized EV Driving Scenarios (`backend/dataset_loaders.py`)

| Scenario | Speed (km/h) | Pack Current (A) | Cell Temp (°C) | Energy Demand (Wh/km) |
| :--- | :---: | :---: | :---: | :---: |
| **Highway Cruise** | `88.0` | `54.0` | `31.4` | `152` |
| **Urban Stop-Go** | `24.0` | `112.0` | `36.8` | `196` |
| **Harsh Braking** | `42.0` | `154.0` | `40.5` | `224` |
| **Steep Incline** | `58.0` | `168.0` | `41.2` | `244` |

- **1,000-Cycle NASA Baseline SoH Curve:** `[100.0, 98.45, 96.74, 94.88, 92.86, 90.69, 88.36, 85.88, 83.24, 80.45, 77.5]` % across `0–1,000` charge-discharge cycles.
- **Zero-Duplicate 6-Camera Dataset:** Extracts non-overlapping clips across all 6 nuScenes EV cameras (`CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK`, `CAM_BACK_LEFT`, `CAM_BACK_RIGHT`), strictly split by scene (`~60% Train / 30% Test / 10% Eval` — **660 unique clips**: `392 Train`, `202 Test`, `66 Eval` on the SIL Colab T4 run).

### 3. Autonomous ECU & CAN Bus Protocol (`backend/ecu_can.py`)

| CAN Arb ID | Signal / Rule | Stress Mitigation | Action |
| :---: | :--- | :---: | :--- |
| `0x18F` | `bms_stress` | Telemetry | Broadcasts live fusion stress, electrical baseline & SoC |
| `0x21C` | `vision_ctx` | Telemetry | Broadcasts optical-flow deceleration (`g`) & road incline (`deg`) |
| `0x1A4` | `eco_mode` | `-6.5 pt` | Smooths inverter torque map under congestion / elevated stress |
| `0x2B0` | `regen_boost` | `-5.5 pt` | Pre-emptively ramps regenerative braking (`+12%`) on decel / grade |
| `0x31F` | `hvac_throttle` | `-4.5 pt` | Reduces auxiliary HVAC load (`-25%`) during high pack demand |
| `0x4C2` | `torque_cap` | `-8.0 pt` | Clamps peak HV bus current to `0.78×` without waiting for driver lift |

> **Total Maximum Autonomous Mitigation:** **`-24.5 pt`** combined stress relief across all four ECU rules.

---

## Technology Stack

| Layer | Tools & Frameworks | Purpose |
| :--- | :--- | :--- |
| **Computer Vision** | `Ultralytics YOLOv8n`, `OpenCV Headless`, `NumPy` | Real-time vehicle detection, Farneback optical flow, Hough road pitch |
| **Deep Learning & Data** | `PyTorch`, `Pandas`, `kagglehub`, `aria2c`, `pigz` | Dual-Head TCN-LSTM fusion, BMW i3 & NASA SoH loading, fast nuScenes extraction |
| **Automotive & Backend** | `python-can (vcan0)`, `FastAPI`, `Uvicorn`, `WebSockets` | Standard CAN frame broadcast (`0x18F–0x4C2`) & real-time telemetry streaming |
| **Diagnostic Cockpit & SIL** | `HTML5 Canvas`, `Tailwind CSS`, `Chart.js`, `Google Colab (SIL Test)` | Interactive diagnostic UI & hardware-free SIL testing/refinement without an EV ECU |

---

## Repository Structure

```text
edunet_project_vision_bms/
├── backend/
│   ├── __init__.py
│   ├── dataset_loaders.py           # 6-camera nuScenes slicer, BMW i3 profiles & NASA SoH curve
│   ├── ecu_can.py                   # Autonomous ECU mitigation rules & python-can (vcan0) bus
│   ├── fusion_model.py              # DualHeadBatteryFusionNet (Conv1d + LSTM) & online trainer
│   ├── main.py                      # FastAPI server, REST endpoints & WebSocket stream
│   ├── vision_pipeline.py           # YOLOv8n detector, Farneback optical flow & horizon pitch
│   └── static/
│       └── index.html               # Resizable dark-mode Vision-BMS diagnostic cockpit
├── docs/
│   └── screenshots/
│       ├── 01_full_cockpit.jpg
│       ├── 02_vision_overlay.png
│       ├── 03_live_training_60_30_10.png
│       ├── 04_stress_range_soh.png
│       └── 05_ecu_can_bus.png
├── notebooks/
│   └── vbms_colab.ipynb             # Hardware-free SIL test & refinement notebook (Colab T4)
├── VBMSCapstonePresentation.pdf     # Final Capstone Presentation (PDF)
├── VBMS_Capstone_Presentation.pptx  # Final Capstone Presentation (PowerPoint)
├── requirements.txt
├── LICENSE                          # MIT License
└── README.md
```

---

## Quickstart

### Option A: Hardware-Free SIL Testing on Google Colab (Recommended for Testing & Refinement)
1. Click the **Open In Colab** badge above (or open `notebooks/vbms_colab.ipynb`) and select a **T4 GPU** runtime.
2. Run the setup cells to install dependencies, download & slice the 6-camera nuScenes dataset into 660 non-overlapping `60/30/10` clips, and start the FastAPI + `vcan0` SIL backend.
3. Open the generated live cockpit URL to inspect real-time video overlays, switch driving scenarios (`Highway Cruise`, `Urban Stop-Go`, `Steep Incline`, `Harsh Braking`), adjust playback speed (`0.5×–2.0×`), and monitor live `vcan0` CAN frames.

### Option B: Local Development Run
```bash
git clone https://github.com/Terrificdatabytes/edunet_project_vision_bms.git
cd edunet_project_vision_bms
pip install -r requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Then open `http://localhost:8000` in your browser.

---

## Research Scope & Future Roadmap

- **Current SIL Validation Scope:** Online stress targets use a physics-inspired proxy formula combined with blended BMW i3 scenario profiles; rolling Test MAE and Eval Accuracy measure model agreement with this proxy rather than destructive physical cell teardown.
- **Roadmap to In-Vehicle Production:**
  1. **Real Pack Ground Truth:** Train against longitudinal EV battery pack logs, cell impedance spectra, and BMS thermal telemetry.
  2. **Edge SoC Quantization:** Export INT8/FP16 ONNX and TensorRT engines for low-power automotive edge SoCs (e.g., NVIDIA Jetson Orin / automotive ECUs).
  3. **Hardware-in-the-Loop (HIL):** Bridge `python-can` from `vcan0` to physical SocketCAN / OBD-II transceivers on a test EV mule.
  4. **RL & V2X Fusion:** Upgrade rule-based ECU triggers to Reinforcement Learning fused with HD elevation maps and live V2X traffic feeds.

---

## Project Team

**Institution:** Anna University Regional Campus Madurai  
**Mentor:** Mrs. Vijayalakshmi  

- **Praveen K S** *(Team Lead)*
- **Mohammed Siddiq O**
- **S Ajay**
- **Jeeva Dharsan S**

---

## License

This project is licensed under the [MIT License](LICENSE) — Copyright © 2026 **Praveen K S**.