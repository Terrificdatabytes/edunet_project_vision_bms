import asyncio
import json
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import torch

from backend.dataset_loaders import RealDatasetBridge
from backend.ecu_can import AutonomousEcuCanController
from backend.fusion_model import RealtimeOnlineFusionTrainer
from backend.vision_pipeline import VisionFeatureExtractor

app = FastAPI(title="V-BMS Colab Unique-Clips Real-Time Cockpit")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

vision = VisionFeatureExtractor("/content/data", extra_roots=["/content/drive/MyDrive"])
datasets = RealDatasetBridge("/content/data")
fusion = RealtimeOnlineFusionTrainer()
ecu_can = AutonomousEcuCanController()


@app.get("/")
def serve_dashboard():
    return FileResponse(Path("backend/static/index.html"))


@app.get("/api/clips")
def list_clips():
    return {
        "split_counts": vision.get_split_counts(),
        "clips": vision.get_catalog(),
        "training": fusion.get_metrics(),
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "unique_clips": vision.get_split_counts(),
        "bmw_i3_samples_loaded": len(datasets.bmw_rows),
        "yolo_loaded": vision.model is not None,
    }


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket):
    await websocket.accept()
    scenario = vision.clips[0].scenario if vision.clips else "stop_and_go"
    split_filter = "all"
    playback_speed = 1.0
    live_train_enabled = True
    overlays = {"boxes": True, "flow": True, "pitch": True}
    pending_frames = []
    pending_events = []

    async def recv_commands():
        nonlocal scenario, split_filter, playback_speed, live_train_enabled
        try:
            while True:
                msg = json.loads(await websocket.receive_text())
                cmd = msg.get("cmd")
                if cmd == "set_scenario":
                    scenario = msg.get("scenario", scenario)
                    clip = vision.select_scenario(scenario)
                    ecu_can.clear_manual_locks()
                    if clip:
                        pending_events.append({
                            "action": f"Scenario: {scenario.replace('_', ' ')}",
                            "reasoning": f"Playing [{clip.split.upper()}] {clip.label} at {playback_speed:.1f}x speed",
                            "severity": "signal",
                        })
                elif cmd == "set_split_filter":
                    split_filter = msg.get("split", "all")
                    clip = vision.select_split(split_filter)
                    if clip:
                        scenario = clip.scenario
                        ecu_can.clear_manual_locks()
                        cnt = vision.get_split_counts().get(split_filter, len(vision.clips))
                        pending_events.append({
                            "action": f"Split -> {split_filter.upper()} ({cnt} unique clips)",
                            "reasoning": f"Streaming {clip.label} at {playback_speed:.1f}x real driving speed",
                            "severity": "safe",
                        })
                elif cmd == "set_speed":
                    playback_speed = max(0.25, min(4.0, float(msg.get("speed", 1.0))))
                elif cmd == "set_live_train":
                    live_train_enabled = bool(msg.get("enabled", True))
                elif cmd == "select_clip":
                    clip = vision.select_clip_by_id(msg.get("clip_id", ""))
                    if clip:
                        scenario = clip.scenario
                        ecu_can.clear_manual_locks()
                elif cmd == "next_clip":
                    clip = vision._advance_next_clip(split_filter)
                    if clip:
                        scenario = clip.scenario
                        ecu_can.clear_manual_locks()
                elif cmd == "prev_clip":
                    if split_filter in ("train", "test", "eval") and vision.clips_by_split.get(split_filter):
                        pool = vision.clips_by_split[split_filter]
                        pos = pool.index(vision.active_clip_idx) if vision.active_clip_idx in pool else 0
                        clip = vision.select_clip_index(pool[(pos - 1) % len(pool)])
                    else:
                        clip = vision.select_clip_index(vision.active_clip_idx - 1)
                    if clip:
                        scenario = clip.scenario
                        ecu_can.clear_manual_locks()
                elif cmd == "toggle_ecu":
                    f_list, ev_list = ecu_can.toggle_manual(msg.get("action_id", ""))
                    pending_frames.extend(f_list)
                    pending_events.extend(ev_list)
                elif cmd == "set_overlays":
                    overlays["boxes"] = bool(msg.get("boxes", True))
                    overlays["flow"] = bool(msg.get("flow", True))
                    overlays["pitch"] = bool(msg.get("pitch", True))
        except Exception:
            pass

    cmd_task = asyncio.create_task(recv_commands())
    try:
        while True:
            vis = vision.step(
                scenario=scenario,
                split_filter=split_filter,
                playback_speed=playback_speed,
                draw_boxes=overlays["boxes"],
                draw_flow=overlays["flow"],
                draw_pitch=overlays["pitch"],
            )
            active_sc = vis["active_scenario"]
            active_split = vis["active_split"]
            scenario = active_sc

            ev = datasets.next_ev_sample(active_sc, throttle_capped=ecu_can.ecu_state["torque_cap"])
            raw_prior = min(
                98.0,
                max(
                    12.0,
                    vis["traffic_density"] * 0.42
                    + vis["harsh_braking_g"] * 48.0
                    + max(0.0, vis["road_incline_deg"]) * 4.4
                    + (ev["current_a"] / 200.0) * 18.0,
                ),
            )

            auto_frames, auto_events = ecu_can.optimize_realtime(
                raw_stress=raw_prior,
                braking_g=vis["harsh_braking_g"],
                incline_deg=vis["road_incline_deg"],
                traffic_density=vis["traffic_density"],
            )
            mitigation_pts = ecu_can.total_mitigation_pts()

            feat_vec = [
                vis["harsh_braking_g"],
                vis["traffic_density"] / 100.0,
                vis["road_incline_deg"] / 10.0,
                vis["vehicle_count"] / 10.0,
                ev["speed_kmh"] / 120.0,
                ev["soc_pct"] / 100.0,
                ev["voltage_v"] / 400.0,
                ev["current_a"] / 200.0,
                ev["temp_c"] / 60.0,
            ]
            unmitigated, stress, fusion_km, static_km = fusion.step_realtime(
                feat_vec=feat_vec,
                raw_stress_target=raw_prior,
                ecu_mitigation_pts=mitigation_pts,
                soc_pct=ev["soc_pct"],
                split=active_split,
                live_train_enabled=live_train_enabled,
            )
            elec_only = min(88.0, max(10.0, (ev["current_a"] / 200.0) * 48.0 + max(0.0, ev["temp_c"] - 25.0) * 1.0))
            eff_wh_km = int(max(120, min(260, 172 * (static_km / max(1.0, fusion_km)))))

            base_frames = ecu_can.emit_bms_and_vision_frames(stress, elec_only, ev["soc_pct"], eff_wh_km, vis["harsh_braking_g"], vis["road_incline_deg"])
            all_frames = base_frames + auto_frames + pending_frames
            all_events = auto_events + pending_events
            pending_frames, pending_events = [], []

            await websocket.send_json({
                "scenario": active_sc,
                "frame_b64": vis["frame_b64"],
                "clip_info": vis["clip_info"],
                "training": fusion.get_metrics(),
                "vision": {
                    "fps": round(1000.0 / max(16.0, vis["inference_ms"]), 1),
                    "inference_ms": vis["inference_ms"],
                    "harsh_braking_g": vis["harsh_braking_g"],
                    "traffic_density": vis["traffic_density"],
                    "vehicle_count": vis["vehicle_count"],
                    "road_incline_deg": vis["road_incline_deg"],
                    "stop_and_go_freq": vis["stop_and_go_freq"],
                    "frame_source": vis["frame_source"],
                    "road_type": vis["road_type"],
                    "driving_style": vis["driving_style"],
                },
                "fusion": {
                    "stress_score": stress,
                    "unmitigated_stress": unmitigated,
                    "auto_mitigated_pts": round(max(0.0, unmitigated - stress), 1),
                    "electrical_baseline_score": round(elec_only, 1),
                    "vision_lead_s": round(1.3 + (stress / 100.0) * 1.2, 1),
                    "fusion_range_km": fusion_km,
                    "static_range_km": static_km,
                    "soc_pct": ev["soc_pct"],
                    "efficiency_wh_km": eff_wh_km,
                    "pack_temp_c": ev["temp_c"],
                    "pack_voltage_v": ev["voltage_v"],
                    "pack_current_a": ev["current_a"],
                    "speed_kmh": ev["speed_kmh"],
                },
                "ecu_state": ecu_can.ecu_state,
                "ecu_events": all_events,
                "can_frames": all_frames,
            })
            await asyncio.sleep(0.03)
    except WebSocketDisconnect:
        pass
    finally:
        cmd_task.cancel()
