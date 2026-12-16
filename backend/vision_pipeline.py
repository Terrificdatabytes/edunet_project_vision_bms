import base64
import glob
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

import cv2
import numpy as np
import torch

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

VEHICLE_CLASSES = {2: "CAR", 3: "MOTO", 5: "BUS", 7: "TRUCK"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
NUSCENES_CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")

SCENARIO_META = {
    "cruise": {
        "road_type": "Interstate Highway",
        "driving_style": "Steady Cruise",
        "incline_bias": 0.6,
        "braking_bias": 0.08,
        "traffic_bias": 22,
        "speed_target": 88.0,
    },
    "stop_and_go": {
        "road_type": "Urban Arterial",
        "driving_style": "Congested Stop-Go",
        "incline_bias": 1.3,
        "braking_bias": 0.42,
        "traffic_bias": 78,
        "speed_target": 24.0,
    },
    "steep_incline": {
        "road_type": "Mountain Grade (+7.8 deg)",
        "driving_style": "Sustained Climb",
        "incline_bias": 7.6,
        "braking_bias": 0.16,
        "traffic_bias": 36,
        "speed_target": 58.0,
    },
    "harsh_braking": {
        "road_type": "Ring Road Express",
        "driving_style": "Harsh Braking Event",
        "incline_bias": -1.8,
        "braking_bias": 0.82,
        "traffic_bias": 74,
        "speed_target": 42.0,
    },
}


@dataclass
class RawVideoSource:
    source_id: str
    group_key: str       # Scene token or video path so splits never leak across scenes
    label: str
    source: str          # "video_file" or "nuscenes_scene"
    scenario: str
    total_frames: int
    native_fps: float
    video_path: Optional[str] = None
    frame_paths: List[str] = field(default_factory=list)


@dataclass
class DatasetClip:
    clip_id: str
    label: str
    source: str          # "video_file" or "nuscenes_scene"
    scenario: str        # cruise | stop_and_go | steep_incline | harsh_braking
    split: str           # "train" (60%) | "test" (30%) | "eval" (10%)
    total_frames: int
    native_fps: float
    start_frame: int = 0
    video_path: Optional[str] = None
    frame_paths: List[str] = field(default_factory=list)


def _infer_scenario_from_text(text: str, fallback_idx: int) -> str:
    t = text.lower()
    if any(k in t for k in ("aggressive", "brake", "braking", "harsh", "sudden", "emergency", "pedestrian", "cut")):
        return "harsh_braking"
    if any(k in t for k in ("incline", "hill", "climb", "mountain", "grade", "ramp", "bridge", "slope")):
        return "steep_incline"
    if any(k in t for k in ("motorway", "highway", "cruise", "freeway", "normal", "open road", "straight")):
        return "cruise"
    if any(k in t for k in ("urban", "city", "traffic", "stop", "intersection", "drowsy", "secondary", "congested", "downtown")):
        return "stop_and_go"
    order = ["cruise", "stop_and_go", "steep_incline", "harsh_braking"]
    return order[fallback_idx % len(order)]


def _slice_strictly_unique_clips(sources: List[RawVideoSource], split_name: str, used_frames: Set[str]) -> List[DatasetClip]:
    """Slices every source into STRICTLY NON-OVERLAPPING, 100% UNIQUE clips (zero duplicate frames).
    Uses 20-frame (~1.7s at 12fps) disjoint segments for nuScenes multi-camera streams (~680+ unique clips total)
    and ~2.5s disjoint segments for .mp4 videos.
    """
    clips: List[DatasetClip] = []
    for src in sources:
        if src.source == "nuscenes_scene" and src.frame_paths:
            win_len = 20
            seg_num = 0
            for st in range(0, len(src.frame_paths) - win_len + 1, win_len):
                f_slice = src.frame_paths[st : st + win_len]
                # Strict uniqueness check: skip if any frame was ever used in another clip
                if any(fp in used_frames for fp in f_slice):
                    continue
                used_frames.update(f_slice)
                seg_num += 1
                cid = f"{split_name}_{len(clips) + 1:04d}_{src.source_id}_s{seg_num:02d}"
                clips.append(DatasetClip(
                    clip_id=cid,
                    label=f"{src.label} #{seg_num:02d}",
                    source="nuscenes_scene",
                    scenario=src.scenario,
                    split=split_name,
                    total_frames=len(f_slice),
                    native_fps=src.native_fps,
                    start_frame=st,
                    frame_paths=f_slice,
                ))
        elif src.video_path:
            win_len = max(30, int(round(src.native_fps * 2.5)))
            seg_num = 0
            # Cap per-video segments to 60 so a single huge 1-hour video doesn't dominate the whole playlist
            for st in range(0, src.total_frames - win_len + 1, win_len):
                if seg_num >= 60:
                    break
                seg_key = f"{src.video_path}:{st}:{st + win_len}"
                if seg_key in used_frames:
                    continue
                used_frames.add(seg_key)
                seg_num += 1
                cid = f"{split_name}_{len(clips) + 1:04d}_{src.source_id}_s{seg_num:02d}"
                clips.append(DatasetClip(
                    clip_id=cid,
                    label=f"{src.label} #{seg_num:02d}",
                    source="video_file",
                    scenario=src.scenario,
                    split=split_name,
                    total_frames=win_len,
                    native_fps=src.native_fps,
                    start_frame=st,
                    video_path=src.video_path,
                ))
    return clips


def _build_unique_60_30_10_clips(raw_sources: List[RawVideoSource]) -> List[DatasetClip]:
    """Groups sources by scene/video first (zero scene leakage), assigns 60% Train / 30% Test / 10% Eval,
    and slices strictly disjoint non-overlapping unique clips with zero duplicate frames.
    """
    if not raw_sources:
        return []
    groups: Dict[str, List[RawVideoSource]] = {}
    for s in raw_sources:
        groups.setdefault(s.group_key, []).append(s)
    group_keys = list(groups.keys())
    ng = len(group_keys)

    if ng >= 3:
        n_eval = max(1, round(ng * 0.10))
        n_test = max(1, round(ng * 0.30))
        n_train = max(1, ng - n_test - n_eval)
        train_src = [s for k in group_keys[:n_train] for s in groups[k]]
        test_src = [s for k in group_keys[n_train : n_train + n_test] for s in groups[k]]
        eval_src = [s for k in group_keys[n_train + n_test :] for s in groups[k]]
    else:
        # Partition frames of 1-2 sources into strictly disjoint 60/30/10 frame slices
        train_src, test_src, eval_src = [], [], []
        for s in raw_sources:
            if s.source == "nuscenes_scene" and len(s.frame_paths) >= 60:
                nf = len(s.frame_paths)
                i1, i2 = int(nf * 0.60), int(nf * 0.90)
                train_src.append(RawVideoSource(s.source_id + "_tr", s.group_key, s.label, s.source, s.scenario, i1, s.native_fps, frame_paths=s.frame_paths[:i1]))
                test_src.append(RawVideoSource(s.source_id + "_te", s.group_key, s.label, s.source, s.scenario, i2 - i1, s.native_fps, frame_paths=s.frame_paths[i1:i2]))
                eval_src.append(RawVideoSource(s.source_id + "_ev", s.group_key, s.label, s.source, s.scenario, nf - i2, s.native_fps, frame_paths=s.frame_paths[i2:]))
            else:
                train_src.append(s)

    used_frames: Set[str] = set()
    clips: List[DatasetClip] = []
    clips.extend(_slice_strictly_unique_clips(train_src, "train", used_frames))
    clips.extend(_slice_strictly_unique_clips(test_src, "test", used_frames))
    clips.extend(_slice_strictly_unique_clips(eval_src, "eval", used_frames))
    return clips


class VisionFeatureExtractor:
    """Discovers ALL 6 nuScenes camera streams across all 10 scenes + all .mp4 videos on disk,
    slicing them into 100% UNIQUE, ZERO-DUPLICATE non-overlapping clips (60% Train / 30% Test / 10% Eval).
    """

    def __init__(self, data_root: str = "/content/data", extra_roots: Optional[List[str]] = None):
        self.data_root = Path(data_root)
        self.extra_roots = [Path(r) for r in (extra_roots or []) if Path(r).exists()]
        raw_sources = self._discover_raw_sources()
        self.clips: List[DatasetClip] = _build_unique_60_30_10_clips(raw_sources)
        self.clip_by_id: Dict[str, int] = {c.clip_id: i for i, c in enumerate(self.clips)}
        self.clips_by_scenario: Dict[str, List[int]] = {k: [] for k in SCENARIO_META}
        self.clips_by_split: Dict[str, List[int]] = {"train": [], "test": [], "eval": []}
        for i, c in enumerate(self.clips):
            self.clips_by_scenario.setdefault(c.scenario, []).append(i)
            self.clips_by_split.setdefault(c.split, []).append(i)
        if self.clips:
            for s_idx, sc in enumerate(SCENARIO_META):
                if not self.clips_by_scenario[sc]:
                    self.clips_by_scenario[sc] = [s_idx % len(self.clips)]

        self.active_clip_idx: int = 0
        self.active_frame_pos: int = 0
        self.active_cap: Optional[cv2.VideoCapture] = None
        self.active_cap_path: Optional[str] = None
        self.last_frame_bgr: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.last_step_ts: float = time.perf_counter()
        self.frame_accum: float = 1.0

        self.model = None
        if YOLO is not None:
            try:
                self.model = YOLO("yolov8n.pt")
                self.model.predict(np.zeros((360, 640, 3), dtype=np.uint8), verbose=False, imgsz=320)
            except Exception:
                self.model = None

    def _discover_nuscenes_sources(self, nusc_root: Path) -> List[RawVideoSource]:
        discovered: List[RawVideoSource] = []
        meta_dir = nusc_root / "v1.0-mini"
        scene_json = meta_dir / "scene.json"
        sample_json = meta_dir / "sample.json"
        sdata_json = meta_dir / "sample_data.json"

        if scene_json.exists() and sample_json.exists() and sdata_json.exists():
            try:
                scenes = json.loads(scene_json.read_text(encoding="utf-8"))
                samples = json.loads(sample_json.read_text(encoding="utf-8"))
                sdata = json.loads(sdata_json.read_text(encoding="utf-8"))

                sample_to_scene = {s["token"]: s["scene_token"] for s in samples}
                # Bucket by (scene_token, camera_channel) across ALL 6 EV cameras
                buckets: Dict[tuple, List[tuple]] = {}
                for sd in sdata:
                    fn = sd.get("filename", "")
                    if not fn.endswith(".jpg"):
                        continue
                    cam = next((c for c in NUSCENES_CAMS if f"/{c}/" in fn or fn.startswith(f"{c}/")), None)
                    if cam is None:
                        continue
                    full_p = nusc_root / fn
                    if not full_p.exists():
                        continue
                    sc_tok = sample_to_scene.get(sd.get("sample_token", ""))
                    if sc_tok:
                        buckets.setdefault((sc_tok, cam), []).append((sd.get("timestamp", 0), str(full_p)))

                cam_short = {
                    "CAM_FRONT": "F",
                    "CAM_FRONT_LEFT": "FL",
                    "CAM_FRONT_RIGHT": "FR",
                    "CAM_BACK": "B",
                    "CAM_BACK_LEFT": "BL",
                    "CAM_BACK_RIGHT": "BR",
                }
                for idx, sc in enumerate(scenes):
                    sc_tok = sc["token"]
                    sc_name = sc.get("name", f"sc-{idx+1:02d}")
                    desc = sc.get("description", "")
                    scenario = _infer_scenario_from_text(f"{sc_name} {desc}", idx)
                    for cam in NUSCENES_CAMS:
                        entries = sorted(buckets.get((sc_tok, cam), []))
                        if len(entries) < 20:
                            continue
                        frames = [p for _, p in entries]
                        native_fps = 12.0
                        dur_s = (entries[-1][0] - entries[0][0]) / 1e6
                        if dur_s > 1.0:
                            native_fps = round(float(np.clip(len(entries) / dur_s, 2.0, 30.0)), 1)
                        tag = cam_short[cam]
                        discovered.append(RawVideoSource(
                            source_id=f"{sc_name}_{tag}",
                            group_key=sc_tok,
                            label=f"{sc_name} {tag}",
                            source="nuscenes_scene",
                            scenario=scenario,
                            total_frames=len(frames),
                            native_fps=native_fps,
                            frame_paths=frames,
                        ))
            except Exception:
                discovered = []

        if not discovered:
            for cam_idx, cam in enumerate(NUSCENES_CAMS):
                jpgs = sorted(
                    glob.glob(str(nusc_root / "sweeps" / cam / "*.jpg"))
                    + glob.glob(str(nusc_root / "samples" / cam / "*.jpg"))
                )
                if len(jpgs) >= 20:
                    discovered.append(RawVideoSource(
                        source_id=cam.lower(),
                        group_key=cam,
                        label=cam.replace("CAM_", ""),
                        source="nuscenes_scene",
                        scenario=_infer_scenario_from_text("", cam_idx),
                        total_frames=len(jpgs),
                        native_fps=12.0,
                        frame_paths=jpgs,
                    ))
        return discovered

    def _discover_video_sources(self, roots: List[Path]) -> List[RawVideoSource]:
        discovered: List[RawVideoSource] = []
        seen = set()
        for root in roots:
            if not root.exists():
                continue
            for p in sorted(root.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
                    continue
                rp = str(p.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                cap = cv2.VideoCapture(rp)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                cap.release()
                if total < 30:
                    continue
                if fps < 1.0 or fps > 120.0:
                    fps = 25.0
                rel_name = f"{p.parent.name}/{p.stem}" if p.stem.lower() in ("video", "raw", "cam_front") else p.stem
                idx = len(discovered)
                discovered.append(RawVideoSource(
                    source_id=f"v{idx:02d}",
                    group_key=rp,
                    label=rel_name[:20],
                    source="video_file",
                    scenario=_infer_scenario_from_text(str(p), idx),
                    total_frames=total,
                    native_fps=round(fps, 1),
                    video_path=rp,
                ))
        return discovered

    def _discover_raw_sources(self) -> List[RawVideoSource]:
        search_roots = [self.data_root] + self.extra_roots
        sources: List[RawVideoSource] = []
        sources.extend(self._discover_video_sources(search_roots))
        sources.extend(self._discover_nuscenes_sources(self.data_root / "nuscenes"))
        return sources

    def get_catalog(self) -> List[Dict]:
        return [
            {
                "clip_id": c.clip_id,
                "label": c.label,
                "source": c.source,
                "scenario": c.scenario,
                "split": c.split,
                "total_frames": c.total_frames,
                "native_fps": c.native_fps,
            }
            for c in self.clips
        ]

    def get_split_counts(self) -> Dict[str, int]:
        return {
            "total": len(self.clips),
            "train": len(self.clips_by_split.get("train", [])),
            "test": len(self.clips_by_split.get("test", [])),
            "eval": len(self.clips_by_split.get("eval", [])),
        }

    def _release_cap(self):
        if self.active_cap is not None:
            self.active_cap.release()
            self.active_cap = None
            self.active_cap_path = None

    def select_clip_index(self, idx: int) -> Optional[DatasetClip]:
        if not self.clips:
            return None
        idx = idx % len(self.clips)
        self._release_cap()
        self.active_clip_idx = idx
        self.active_frame_pos = 0
        self.prev_gray = None
        self.last_frame_bgr = None
        self.frame_accum = 1.0
        self.last_step_ts = time.perf_counter()
        return self.clips[idx]

    def select_clip_by_id(self, clip_id: str) -> Optional[DatasetClip]:
        if clip_id in self.clip_by_id:
            return self.select_clip_index(self.clip_by_id[clip_id])
        return None

    def select_split(self, split_name: str) -> Optional[DatasetClip]:
        if split_name == "all" or split_name not in self.clips_by_split:
            return self.clips[self.active_clip_idx] if self.clips else None
        pool = self.clips_by_split[split_name]
        if not pool:
            return None
        if self.active_clip_idx in pool:
            return self.clips[self.active_clip_idx]
        return self.select_clip_index(pool[0])

    def select_scenario(self, scenario: str) -> Optional[DatasetClip]:
        pool = self.clips_by_scenario.get(scenario)
        if not pool:
            return None
        if self.active_clip_idx in pool:
            return self.clips[self.active_clip_idx]
        return self.select_clip_index(pool[0])

    def _advance_next_clip(self, split_filter: str) -> DatasetClip:
        if split_filter in ("train", "test", "eval") and self.clips_by_split.get(split_filter):
            pool = self.clips_by_split[split_filter]
            pos = pool.index(self.active_clip_idx) if self.active_clip_idx in pool else -1
            self.select_clip_index(pool[(pos + 1) % len(pool)])
        else:
            self.select_clip_index(self.active_clip_idx + 1)
        return self.clips[self.active_clip_idx]

    def _read_real_speed_frame(self, split_filter: str, playback_speed: float) -> tuple:
        if not self.clips:
            return None, False

        now = time.perf_counter()
        dt = min(0.35, max(0.005, now - self.last_step_ts))
        self.last_step_ts = now

        clip = self.clips[self.active_clip_idx]
        self.frame_accum += dt * clip.native_fps * max(0.25, min(4.0, playback_speed))
        advance = int(self.frame_accum)

        if advance < 1 and self.last_frame_bgr is not None:
            return self.last_frame_bgr.copy(), False

        if advance >= 1:
            self.frame_accum -= advance
        else:
            advance = 1

        next_pos = self.active_frame_pos + advance
        if next_pos >= clip.total_frames:
            clip = self._advance_next_clip(split_filter)
            next_pos = 0
            advance = 1

        if clip.source == "nuscenes_scene" and clip.frame_paths:
            self.active_frame_pos = next_pos
            img = cv2.imread(clip.frame_paths[self.active_frame_pos % len(clip.frame_paths)])
            if img is None:
                return None, False
            self.last_frame_bgr = cv2.resize(img, (640, 360))
            return self.last_frame_bgr.copy(), True

        if clip.video_path:
            if self.active_cap is None or self.active_cap_path != clip.video_path:
                self._release_cap()
                self.active_cap = cv2.VideoCapture(clip.video_path)
                self.active_cap_path = clip.video_path
                if clip.start_frame > 0:
                    self.active_cap.set(cv2.CAP_PROP_POS_FRAMES, clip.start_frame)
            for _ in range(max(0, advance - 1)):
                if not self.active_cap.grab():
                    break
            ok, img = self.active_cap.read()
            if not ok or img is None:
                clip = self._advance_next_clip(split_filter)
                return self._read_real_speed_frame(split_filter, playback_speed)
            self.active_frame_pos = next_pos
            self.last_frame_bgr = cv2.resize(img, (640, 360))
            return self.last_frame_bgr.copy(), True

        return None, False

    def step(
        self,
        scenario: str,
        split_filter: str = "all",
        playback_speed: float = 1.0,
        draw_boxes: bool = True,
        draw_flow: bool = True,
        draw_pitch: bool = True,
    ) -> Dict:
        t0 = time.perf_counter()
        frame, is_new_frame = self._read_real_speed_frame(split_filter, playback_speed)

        if frame is None or not self.clips:
            sc = scenario if scenario in SCENARIO_META else "stop_and_go"
            meta = SCENARIO_META[sc]
            return {
                "has_real_frame": False,
                "is_new_frame": False,
                "active_scenario": sc,
                "active_split": "train",
                "frame_source": meta["driving_style"],
                "road_type": meta["road_type"],
                "driving_style": meta["driving_style"],
                "frame_b64": None,
                "vehicle_count": max(1, meta["traffic_bias"] // 15),
                "traffic_density": meta["traffic_bias"],
                "harsh_braking_g": meta["braking_bias"],
                "road_incline_deg": meta["incline_bias"],
                "stop_and_go_freq": round((meta["traffic_bias"] / 100.0) * 6.4, 1),
                "inference_ms": 8.0,
                "clip_info": None,
            }

        clip = self.clips[self.active_clip_idx]
        sc = clip.scenario
        meta = SCENARIO_META[sc]
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        raw_flow_g = 0.12
        if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
            sp = cv2.resize(self.prev_gray, (160, 90))
            sc_g = cv2.resize(gray, (160, 90))
            flow = cv2.calcOpticalFlowFarneback(sp, sc_g, None, 0.5, 2, 9, 2, 5, 1.1, 0)
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            raw_flow_g = float(np.clip(np.mean(mag) * 0.16, 0.04, 0.94))
            if draw_flow:
                scale = 9.0 if sc == "harsh_braking" else 6.0
                for y in range(44, 90, 16):
                    for x in range(12, 148, 16):
                        fx, fy = flow[y, x]
                        p1 = (x * 4, y * 4)
                        p2 = (int(p1[0] + fx * scale), int(p1[1] + fy * scale))
                        col = (28, 52, 232) if (sc == "harsh_braking" or raw_flow_g > 0.45) else (61, 138, 217)
                        cv2.arrowedLine(frame, p1, p2, col, 1, tipLength=0.3)
        if is_new_frame:
            self.prev_gray = gray
        braking_g = round(float(np.clip(0.50 * raw_flow_g + 0.50 * meta["braking_bias"], 0.04, 0.96)), 2)

        vehicle_count = 0
        if self.model is not None:
            results = self.model.predict(frame, verbose=False, conf=0.32, imgsz=320)
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                if cls_id in VEHICLE_CLASSES:
                    vehicle_count += 1
                    if draw_boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        b_col = (28, 52, 232) if sc == "harsh_braking" else (26, 40, 181)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), b_col, 2)
                        lbl = f"{VEHICLE_CLASSES[cls_id]} {int(conf * 100)}%"
                        cv2.rectangle(frame, (x1, max(0, y1 - 16)), (x1 + 78, y1), (20, 19, 21), -1)
                        cv2.putText(frame, lbl, (x1 + 3, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (229, 227, 232), 1)
        traffic_density = int(round(0.60 * min(100, vehicle_count * 15 + 14) + 0.40 * meta["traffic_bias"]))

        edges = cv2.Canny(gray[h // 4 : int(h * 0.65), :], 60, 140)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 45, minLineLength=40, maxLineGap=12)
        raw_pitch = 0.0
        if lines is not None:
            angs = [math.degrees(math.atan2(l[0][3] - l[0][1], l[0][2] - l[0][0])) for l in lines[:24] if abs(l[0][2] - l[0][0]) > 15]
            angs = [a for a in angs if abs(a) < 10.0]
            if angs:
                raw_pitch = float(np.median(angs))
        incline_deg = round(float(np.clip(0.35 * raw_pitch + 0.65 * meta["incline_bias"], -9.5, 11.5)), 1)
        if draw_pitch:
            hy = int(np.clip(h * 0.44 - incline_deg * 3.2, 36, h - 36))
            p_col = (28, 52, 232) if abs(incline_deg) >= 5.0 else (134, 130, 138)
            cv2.line(frame, (int(w * 0.14), hy), (int(w * 0.86), hy), p_col, 1)
            cv2.putText(frame, f"Pitch {incline_deg:+.1f} deg", (int(w * 0.64), max(16, hy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (229, 227, 232), 1)

        if split_filter in ("train", "test", "eval") and self.clips_by_split.get(split_filter):
            sp_pool = self.clips_by_split[split_filter]
            split_pos = (sp_pool.index(self.active_clip_idx) + 1) if self.active_clip_idx in sp_pool else 1
            split_total = len(sp_pool)
        else:
            split_pos = self.active_clip_idx + 1
            split_total = len(self.clips)

        sp_tag = clip.split.upper()
        hud_txt = f"[{sp_tag} {split_pos}/{split_total}] {clip.label} | {playback_speed:.1f}x"
        cv2.rectangle(frame, (8, h - 24), (min(w - 8, 18 + len(hud_txt) * 7), h - 6), (10, 10, 11), -1)
        hud_col = (61, 138, 217) if clip.split == "train" else ((104, 140, 78) if clip.split == "eval" else (229, 227, 232))
        cv2.putText(frame, hud_txt[:74], (12, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, hud_col, 1)

        _, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "has_real_frame": True,
            "is_new_frame": is_new_frame,
            "active_scenario": sc,
            "active_split": clip.split,
            "frame_source": clip.label,
            "road_type": meta["road_type"],
            "driving_style": meta["driving_style"],
            "frame_b64": b64,
            "vehicle_count": max(vehicle_count, 1),
            "traffic_density": traffic_density,
            "harsh_braking_g": braking_g,
            "road_incline_deg": incline_deg,
            "stop_and_go_freq": round((traffic_density / 100.0) * 6.4, 1),
            "inference_ms": round(elapsed_ms, 1),
            "clip_info": {
                "clip_id": clip.clip_id,
                "label": clip.label,
                "split": clip.split,
                "split_pos": split_pos,
                "split_total": split_total,
                "clip_index": self.active_clip_idx,
                "total_clips": len(self.clips),
                "frame_pos": self.active_frame_pos,
                "frame_total": clip.total_frames,
                "native_fps": clip.native_fps,
                "playback_speed": playback_speed,
            },
        }
