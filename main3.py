#!/usr/bin/env python3
"""AI-based dynamic traffic management demo for a four-way intersection.

Run with Python 3.9+ and OpenCV/NumPy. By default the program trains an
ambulance detector from ``ambulance_dataset`` before opening the traffic
dashboard. Install Ultralytics with ``pip install ultralytics``. Vehicle
detection uses the pretrained COCO model and the trained ambulance detector
together, since an ambulance-only dataset cannot teach the other vehicle classes.

Emergency vehicle recognition is meaningful only with a custom model whose
class names include ambulance/fire truck/police car. Standard COCO weights do
not contain those labels and are never silently treated as an emergency model.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class Config:
    road_names: Tuple[str, ...] = ("NORTH", "EAST", "SOUTH", "WEST")
    weights: str = "yolo11n.pt"
    emergency_weights: Optional[str] = None
    vehicle_class_ids: Tuple[int, ...] = (2, 3, 5, 7)
    vehicle_names: Dict[int, str] = field(default_factory=lambda: {
        2: "car", 3: "motorcycle", 5: "bus", 7: "truck"
    })
    emergency_aliases: Tuple[str, ...] = (
        "ambulance", "fire truck", "firetruck", "police car", "police vehicle"
    )
    emergency_confidence: float = 0.50
    ambulance_visual_heuristic: bool = True
    ambulance_confirm_frames: int = 3
    detection_confidence: float = 0.25
    base_green_seconds: float = 10.0
    alpha_seconds_per_vehicle: float = 2.5
    min_green_seconds: float = 10.0
    max_green_seconds: float = 60.0
    yellow_seconds: float = 3.0
    adverse_yellow_seconds: float = 5.0
    adverse_green_buffer_seconds: float = 5.0
    emergency_failsafe_seconds: float = 45.0
    emergency_track_grace_seconds: float = 1.5
    starvation_cycles: int = 2
    fog_contrast_threshold: float = 0.52
    fog_luminance_threshold: float = 100.0
    fog_sv_threshold: float = 0.70
    fog_dark_channel_threshold: float = 45.0
    fog_score_threshold: float = 0.42
    rain_streak_threshold: float = 0.0004
    rain_noise_threshold: float = 2.0
    rain_score_threshold: float = 0.50
    frame_width: int = 640
    frame_height: int = 360
    output_width: int = 1280
    output_height: int = 720
    static_average_delay_seconds: float = 45.0
    log_level: str = "INFO"


def log_event(category: str, message: str, level: int = logging.INFO) -> None:
    logging.log(level, "[%s] [%s] %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), category, message)


class WeatherAnalyzer:
    """Deterministic per-frame fog and rain heuristics; not a safety-certified sensor."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.previous_gray: Dict[int, np.ndarray] = {}
        self.history: Dict[int, Dict[str, List[bool]]] = {}

    def analyze(self, frame: np.ndarray, lane_index: int = 0) -> Dict[str, Any]:
        if frame is None or frame.size == 0:
            return {"fog": False, "rain": False, "contrast": 0.0, "luminance": 0.0,
                    "sv": 0.0, "streak": 0.0, "noise": 0.0,
                    "fog_score": 0.0, "rain_score": 0.0}
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        gray_u8 = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = gray_u8.astype(np.float32)
        # Restrict haze estimates to the lower road-facing part of the image;
        # sky, signage, and headlights can otherwise dominate the statistics.
        y_start = int(small.shape[0] * .20)
        road_bgr = small[y_start:, :, :]
        road_gray = gray[y_start:, :]
        road_hsv = hsv[y_start:, :, :]
        road_lab = lab[y_start:, :, :]
        luminance = float(np.mean(road_lab[:, :, 0]))
        lo, hi = np.percentile(road_gray, (10, 90))
        # Percentile contrast is less sensitive to isolated headlights and
        # dark pixels than a max/min Michelson contrast measurement.
        contrast = float((hi - lo) / 255.0)
        saturation = float(np.mean(road_hsv[:, :, 1])) / 255.0
        value = float(np.mean(road_hsv[:, :, 2])) / 255.0
        sv_ratio = saturation / max(value, 0.05)
        # Dark-channel prior: clear outdoor scenes usually contain locally
        # dark pixels, while atmospheric scattering lifts those dark regions.
        channel_min = np.min(road_bgr, axis=2)
        dark_channel = cv2.erode(channel_min, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        dark_channel_mean = float(np.mean(dark_channel))

        # Rain streaks are thin and mostly vertical, but often slanted by wind
        # or camera perspective. Use a small bank of oriented line kernels.
        blurred = cv2.GaussianBlur(gray_u8, (3, 3), 0.8)
        highpass = cv2.absdiff(gray_u8, blurred)
        oriented_kernels = []
        for size in (5, 7, 9):
            for angle in (-25, -12, 0, 12, 25):
                kernel = np.zeros((size, size), dtype=np.uint8)
                center = size // 2
                half_length = center
                radians = np.deg2rad(angle)
                dx = int(round(half_length * np.sin(radians)))
                dy = int(round(half_length * np.cos(radians)))
                cv2.line(kernel, (center-dx, center-dy), (center+dx, center+dy), 1, 1)
                oriented_kernels.append(kernel)

        def line_response(image: np.ndarray) -> np.ndarray:
            response = np.zeros_like(image)
            for directional_kernel in oriented_kernels:
                opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, directional_kernel)
                response = np.maximum(response, opened)
            return response

        streak_response = line_response(highpass)
        spatial_candidates = (streak_response > 10).astype(np.uint8) * 255
        laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        noise_variance = float(np.var(laplacian))

        # Moving rain can be clearer in temporal differences than in a single
        # frame. Each road stores its own previous image to avoid cross-lane
        # differences when the four feeds are processed synchronously.
        previous = self.previous_gray.get(lane_index)
        temporal_density = 0.0
        temporal_count = 0
        temporal_cells = 0
        if previous is not None and previous.shape == gray_u8.shape:
            difference = cv2.absdiff(gray_u8, previous)
            _, motion_binary = cv2.threshold(difference, 15, 255, cv2.THRESH_BINARY)
            # Identify and mask broad moving objects (cars, buses, shadows).
            # Their long vertical edges were the main source of false rain hits.
            closed_motion = cv2.morphologyEx(
                motion_binary, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
            motion_labels, motion_map, motion_stats, _ = cv2.connectedComponentsWithStats(
                closed_motion, connectivity=8)
            vehicle_motion_mask = np.zeros_like(motion_binary)
            for label in range(1, motion_labels):
                x, y, comp_w, comp_h, area = [int(v) for v in motion_stats[label]]
                if area >= 80 and (comp_w >= 9 or comp_h >= 18):
                    pad = 3
                    cv2.rectangle(vehicle_motion_mask,
                                  (max(0, x-pad), max(0, y-pad)),
                                  (min(gray_u8.shape[1]-1, x+comp_w+pad),
                                   min(gray_u8.shape[0]-1, y+comp_h+pad)), 255, -1)
            rain_motion = cv2.bitwise_and(motion_binary, cv2.bitwise_not(vehicle_motion_mask))
            moving_streaks = line_response(rain_motion)
            candidate_binary = (moving_streaks > 120).astype(np.uint8) * 255
            comp_count, comp_labels, comp_stats, comp_centers = cv2.connectedComponentsWithStats(
                candidate_binary, connectivity=8)
            occupied_cells = set()
            accepted_area = 0
            for label in range(1, comp_count):
                x, y, comp_w, comp_h, area = [int(v) for v in comp_stats[label]]
                # A rain streak should be narrow, elongated, and short. Discard
                # broad scene changes and tiny compression/noise components.
                if (4 <= area <= 100 and 1 <= comp_w <= 6 and comp_h >= 5 and
                        comp_h >= 1.35 * comp_w):
                    temporal_count += 1
                    accepted_area += area
                    center_x, center_y = comp_centers[label]
                    occupied_cells.add((min(3, int(center_x * 4 / gray_u8.shape[1])),
                                        min(2, int(center_y * 3 / gray_u8.shape[0]))))
            temporal_cells = len(occupied_cells)
            temporal_density = float(accepted_area) / float(candidate_binary.size)
        self.previous_gray[lane_index] = gray_u8
        spatial_density = float(np.count_nonzero(spatial_candidates)) / float(spatial_candidates.size)
        streak_measure = max(spatial_density, temporal_density)
        count_score = min(temporal_count / 12.0, 1.0)
        spread_score = min(temporal_cells / 6.0, 1.0)
        spatial_score = min(spatial_density / .003, 1.0)
        rain_score = float(.60 * count_score + .25 * spread_score + .15 * spatial_score)
        raw_rain = (rain_score >= self.config.rain_score_threshold and
                    temporal_count >= 6 and temporal_cells >= 3 and
                    temporal_density >= self.config.rain_streak_threshold)

        contrast_haze = np.clip((self.config.fog_contrast_threshold - contrast) / .32, 0.0, 1.0)
        saturation_haze = np.clip((self.config.fog_sv_threshold - sv_ratio) / .50, 0.0, 1.0)
        brightness_haze = np.clip((luminance - self.config.fog_luminance_threshold) / 75.0, 0.0, 1.0)
        dark_channel_haze = np.clip((dark_channel_mean - self.config.fog_dark_channel_threshold) / 70.0, 0.0, 1.0)
        fog_score = float(.40 * contrast_haze + .18 * saturation_haze +
                          .15 * brightness_haze + .27 * dark_channel_haze)
        raw_fog = fog_score >= self.config.fog_score_threshold
        lane_history = self.history.setdefault(lane_index, {"fog": [], "rain": []})
        lane_history["fog"].append(bool(raw_fog))
        lane_history["rain"].append(bool(raw_rain))
        lane_history["fog"] = lane_history["fog"][-5:]
        lane_history["rain"] = lane_history["rain"][-5:]
        # Require repeated evidence to suppress one-frame glare, compression
        # artifacts, and vehicle edges while still responding quickly.
        fog = sum(lane_history["fog"]) >= 3
        rain = sum(lane_history["rain"]) >= 3
        return {"fog": bool(fog), "rain": bool(rain), "contrast": contrast,
                "luminance": luminance, "sv": sv_ratio, "streak": streak_measure,
                "noise": noise_variance, "dark_channel": dark_channel_mean,
                "fog_score": fog_score, "rain_score": rain_score}


class VideoSource:
    """Video file or deterministic animated synthetic road feed."""

    def __init__(self, index: int, path: Optional[str]) -> None:
        self.index = index
        self.path = path
        self.cap: Optional[cv2.VideoCapture] = None
        self.synthetic = False
        self.ended = False
        self.last_frame: Optional[np.ndarray] = None
        self.frame_no = 0
        self.synthetic_tracks: Dict[int, Dict[str, Any]] = {}
        if path:
            candidate = Path(path).expanduser()
            if candidate.suffix.lower() == ".mp3":
                log_event("INPUT", f"Road {index + 1}: '{candidate}' is MP3 audio, not a video. Use an MP4 video file; using synthetic feed.", logging.ERROR)
                self.synthetic = True
                log_event("INPUT", f"Road {index + 1}: synthetic feed active.")
                return
            if candidate.is_file():
                # MP4 decoding depends on the OpenCV video backend and the
                # codecs available on the host. Try FFmpeg first, then the
                # Windows Media Foundation backend, then OpenCV auto-detect.
                backends: List[Tuple[int, str]] = []
                if hasattr(cv2, "CAP_FFMPEG"):
                    backends.append((cv2.CAP_FFMPEG, "FFmpeg"))
                if hasattr(cv2, "CAP_MSMF"):
                    backends.append((cv2.CAP_MSMF, "Media Foundation"))
                backends.append((cv2.CAP_ANY, "automatic"))
                attempted = set()
                for backend, backend_name in backends:
                    if backend in attempted:
                        continue
                    attempted.add(backend)
                    cap = cv2.VideoCapture()
                    try:
                        opened = cap.open(str(candidate), backend)
                        if opened and cap.isOpened():
                            ok, frame = cap.read()
                            if ok and frame is not None and frame.size:
                                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                self.cap = cap
                                self.last_frame = frame
                                log_event("INPUT", f"Road {index + 1}: opened '{candidate.name}' using {backend_name} backend.")
                                return
                    except cv2.error as exc:
                        log_event("INPUT", f"Road {index + 1}: {backend_name} backend could not open '{candidate.name}': {exc}", logging.DEBUG)
                    cap.release()
                log_event("INPUT", f"Road {index + 1}: unable to decode '{candidate}'. For MP4, install a full FFmpeg-enabled OpenCV build (pip install --upgrade opencv-python); using synthetic feed.", logging.ERROR)
            else:
                log_event("INPUT", f"Road {index + 1}: file '{candidate}' does not exist; using synthetic feed.", logging.ERROR)
        self.synthetic = True
        log_event("INPUT", f"Road {index + 1}: synthetic feed active.")

    def read(self) -> Tuple[Optional[np.ndarray], List[Dict[str, Any]], bool]:
        self.frame_no += 1
        if self.synthetic:
            frame, objects = self._synthetic_frame()
            self.last_frame = frame
            return frame, objects, False
        assert self.cap is not None
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.last_frame = frame
            return frame, [], False
        # Rewind on end-of-file. If a codec cannot seek, hold the last frame.
        if self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
            ok, frame = self.cap.read()
            if ok and frame is not None:
                self.last_frame = frame
                log_event("INPUT", f"Road {self.index + 1}: video reached EOF and was looped.")
                return frame, [], False
        self.ended = True
        return self.last_frame, [], True

    def _synthetic_frame(self) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        w, h = 960, 540
        frame = np.full((h, w, 3), (54, 57, 58), dtype=np.uint8)
        cv2.rectangle(frame, (0, 0), (w, h), (70, 105, 60), -1)
        cv2.rectangle(frame, (int(w * .10), 0), (int(w * .90), h), (48, 49, 50), -1)
        cv2.line(frame, (w // 2, 0), (w // 2, h), (205, 205, 205), 3, cv2.LINE_AA)
        cv2.line(frame, (int(w*.10), h//2), (int(w*.90), h//2), (232, 232, 232), 4)
        for y in range(20, h, 82):
            cv2.line(frame, (w//2, y), (w//2, min(y+38, h)), (220, 190, 100), 3)
        rng = np.random.default_rng(173 + self.index)
        count = 2 + (self.index % 3)
        objects: List[Dict[str, Any]] = []
        for slot in range(count):
            track_id = self.index * 1000 + slot + 1
            direction = 1 if slot % 2 == 0 else -1
            speed = 3 + (slot % 3)
            y = int((self.frame_no * speed * direction + 135 + slot * 126) % (h + 100))
            if direction < 0:
                y = h - y
            x = int(w * (0.31 + (slot % 3) * 0.18) + 20 * math.sin(self.frame_no / 35 + slot))
            bw, bh = 46, 76
            emergency = (slot == 0 and self.index == 1 and (self.frame_no // 180) % 2 == 1)
            color = (20, 30, 225) if emergency else tuple(int(v) for v in rng.integers(80, 230, 3))
            x1, y1 = max(0, x-bw//2), max(0, y-bh//2)
            x2, y2 = min(w-1, x+bw//2), min(h-1, y+bh//2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(frame, (x1+8, y1+9), (x2-8, y1+22), (185, 215, 225), -1)
            cv2.rectangle(frame, (x1+7, y2-19), (x2-7, y2-7), (25, 28, 30), -1)
            if emergency:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, "EMS", (x1+4, y1+43), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 2)
            objects.append({"xyxy": (x1, y1, x2, y2), "confidence": .91,
                            "class_name": "ambulance" if emergency else "car",
                            "track_id": track_id, "emergency": emergency})
        cv2.putText(frame, f"SYNTHETIC ROAD {self.index+1}", (22, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, .75, (255,255,255), 2, cv2.LINE_AA)
        return frame, objects

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


class AmbulanceModelTrainer:
    """Validate a YOLO-format dataset, train an ambulance detector, and return best.pt."""

    IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    def __init__(self, dataset: Path, base_weights: str, output_dir: Path,
                 epochs: int = 100, image_size: int = 640, batch: int = 2,
                 device: Optional[Any] = 0) -> None:
        self.dataset = dataset.expanduser().resolve()
        self.base_weights = base_weights
        self.output_dir = output_dir.resolve()
        self.epochs = epochs
        self.image_size = image_size
        self.batch = batch
        self.device = device
        self.validation_yaml: Optional[Path] = None

    @staticmethod
    def _images(path: Path) -> List[Path]:
        if not path.is_dir():
            return []
        return [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in AmbulanceModelTrainer.IMAGE_SUFFIXES]

    @staticmethod
    def _label_files(image_dir: Path) -> List[Path]:
        candidates = [image_dir]
        if image_dir.parent.name.lower() == "images":
            # Dataset/images/train -> Dataset/labels/train
            candidates.append(image_dir.parent.parent / "labels" / image_dir.name)
        elif image_dir.name.lower() == "images":
            # Dataset/train/images -> Dataset/train/labels
            candidates.append(image_dir.parent / "labels")
        labels: Dict[str, Path] = {}
        for candidate in candidates:
            if candidate.is_dir():
                for label in candidate.rglob("*.txt"):
                    labels[str(label.resolve()).lower()] = label
        # Dataset/<split>/images labels live alongside images in some exports;
        # search its sibling labels directory as a final common layout.
        return list(labels.values())

    @staticmethod
    def _load_yaml_module() -> Any:
        try:
            import yaml  # type: ignore
            return yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required for YOLO dataset configuration. Install ultralytics and pyyaml.") from exc

    def _find_dataset_yaml(self) -> Optional[Path]:
        if self.dataset.is_file() and self.dataset.suffix.lower() in (".yaml", ".yml"):
            return self.dataset
        for name in ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml"):
            candidate = self.dataset / name
            if candidate.is_file():
                return candidate
        return None

    def _resolve_yaml_split(self, value: Any, data_root: Path, field_name: str) -> Any:
        if isinstance(value, list):
            resolved = [self._resolve_yaml_split(item, data_root, field_name) for item in value]
            return resolved
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError(f"Dataset YAML is missing a valid '{field_name}' path.")
        candidate = Path(value).expanduser()
        return str((candidate if candidate.is_absolute() else data_root / candidate).resolve())

    def _prepare_from_yaml(self, source_yaml: Path, output_yaml: Path) -> Path:
        yaml = self._load_yaml_module()
        try:
            raw = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
        except Exception as exc:
            raise RuntimeError(f"Could not read dataset YAML '{source_yaml}': {exc}") from exc
        if not isinstance(raw, dict):
            raise RuntimeError(f"Dataset YAML '{source_yaml}' must contain a mapping.")
        raw_root = Path(raw.get("path", source_yaml.parent)).expanduser()
        data_root = (raw_root if raw_root.is_absolute() else source_yaml.parent / raw_root).resolve()
        train = raw.get("train")
        val = raw.get("val", raw.get("valid", raw.get("validation")))
        test = raw.get("test")
        train = self._resolve_yaml_split(train, data_root, "train")
        val = self._resolve_yaml_split(val, data_root, "val/valid")
        names = raw.get("names")
        if isinstance(names, dict):
            names = [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
        elif isinstance(names, (tuple, list)):
            names = [str(name) for name in names]
        else:
            raise RuntimeError("Dataset YAML must define class names in a 'names' list or mapping.")
        if not names:
            raise RuntimeError("The dataset YAML has no class names.")
        ambulance_indices = [i for i, name in enumerate(names) if "ambulance" in name.lower()]
        if len(names) == 1:
            # Most ambulance-only datasets call their single class 'object' or
            # 'vehicle'. Rename class 0 so runtime preemption can identify it.
            names[0] = "ambulance"
        elif not ambulance_indices:
            raise RuntimeError("The dataset has multiple classes but none is named 'ambulance'. Rename the ambulance class in its data YAML.")
        output = {"path": str(data_root), "train": train, "val": val,
                  "names": {i: name for i, name in enumerate(names)}}
        if test:
            output["test"] = self._resolve_yaml_split(test, data_root, "test")
        output_yaml.parent.mkdir(parents=True, exist_ok=True)
        output_yaml.write_text(yaml.safe_dump(output, sort_keys=False), encoding="utf-8")
        for split_key in ("train", "val"):
            split_value = output[split_key]
            candidates = split_value if isinstance(split_value, list) else [split_value]
            if not any(self._images(Path(item)) for item in candidates):
                raise RuntimeError(f"Dataset YAML {split_key} path has no supported images: {split_value}")
        return output_yaml

    def _find_split_images(self, names: Sequence[str]) -> Optional[Path]:
        candidates: List[Path] = []
        for name in names:
            candidates.extend((self.dataset / "images" / name,
                               self.dataset / name / "images",
                               self.dataset / name))
        return next((candidate for candidate in candidates if self._images(candidate)), None)

    def _prepare_inferred_yaml(self, output_yaml: Path) -> Path:
        train_dir = self._find_split_images(("train",))
        val_dir = self._find_split_images(("valid", "val", "validation"))
        test_dir = self._find_split_images(("test",))
        if train_dir is None or val_dir is None:
            raise RuntimeError(
                f"Could not find train and valid image folders under '{self.dataset}'. Expected images/train + images/valid, or train/images + valid/images."
            )
        yaml = self._load_yaml_module()
        output: Dict[str, Any] = {"path": str(self.dataset), "train": str(train_dir),
                                  "val": str(val_dir), "names": {0: "ambulance"}}
        if test_dir is not None:
            output["test"] = str(test_dir)
        output_yaml.parent.mkdir(parents=True, exist_ok=True)
        output_yaml.write_text(yaml.safe_dump(output, sort_keys=False), encoding="utf-8")
        return output_yaml

    def prepare_dataset_yaml(self) -> Path:
        if not self.dataset.exists():
            raise RuntimeError(
                f"Ambulance dataset folder not found: '{self.dataset}'. Place ambulance_dataset beside the script/project, or use --dataset PATH."
            )
        output_yaml = self.output_dir / "ambulance_data.yaml"
        source_yaml = self._find_dataset_yaml()
        if source_yaml:
            self.validation_yaml = self._prepare_from_yaml(source_yaml, output_yaml)
            return source_yaml
        self.validation_yaml = self._prepare_inferred_yaml(output_yaml)
        return self.validation_yaml

    def train(self) -> Path:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Ultralytics is required to train the ambulance detector. Install it with: pip install ultralytics") from exc
        data_yaml = self.prepare_dataset_yaml()
        validation_yaml = self.validation_yaml or data_yaml
        data_config = self._load_yaml_module().safe_load(validation_yaml.read_text(encoding="utf-8")) or {}
        train_paths = data_config["train"] if isinstance(data_config["train"], list) else [data_config["train"]]
        val_paths = data_config["val"] if isinstance(data_config["val"], list) else [data_config["val"]]
        image_count = sum(len(self._images(Path(split))) for split in train_paths + val_paths)
        if image_count == 0:
            raise RuntimeError("No training or validation images were found in ambulance_dataset.")
        train_label_count = sum(len(self._label_files(Path(split))) for split in train_paths)
        val_label_count = sum(len(self._label_files(Path(split))) for split in val_paths)
        if train_label_count == 0 or val_label_count == 0:
            raise RuntimeError(
                "YOLO label .txt files were not found for both train and valid splits. "
                "Export ambulance_dataset in YOLO format (images plus matching labels/*.txt)."
            )
        log_event("TRAIN", f"Starting ambulance training from '{self.base_weights}' using {image_count} train/valid images.")
        model = YOLO(self.base_weights)
        train_args: Dict[str, Any] = {
            "data": str(data_yaml), "epochs": self.epochs, "imgsz": self.image_size,
            "batch": self.batch, "device": self.device, "workers": 0,
            "patience": 20, "project": "runs/ambulance",
            "name": "yolo11_ambulance", "exist_ok": True,
            "plots": True, "verbose": True
        }
        result = model.train(**train_args)
        save_dir = Path(getattr(result, "save_dir", Path("runs/ambulance/yolo11_ambulance")))
        best = save_dir / "weights" / "best.pt"
        if not best.is_file():
            raise RuntimeError(f"Training finished but best.pt was not created at '{best}'. Check the Ultralytics training output.")
        data = data_config
        if data.get("test"):
            try:
                log_event("TRAIN", "Evaluating the trained ambulance detector on the held-out test split.")
                YOLO(str(best)).val(data=str(validation_yaml), split="test", imgsz=self.image_size,
                                   device=self.device, verbose=True)
            except Exception as exc:
                log_event("TRAIN", f"Test-split evaluation could not complete: {exc}", logging.WARNING)
        log_event("TRAIN", f"Ambulance model training complete: {best}")
        return best.resolve()


class VehicleDetectorTracker:
    """Ultralytics detector/ByteTrack adapter with ROI filtering and safe fallback."""

    def __init__(self, config: Config, enable_model: bool = True) -> None:
        self.config = config
        self.enabled = enable_model
        self.model: Any = None
        self.emergency_model: Any = None
        self.model_names: Dict[int, str] = {}
        self.emergency_model_names: Dict[int, str] = {}
        self.model_error: Optional[str] = None
        self.roi_polygon = np.array([[.08, .32], [.92, .32], [.99, .98], [.01, .98]], dtype=np.float32)
        self.fallback_ids: Dict[int, int] = {}
        self.next_id = 1
        self.ambulance_streaks: Dict[Tuple[int, int], int] = defaultdict(int)
        if enable_model:
            self._load_model(config.weights)
            if self.model is None and config.weights != "yolov8n.pt":
                self._load_model("yolov8n.pt")
            if config.emergency_weights:
                self._load_emergency_model(config.emergency_weights)

    def _load_model(self, weights: str) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
            self.model = YOLO(weights)
            names = self.model.names
            self.model_names = {int(k): str(v).lower() for k, v in names.items()} if isinstance(names, dict) else {
                i: str(v).lower() for i, v in enumerate(names)}
            log_event("MODEL", f"Loaded '{weights}' with Ultralytics ByteTrack support.")
        except Exception as exc:
            self.model = None
            self.model_error = str(exc)
            log_event("MODEL", f"Could not load '{weights}' ({exc}); synthetic feeds use mock detections and video feeds show no boxes.", logging.WARNING)

    def _load_emergency_model(self, weights: str) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
            self.emergency_model = YOLO(weights)
            names = self.emergency_model.names
            self.emergency_model_names = ({int(k): str(v).lower() for k, v in names.items()}
                                          if isinstance(names, dict) else
                                          {i: str(v).lower() for i, v in enumerate(names)})
            if not any(self._is_emergency(name) for name in self.emergency_model_names.values()):
                if len(self.emergency_model_names) == 1:
                    self.emergency_model_names[next(iter(self.emergency_model_names))] = "ambulance"
                else:
                    raise RuntimeError("The custom model has multiple classes but no class name contains 'ambulance'.")
            log_event("MODEL", f"Loaded trained ambulance detector '{weights}' with its own ByteTrack instance.")
        except Exception as exc:
            self.emergency_model = None
            log_event("MODEL", f"Could not load trained ambulance weights '{weights}': {exc}", logging.ERROR)

    def roi_points(self, width: int, height: int) -> np.ndarray:
        return (self.roi_polygon * np.array([width, height], dtype=np.float32)).astype(np.int32)

    def _inside_roi(self, box: Sequence[float], width: int, height: int) -> bool:
        cx, cy = (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0
        return cv2.pointPolygonTest(self.roi_points(width, height), (cx, cy), False) >= 0

    def process(self, frame: np.ndarray, road_index: int,
                mock_objects: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        h, w = frame.shape[:2]
        result_objects: List[Dict[str, Any]] = []
        # Synthetic feeds include deterministic ground-truth objects. Prefer
        # those over trying to recognize the deliberately simple demo shapes
        # with a neural model; this guarantees a useful dashboard without
        # downloading weights or depending on model accuracy for the demo.
        if mock_objects is not None:
            for source_object in mock_objects:
                obj = dict(source_object)
                obj["in_roi"] = self._inside_roi(obj["xyxy"], w, h)
                obj["emergency"] = bool(obj.get("emergency")) and obj["in_roi"]
                obj["detection_source"] = "synthetic"
                result_objects.append(obj)
            return result_objects
        def collect(model: Any, names: Dict[int, str], emergency_only: bool,
                    track_namespace: int, source_name: str) -> List[Dict[str, Any]]:
            objects: List[Dict[str, Any]] = []
            if model is None:
                return objects
            try:
                result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                     conf=self.config.detection_confidence, verbose=False)[0]
                boxes = result.boxes
                if boxes is None:
                    return objects
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.full(len(xyxy), -1)
                for box, confidence, class_id, raw_track_id in zip(xyxy, confs, classes, ids):
                    class_name = names.get(int(class_id), str(class_id)).lower()
                    is_emergency = self._is_emergency(class_name)
                    if emergency_only and len(names) == 1:
                        # A one-class ambulance dataset may have been exported
                        # with an arbitrary label such as "vehicle". Training
                        # YAML normalization normally renames this to ambulance.
                        class_name = "ambulance"
                        is_emergency = True
                    if emergency_only:
                        if not is_emergency:
                            continue
                    elif class_id not in self.config.vehicle_class_ids and not is_emergency:
                        continue
                    in_roi = self._inside_roi(box, w, h)
                    confidence_value = float(confidence)
                    if (not emergency_only and not is_emergency and self.config.ambulance_visual_heuristic
                            and class_name in ("car", "truck", "bus") and int(raw_track_id) >= 0):
                        track_key = (road_index, int(raw_track_id))
                        visual_score = self._ambulance_visual_score(frame, box)
                        self.ambulance_streaks[track_key] = (
                            self.ambulance_streaks[track_key] + 1 if visual_score >= .60 else 0
                        )
                        if self.ambulance_streaks[track_key] >= self.config.ambulance_confirm_frames:
                            is_emergency = True
                            class_name = "ambulance"
                            confidence_value = min(confidence_value, visual_score)
                    track_id = int(raw_track_id) + track_namespace if int(raw_track_id) >= 0 else -1
                    objects.append({"xyxy": tuple(float(x) for x in box),
                                    "confidence": confidence_value,
                                    "class_name": class_name, "track_id": track_id,
                                    "in_roi": in_roi,
                                    "emergency": in_roi and is_emergency and confidence_value > self.config.emergency_confidence,
                                    "detection_source": source_name})
            except Exception as exc:
                log_event("MODEL", f"{source_name} inference/tracking failed on Road {road_index+1}: {exc}", logging.ERROR)
            return objects

        result_objects.extend(collect(self.model, self.model_names, False, 0, "vehicle YOLO/ByteTrack"))
        emergency_objects = collect(self.emergency_model, self.emergency_model_names, True,
                                    1_000_000, "trained ambulance YOLO/ByteTrack")
        # The standard COCO detector can also call an ambulance a car or truck.
        # Prefer the trained ambulance box when the two models overlap.
        for emergency_object in emergency_objects:
            ex1, ey1, ex2, ey2 = emergency_object["xyxy"]
            kept: List[Dict[str, Any]] = []
            for vehicle_object in result_objects:
                if vehicle_object.get("emergency"):
                    kept.append(vehicle_object)
                    continue
                vx1, vy1, vx2, vy2 = vehicle_object["xyxy"]
                intersection = max(0.0, min(ex2, vx2)-max(ex1, vx1)) * max(0.0, min(ey2, vy2)-max(ey1, vy1))
                emergency_area = max(1.0, (ex2-ex1)*(ey2-ey1))
                vehicle_area = max(1.0, (vx2-vx1)*(vy2-vy1))
                overlap = intersection / max(emergency_area + vehicle_area - intersection, 1.0)
                if overlap <= .30:
                    kept.append(vehicle_object)
            result_objects = kept
            result_objects.append(emergency_object)
        return result_objects

    def _is_emergency(self, class_name: str) -> bool:
        normalized = class_name.lower().replace("_", " ").replace("-", " ")
        return any(alias in normalized for alias in self.config.emergency_aliases)

    @staticmethod
    def _ambulance_visual_score(frame: np.ndarray, box: Sequence[float]) -> float:
        """Score a tracked vehicle crop for common marked-ambulance visual cues."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 12 or y2 - y1 < 12:
            return 0.0
        crop = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        white = (saturation < 85) & (value > 145)
        red = (((hue <= 10) | (hue >= 170)) & (saturation > 100) & (value > 65))
        blue = ((hue >= 92) & (hue <= 135) & (saturation > 90) & (value > 65))
        white_ratio = float(np.mean(white))
        red_ratio = float(np.mean(red))
        top = max(1, int(hsv.shape[0] * .28))
        roof_red = float(np.mean(red[:top, :]))
        roof_blue = float(np.mean(blue[:top, :]))
        if white_ratio >= .42 and red_ratio >= .025:
            return min(.90, .63 + white_ratio * .18 + red_ratio * 1.5)
        if white_ratio >= .38 and roof_red >= .010 and roof_blue >= .010:
            return min(.88, .65 + white_ratio * .18 + (roof_red + roof_blue) * 2.0)
        return 0.0


class SignalController:
    """Thread-safe signal FSM, including emergency preemption and starvation control."""

    NORMAL_DENSITY_CYCLE = "NORMAL_DENSITY_CYCLE"
    EMERGENCY_OVERRIDE = "EMERGENCY_OVERRIDE"
    PHASE_TRANSITION_YELLOW = "PHASE_TRANSITION_YELLOW"

    def __init__(self, config: Config) -> None:
        self.config = config
        self.lock = threading.RLock()
        self.mode = self.NORMAL_DENSITY_CYCLE
        self.signals = ["GREEN", "RED", "RED", "RED"]
        self.current_lane = 0
        self.target_lane: Optional[int] = None
        self.phase_until = time.monotonic() + config.base_green_seconds
        started = time.monotonic()
        self.green_started: Dict[int, Optional[float]] = {i: (started if i == 0 else None) for i in range(4)}
        self.green_seconds = [0.0] * 4
        self.red_cycles = [0] * 4
        self.emergency_lane: Optional[int] = None
        self.emergency_started = 0.0
        self.emergency_last_seen: Dict[int, float] = {}
        self.weather = [set() for _ in range(4)]
        self.last_weather = [set() for _ in range(4)]
        self.log_event("SIGNAL", f"Road 1 switched to GREEN (Duration: {config.base_green_seconds:.0f}s)")

    def log_event(self, category: str, message: str, level: int = logging.INFO) -> None:
        log_event(category, message, level)

    def update_weather(self, weather: Sequence[set]) -> None:
        with self.lock:
            newly_adverse = False
            for i, tags in enumerate(weather):
                self.weather[i] = set(tags)
                for tag in set(tags) - self.last_weather[i]:
                    newly_adverse = True
                    name = "FOG" if tag == "fog" else "RAIN"
                    print(f"[WEATHER ALERT] Lane Road {self.config.road_names[i]} has detected {name}! "
                          "Visibility reduced. Adjusting minimum clearance buffers.", flush=True)
                    log_event("WEATHER", f"Road {i+1} detected {name}! Visibility/friction safety buffer enabled.")
                self.last_weather[i] = set(tags)
            if newly_adverse and self.mode == self.PHASE_TRANSITION_YELLOW:
                self.phase_until = max(self.phase_until,
                                       time.monotonic() + self.config.adverse_yellow_seconds)

    def _yellow_duration(self) -> float:
        return self.config.adverse_yellow_seconds if any(self.weather) else self.config.yellow_seconds

    def _green_duration(self, lane: int, queues: Sequence[int]) -> float:
        raw = self.config.base_green_seconds + queues[lane] * self.config.alpha_seconds_per_vehicle
        if any(self.weather):
            raw += self.config.adverse_green_buffer_seconds
        return float(np.clip(raw, self.config.min_green_seconds, self.config.max_green_seconds))

    def _choose_lane(self, queues: Sequence[int]) -> int:
        starved = [i for i, cycles in enumerate(self.red_cycles) if cycles >= self.config.starvation_cycles]
        if starved:
            return max(starved, key=lambda i: (self.red_cycles[i], queues[i], -i))
        return max(range(4), key=lambda i: (queues[i], -i))

    def _begin_yellow(self, now: float, target: Optional[int], reason: str) -> None:
        old = self.current_lane
        if self.signals[old] == "GREEN":
            self.signals[old] = "YELLOW"
            self._close_green(now, old)
            log_event("SIGNAL", f"Road {old+1} switched to YELLOW ({self._yellow_duration():.0f}s) — {reason}")
        for i in range(4):
            if i != old:
                self.signals[i] = "RED"
        self.mode = self.PHASE_TRANSITION_YELLOW
        self.target_lane = target
        self.phase_until = now + self._yellow_duration()

    def _close_green(self, now: float, lane: int) -> None:
        started = self.green_started.get(lane)
        if started is not None:
            self.green_seconds[lane] += max(0.0, now - started)
            self.green_started[lane] = None

    def _open_green(self, lane: int, now: float, queues: Sequence[int], emergency: bool = False) -> None:
        self.current_lane = lane
        self.signals = ["RED"] * 4
        self.signals[lane] = "GREEN"
        self.green_started[lane] = now
        if emergency:
            self.mode = self.EMERGENCY_OVERRIDE
            self.emergency_lane = lane
            self.emergency_started = now
            self.phase_until = now + self.config.emergency_failsafe_seconds
            log_event("SIGNAL", f"Road {lane+1} switched to EMERGENCY GREEN.")
        else:
            self.mode = self.NORMAL_DENSITY_CYCLE
            duration = self._green_duration(lane, queues)
            self.phase_until = now + duration
            self.emergency_lane = None
            log_event("SIGNAL", f"Road {lane+1} switched to GREEN (Duration: {duration:.0f}s)")

    def update(self, queues: Sequence[int], emergencies: Sequence[Sequence[Dict[str, Any]]],
               now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        with self.lock:
            for lane, objects in enumerate(emergencies):
                for obj in objects:
                    if obj.get("emergency") and float(obj.get("confidence", 0)) > self.config.emergency_confidence:
                        self.emergency_last_seen[lane] = now
            candidates = [i for i, seen in self.emergency_last_seen.items()
                          if now - seen <= self.config.emergency_track_grace_seconds]
            emergency_target = candidates[0] if candidates else None

            if self.mode != self.EMERGENCY_OVERRIDE and emergency_target is not None:
                if self.mode == self.PHASE_TRANSITION_YELLOW:
                    if self.target_lane != emergency_target:
                        log_event("EMERGENCY", f"Emergency vehicle detected on Road {emergency_target+1}! Initiating emergency preemption.")
                        self.target_lane = emergency_target
                else:
                    log_event("EMERGENCY", f"Emergency vehicle detected on Road {emergency_target+1}! Initiating emergency preemption.")
                    self._begin_yellow(now, emergency_target, "emergency preemption")

            if self.mode == self.EMERGENCY_OVERRIDE:
                lane = self.emergency_lane if self.emergency_lane is not None else self.current_lane
                seen = self.emergency_last_seen.get(lane, 0.0)
                cleared = now - seen > self.config.emergency_track_grace_seconds
                timeout = now >= self.phase_until
                if cleared or timeout:
                    log_event("EMERGENCY", f"Road {lane+1} preemption cleared ({'vehicle left ROI' if cleared else 'failsafe timeout'}).")
                    self._begin_yellow(now, None, "emergency clearance")
            elif self.mode == self.PHASE_TRANSITION_YELLOW and now >= self.phase_until:
                if self.target_lane is not None and emergency_target is not None:
                    self._open_green(self.target_lane, now, queues, emergency=True)
                else:
                    lane = self.target_lane if self.target_lane is not None else self._choose_lane(queues)
                    log_event("CYCLE", "Density check: " + ", ".join(f"R{i+1}={int(queues[i])}" for i in range(4)))
                    for i in range(4):
                        self.red_cycles[i] = 0 if i == lane else self.red_cycles[i] + 1
                    self._open_green(lane, now, queues, emergency=False)
            elif self.mode == self.NORMAL_DENSITY_CYCLE and now >= self.phase_until:
                self._begin_yellow(now, self._choose_lane(queues), "green timer complete")

    def snapshot(self, now: Optional[float] = None) -> Dict[str, Any]:
        now = time.monotonic() if now is None else now
        with self.lock:
            remaining = max(0.0, self.phase_until - now)
            return {"signals": list(self.signals), "mode": self.mode,
                    "current_lane": self.current_lane, "remaining": remaining,
                    "emergency_lane": self.emergency_lane,
                    "green_seconds": [self.green_seconds[i] +
                        (max(0.0, now - self.green_started[i]) if self.green_started[i] is not None else 0.0)
                        for i in range(4)]}


class DashboardRenderer:
    """OpenCV-only 2x2 multi-feed HUD renderer."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.window = "Smart 4-Way Traffic Management Console"
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, config.output_width, config.output_height)

    @staticmethod
    def _text(image: np.ndarray, text: str, origin: Tuple[int, int], scale: float = .55,
              color: Tuple[int, int, int] = (245, 245, 245), thickness: int = 1) -> None:
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    def _draw_signal(self, tile: np.ndarray, signal: str, x: int = 579, y: int = 72) -> None:
        cv2.rectangle(tile, (x-22, y-54), (x+22, y+58), (23, 24, 27), -1)
        for offset, color, state in [(-32, (0, 0, 235), "RED"), (0, (0, 210, 255), "YELLOW"),
                                     (32, (0, 220, 0), "GREEN")]:
            bright = signal == state
            cv2.circle(tile, (x, y+offset), 12, color if bright else tuple(int(c*.22) for c in color), -1)
            cv2.circle(tile, (x, y+offset), 12, (185, 185, 185), 1)

    def render(self, frames: Sequence[np.ndarray], detections: Sequence[Sequence[Dict[str, Any]]],
               weathers: Sequence[Dict[str, Any]], queues: Sequence[int], controller: Dict[str, Any],
               uptime: float, cleared: int, model_enabled: bool = True,
               model_available: bool = True) -> np.ndarray:
        canvas = np.zeros((self.config.output_height, self.config.output_width, 3), dtype=np.uint8)
        tile_w, tile_h = self.config.frame_width, self.config.frame_height
        for i in range(4):
            frame = frames[i]
            tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            sx, sy = tile_w / frame.shape[1], tile_h / frame.shape[0]
            for obj in detections[i]:
                x1, y1, x2, y2 = obj["xyxy"]
                p1, p2 = (int(x1*sx), int(y1*sy)), (int(x2*sx), int(y2*sy))
                emergency = bool(obj.get("emergency"))
                color = (255, 0, 255) if emergency else ((40, 230, 65) if obj.get("in_roi", True) else (255, 210, 35))
                if emergency:
                    glow = tile.copy()
                    cv2.rectangle(glow, p1, p2, (255, 0, 255), 9)
                    tile = cv2.addWeighted(glow, .28, tile, .72, 0)
                cv2.rectangle(tile, p1, p2, color, 2)
                track_label = obj.get("track_id", -1)
                label = f"{obj['class_name']} {obj['confidence']:.2f} ID:{track_label}"
                self._text(tile, label, (p1[0], max(17, p1[1]-6)), .42, color, 1)
            roi = np.array([[int(x*tile_w), int(y*tile_h)] for x,y in
                            ((.08,.32),(.92,.32),(.99,.98),(.01,.98))], dtype=np.int32)
            cv2.polylines(tile, [roi], True, (0, 220, 255), 1, cv2.LINE_AA)
            road = self.config.road_names[i]
            state = controller["signals"][i]
            header = f"ROAD {i+1}: {road}"
            cv2.rectangle(tile, (0, 0), (tile_w, 38), (18, 22, 28), -1)
            self._text(tile, header, (12, 26), .65, (255,255,255), 2)
            self._draw_signal(tile, state)
            cv2.rectangle(tile, (8, tile_h-91), (tile_w-8, tile_h-8), (15, 19, 25), -1)
            mode_label = "EMERGENCY GREEN" if controller["mode"] == SignalController.EMERGENCY_OVERRIDE and controller["emergency_lane"] == i else state
            self._text(tile, f"STATE: {mode_label} [{controller['remaining']:.0f}s]", (18, tile_h-65), .52,
                       (70, 255, 110) if state == "GREEN" else ((0,220,255) if state == "YELLOW" else (240,240,240)), 1)
            self._text(tile, f"QUEUE ROI: {queues[i]} vehicles", (18, tile_h-42), .5)
            tags = [name.upper() for name in ("fog", "rain") if weathers[i].get(name)]
            weather_text = "[!] " + " / ".join(tags) + " ALERT" if tags else "WEATHER: CLEAR"
            weather_color = (0, 80, 255) if tags else (170, 220, 255)
            self._text(tile, weather_text, (18, tile_h-26), .45, weather_color, 2 if tags else 1)
            self._text(tile, f"FOG {weathers[i].get('fog_score', 0.0):.2f}  RAIN {weathers[i].get('rain_score', 0.0):.2f}",
                       (365, tile_h-26), .40, (195, 205, 220), 1)
            if detections[i] and all(obj.get("detection_source") == "synthetic" for obj in detections[i]):
                tracker_status = "DEMO TRACKS"
                tracker_color = (120, 220, 255)
            elif detections[i]:
                tracker_status = "YOLO + BYTETRACK"
                tracker_color = (100, 255, 125)
            elif not model_enabled:
                tracker_status = "MODEL DISABLED"
                tracker_color = (90, 170, 255)
            elif not model_available:
                tracker_status = "MODEL OFFLINE - CHECK TERMINAL"
                tracker_color = (80, 100, 255)
            else:
                tracker_status = "YOLO READY - NO VEHICLES"
                tracker_color = (185, 190, 200)
            cv2.rectangle(tile, (tile_w-226, tile_h-61), (tile_w-12, tile_h-36), (15,19,25), -1)
            self._text(tile, tracker_status, (tile_w-218, tile_h-43), .36, tracker_color, 1)
            row, col = divmod(i, 2)
            y0 = row * tile_h
            x0 = col * tile_w
            canvas[y0:y0+tile_h, x0:x0+tile_w] = tile
        cv2.rectangle(canvas, (0,0), (self.config.output_width, 30), (7, 11, 17), -1)
        mode = "EMERGENCY PREEMPTION" if controller["mode"] == SignalController.EMERGENCY_OVERRIDE else "NORMAL"
        self._text(canvas, f"SMART TRAFFIC CONTROL  |  UPTIME {uptime:,.0f}s  |  VEHICLES CLEARED {cleared}  |  MODE {mode}",
                   (12, 22), .56, (235, 245, 255), 1)
        cv2.rectangle(canvas, (0, self.config.output_height-22), (self.config.output_width, self.config.output_height), (7,11,17), -1)
        self._text(canvas, "Press Q to exit  |  Synthetic feeds provide a runnable demo when video/model inputs are unavailable",
                   (10, self.config.output_height-5), .40, (180,190,205), 1)
        return canvas

    def close(self) -> None:
        cv2.destroyAllWindows()


class TrafficSystemManager:
    """Coordinates sources, CV analysis, the controller, dashboard, and summary metrics."""

    def __init__(self, config: Config, paths: Sequence[Optional[str]], enable_model: bool = True) -> None:
        self.config = config
        self.sources = [VideoSource(i, paths[i]) for i in range(4)]
        self.weather_analyzer = WeatherAnalyzer(config)
        self.detector = VehicleDetectorTracker(config, enable_model)
        self.controller = SignalController(config)
        self.dashboard = DashboardRenderer(config)
        self.started = time.monotonic()
        self.frame_count = 0
        self.detected_per_lane = [set() for _ in range(4)]
        self.cleared_per_lane = [0] * 4
        self.last_seen: List[Dict[int, float]] = [dict() for _ in range(4)]
        self.track_entered: List[Dict[int, float]] = [dict() for _ in range(4)]
        self.delay_samples: List[float] = []
        self.emergency_events = 0
        self.emergency_cleared = 0
        self.emergency_active: set = set()
        self.emergency_seen_all: set = set()
        self.weather_events = [{"fog": 0, "rain": 0} for _ in range(4)]
        self.weather_active = [set() for _ in range(4)]

    def run(self) -> None:
        log_event("SYSTEM", "Four-way adaptive traffic management started. Press Q in the dashboard to exit.")
        try:
            while True:
                frames: List[np.ndarray] = []
                detections: List[List[Dict[str, Any]]] = []
                weathers: List[Dict[str, Any]] = []
                all_ended = True
                for i, source in enumerate(self.sources):
                    frame, mock_objects, ended = source.read()
                    all_ended = all_ended and ended
                    if frame is None:
                        frame = np.zeros((540, 960, 3), dtype=np.uint8)
                    frames.append(frame)
                    weather = self.weather_analyzer.analyze(frame, i)
                    weathers.append(weather)
                    found = self.detector.process(frame, i, mock_objects if source.synthetic else None)
                    detections.append(found)
                    self.frame_count += 1
                    self._record_metrics(i, found, weather)
                self.controller.update_weather([set(k for k in ("fog", "rain") if w[k]) for w in weathers])
                queues = [sum(1 for obj in objects if obj.get("in_roi", True)) for objects in detections]
                emergencies = [[obj for obj in objects if obj.get("emergency") and obj.get("in_roi", True)]
                               for objects in detections]
                self.controller.update(queues, emergencies)
                state = self.controller.snapshot()
                uptime = time.monotonic() - self.started
                cleared = sum(self.cleared_per_lane)
                canvas = self.dashboard.render(frames, detections, weathers, queues, state, uptime, cleared,
                                               model_enabled=self.detector.enabled,
                                               model_available=self.detector.model is not None)
                cv2.imshow(self.dashboard.window, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    break
                if all_ended:
                    log_event("SYSTEM", "All video streams ended; stopping.")
                    break
        except KeyboardInterrupt:
            log_event("SYSTEM", "Interrupted by user.")
        except Exception as exc:
            log_event("SYSTEM", f"Runtime error: {exc}", logging.ERROR)
            logging.exception("Unhandled traffic manager error")
        finally:
            self.dashboard.close()
            for source in self.sources:
                source.close()
            self._print_summary()

    def _record_metrics(self, lane: int, objects: Sequence[Dict[str, Any]], weather: Dict[str, Any]) -> None:
        now = time.monotonic()
        current_ids = set()
        emergency_ids = set()
        for obj in objects:
            if not obj.get("in_roi", True):
                continue
            track_id = int(obj.get("track_id", -1))
            if track_id < 0:
                track_id = self._synthetic_id(lane, obj)
                obj["track_id"] = track_id
            current_ids.add(track_id)
            self.detected_per_lane[lane].add(track_id)
            self.last_seen[lane][track_id] = now
            self.track_entered[lane].setdefault(track_id, now)
            if obj.get("emergency"):
                emergency_ids.add(track_id)
                key = (lane, track_id)
                if key not in self.emergency_active:
                    self.emergency_active.add(key)
                    self.emergency_seen_all.add(key)
                    self.emergency_events += 1
            elif track_id in self.emergency_active:
                emergency_ids.add(track_id)
        # A track absent from the current ROI is counted as cleared only while
        # its approach has a green signal; this is an estimate, not detector truth.
        for track_id, seen in list(self.last_seen[lane].items()):
            if track_id not in current_ids and now - seen > .8:
                if self.controller.signals[lane] == "GREEN":
                    self.cleared_per_lane[lane] += 1
                    entered = self.track_entered[lane].pop(track_id, seen)
                    self.delay_samples.append(max(0.0, seen - entered))
                self.last_seen[lane].pop(track_id, None)
                if (lane, track_id) in self.emergency_active:
                    self.emergency_active.remove((lane, track_id))
                    self.emergency_cleared += 1
        active = set(k for k in ("fog", "rain") if weather[k])
        for tag in active - self.weather_active[lane]:
            self.weather_events[lane][tag] += 1
        self.weather_active[lane] = active

    def _synthetic_id(self, lane: int, obj: Dict[str, Any]) -> int:
        # Detection outputs without ByteTrack IDs receive a stable coarse key.
        key = hash((lane, tuple(int(float(v)//32) for v in obj["xyxy"]), obj["class_name"]))
        if key not in self.detector.fallback_ids:
            self.detector.fallback_ids[key] = self.detector.next_id
            self.detector.next_id += 1
        return self.detector.fallback_ids[key]

    def _print_summary(self) -> None:
        runtime = max(0.001, time.monotonic() - self.started)
        state = self.controller.snapshot()
        green = state["green_seconds"]
        total_green = sum(green)
        average_delay = float(np.mean(self.delay_samples)) if self.delay_samples else self.config.static_average_delay_seconds
        reduction = float(np.clip((self.config.static_average_delay_seconds - average_delay) /
                                  max(self.config.static_average_delay_seconds, 1.0) * 100.0, 0.0, 100.0))
        print("\n+" + "-"*108 + "+")
        print("|" + " AI-BASED DYNAMIC TRAFFIC SIGNAL MANAGEMENT — POST-RUN ANALYTICS ".center(108) + "|")
        print("+" + "-"*108 + "+")
        print(f"| Runtime: {runtime:8.1f}s | Frames analyzed: {self.frame_count:8d} | Total vehicles cleared: {sum(self.cleared_per_lane):8d}".ljust(109) + "|")
        print("+" + "-"*108 + "+")
        header = f"| {'LANE':<14} | {'DETECTED':>9} | {'CLEARED':>8} | {'EMERGENCY EVENTS':>16} | {'FOG':>5} | {'RAIN':>5} | {'GREEN s':>9} | {'GREEN %':>8} |"
        print(header)
        print("+" + "-"*108 + "+")
        for i, road in enumerate(self.config.road_names):
            # Events are tracked globally; provide per-lane event count from seen emergency history.
            emergency_count = self._emergency_count_lane(i)
            pct = green[i] / total_green * 100.0 if total_green else 0.0
            print(f"| Road {i+1} {road:<8} | {len(self.detected_per_lane[i]):9d} | {self.cleared_per_lane[i]:8d} | {emergency_count:16d} | {self.weather_events[i]['fog']:5d} | {self.weather_events[i]['rain']:5d} | {green[i]:9.1f} | {pct:7.1f}% |")
        print("+" + "-"*108 + "+")
        print(f"Emergency events intercepted: {self.emergency_events}; cleared: {self.emergency_cleared}")
        print(f"Estimated average queue delay: {average_delay:.1f}s (static 30s fixed timer baseline: {self.config.static_average_delay_seconds:.1f}s)")
        print(f"Estimated average queue delay reduction: {reduction:.1f}%")
        if not self.delay_samples:
            print("Delay estimate note: no completed tracked journeys were observed; the static baseline is used until trips are measured.")
        print("\n")

    def _emergency_count_lane(self, lane: int) -> int:
        return sum(1 for key in self.emergency_seen_all if key[0] == lane)


def collect_video_paths() -> List[Optional[str]]:
    paths: List[Optional[str]] = []
    used: set = set()
    labels = ("Road 1 (North Approach)", "Road 2 (East Approach)",
              "Road 3 (South Approach)", "Road 4 (West Approach)")
    for label in labels:
        while True:
            value = input(f"[INPUT] Enter file path for {label}: ").strip().strip('"')
            normalized = os.path.normcase(os.path.abspath(os.path.expanduser(value))) if value else ""
            if normalized and normalized in used:
                print("[ERROR] Each road must use a distinct file path. Enter a different path.")
                continue
            if normalized:
                used.add(normalized)
            paths.append(value or None)
            break
    return paths


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI-based dynamic traffic signal management system for a 4-way intersection.")
    parser.add_argument("--video", nargs=4, metavar=("NORTH", "EAST", "SOUTH", "WEST"),
                        help="four distinct video paths (including MP4); omitted values are prompted interactively")
    parser.add_argument("--weights", default="yolo11n.pt", help="Ultralytics vehicle detector weights (default: yolo11n.pt)")
    parser.add_argument("--dataset", default="ambulance_dataset/data.yaml",
                        help="ambulance dataset YAML path (default: ambulance_dataset/data.yaml)")
    parser.add_argument("--epochs", type=int, default=100, help="ambulance training epochs (default: 100)")
    parser.add_argument("--imgsz", type=int, default=640, help="training image size (default: 640)")
    parser.add_argument("--batch", type=int, default=2, help="training batch size (default: 2)")
    parser.add_argument("--device", default="0", help="training device (default: GPU 0; use cpu when no CUDA GPU is available)")
    parser.add_argument("--skip-training", action="store_true",
                        help="reuse --emergency-weights or the latest saved ambulance best.pt")
    parser.add_argument("--emergency-weights", help="existing ambulance-trained weights; implies --skip-training")
    parser.add_argument("--disable-ambulance-heuristic", action="store_true",
                        help="use emergency labels from custom weights only; disable visual cue recognition")
    parser.add_argument("--fog-score-threshold", type=float, default=0.42,
                        help="fog score needed to trigger an alert (lower values are more sensitive; default: 0.42)")
    parser.add_argument("--rain-score-threshold", type=float, default=0.50,
                        help="rain score needed to trigger an alert (higher values are less sensitive; default: 0.50)")
    parser.add_argument("--no-model", action="store_true", help="disable Ultralytics inference and use mock detections on synthetic feeds")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(message)s")
    print(r"""
  _____ __  __    _    ____  _____ _____ ____
 |_   _|  \/  |  / \  / ___|| ____| ____|  _ \
   | | | |\/| | / _ \ \___ \|  _| |  _| | |_) |
   | | | |  | |/ ___ \ ___) | |___| |___|  _ <
   |_| |_|  |_/_/   \_\____/|_____|_____|_| \_\
        AI-BASED DYNAMIC TRAFFIC SIGNAL MANAGEMENT
""")
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    dataset_argument = Path(args.dataset).expanduser()
    if dataset_argument.is_absolute() or dataset_argument.exists():
        dataset_path = dataset_argument
    else:
        dataset_candidates = (script_dir / dataset_argument, project_dir / dataset_argument)
        dataset_path = next((candidate for candidate in dataset_candidates if candidate.exists()),
                            project_dir / dataset_argument)
    training_output = Path("runs/ambulance")
    emergency_weights: Optional[Path] = None
    try:
        if args.emergency_weights:
            emergency_weights = Path(args.emergency_weights).expanduser().resolve()
            if not emergency_weights.is_file():
                raise RuntimeError(f"Ambulance weights not found: '{emergency_weights}'.")
            log_event("TRAIN", f"Using existing ambulance weights: {emergency_weights}")
        elif args.skip_training:
            emergency_weights = training_output / "yolo11_ambulance" / "weights" / "best.pt"
            if not emergency_weights.is_file():
                raise RuntimeError(f"No trained ambulance model found at '{emergency_weights}'. Run once without --skip-training first.")
            log_event("TRAIN", f"Skipping training; reusing '{emergency_weights}'.")
        else:
            device_value: Any = args.device
            if isinstance(device_value, str) and device_value.isdigit():
                device_value = int(device_value)
            trainer = AmbulanceModelTrainer(dataset_path, args.weights, training_output,
                                           epochs=max(1, args.epochs), image_size=max(160, args.imgsz),
                                           batch=max(1, args.batch), device=device_value)
            emergency_weights = trainer.train()
    except Exception as exc:
        log_event("TRAIN", str(exc), logging.ERROR)
        return 2

    paths = list(args.video) if args.video else collect_video_paths()
    normalized_paths = [os.path.normcase(os.path.abspath(os.path.expanduser(p))) for p in paths if p]
    if len(normalized_paths) != len(set(normalized_paths)):
        print("[ERROR] Video paths must be distinct. Re-enter all four paths.")
        paths = collect_video_paths()
    config = Config(weights=args.weights, emergency_weights=str(emergency_weights),
                    ambulance_visual_heuristic=not args.disable_ambulance_heuristic,
                    fog_score_threshold=float(np.clip(args.fog_score_threshold, 0.05, 0.95)),
                    rain_score_threshold=float(np.clip(args.rain_score_threshold, 0.05, 0.95)),
                    log_level=args.log_level)
    try:
        TrafficSystemManager(config, paths, enable_model=not args.no_model).run()
    except cv2.error as exc:
        log_event("SYSTEM", f"OpenCV display initialization failed: {exc}", logging.ERROR)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
