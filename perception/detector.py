"""
perception/detector.py
Ultralytics YOLO + ByteTrack wrapper for multi-lane detection and tracking.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from config.settings import COCO_VEHICLES


class LaneDetectorTracker:
    """
    Performs real-time object tracking using YOLO11/YOLOv8 and ByteTrack.
    Includes beacon-based emergency vehicle identification.
    """
    def __init__(self, model_name: str = "yolo11n.pt"):
        try:
            print(f"[AI STACK] Loading detection model '{model_name}'...")
            self.model = YOLO(model_name)
        except Exception as e:
            print(f"[AI STACK WARNING] Failed to load '{model_name}' ({e}). Falling back to 'yolov8n.pt'...")
            self.model = YOLO("yolov8n.pt")

    def process_frame(self, frame: np.ndarray):
        """
        Executes tracking on the input frame.
        Returns:
            detections (list): list of dicts with box, id, class, is_emergency
            queue_count (int): count of active vehicles in lane
            has_emergency (bool): True if emergency vehicle is present
            emergency_type (str or None): Label of emergency vehicle
        """
        detections = []
        has_emergency = False
        emergency_type = None

        results = self.model.track(
            source=frame,
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
            conf=0.25,
            iou=0.5
        )

        if not results or len(results) == 0:
            return detections, 0, False, None

        r = results[0]
        if r.boxes is not None and len(r.boxes) > 0:
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                track_id = int(box.id[0].item()) if box.id is not None else -1
                xyxy = box.xyxy[0].cpu().numpy().astype(int)

                class_label = COCO_VEHICLES.get(cls_id, None)
                is_emergency = False
                cur_emergency_label = None

                model_cls_name = self.model.names.get(cls_id, "").lower()
                if "ambulance" in model_cls_name or "fire" in model_cls_name:
                    is_emergency = True
                    cur_emergency_label = model_cls_name.upper()
                elif class_label in ["bus", "truck", "car"]:
                    # Beacon strobe analysis in upper vehicle segment
                    x1, y1, x2, y2 = xyxy
                    h_crop = max(10, (y2 - y1) // 3)
                    roi = frame[max(0, y1):max(0, y1 + h_crop), max(0, x1):max(0, x2)]
                    if roi.size > 0:
                        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                        red_mask = cv2.inRange(hsv_roi, (0, 160, 160), (10, 255, 255))
                        blue_mask = cv2.inRange(hsv_roi, (100, 160, 160), (130, 255, 255))
                        strobe_ratio = (cv2.countNonZero(red_mask) + cv2.countNonZero(blue_mask)) / (roi.shape[0] * roi.shape[1] + 1e-5)
                        if strobe_ratio > 0.12 and conf > 0.4:
                            is_emergency = True
                            cur_emergency_label = "AMBULANCE / EMERGENCY"

                if class_label or is_emergency:
                    if is_emergency:
                        has_emergency = True
                        emergency_type = cur_emergency_label if cur_emergency_label else "EMERGENCY"
                        display_name = cur_emergency_label
                    else:
                        display_name = class_label.upper()

                    detections.append({
                        "box": xyxy,
                        "id": track_id,
                        "class": display_name,
                        "is_emergency": is_emergency,
                        "conf": conf
                    })

        return detections, len(detections), has_emergency, emergency_type