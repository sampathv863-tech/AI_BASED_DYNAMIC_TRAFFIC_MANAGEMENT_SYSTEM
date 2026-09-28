"""
simulation/synthetic_feed.py
Procedural traffic video generator fallback for missing input video files.
"""

import cv2
import numpy as np
from config.settings import ROADS


class SyntheticTrafficFeed:
    """
    Generates procedural traffic video frames including road markings,
    moving vehicles, emergency vehicles, and synthetic weather effects.
    """
    def __init__(self, lane_index: int, width: int = 640, height: int = 360, fps: int = 30):
        self.lane_index = lane_index
        self.w = width
        self.h = height
        self.fps = fps
        self.frame_idx = 0
        self.road_name = ROADS[lane_index]["name"]
        self.vehicles = []
        self._spawn_vehicles(count=np.random.randint(4, 9))

    def _spawn_vehicles(self, count: int):
        types = [
            ("car", (45, 80), (190, 160, 60)),
            ("car", (45, 85), (210, 210, 210)),
            ("bus", (65, 140), (40, 140, 220)),
            ("truck", (60, 130), (50, 90, 180)),
            ("motorcycle", (25, 45), (180, 50, 50))
        ]
        
        # Periodic ambulance on South Road
        if self.lane_index == 2:
            types.append(("ambulance", (55, 110), (255, 255, 255)))

        for _ in range(count):
            v_type, (bw, bh), color = types[np.random.randint(0, len(types))]
            lane_x = np.random.choice([self.w // 2 - 80, self.w // 2 + 10])
            self.vehicles.append({
                "x": lane_x + np.random.randint(-15, 15),
                "y": np.random.randint(40, self.h - 100),
                "speed": np.random.uniform(1.5, 3.8),
                "w": bw,
                "h": bh,
                "type": v_type,
                "color": color,
                "beacon": 0
            })

    def read(self):
        self.frame_idx += 1
        frame = np.full((self.h, self.w, 3), 42, dtype=np.uint8)

        # Road boundaries
        road_left = self.w // 2 - 120
        road_right = self.w // 2 + 120
        cv2.rectangle(frame, (road_left, 0), (road_right, self.h), (60, 60, 60), -1)
        cv2.line(frame, (road_left, 0), (road_left, self.h), (255, 255, 255), 2)
        cv2.line(frame, (road_right, 0), (road_right, self.h), (255, 255, 255), 2)

        # Dashed lane dividers
        dash_offset = (self.frame_idx * 4) % 40
        for y in range(-40 + dash_offset, self.h, 40):
            cv2.line(frame, (self.w // 2, y), (self.w // 2, y + 20), (0, 215, 255), 2)

        # Stop bar
        cv2.line(frame, (road_left, self.h - 60), (road_right, self.h - 60), (255, 255, 255), 4)

        # Vehicles
        for v in self.vehicles:
            v["y"] += v["speed"]
            if v["y"] > self.h + 50:
                v["y"] = -100
                v["x"] = np.random.choice([self.w // 2 - 80, self.w // 2 + 10]) + np.random.randint(-10, 10)

            vx, vy, vw, vh = int(v["x"]), int(v["y"]), v["w"], v["h"]
            cv2.rectangle(frame, (vx, vy), (vx + vw, vy + vh), v["color"], -1)
            cv2.rectangle(frame, (vx, vy), (vx + vw, vy + vh), (20, 20, 20), 2)

            if v["type"] == "ambulance":
                v["beacon"] = (v["beacon"] + 1) % 10
                beacon_col = (0, 0, 255) if v["beacon"] < 5 else (255, 0, 0)
                cv2.circle(frame, (vx + vw // 2, vy + 15), 6, beacon_col, -1)
                cv2.putText(frame, "+", (vx + vw // 2 - 4, vy + vh // 2 + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Synthetic Weather Effects
        if self.lane_index == 1:  # East Road: Rain
            num_drops = 220
            dxs = np.random.randint(0, self.w, num_drops)
            dys = np.random.randint(0, self.h, num_drops)
            for dx, dy in zip(dxs, dys):
                cv2.line(frame, (dx, dy), (dx + 2, dy + 10), (180, 180, 190), 1)

        elif self.lane_index == 3:  # West Road: Fog
            fog_overlay = np.full(frame.shape, 200, dtype=np.uint8)
            frame = cv2.addWeighted(frame, 0.45, fog_overlay, 0.55, 0)

        return True, frame

    def release(self):
        pass