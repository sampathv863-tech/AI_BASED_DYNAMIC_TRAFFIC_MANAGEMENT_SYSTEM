"""
ui/display.py
Heads-Up Display (HUD), bounding box overlays, and 2x2 grid synchronization.
"""

import cv2
import numpy as np


def draw_hud(frame: np.ndarray, road_name: str, queue_count: int, signal_state: str,
             time_left: float, weather_status: str, has_emergency: bool) -> np.ndarray:
    """
    Renders top status banners, countdown pills, and weather/emergency badges.
    """
    fh, fw = frame.shape[:2]

    # Semi-transparent top HUD banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (fw, 70), (18, 18, 22), -1)
    frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)

    # Road Name & Queue Count
    cv2.putText(frame, road_name, (15, 26), cv2.FONT_HERSHEY_DUPLEX, 0.68, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"QUEUE: {queue_count} VEHS", (15, 52), cv2.FONT_HERSHEY_DUPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)

    # Signal Indicator Badge
    if signal_state == "GREEN":
        sig_color = (40, 220, 60)
        badge_text = f"GREEN [{int(time_left):02d}s]"
    elif signal_state == "YELLOW":
        sig_color = (0, 215, 255)
        badge_text = f"YELLOW [{int(time_left):02d}s]"
    else:
        sig_color = (50, 50, 240)
        badge_text = "STOP [RED]"

    badge_x = fw - 190
    cv2.rectangle(frame, (badge_x, 12), (fw - 15, 54), (35, 35, 45), -1)
    cv2.rectangle(frame, (badge_x, 12), (fw - 15, 54), sig_color, 2)
    cv2.circle(frame, (badge_x + 20, 33), 8, sig_color, -1)
    cv2.putText(frame, badge_text, (badge_x + 36, 38), cv2.FONT_HERSHEY_DUPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    # Weather Badge
    if weather_status != "CLEAR":
        w_color = (0, 140, 255) if weather_status == "RAIN" else (180, 210, 210)
        w_text = f"[!] {weather_status} DETECTED"
        cv2.rectangle(frame, (15, fh - 40), (220, fh - 12), (20, 20, 30), -1)
        cv2.rectangle(frame, (15, fh - 40), (220, fh - 12), w_color, 1)
        cv2.putText(frame, w_text, (25, fh - 20), cv2.FONT_HERSHEY_DUPLEX, 0.48, w_color, 1, cv2.LINE_AA)

    # Flashing Emergency Callout
    if has_emergency:
        cv2.rectangle(frame, (0, fh - 42), (fw, fh), (0, 0, 230), -1)
        cv2.putText(frame, ">>> PRIORITY OVERRIDE: EMERGENCY VEHICLE DETECTED <<<",
                    (fw // 2 - 250, fh - 14), cv2.FONT_HERSHEY_DUPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    return frame


def render_detections(frame: np.ndarray, detections: list) -> np.ndarray:
    """
    Renders styled bounding boxes and track labels on localized vehicles.
    """
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        track_id = det["id"]
        label = det["class"]
        is_em = det["is_emergency"]

        box_color = (0, 0, 255) if is_em else (255, 180, 0)
        thickness = 2 if is_em else 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)
        tag = f"#{track_id} {label}" if track_id != -1 else label
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - 18)), (x1 + tw + 6, max(18, y1)), box_color, -1)
        cv2.putText(frame, tag, (x1 + 3, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (0, 0, 0) if not is_em else (255, 255, 255), 1, cv2.LINE_AA)

    return frame


def assemble_2x2_grid(panes: list) -> np.ndarray:
    """
    Stitches 4 video frames into a 2x2 synchronized grid.
    Order: Top (North, East), Bottom (West, South).
    """
    row_top = np.hstack((panes[0], panes[1]))
    row_bottom = np.hstack((panes[3], panes[2]))
    return np.vstack((row_top, row_bottom))