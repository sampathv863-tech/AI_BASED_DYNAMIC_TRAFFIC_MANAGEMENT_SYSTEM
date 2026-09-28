#!/usr/bin/env python3
"""
main.py
Root entrypoint for the AI-Based Dynamic Traffic Signal Management System.
"""

import os
import sys
import time
import cv2
import numpy as np

from config.settings import ROADS, GRID_W, GRID_H, PANE_W, PANE_H
from perception.detector import LaneDetectorTracker
from perception.weather import WeatherAnalyzer
from controller.signal_manager import DynamicTrafficSignalController
from simulation.synthetic_feed import SyntheticTrafficFeed
from ui.display import draw_hud, render_detections, assemble_2x2_grid


def initialize_video_streams() -> list:
    """
    Interactively prompts for 4 video paths and validates them.
    Falls back to synthetic feeds if left blank or path does not exist.
    """
    print("\n" + "=" * 78)
    print("      AI-BASED DYNAMIC TRAFFIC SIGNAL MANAGEMENT SYSTEM (4-WAY)")
    print("      Edge-AI Vision & Dynamic Arbitration Engine")
    print("=" * 78)
    print("Enter paths to 4 video files representing the intersection lanes.")
    print("Press [ENTER] without input to trigger the Real-Time Synthetic Simulator.\n")

    caps = []
    for road in ROADS:
        while True:
            try:
                user_input = input(f"Enter path for {road['name']} video: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[!] Startup aborted by user.")
                sys.exit(0)

            clean_path = user_input.replace("'", "").replace('"', "")

            if clean_path == "":
                print(f"  -> Path empty. Launching procedural synthetic feed for {road['name']}.")
                caps.append(SyntheticTrafficFeed(lane_index=road["id"]))
                break
            elif os.path.exists(clean_path):
                cap = cv2.VideoCapture(clean_path)
                if cap.isOpened():
                    print(f"  -> Successfully loaded '{clean_path}' for {road['name']}.")
                    caps.append(cap)
                    break
                else:
                    print(f"  [!] OpenCV could not decode '{clean_path}'. Falling back to synthetic feed.")
                    caps.append(SyntheticTrafficFeed(lane_index=road["id"]))
                    break
            else:
                print(f"  [!] File '{clean_path}' not found on disk. Falling back to synthetic feed.")
                caps.append(SyntheticTrafficFeed(lane_index=road["id"]))
                break

    print("\n[INIT] All 4 video streams ready.\n")
    return caps


def main():
    # 1. Initialize video sources
    caps = initialize_video_streams()

    # 2. Instantiate pipeline modules
    tracker = LaneDetectorTracker(model_name="yolo11n.pt")
    weather_analyzers = [WeatherAnalyzer() for _ in range(4)]
    controller = DynamicTrafficSignalController()

    window_name = "Smart 4-Way Traffic Management System"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, GRID_W, GRID_H)

    prev_weather_alerts = ["CLEAR"] * 4
    start_wall_time = time.time()

    print("[SYSTEM] Pipeline active. Press 'q' or 'ESC' in the display window to terminate.\n")

    try:
        while True:
            lane_processed_frames = []
            queue_counts = [0] * 4
            emergencies = [False] * 4
            weather_conditions = ["CLEAR"] * 4

            # Process 4 lanes
            for i in range(4):
                cap = caps[i]
                ret, frame = cap.read()

                # Loop local video files upon EOF
                if not ret or frame is None:
                    if isinstance(cap, cv2.VideoCapture):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = cap.read()
                    if not ret or frame is None:
                        frame = np.zeros((360, 640, 3), dtype=np.uint8)

                # Weather analysis
                weather_state = weather_analyzers[i].analyze(frame)
                weather_conditions[i] = weather_state

                if weather_state != "CLEAR" and weather_state != prev_weather_alerts[i]:
                    print(f"[WEATHER ALERT] Lane {i+1} ({ROADS[i]['name']}) has detected {weather_state}! Adapting signal visibility timings.")
                    controller.metrics["weather_alerts_logged"] += 1
                prev_weather_alerts[i] = weather_state

                # Tracking & emergency perception
                detections, q_cnt, has_em, _ = tracker.process_frame(frame)
                queue_counts[i] = q_cnt
                emergencies[i] = has_em

                # Render Bounding Boxes
                annotated = render_detections(frame, detections)

                # Fetch Signal State & Render HUD
                sig_state, time_left = controller.get_lane_status(i)
                annotated = draw_hud(
                    frame=annotated,
                    road_name=ROADS[i]["name"],
                    queue_count=q_cnt,
                    signal_state=sig_state,
                    time_left=time_left,
                    weather_status=weather_state,
                    has_emergency=has_em
                )

                pane = cv2.resize(annotated, (PANE_W, PANE_H))
                lane_processed_frames.append(pane)

            # Step Signal Arbitration State Machine
            controller.update(queue_counts, emergencies, weather_conditions)

            # Assemble and show 2x2 grid
            grid_frame = assemble_2x2_grid(lane_processed_frames)
            cv2.imshow(window_name, grid_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                print("\n[SYSTEM] Termination signal received. Shutting down system gracefully...")
                break

    except KeyboardInterrupt:
        print("\n[SYSTEM] KeyboardInterrupt caught. Terminating pipeline...")

    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()

        # Audit Summary
        total_runtime = time.time() - start_wall_time
        print("\n" + "=" * 78)
        print("          POST-EXECUTION TRAFFIC MANAGEMENT AUDIT SUMMARY")
        print("=" * 78)
        print(f"  Total Monitoring Duration     : {total_runtime:.2f} seconds")
        print(f"  Signal Cycles Completed       : {controller.metrics['total_cycles']}")
        print(f"  Emergency Vehicle Preemptions : {controller.metrics['emergency_preemptions']}")
        print(f"  Adverse Weather Events Logged : {controller.metrics['weather_alerts_logged']}")
        print("-" * 78)
        print("  LANE ALLOCATION BREAKDOWN:")
        for idx, road in enumerate(ROADS):
            peak_q = controller.metrics["lane_vehicles_seen"][idx]
            cum_green = controller.metrics["lane_green_time_accum"][idx]
            duty_cycle = (cum_green / max(total_runtime, 1e-4)) * 100
            print(f"    * {road['name']:<18} | Peak Queue: {peak_q:2d} veh | Green Duration: {cum_green:5.1f}s ({duty_cycle:4.1f}% duty)")
        print("=" * 78)
        print("[SYSTEM] Safe shutdown completed.\n")


if __name__ == "__main__":
    main()