"""
controller/signal_manager.py
Dynamic state machine for adaptive signal timing and emergency override.
"""

import time
import config.settings



class DynamicTrafficSignalController:
    """
    Arbitrates multi-lane traffic flow based on real-time vehicle density,
    adverse weather visibility penalties, and emergency preemption.
    """
    def __init__(self):
        self.current_green_lane = 0
        self.state = "GREEN"  # 'GREEN' or 'YELLOW'
        self.state_start_time = time.time()
        self.current_phase_duration = config.settings.BASE_GREEN
        self.yellow_duration = config.settings.YELLOW_TIME

        self.emergency_override = False
        self.emergency_lane = -1
        self.emergency_start_time = 0.0

        # Anti-starvation timestamps
        self.last_served = [time.time()] * 4

        # Cumulative Metrics & Telemetry
        self.metrics = {
            "total_cycles": 0,
            "emergency_preemptions": 0,
            "weather_alerts_logged": 0,
            "lane_vehicles_seen": [0] * 4,
            "lane_green_time_accum": [0.0] * 4,
        }

    def compute_green_time(self, queue_count: int, weather_condition: str) -> float:
        """
        Calculates green signal duration clamped between MIN_GREEN and MAX_GREEN.
        """
        raw_time = config.settings.BASE_GREEN + (queue_count * config.settings.VEHICLE_MULTIPLIER)
        if weather_condition in ["RAIN", "FOG"]:
            raw_time += config.settings.WEATHER_MIN_GREEN_EXTENSION

        allocated_time = max(config.settings.MIN_GREEN, min(config.settings.MAX_GREEN, raw_time))
        return round(allocated_time, 1)

    def update(self, queues: list, emergencies: list, weathers: list):
        """
        Steps the signal arbitration state machine.
        """
        now = time.time()
        elapsed = now - self.state_start_time

        for i, q in enumerate(queues):
            self.metrics["lane_vehicles_seen"][i] = max(self.metrics["lane_vehicles_seen"][i], q)

        # 1. Emergency Preemption
        active_emergency_lanes = [i for i, has_em in enumerate(emergencies) if has_em]

        if active_emergency_lanes:
            target_lane = active_emergency_lanes[0]
            if not self.emergency_override or self.current_green_lane != target_lane:
                self.emergency_override = True
                self.emergency_lane = target_lane
                self.emergency_start_time = now
                self.current_green_lane = target_lane
                self.state = "GREEN"
                self.current_phase_duration = config.settings.EMERGENCY_TIMEOUT
                self.state_start_time = now
                self.metrics["emergency_preemptions"] += 1
                print(f"\n[!] [EMERGENCY PREEMPTION] Priority vehicle detected on {config.settings.ROADS[target_lane]['name']}!")
                print(f"    -> INSTANT OVERRIDE: {config.settings.ROADS[target_lane]['name']} granted GREEN. All other lanes RED.")
            return

        # Check emergency clear / timeout
        if self.emergency_override:
            if not active_emergency_lanes or (now - self.emergency_start_time > config.settings.EMERGENCY_TIMEOUT):
                print(f"\n[*] [EMERGENCY CLEARED] Resuming standard density-based signal scheduling.")
                self.emergency_override = False
                self.emergency_lane = -1
                self.state = "YELLOW"
                self.state_start_time = now
                self.current_phase_duration = self.yellow_duration
            return

        # 2. Normal Density-Based Scheduling
        if self.state == "GREEN":
            self.metrics["lane_green_time_accum"][self.current_green_lane] += 0.033
            if elapsed >= self.current_phase_duration:
                self.state = "YELLOW"
                self.state_start_time = now
                self.current_phase_duration = self.yellow_duration

        elif self.state == "YELLOW":
            if elapsed >= self.current_phase_duration:
                self.last_served[self.current_green_lane] = now

                # Weighted arbitration: queue density + anti-starvation latency
                best_lane = self.current_green_lane
                max_priority_score = -1.0

                for lane_idx in range(4):
                    if lane_idx == self.current_green_lane:
                        continue
                    starvation_sec = now - self.last_served[lane_idx]
                    starvation_weight = starvation_sec * 0.75
                    density_weight = queues[lane_idx] * 2.0
                    priority_score = density_weight + starvation_weight

                    if priority_score > max_priority_score:
                        max_priority_score = priority_score
                        best_lane = lane_idx

                self.current_green_lane = best_lane
                self.state = "GREEN"
                self.state_start_time = now
                self.current_phase_duration = self.compute_green_time(queues[best_lane], weathers[best_lane])
                self.metrics["total_cycles"] += 1

                log_parts = []
                for idx in range(4):
                    if idx == self.current_green_lane:
                        log_parts.append(f"{config.settings.ROADS[idx]['short']}: GREEN ({int(self.current_phase_duration)}s)")
                    else:
                        log_parts.append(f"{config.settings.ROADS[idx]['short']}: RED")
                print(f"[SIGNAL UPDATE] {' | '.join(log_parts)} | Dynamic Queue: {queues[best_lane]} vehicles")

    def get_lane_status(self, lane_idx: int):
        """
        Returns (color_state, time_remaining) for the specified lane.
        """
        now = time.time()
        time_left = max(0.0, self.current_phase_duration - (now - self.state_start_time))

        if lane_idx == self.current_green_lane:
            return self.state, time_left
        return "RED", time_left