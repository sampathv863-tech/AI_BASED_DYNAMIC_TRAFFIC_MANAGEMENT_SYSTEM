"""
config/settings.py
Centralized configuration parameters for the traffic management system.
"""

# Intersection Roads Definition
ROADS = [
    {"id": 0, "name": "Road 1 (North)", "short": "R1-N"},
    {"id": 1, "name": "Road 2 (East)",  "short": "R2-E"},
    {"id": 2, "name": "Road 3 (South)", "short": "R3-S"},
    {"id": 3, "name": "Road 4 (West)",  "short": "R4-W"},
]

# Signal Timing Constraints (seconds)
MIN_GREEN = 8.0
MAX_GREEN = 60.0
BASE_GREEN = 5.0
VEHICLE_MULTIPLIER = 2.5
YELLOW_TIME = 3.0
EMERGENCY_TIMEOUT = 25.0
WEATHER_MIN_GREEN_EXTENSION = 4.0

# Target COCO Vehicle Classes
# 2: car, 3: motorcycle, 5: bus, 7: truck
COCO_VEHICLES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# Display Resolution Configuration
GRID_W, GRID_H = 1280, 720
PANE_W, PANE_H = GRID_W // 2, GRID_H // 2