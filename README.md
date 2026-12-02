# 🚦 AI-Based Dynamic Traffic Management System

An intelligent, AI-powered traffic management system that uses Computer Vision, Deep Learning, and YOLOv11 to monitor traffic conditions, detect emergency vehicles, and dynamically manage traffic signals.

The system aims to reduce traffic congestion, improve road safety, and provide priority passage to emergency vehicles such as ambulances.

## 📌 Project Overview

Traditional traffic signal systems operate using fixed time intervals, which often lead to unnecessary waiting times and traffic congestion.

This project introduces an AI-based dynamic traffic management solution that analyzes traffic videos, detects vehicles, estimates traffic density, and adjusts signal timings according to real-time traffic conditions.

A custom-trained YOLOv11 model is integrated to identify ambulances and provide emergency vehicle priority.

## ✨ Key Features

### 1. 🚗 Vehicle Detection and Tracking
- Detects vehicles using YOLOv11.
- Processes traffic video streams.
- Identifies and tracks vehicles.
- Estimates vehicle count and traffic density.

### 2. 🚑 Ambulance Detection
- Uses a custom-trained YOLOv11 model.
- Identifies ambulances from uploaded traffic videos.
- Draws bounding boxes around detected ambulances.
- Provides priority to emergency vehicles.

### 3. 🚦 Dynamic Traffic Signal Management
- Calculates traffic density for different lanes.
- Determines signal timing based on traffic conditions.
- Allocates green signal duration dynamically.
- Reduces unnecessary waiting time.

### 4. 🌦️ Weather Detection
- Analyzes environmental conditions.
- Identifies weather-related visibility issues.
- Provides warnings for conditions such as fog and rain (where supported by the configured detection module).

### 5. 📊 Traffic Monitoring Dashboard
- Displays vehicle detection results.
- Shows traffic conditions.
- Provides visual traffic monitoring.
- Displays relevant detection and signal information.

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.10 | Core programming language |
| YOLOv11 | Object detection |
| Custom YOLOv11 Model | Ambulance detection |
| PyTorch | Deep learning framework |
| OpenCV | Video processing |
| NumPy | Numerical computations |
| CUDA | GPU acceleration |
| VS Code | Development environment |
| Git & GitHub | Version control |

## 🏗️ Project Architecture

The system follows a modular architecture consisting of the following components:

1. **Input Module:** Accepts traffic video streams.
2. **Perception Module:** Detects and tracks vehicles using computer vision.
3. **Emergency Detection Module:** Identifies ambulances using the custom-trained YOLOv11 model.
4. **Weather Analysis Module:** Analyzes weather-related conditions.
5. **Traffic Controller:** Determines dynamic traffic signal timings.
6. **Simulation Module:** Generates synthetic traffic data when required.
7. **Visualization Module:** Displays detection results and traffic information.

## 📂 Project Structure

```text
AI_BASED_DYNAMIC_TRAFFIC_MANAGEMENT_SYSTEM/
│
├── config/
│   └── settings.py
│
├── controller/
│   └── signal_manager.py
│
├── perception/
│   ├── detector.py
│   ├── weather.py
│   └── yolo.py
│
├── simulation/
│   └── synthetic_feed.py
│
├── ui/
│   └── display.py
│
├── videos/
│
├── runs/
│
├── main.py
├── main2.py
├── train_ambulance.py
├── detect_ambulance_video.py
├── test_ambulance.py
│
├── yolov11n.pt
├── requirements.txt
└── README.md
```

*Note: The structure above represents the main project modules. Update filenames if your final repository differs.*

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10
- NVIDIA GPU (recommended for accelerated inference and training)
- NVIDIA GPU drivers
- CUDA-compatible PyTorch installation
- Visual Studio Code

### Step 1: Clone the Repository

```bash
git clone https://github.com/sampathv863-tech/AI_BASED_DYNAMIC_TRAFFIC_MANAGEMENT_SYSTEM.git
```

### Step 2: Navigate to the Project Directory

```bash
cd AI_BASED_DYNAMIC_TRAFFIC_MANAGEMENT_SYSTEM
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv310
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv310\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Download Model Weights

Ensure the required YOLOv11 model weights are available in the project root directory.

- `yolo11n.pt` – Base YOLOv11 Nano model.
- `best.pt` – Custom-trained ambulance detection model.

Place the custom-trained `best.pt` file in the appropriate location and update the model path in the detection script if necessary.

### Step 7: Run the Application

```bash
python main.py
```

### Step 8: Run Ambulance Detection

```bash
python detect_ambulance_video.py
```

The ambulance detection module processes the selected traffic video and identifies ambulances using the trained model.

## 🎯 Custom Model Training

A custom ambulance detection dataset was collected and annotated using Roboflow.

The YOLOv11 Nano architecture was used for training.

**Training Configuration:**
- Model: YOLOv11 Nano
- Dataset: Custom Ambulance Detection Dataset
- Training Epochs: 100
- Image Size: 640 × 640
- Classes: 1
- Class Name: Ambulance
- Framework: Ultralytics YOLO
- Hardware: NVIDIA GeForce RTX 3050 Laptop GPU

The trained model was evaluated using validation metrics such as Precision, Recall, mAP50, and mAP50-95.

## 📈 Model Performance

The custom ambulance detection model achieved the following validation results:

| Evaluation Metric | Result |
|---|---:|
| Precision | 0.976 |
| Recall | 0.876 |
| mAP@50 | 0.946 |
| mAP@50-95 | 0.882 |

These results are based on the validation output obtained during model training.

## 🚀 Future Enhancements

- Integration with live CCTV camera feeds.
- Improved multi-class vehicle detection.
- Advanced accident detection.
- Machine learning-based traffic prediction.
- Cloud-based traffic monitoring.
- Emergency vehicle route optimization.
- Real-time traffic analytics and reporting.
- Integration with smart city infrastructure.

## 🎓 Project Information

**Project Title:** AI-Based Dynamic Traffic Management System

**Domain:** Artificial Intelligence and Machine Learning

**Technologies:** Python, Computer Vision, Deep Learning, YOLOv11

**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU

**Development Environment:** Visual Studio Code

## 👨‍💻 Author

**Sampath Varma**

GitHub: https://github.com/sampathv863-tech

---

⭐ If you find this project interesting, consider giving the repository a star!

