
from ultralytics import YOLO
import torch


def main():

    print("===== AMBULANCE DETECTION TRAINING =====", flush=True)

    print("CUDA Available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading YOLO11 Nano...", flush=True)

    model = YOLO("yolo11n.pt")

    print("Model loaded successfully!", flush=True)

    print("\nStarting training...", flush=True)

    model.train(
        data="ambulance_dataset/data.yaml",
        epochs=100,
        imgsz=640,
        batch=2,
        device=0,
        workers=0,
        patience=20,
        project="runs/ambulance",
        name="yolo11_ambulance"
    )

    print("\nTRAINING COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
