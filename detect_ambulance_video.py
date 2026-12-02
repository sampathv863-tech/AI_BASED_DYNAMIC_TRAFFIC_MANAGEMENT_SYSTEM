
import cv2
import os
import tkinter as tk
from tkinter import filedialog
from ultralytics import YOLO

# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

MODEL_PATH = (
    "runs/detect/runs/ambulance/"
    "yolo11_ambulance-3/weights/best.pt"
)

CONFIDENCE = 0.40

# ---------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------

print("Loading custom YOLO11 ambulance model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = YOLO(MODEL_PATH)

print("Model loaded successfully!")

# ---------------------------------------
# SELECT VIDEO
# ---------------------------------------

root = tk.Tk()
root.withdraw()

video_path = filedialog.askopenfilename(
    title="Select Traffic Video",
    filetypes=[
        ("Video files", "*.mp4 *.avi *.mov *.mkv"),
        ("All files", "*.*")
    ]
)

if not video_path:
    print("No video selected. Exiting.")
    raise SystemExit

print("Selected video:", video_path)

# ---------------------------------------
# OPEN VIDEO
# ---------------------------------------

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Unable to open selected video.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 25

# Output video
output_path = os.path.join(
    os.path.dirname(video_path),
    "ambulance_detected_output.mp4"
)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Unable to create output video.")

# ---------------------------------------
# VIDEO PROCESSING
# ---------------------------------------

frame_count = 0
ambulance_frames = 0

print("\nStarting ambulance detection...")
print("Press Q in the video window to stop.")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        # YOLO prediction on current frame
        results = model.predict(
            frame,
            conf=CONFIDENCE,
            device=0,
            verbose=False
        )

        result = results[0]

        # Draw detections
        annotated_frame = result.plot()

        # Count ambulance detections
        ambulance_count = 0

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])

                class_name = model.names[class_id]

                if class_name.lower() == "ambulance":
                    ambulance_count += 1

        if ambulance_count > 0:
            ambulance_frames += 1

            cv2.putText(
                annotated_frame,
                "AMBULANCE DETECTED!",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

        # Display frame information
        cv2.putText(
            annotated_frame,
            f"Frame: {frame_count}/{total_frames}",
            (30, height - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Save processed frame
        writer.write(annotated_frame)

        # Display video
        cv2.imshow(
            "YOLO11 - Ambulance Detection",
            annotated_frame
        )

        # Stop if Q is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Video processing stopped by user.")
            break

finally:
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

# ---------------------------------------
# FINAL REPORT
# ---------------------------------------

print("\n========== DETECTION REPORT ==========")
print("Total frames processed:", frame_count)
print("Frames containing ambulance:", ambulance_frames)
print("Output video:", output_path)
print("======================================")

print("\nAmbulance video detection completed!")
