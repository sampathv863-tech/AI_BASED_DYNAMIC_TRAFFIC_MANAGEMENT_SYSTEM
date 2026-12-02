
from ultralytics import YOLO
import cv2
import os

# Load trained ambulance model
model = YOLO(
    "runs/detect/runs/ambulance/yolo11_ambulance-3/weights/best.pt"
)

# Input image
image_path = "ambulance_images/ambulance2 (518).jpg"

if not os.path.exists(image_path):
    print("Image not found:", image_path)
    raise SystemExit

print("Detecting ambulance...")

# Run detection
results = model.predict(
    source=image_path,
    conf=0.40,
    device=0,
    verbose=True
)

# Draw bounding boxes
annotated_image = results[0].plot()

# Save the output image
cv2.imwrite("ambulance_prediction.jpg", annotated_image)

print("Detection completed!")
print("Output saved as ambulance_prediction.jpg")

# Display image and keep window open
cv2.imshow("YOLO11 Ambulance Detection", annotated_image)

print("Press any key on the image window to close it.")

cv2.waitKey(0)
cv2.destroyAllWindows()
