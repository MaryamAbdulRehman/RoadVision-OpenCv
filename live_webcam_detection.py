
import cv2
from ultralytics import YOLO

# Load the lightweight YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# COCO class IDs for vehicles
# 2 = Car, 3 = Motorcycle, 5 = Bus, 7 = Truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# Open the default webcam (usually camera index 0)
cap = cv2.VideoCapture(0)

# Check whether the webcam opened successfully
if not cap.isOpened():
    print("Error: Webcam could not be opened!")
    exit()

print("Live webcam vehicle detection started!")
print("Press 'q' to close the webcam.")

# Process webcam frames continuously
while True:

    # Read one frame from the webcam
    ret, frame = cap.read()

    # Stop if a frame could not be read
    if not ret:
        print("Error: Could not read webcam frame!")
        break

    # Run YOLO vehicle detection on the current frame
    results = model(
        frame,
        conf=0.35,
        classes=VEHICLE_CLASSES,
        device="cpu",
        verbose=False
    )

    # Draw bounding boxes and labels on the frame
    annotated_frame = results[0].plot()

    # Display the live webcam output
    cv2.imshow("RoadVision AI - Live Vehicle Detection", annotated_frame)

    # Press q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release the webcam
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()

print("Webcam vehicle detection stopped!")
