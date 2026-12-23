
# Import OpenCV for video processing.
import cv2

# Import YOLO for vehicle detection.
from ultralytics import YOLO

# Import our Centroid Tracker.
from centroid_tracker import CentroidTracker


# Define real traffic video path.
VIDEO_PATH = "data/videos/real_traffic.mp4"

# Load YOLOv8 Nano model.
model = YOLO("yolov8n.pt")

# Initialize Centroid Tracker.
tracker = CentroidTracker(
    max_distance=100,
    max_disappeared=10
)

# COCO vehicle class IDs.
# 2 = Car, 3 = Motorcycle, 5 = Bus, 7 = Truck
vehicle_classes = [2, 3, 5, 7]

# Set minimum confidence threshold.
confidence_threshold = 0.25

# Open traffic video.
cap = cv2.VideoCapture(VIDEO_PATH)

# Check video.
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

frame_count = 0

print("YOLO vehicle tracking started!")

while True:

    # Read current frame.
    ret, frame = cap.read()

    if not ret:
        break

    # Run YOLO detection.
    results = model.predict(
        source=frame,
        conf=confidence_threshold,
        imgsz=640,
        classes=vehicle_classes,
        device="cpu",
        verbose=False
    )

    result = results[0]

    # Store tracker rectangles.
    rectangles = []

    # Store detection details using centroids.
    detection_info = {}

    if result.boxes is not None:

        for box in result.boxes:

            # Get YOLO bounding box coordinates.
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            # Convert YOLO coordinates into width and height.
            width = x2 - x1
            height = y2 - y1

            # IMPORTANT:
            # CentroidTracker expects (x, y, width, height).
            rectangles.append(
                (x1, y1, width, height)
            )

            # Calculate centroid using the same tracker formula.
            center_x = int(x1 + width / 2)
            center_y = int(y1 + height / 2)

            centroid = (center_x, center_y)

            # Get vehicle class.
            class_id = int(box.cls[0].item())
            class_name = model.names[class_id]

            # Get confidence score.
            confidence = float(box.conf[0].item())

            # Store detection information.
            detection_info[centroid] = {
                "box": (x1, y1, x2, y2),
                "class_name": class_name,
                "confidence": confidence
            }

    # Update tracker.
    tracked_objects = tracker.update(rectangles)

    # Draw vehicle information.
    for object_id, centroid in tracked_objects.items():

        # Get detection information for this centroid.
        info = detection_info.get(centroid)

        # Skip objects that are temporarily missing.
        if info is None:
            continue

        # Get stored information.
        x1, y1, x2, y2 = info["box"]
        class_name = info["class_name"]
        confidence = info["confidence"]

        # Draw green bounding box.
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Prepare vehicle label.
        label = (
            f"ID: {object_id} | {class_name} "
            f"| {confidence:.2f}"
        )

        # Draw label above vehicle.
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

        # Draw red centroid.
        cv2.circle(
            frame,
            centroid,
            4,
            (0, 0, 255),
            -1
        )

    # Calculate total unique IDs.
    total_unique = tracker.next_object_id - 1

    # Display unique ID count.
    cv2.putText(
        frame,
        f"Total Unique IDs: {total_unique}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    frame_count += 1

    # Display processed video.
    cv2.imshow(
        "RoadVision - YOLO Vehicle Tracking",
        frame
    )

    # Press Q to stop.
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release video resources.
cap.release()

# Close OpenCV windows.
cv2.destroyAllWindows()

print("\nVehicle tracking completed!")
print(f"Processed frames: {frame_count}")
print(f"Total unique IDs: {tracker.next_object_id - 1}")
