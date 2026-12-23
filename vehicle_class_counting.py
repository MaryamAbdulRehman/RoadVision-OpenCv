
# Import OpenCV for video processing.
import cv2

# Import YOLO for vehicle detection.
from ultralytics import YOLO

# Import our Centroid Tracker.
from centroid_tracker import CentroidTracker


# Define real traffic video path.
VIDEO_PATH = "data/videos/real_traffic.mp4"

# Load pretrained YOLOv8 Nano model.
model = YOLO("yolov8n.pt")

# Initialize Centroid Tracker.
tracker = CentroidTracker(
    max_distance=100,
    max_disappeared=10
)

# COCO vehicle class IDs.
vehicle_classes = [2, 3, 5, 7]

# Minimum detection confidence.
confidence_threshold = 0.25

# Open traffic video.
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# Store vehicle IDs that have already been counted.
counted_vehicle_ids = set()

# Store counts for each vehicle category.
vehicle_counts = {
    "car": 0,
    "truck": 0,
    "bus": 0,
    "motorcycle": 0
}

frame_count = 0

print("Vehicle classification and counting started!")

while True:

    # Read current video frame.
    ret, frame = cap.read()

    if not ret:
        break

    # Run YOLO vehicle detection.
    results = model.predict(
        source=frame,
        conf=confidence_threshold,
        imgsz=640,
        classes=vehicle_classes,
        device="cpu",
        verbose=False
    )

    result = results[0]

    # Store bounding boxes for tracker.
    rectangles = []

    # Store information about detected vehicles.
    detection_info = {}

    if result.boxes is not None:

        for box in result.boxes:

            # Get bounding box coordinates.
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            # Calculate width and height.
            width = x2 - x1
            height = y2 - y1

            # Store rectangle in tracker format.
            rectangles.append(
                (x1, y1, width, height)
            )

            # Calculate centroid.
            center_x = int(x1 + width / 2)
            center_y = int(y1 + height / 2)

            centroid = (center_x, center_y)

            # Get vehicle class.
            class_id = int(box.cls[0].item())
            class_name = model.names[class_id]

            # Get confidence score.
            confidence = float(box.conf[0].item())

            # Save detection information.
            detection_info[centroid] = {
                "box": (x1, y1, x2, y2),
                "class_name": class_name,
                "confidence": confidence
            }

    # Update tracker with current detections.
    tracked_objects = tracker.update(rectangles)

    # Process tracked vehicles.
    for object_id, centroid in tracked_objects.items():

        # Get current detection information.
        info = detection_info.get(centroid)

        # Skip temporarily missing objects.
        if info is None:
            continue

        # Extract detection details.
        x1, y1, x2, y2 = info["box"]
        class_name = info["class_name"]
        confidence = info["confidence"]

        # Count this tracking ID only once.
        if object_id not in counted_vehicle_ids:

            # Add ID to the counted set.
            counted_vehicle_ids.add(object_id)

            # Increase the correct category counter.
            if class_name in vehicle_counts:
                vehicle_counts[class_name] += 1

        # Draw vehicle bounding box.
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

        # Draw vehicle label.
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    # Calculate total counted IDs.
    total_vehicles = len(counted_vehicle_ids)

    # Display vehicle category counts.
    cv2.putText(
        frame,
        f"Cars: {vehicle_counts['car']}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Trucks: {vehicle_counts['truck']}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Buses: {vehicle_counts['bus']}",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Motorcycles: {vehicle_counts['motorcycle']}",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Total Unique Vehicles: {total_vehicles}",
        (10, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    frame_count += 1

    # Display processed video.
    cv2.imshow(
        "RoadVision - Vehicle Classification and Counting",
        frame
    )

    # Press Q to stop.
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release video resources.
cap.release()

# Close OpenCV windows.
cv2.destroyAllWindows()

# Print final counting report.
print("\nVehicle Counting Report")
print("-----------------------")
print(f"Cars: {vehicle_counts['car']}")
print(f"Trucks: {vehicle_counts['truck']}")
print(f"Buses: {vehicle_counts['bus']}")
print(f"Motorcycles: {vehicle_counts['motorcycle']}")
print(f"Total Unique IDs: {len(counted_vehicle_ids)}")
print(f"Processed Frames: {frame_count}")
