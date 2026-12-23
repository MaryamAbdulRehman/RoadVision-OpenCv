
import cv2
from ultralytics import YOLO
from centroid_tracker import CentroidTracker


# Load lightweight YOLO model
model = YOLO("yolov8n.pt")

# Initialize centroid tracker
tracker = CentroidTracker(
    max_distance=100,
    max_disappeared=10
)

# COCO vehicle class IDs
# 2 = Car, 3 = Motorcycle, 5 = Bus, 7 = Truck
vehicle_classes = [2, 3, 5, 7]

# Input video path
video_path = "data/videos/real_traffic.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video!")
    exit()

processed_frames = 0

print("Traffic density analysis started!")

while True:

    # Read next frame
    ret, frame = cap.read()

    if not ret:
        break

    processed_frames += 1

    # Detect vehicles using YOLO
    results = model(
        frame,
        conf=0.25,
        classes=vehicle_classes,
        device="cpu",
        verbose=False
    )

    rectangles = []

    # Extract vehicle bounding boxes
    for result in results:

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            width = x2 - x1
            height = y2 - y1

            rectangles.append(
                (x1, y1, width, height)
            )

    # Update tracker
    objects = tracker.update(rectangles)

    # Count active tracked vehicles
    active_vehicles = len(objects)

    # Determine traffic density
    if active_vehicles <= 5:
        traffic_status = "Low Traffic"
        color = (0, 255, 0)

    elif active_vehicles <= 12:
        traffic_status = "Medium Traffic"
        color = (0, 255, 255)

    else:
        traffic_status = "High Traffic"
        color = (0, 0, 255)

    # Draw vehicle IDs and centroids
    for object_id, centroid in objects.items():

        center_x, center_y = map(int, centroid)

        cv2.circle(
            frame,
            (center_x, center_y),
            5,
            color,
            -1
        )

        cv2.putText(
            frame,
            f"ID: {object_id}",
            (center_x + 10, center_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # Display active vehicle count
    cv2.putText(
        frame,
        f"Active Vehicles: {active_vehicles}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # Display traffic status
    cv2.putText(
        frame,
        f"Traffic: {traffic_status}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    # Show processed video
    cv2.imshow(
        "RoadVision AI - Traffic Density",
        frame
    )

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

print("\nTraffic Density Analysis Report")
print("--------------------------------")
print("Processed Frames:", processed_frames)
print("Analysis completed!")
