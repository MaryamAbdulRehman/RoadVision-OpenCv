
import cv2
import math
from ultralytics import YOLO
from centroid_tracker import CentroidTracker


# Load YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Initialize vehicle tracker
tracker = CentroidTracker(
    max_distance=100,
    max_disappeared=10
)

# COCO vehicle class IDs
# 2 = Car, 3 = Motorcycle, 5 = Bus, 7 = Truck
vehicle_classes = [2, 3, 5, 7]

# Input video
video_path = "data/videos/real_traffic.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video!")
    exit()

# Get actual video FPS
fps = cap.get(cv2.CAP_PROP_FPS)

# Educational calibration assumption:
# 100 pixels = 5 meters
PIXEL_TO_METER = 5 / 100

# Store previous centroid of each vehicle
previous_centroids = {}

# Store the frame number of each vehicle's previous position
previous_frames = {}

# Store latest estimated speed for each vehicle
vehicle_speeds = {}

# Count processed frames
frame_number = 0

print("Vehicle speed estimation started!")

while True:

    # Read next frame
    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # Detect vehicles using YOLO
    results = model(
        frame,
        conf=0.25,
        classes=vehicle_classes,
        device="cpu",
        verbose=False
    )

    rectangles = []

    # Extract bounding boxes
    for result in results:

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            # Convert YOLO format into tracker format
            width = x2 - x1
            height = y2 - y1

            rectangles.append(
                (x1, y1, width, height)
            )

    # Update tracker with current detections
    objects = tracker.update(rectangles)

    # Process each tracked vehicle
    for object_id, centroid in objects.items():

        # Check whether this vehicle was detected in this frame
        if tracker.disappeared.get(object_id, 0) != 0:
            continue

        # Convert centroid coordinates into integers
        center_x, center_y = map(int, centroid)

        # Calculate speed if previous position exists
        if object_id in previous_centroids:

            old_x, old_y = previous_centroids[object_id]

            # Calculate movement in pixels
            x_difference = center_x - old_x
            y_difference = center_y - old_y

            # Calculate straight-line pixel distance
            pixel_distance = math.hypot(
                x_difference,
                y_difference
            )

            # Calculate time between these observations
            frame_difference = (
                frame_number - previous_frames[object_id]
            )

            time_difference = frame_difference / fps

            if time_difference > 0:

                # Convert pixel distance into meters
                distance_meters = (
                    pixel_distance * PIXEL_TO_METER
                )

                # Calculate speed in meters per second
                speed_mps = distance_meters / time_difference

                # Convert m/s into km/h
                speed_kmph = speed_mps * 3.6

                # Save latest estimated speed
                vehicle_speeds[object_id] = speed_kmph

        # Save current position for next comparison
        previous_centroids[object_id] = (center_x, center_y)

        # Save current frame number
        previous_frames[object_id] = frame_number

        # Get latest speed, if available
        speed = vehicle_speeds.get(object_id)

        # Draw vehicle tracking point
        cv2.circle(
            frame,
            (center_x, center_y),
            5,
            (0, 255, 0),
            -1
        )

        # Display ID and speed
        if speed is not None:

            label = f"ID: {object_id} | {speed:.1f} km/h"

        else:

            label = f"ID: {object_id} | Calculating..."

        cv2.putText(
            frame,
            label,
            (center_x + 10, center_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    # Remove speed history of deregistered vehicles
    active_ids = set(objects.keys())

    for object_id in list(previous_centroids.keys()):

        if object_id not in active_ids:

            previous_centroids.pop(object_id, None)
            previous_frames.pop(object_id, None)
            vehicle_speeds.pop(object_id, None)

    # Display FPS and frame information
    cv2.putText(
        frame,
        f"FPS: {fps:.2f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Frame: {frame_number}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Display processed video
    cv2.imshow(
        "RoadVision AI - Speed Estimation",
        frame
    )

    # Press Q to stop video
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release video resources
cap.release()
cv2.destroyAllWindows()

print("\nVehicle Speed Estimation Report")
print("--------------------------------")
print("Processed Frames:", frame_number)
print("Video FPS:", round(fps, 2))
print("Speed estimation completed!")
