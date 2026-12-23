
import cv2
import csv

from pathlib import Path
from ultralytics import YOLO
from centroid_tracker import CentroidTracker


# -----------------------------------------
# 1. Load YOLO model
# -----------------------------------------

model = YOLO("yolov8n.pt")


# -----------------------------------------
# 2. Initialize centroid tracker
# -----------------------------------------

tracker = CentroidTracker(
    max_distance=100,
    max_disappeared=10
)


# -----------------------------------------
# 3. Vehicle class IDs
# -----------------------------------------

# 2 = Car
# 3 = Motorcycle
# 5 = Bus
# 7 = Truck

vehicle_classes = [2, 3, 5, 7]


# -----------------------------------------
# 4. Input video
# -----------------------------------------

video_path = "data/videos/real_traffic.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():

    print("Error: Could not open video!")
    exit()


# -----------------------------------------
# 5. Read video FPS
# -----------------------------------------

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 1.0


# -----------------------------------------
# 6. Create output folder
# -----------------------------------------

output_dir = Path("outputs")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# -----------------------------------------
# 7. CSV history file
# -----------------------------------------

csv_path = output_dir / "traffic_density_history.csv"

csv_file = open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
)

csv_writer = csv.writer(csv_file)

# Write CSV column headings.
csv_writer.writerow([
    "Frame_Number",
    "Timestamp",
    "Active_Vehicles",
    "Traffic_Status"
])


# -----------------------------------------
# 8. Initialize counters
# -----------------------------------------

processed_frames = 0

low_frames = 0
medium_frames = 0
high_frames = 0

print("Traffic density analysis started!")


# -----------------------------------------
# 9. Process video frames
# -----------------------------------------

while True:

    # Read next frame.
    ret, frame = cap.read()

    if not ret:
        break

    processed_frames += 1

    # Calculate video timestamp.
    timestamp = processed_frames / fps


    # -------------------------------------
    # 10. YOLO vehicle detection
    # -------------------------------------

    results = model(
        frame,
        conf=0.25,
        classes=vehicle_classes,
        device="cpu",
        verbose=False
    )

    rectangles = []

    # Extract vehicle bounding boxes.
    for result in results:

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            width = x2 - x1
            height = y2 - y1

            rectangles.append(
                (x1, y1, width, height)
            )


    # -------------------------------------
    # 11. Update vehicle tracker
    # -------------------------------------

    objects = tracker.update(rectangles)

    # Count currently active tracked IDs.
    active_vehicles = len(objects)


    # -------------------------------------
    # 12. Classify traffic density
    # -------------------------------------

    if active_vehicles <= 5:

        traffic_status = "Low Traffic"

        color = (0, 255, 0)

        low_frames += 1

    elif active_vehicles <= 12:

        traffic_status = "Medium Traffic"

        color = (0, 255, 255)

        medium_frames += 1

    else:

        traffic_status = "High Traffic"

        color = (0, 0, 255)

        high_frames += 1


    # -------------------------------------
    # 13. Save frame-wise CSV record
    # -------------------------------------

    csv_writer.writerow([
        processed_frames,
        f"{timestamp:.3f}",
        active_vehicles,
        traffic_status
    ])


    # -------------------------------------
    # 14. Draw vehicle IDs and centroids
    # -------------------------------------

    for object_id, centroid in objects.items():

        center_x, center_y = map(
            int,
            centroid
        )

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


    # -------------------------------------
    # 15. Display active vehicle count
    # -------------------------------------

    cv2.putText(
        frame,
        f"Active Vehicles: {active_vehicles}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    # -------------------------------------
    # 16. Display traffic status
    # -------------------------------------

    cv2.putText(
        frame,
        f"Traffic: {traffic_status}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )


    # -------------------------------------
    # 17. Display processed video
    # -------------------------------------

    cv2.imshow(
        "RoadVision AI - Traffic Density",
        frame
    )

    # Press Q to stop processing.
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# -----------------------------------------
# 18. Release resources
# -----------------------------------------

cap.release()

cv2.destroyAllWindows()

csv_file.close()


# -----------------------------------------
# 19. Final traffic density report
# -----------------------------------------

print("\nTraffic Density Analysis Report")

print("--------------------------------")

print("Processed Frames:", processed_frames)

print("Low Traffic Frames:", low_frames)

print("Medium Traffic Frames:", medium_frames)

print("High Traffic Frames:", high_frames)

print("\nCSV History saved successfully!")

print("Location:", csv_path)

print("Analysis completed!")
