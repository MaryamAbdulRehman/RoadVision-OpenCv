
import cv2
import os
import csv

from ultralytics import YOLO
from centroid_tracker import CentroidTracker

# Load YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# CCTV video path
VIDEO_PATH = "data/videos/real_traffic.mp4"

# Folder for saving CCTV evidence
EVIDENCE_DIR = "outputs/cctv_evidence"

# CSV report path
CSV_PATH = os.path.join(EVIDENCE_DIR, "vehicle_evidence.csv")

# Create evidence folder if it does not exist
os.makedirs(EVIDENCE_DIR, exist_ok=True)

# COCO vehicle class IDs
# 2 = Car, 3 = Motorcycle, 5 = Bus, 7 = Truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# Open recorded CCTV footage
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: CCTV footage could not be opened!")
    exit()

# Read video properties
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("CCTV Evidence Logging Started!")
print("--------------------------------")
print(f"Video FPS: {fps:.2f}")
print(f"Total Frames: {total_frames}")

# Initialize vehicle tracker
tracker = CentroidTracker(
    max_distance=100,
    max_disappeared=10
)

# Track processing progress
processed_frames = 0

# Remember IDs whose evidence has already been saved
logged_vehicle_ids = set()

# Open CSV report in write mode
with open(CSV_PATH, "w", newline="", encoding="utf-8") as csv_file:

    # Create CSV writer
    csv_writer = csv.writer(csv_file)

    # Write CSV column headings
    csv_writer.writerow([
        "Vehicle_ID",
        "Vehicle_Class",
        "Confidence",
        "Frame_Number",
        "Video_Timestamp",
        "Evidence_Image"
    ])

    # Process CCTV footage frame by frame
    while True:

        # Read next frame
        ret, frame = cap.read()

        # Stop when video ends
        if not ret:
            break

        processed_frames += 1

        # Run YOLO vehicle detection
        results = model(
            frame,
            conf=0.35,
            classes=VEHICLE_CLASSES,
            device="cpu",
            verbose=False
        )

        # Store bounding boxes for tracker
        rectangles = []

        # Store information about detected vehicles
        detection_info = {}

        # Process each YOLO detection
        for box in results[0].boxes:

            # Get bounding box coordinates
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            # Calculate bounding box dimensions
            width = x2 - x1
            height = y2 - y1

            # Calculate vehicle centroid
            center_x = int(x1 + width / 2)
            center_y = int(y1 + height / 2)

            # Tracker requires (x, y, width, height)
            rectangles.append(
                (x1, y1, width, height)
            )

            # Get vehicle class
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            # Get detection confidence
            confidence = float(box.conf[0])

            # Save detection details using centroid
            detection_info[(center_x, center_y)] = {
                "box": (x1, y1, x2, y2),
                "class_name": class_name,
                "confidence": confidence
            }

        # Update tracker
        objects = tracker.update(rectangles)

        # Count vehicles currently visible
        active_vehicles = 0

        # Process tracked vehicles
        for object_id, centroid in objects.items():

            # Ignore vehicles missing in the current frame
            if tracker.disappeared.get(object_id, 0) != 0:
                continue

            # Normalize centroid for dictionary lookup
            centroid_key = (
                int(centroid[0]),
                int(centroid[1])
            )

            # Find corresponding YOLO detection
            info = detection_info.get(centroid_key)

            if info is None:
                continue

            # Extract vehicle information
            x1, y1, x2, y2 = info["box"]
            class_name = info["class_name"]
            confidence = info["confidence"]

            active_vehicles += 1

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Create vehicle label
            label = f"ID: {object_id} | {class_name}"

            # Draw vehicle label
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

            # Draw vehicle centroid
            cv2.circle(
                frame,
                (int(centroid[0]), int(centroid[1])),
                4,
                (0, 0, 255),
                -1
            )

            # Save evidence only once per tracking ID
            if object_id not in logged_vehicle_ids:

                # Calculate timestamp from video frame position
                timestamp_seconds = (
                    (processed_frames - 1) / fps
                    if fps > 0 else 0
                )

                # Convert timestamp into hours, minutes and seconds
                total_milliseconds = int(
                    timestamp_seconds * 1000
                )

                hours = total_milliseconds // 3600000
                minutes = (total_milliseconds % 3600000) // 60000
                seconds = (total_milliseconds % 60000) // 1000
                milliseconds = total_milliseconds % 1000

                video_timestamp = (
                    f"{hours:02d}:{minutes:02d}:"
                    f"{seconds:02d}.{milliseconds:03d}"
                )

                # Create evidence image filename
                image_filename = f"vehicle_{object_id}.jpg"

                # Create full evidence image path
                image_path = os.path.join(
                    EVIDENCE_DIR,
                    image_filename
                )

                # Save annotated CCTV frame as evidence
                image_saved = cv2.imwrite(
                    image_path,
                    frame.copy()
                )

                # Add record to CSV if image was saved
                if image_saved:

                    csv_writer.writerow([
                        object_id,
                        class_name,
                        round(confidence, 3),
                        processed_frames,
                        video_timestamp,
                        image_filename
                    ])

                    # Remember this ID to avoid duplicate records
                    logged_vehicle_ids.add(object_id)

        # Calculate total unique IDs assigned
        total_unique_ids = tracker.next_object_id - 1

        # Display active vehicle count
        cv2.putText(
            frame,
            f"Active Vehicles: {active_vehicles}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

        # Display total unique tracking IDs
        cv2.putText(
            frame,
            f"Total Unique IDs: {total_unique_ids}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

        # Display CCTV monitoring window
        cv2.imshow(
            "RoadVision AI - CCTV Evidence Monitoring",
            frame
        )

        # Press q to stop video processing
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# Release video resource
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()

# Print final processing report
print("\nCCTV Evidence Logging Report")
print("--------------------------------")
print(f"Processed Frames: {processed_frames}")
print(f"Total Unique IDs: {tracker.next_object_id - 1}")
print(f"Evidence Records Saved: {len(logged_vehicle_ids)}")
print(f"CSV Report: {CSV_PATH}")
print(f"Evidence Folder: {EVIDENCE_DIR}")

print("\nCCTV evidence logging completed!")
