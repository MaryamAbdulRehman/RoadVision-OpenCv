
# Import OpenCV for video reading and displaying.
import cv2

# Import YOLO from the Ultralytics library.
from ultralytics import YOLO


# Define the path of our sample traffic video.
VIDEO_PATH = "data/videos/sample_traffic.mp4"

# Load the pretrained YOLOv8 Nano model.
# The weights will download automatically on the first run.
model = YOLO("yolov8n.pt")


# Open our traffic video.
cap = cv2.VideoCapture(VIDEO_PATH)

# Check whether the video opened successfully.
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()


# COCO class IDs for the vehicle categories we want.
# 2 = Car, 3 = Motorcycle, 5 = Bus, 7 = Truck
vehicle_classes = [2, 3, 5, 7]

# Set the minimum confidence threshold.
confidence_threshold = 0.35

# Count processed frames.
frame_count = 0

print("YOLO vehicle detection started!")


# Read and process the video frame by frame.
while True:

    # Read the next video frame.
    ret, frame = cap.read()

    # Stop when the video ends.
    if not ret:
        break

    # Run YOLO detection on the current frame.
    results = model.predict(
        source=frame,
        conf=confidence_threshold,
        imgsz=640,
        classes=vehicle_classes,
        device="cpu",
        verbose=False
    )

    # Get the detection result for this frame.
    result = results[0]

    # Count detected vehicles in this frame.
    detected_count = 0

    # Check whether YOLO detected any bounding boxes.
    if result.boxes is not None:

        detected_count = len(result.boxes)

        # Read each detected object's information.
        for box in result.boxes:

            # Get the predicted class ID.
            class_id = int(box.cls[0].item())

            # Get the confidence score.
            confidence = float(box.conf[0].item())

            # Get the class name from YOLO.
            class_name = model.names[class_id]

            # Print the detection details.
            print(
                f"Frame {frame_count + 1}: "
                f"{class_name} | Confidence: {confidence:.2f}"
            )

    # Draw bounding boxes and labels on the frame.
    annotated_frame = result.plot()

    # Display the number of detections in this frame.
    cv2.putText(
        annotated_frame,
        f"Detected Vehicles: {detected_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Increase the frame counter.
    frame_count += 1

    # Display the annotated video.
    cv2.imshow(
        "RoadVision - YOLO Vehicle Detection",
        annotated_frame
    )

    # Press Q to stop the video.
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break


# Release the video resource.
cap.release()

# Close all OpenCV windows.
cv2.destroyAllWindows()

print("\nYOLO detection completed!")
print(f"Total processed frames: {frame_count}")
