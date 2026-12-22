
# Import OpenCV for video processing.
import cv2

# Import our previously created centroid tracker.
from centroid_tracker import CentroidTracker


# Define the sample video path.
VIDEO_PATH = "data/videos/sample_traffic.mp4"

# Open the traffic video.
cap = cv2.VideoCapture(VIDEO_PATH)

# Check if the video opened successfully.
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()


# Create a background subtractor to detect moving objects.
background_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=100,
    varThreshold=40,
    detectShadows=False
)

# Create a small kernel for noise removal.
kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (3, 3)
)

# Create the centroid tracker.
tracker = CentroidTracker(
    max_distance=50,
    max_disappeared=5
)

# Ignore small foreground regions.
minimum_area = 300

# Count processed frames.
frame_count = 0


print("Vehicle counting started...")


# Process the video frame by frame.
while True:

    # Read the next video frame.
    ret, frame = cap.read()

    # Stop when the video ends.
    if not ret:
        break

    # Detect moving foreground regions.
    foreground_mask = background_subtractor.apply(frame)

    # Remove small white noise.
    foreground_mask = cv2.morphologyEx(
        foreground_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2
    )

    # Fill small black gaps.
    foreground_mask = cv2.morphologyEx(
        foreground_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    # Find contours in the foreground mask.
    contours, hierarchy = cv2.findContours(
        foreground_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Store valid bounding rectangles.
    detections = []

    # Examine every detected contour.
    for contour in contours:

        # Calculate contour area.
        area = cv2.contourArea(contour)

        # Ignore small regions.
        if area < minimum_area:
            continue

        # Calculate the bounding rectangle.
        x, y, w, h = cv2.boundingRect(contour)

        # Store the rectangle.
        detections.append((x, y, w, h))

    # Update tracker with current frame detections.
    tracked_objects = tracker.update(detections)

    # Calculate total unique objects registered so far.
    total_unique_objects = tracker.next_object_id - 1

    # Draw tracked objects and their IDs.
    for object_id, centroid in tracked_objects.items():

        # Draw the object's centroid.
        cv2.circle(
            frame,
            centroid,
            5,
            (0, 0, 255),
            -1
        )

        # Display the tracking ID.
        cv2.putText(
            frame,
            f"ID: {object_id}",
            (centroid[0] - 20, centroid[1] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

    # Display the total unique object count.
    cv2.putText(
        frame,
        f"Total Unique Objects: {total_unique_objects}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Display currently active tracked objects.
    cv2.putText(
        frame,
        f"Active Objects: {len(tracked_objects)}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Display the processed video.
    cv2.imshow("RoadVision - Object Counting", frame)

    # Increase frame counter.
    frame_count += 1

    # Press Q to stop the video.
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break


# Release the video resource.
cap.release()

# Close all OpenCV windows.
cv2.destroyAllWindows()

# Print final results.
print("\nVideo processing completed!")
print(f"Total processed frames: {frame_count}")
print(f"Total unique objects: {tracker.next_object_id - 1}")
