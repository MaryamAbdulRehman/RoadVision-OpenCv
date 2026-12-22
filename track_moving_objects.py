
# Import OpenCV for video processing and image operations.
import cv2

# Import our CentroidTracker class from the existing file.
from centroid_tracker import CentroidTracker


# Define the path of our sample traffic video.
VIDEO_PATH = "data/videos/sample_traffic.mp4"

# Open the video file.
cap = cv2.VideoCapture(VIDEO_PATH)

# Check whether the video opened successfully.
if not cap.isOpened():
    print("Error: Could not open the video.")
    exit()


# Create the background subtractor.
# It separates moving foreground objects from the static background.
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

# Create our centroid tracker.
# max_distance controls how far an object can move between matching frames.
# max_disappeared controls how many missing frames an object can survive.
tracker = CentroidTracker(
    max_distance=50,
    max_disappeared=5
)

# Ignore very small detected regions.
minimum_area = 300

# Count the processed video frames.
frame_count = 0

print("Video opened successfully!")
print("Object tracking started...")


# Process the video one frame at a time.
while True:

    # Read the next frame.
    ret, frame = cap.read()

    # Stop when the video ends or a frame cannot be read.
    if not ret:
        break

    # Apply background subtraction to find moving regions.
    foreground_mask = background_subtractor.apply(frame)

    # Opening removes small white noise.
    foreground_mask = cv2.morphologyEx(
        foreground_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2
    )

    # Closing fills small black gaps inside white regions.
    foreground_mask = cv2.morphologyEx(
        foreground_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    # Find the boundaries of detected foreground regions.
    contours, hierarchy = cv2.findContours(
        foreground_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Store the bounding rectangles of valid detections.
    detections = []

    # Examine every detected contour.
    for contour in contours:

        # Calculate the contour area.
        area = cv2.contourArea(contour)

        # Ignore regions smaller than the minimum area.
        if area < minimum_area:
            continue

        # Calculate the bounding rectangle.
        x, y, w, h = cv2.boundingRect(contour)

        # Save the rectangle for the tracker.
        detections.append((x, y, w, h))

    # Match current detections with previously tracked objects.
    tracked_objects = tracker.update(detections)

    # Draw the tracked objects on the original frame.
    for object_id, centroid in tracked_objects.items():

        # Find the detection rectangle nearest to this tracked centroid.
        # This rectangle is used only for visualization.
        matching_rectangle = None
        smallest_distance = float("inf")

        for (x, y, w, h) in detections:

            # Calculate the rectangle's center.
            center_x = int(x + w / 2)
            center_y = int(y + h / 2)

            # Calculate the distance from the tracked centroid.
            distance = (
                (centroid[0] - center_x) ** 2
                + (centroid[1] - center_y) ** 2
            )

            if distance < smallest_distance:
                smallest_distance = distance
                matching_rectangle = (x, y, w, h)

        # Draw a bounding box when a nearby detection exists.
        if matching_rectangle is not None:

            x, y, w, h = matching_rectangle

            # Draw a green rectangle around the detected region.
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        # Draw the centroid of the tracked object.
        cv2.circle(
            frame,
            centroid,
            5,
            (0, 0, 255),
            -1
        )

        # Display the object's unique tracking ID.
        cv2.putText(
            frame,
            f"ID: {object_id}",
            (centroid[0] - 20, centroid[1] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

    # Increase the processed frame counter.
    frame_count += 1

    # Display the frame number and active tracked object count.
    cv2.putText(
        frame,
        f"Frame: {frame_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Tracked Objects: {len(tracked_objects)}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Display the final tracked video.
    cv2.imshow("RoadVision - Object Tracking", frame)

    # Wait briefly and stop if the Q key is pressed.
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break


# Release the video resource.
cap.release()

# Close all OpenCV display windows.
cv2.destroyAllWindows()

print("Video tracking completed!")
print(f"Total processed frames: {frame_count}")
