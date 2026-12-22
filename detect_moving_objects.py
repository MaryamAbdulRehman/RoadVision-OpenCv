
# Import OpenCV for video and contour processing.
import cv2

# Import Path to locate the video.
from pathlib import Path


# Locate the project folder.
PROJECT_ROOT = Path(__file__).resolve().parent

# Set the input video path.
VIDEO_PATH = PROJECT_ROOT / "data" / "videos" / "sample_traffic.mp4"

# Open the video.
cap = cv2.VideoCapture(str(VIDEO_PATH))


# Create the background subtractor.
background_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=100,
    varThreshold=40,
    detectShadows=False
)

# Create a 3x3 morphological kernel.
kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (3, 3)
)

# Ignore contours smaller than this area.
minimum_area = 300


# Check whether the video opened.
if not cap.isOpened():
    print("Error: Could not open video.")

else:

    # Count processed frames.
    frame_count = 0

    # Process each video frame.
    while True:

        # Read the next frame.
        ret, frame = cap.read()

        # Stop at the end of the video.
        if not ret:
            print("Video processing completed!")
            break

        # Detect foreground objects.
        foreground_mask = background_subtractor.apply(frame)

        # Remove small white noise.
        opening = cv2.morphologyEx(
            foreground_mask,
            cv2.MORPH_OPEN,
            kernel,
            iterations=2
        )

        # Fill small black gaps.
        cleaned_mask = cv2.morphologyEx(
            opening,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=2
        )

        # Find object boundaries in the cleaned mask.
        contours, hierarchy = cv2.findContours(
            cleaned_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # Count detected objects in this frame.
        detected_objects = 0

        # Examine every detected contour.
        for contour in contours:

            # Calculate the contour's area.
            area = cv2.contourArea(contour)

            # Ignore very small contours.
            if area < minimum_area:
                continue

            # Calculate the bounding rectangle.
            x, y, w, h = cv2.boundingRect(contour)

            # Draw a green rectangle around the object.
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Increase the detected object counter.
            detected_objects += 1

            # Display the contour area above the rectangle.
            cv2.putText(
                frame,
                f"Area: {int(area)}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )

        # Count the processed frame.
        frame_count += 1

        # Display the video with bounding boxes.
        cv2.imshow("Moving Object Detection", frame)

        # Display the cleaned foreground mask.
        cv2.imshow("Cleaned Foreground Mask", cleaned_mask)

        # Print detected object count occasionally.
        if frame_count % 20 == 0:
            print(
                "Frame:",
                frame_count,
                "| Detected objects:",
                detected_objects
            )

        # Press Q to stop processing.
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    # Release the video.
    cap.release()

    # Close all OpenCV windows.
    cv2.destroyAllWindows()

    # Print total processed frames.
    print("Total processed frames:", frame_count)
