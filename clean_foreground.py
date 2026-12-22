
# Import OpenCV for video processing.
import cv2

# Import Path to locate our sample video.
from pathlib import Path


# Locate the project folder.
PROJECT_ROOT = Path(__file__).resolve().parent

# Set the sample video path.
VIDEO_PATH = PROJECT_ROOT / "data" / "videos" / "sample_traffic.mp4"

# Open the video.
cap = cv2.VideoCapture(str(VIDEO_PATH))


# Create the MOG2 background subtractor.
background_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=100,
    varThreshold=40,
    detectShadows=False
)

# Create a 3x3 kernel for morphological operations.
kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (3, 3)
)


# Check whether the video opened successfully.
if not cap.isOpened():
    print("Error: Could not open video.")

else:

    # Count processed frames.
    frame_count = 0

    # Process video frames one by one.
    while True:

        # Read the next frame.
        ret, frame = cap.read()

        # Stop if no frame is available.
        if not ret:
            print("Video processing completed!")
            break

        # Extract moving foreground objects.
        foreground_mask = background_subtractor.apply(frame)

        # Remove small white noise using Opening.
        opening = cv2.morphologyEx(
            foreground_mask,
            cv2.MORPH_OPEN,
            kernel,
            iterations=2
        )

        # Fill small black gaps using Closing.
        closing = cv2.morphologyEx(
            opening,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=2
        )

        # Count the processed frame.
        frame_count += 1

        # Display the original video.
        cv2.imshow("Original Video", frame)

        # Display the original foreground mask.
        cv2.imshow("Original Mask", foreground_mask)

        # Display the cleaned mask.
        cv2.imshow("Cleaned Mask", closing)

        # Press Q to stop the video.
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    # Release video resources.
    cap.release()

    # Close all OpenCV windows.
    cv2.destroyAllWindows()

    # Print total processed frames.
    print("Total processed frames:", frame_count)
