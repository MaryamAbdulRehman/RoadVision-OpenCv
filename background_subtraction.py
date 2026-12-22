
# Import OpenCV for video processing.
import cv2

# Import Path to locate our video.
from pathlib import Path


# Locate the project folder.
PROJECT_ROOT = Path(__file__).resolve().parent

# Set the sample video path.
VIDEO_PATH = PROJECT_ROOT / "data" / "videos" / "sample_traffic.mp4"

# Open the video.
cap = cv2.VideoCapture(str(VIDEO_PATH))


# Create a background subtractor using MOG2.
background_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=100,
    varThreshold=40,
    detectShadows=False
)


# Check whether the video opened successfully.
if not cap.isOpened():
    print("Error: Could not open video.")

else:

    # Keep track of processed frames.
    frame_count = 0

    # Read and process frames continuously.
    while True:

        # Read the next video frame.
        ret, frame = cap.read()

        # Stop when no frame is available.
        if not ret:
            print("Video processing completed!")
            break

        # Apply background subtraction to the current frame.
        foreground_mask = background_subtractor.apply(frame)

        # Count the processed frame.
        frame_count += 1

        # Display the original video.
        cv2.imshow("Original Video", frame)

        # Display the foreground mask.
        cv2.imshow("Foreground Mask", foreground_mask)

        # Press Q to stop.
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    # Release the video resource.
    cap.release()

    # Close all OpenCV windows.
    cv2.destroyAllWindows()

    # Display the total processed frames.
    print("Total processed frames:", frame_count)
