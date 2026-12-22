
# Import OpenCV for image and video processing.
import cv2

# Import Path to locate our project files.
from pathlib import Path


# Locate the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parent

# Set the input video path.
VIDEO_PATH = PROJECT_ROOT / "data" / "videos" / "sample_traffic.mp4"

# Open the input video.
cap = cv2.VideoCapture(str(VIDEO_PATH))


# Check whether the video opened successfully.
if not cap.isOpened():
    print("Error: Could not open video.")

else:

    # Count how many frames we have processed.
    frame_count = 0

    # Process frames continuously.
    while True:

        # Read the next frame from the video.
        ret, frame = cap.read()

        # Stop if no frame is available.
        if not ret:
            print("Video processing completed!")
            break

        # Convert the current frame into grayscale.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian Blur to reduce noise.
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Detect edges in the blurred frame.
        edges = cv2.Canny(blurred, 100, 200)

        # Count the processed frame.
        frame_count += 1

        # Display the original video frame.
        cv2.imshow("Original Video", frame)

        # Display the grayscale frame.
        cv2.imshow("Grayscale Video", gray)

        # Display the edge-detected frame.
        cv2.imshow("Canny Edges", edges)

        # Press Q to stop processing.
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    # Release the video resource.
    cap.release()

    # Close all display windows.
    cv2.destroyAllWindows()

    # Print the total processed frames.
    print("Total processed frames:", frame_count)
