
# Import OpenCV for video processing.
import cv2

# Import Path to locate our video file.
from pathlib import Path


# Get the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parent

# Set the path of our sample video.
VIDEO_PATH = PROJECT_ROOT / "data" / "videos" / "sample_traffic.mp4"

# Open the video using OpenCV.
cap = cv2.VideoCapture(str(VIDEO_PATH))


# Check whether the video opened successfully.
if not cap.isOpened():
    print("Error: Could not open video.")

else:

    # Get the video's frames per second.
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Get the total number of frames.
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    # Get the video's width.
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)

    # Get the video's height.
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    # Display video information.
    print("Video opened successfully!")
    print("FPS:", fps)
    print("Total Frames:", int(total_frames))
    print("Width:", int(width))
    print("Height:", int(height))

    # Read the video one frame at a time.
    while True:

        # Read the next frame.
        ret, frame = cap.read()

        # Stop when no frame is available.
        if not ret:
            print("Video ended or frame could not be read.")
            break

        # Display the current frame.
        cv2.imshow("RoadVision-AI Video", frame)

        # Wait 30 milliseconds for a key press.
        # Press Q to stop the video.
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    # Release the video resource.
    cap.release()

    # Close all OpenCV display windows.
    cv2.destroyAllWindows()
