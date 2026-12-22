
# OpenCV helps us create and save video frames.
import cv2

# NumPy helps us create the background image.
import numpy as np

# Path helps us locate project folders.
from pathlib import Path


# Locate the main project folder.
PROJECT_ROOT = Path(__file__).resolve().parent

# Create the video folder if it does not exist.
VIDEO_FOLDER = PROJECT_ROOT / "data" / "videos"
VIDEO_FOLDER.mkdir(parents=True, exist_ok=True)

# Set the location of our output video.
VIDEO_PATH = VIDEO_FOLDER / "sample_traffic.mp4"


# Set the video dimensions.
width = 800
height = 450

# Set how many frames will be created per second.
fps = 20

# Set the total video duration in seconds.
duration = 10

# Calculate the total number of frames.
total_frames = fps * duration


# Select the MP4 video codec.
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# Create a video writer to save our frames as a video.
video_writer = cv2.VideoWriter(
    str(VIDEO_PATH),
    fourcc,
    fps,
    (width, height)
)


# Check whether the video writer opened successfully.
if not video_writer.isOpened():
    print("Error: Could not create the video.")

else:

    # Generate each frame one by one.
    for frame_number in range(total_frames):

        # Create a green background for the surroundings.
        frame = np.full(
            (height, width, 3),
            (80, 130, 80),
            dtype=np.uint8
        )

        # Draw the grey road.
        cv2.rectangle(
            frame,
            (0, 150),
            (width, 420),
            (65, 65, 65),
            -1
        )

        # Draw the road's dashed lane markings.
        for x in range(0, width, 120):
            cv2.rectangle(
                frame,
                (x, 280),
                (x + 60, 285),
                (255, 255, 255),
                -1
            )

        # Calculate the first car's moving position.
        car1_x = (frame_number * 6) % (width + 100) - 100

        # Draw the first car's body.
        cv2.rectangle(
            frame,
            (car1_x, 190),
            (car1_x + 90, 235),
            (0, 0, 255),
            -1
        )

        # Draw the first car's windows.
        cv2.rectangle(
            frame,
            (car1_x + 20, 170),
            (car1_x + 70, 200),
            (200, 220, 255),
            -1
        )

        # Calculate the second car's moving position.
        car2_x = width - ((frame_number * 4) % (width + 100))

        # Draw the second car's body.
        cv2.rectangle(
            frame,
            (car2_x, 320),
            (car2_x + 100, 365),
            (255, 100, 0),
            -1
        )

        # Draw the second car's windows.
        cv2.rectangle(
            frame,
            (car2_x + 20, 300),
            (car2_x + 80, 330),
            (200, 220, 255),
            -1
        )

        # Add a title to the video frame.
        cv2.putText(
            frame,
            "RoadVision-AI Traffic Simulation",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Write the current frame into the video.
        video_writer.write(frame)

    # Release the video writer after all frames are written.
    video_writer.release()

    print("Sample traffic video created successfully!")
    print("Video location:", VIDEO_PATH)
    print("Video FPS:", fps)
    print("Video duration:", duration, "seconds")
    print("Total frames:", total_frames)
    print("Video resolution:", width, "x", height)
