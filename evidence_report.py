
import cv2
import hashlib
import csv
import json

from pathlib import Path
from datetime import datetime


# -----------------------------------------
# 1. Define project file paths
# -----------------------------------------

VIDEO_PATH = Path("data/videos/real_traffic.mp4")

EVIDENCE_DIR = Path("outputs/cctv_evidence")

CSV_PATH = EVIDENCE_DIR / "vehicle_evidence.csv"

REPORT_PATH = EVIDENCE_DIR / "evidence_report.json"


# -----------------------------------------
# 2. Calculate SHA-256 hash
# -----------------------------------------

def calculate_sha256(file_path):

    # Create a SHA-256 hash object.
    sha256 = hashlib.sha256()

    # Read the file in small chunks to save memory.
    with open(file_path, "rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    # Return the hexadecimal hash string.
    return sha256.hexdigest()


# -----------------------------------------
# 3. Read original video information
# -----------------------------------------

def get_video_information(video_path):

    # Open the original video for reading.
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open the original video.")

    # Extract video properties.
    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Calculate video duration in seconds.
    duration = total_frames / fps if fps > 0 else 0

    # Release video resource.
    cap.release()

    return {
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_seconds": round(duration, 2)
    }


# -----------------------------------------
# 4. Count saved evidence images
# -----------------------------------------

def count_evidence_images(evidence_dir):

    # Find all JPG images inside evidence folder.
    images = list(evidence_dir.glob("*.jpg"))

    return len(images)


# -----------------------------------------
# 5. Count CSV evidence records
# -----------------------------------------

def count_csv_records(csv_path):

    if not csv_path.exists():
        return 0

    # Read CSV and count records excluding header.
    with open(csv_path, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        return sum(1 for row in reader)


# -----------------------------------------
# 6. Generate complete evidence report
# -----------------------------------------

def generate_evidence_report():

    print("Generating CCTV Evidence Report...")
    print("----------------------------------")

    # Check whether required files exist.
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    if not EVIDENCE_DIR.exists():
        raise FileNotFoundError(f"Evidence folder not found: {EVIDENCE_DIR}")

    # Calculate original video hash.
    video_hash = calculate_sha256(VIDEO_PATH)

    # Collect original video metadata.
    video_info = get_video_information(VIDEO_PATH)

    # Count saved evidence images.
    image_count = count_evidence_images(EVIDENCE_DIR)

    # Count CSV records.
    csv_record_count = count_csv_records(CSV_PATH)

    # Create report dictionary.
    report = {
        "report_generated_at": datetime.now().astimezone().isoformat(),

        "source_video": {
            "filename": VIDEO_PATH.name,
            "path": str(VIDEO_PATH),
            "sha256": video_hash,
            **video_info
        },

        "evidence": {
            "folder": str(EVIDENCE_DIR),
            "image_count": image_count,
            "csv_file": str(CSV_PATH),
            "csv_record_count": csv_record_count
        },

        "integrity": {
            "hash_algorithm": "SHA-256",
            "hash_recorded": True,
            "note": "This hash can be used later to check whether the video content has changed."
        }
    }

    # Save report as JSON.
    with open(REPORT_PATH, "w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    # Display report summary.
    print("\nCCTV Evidence Report")
    print("----------------------------------")

    print(f"Video: {VIDEO_PATH.name}")

    print(f"FPS: {video_info['fps']}")

    print(f"Resolution: {video_info['width']} x {video_info['height']}")

    print(f"Total Frames: {video_info['total_frames']}")

    print(f"Duration: {video_info['duration_seconds']} seconds")

    print(f"Evidence Images: {image_count}")

    print(f"CSV Records: {csv_record_count}")

    print(f"SHA-256: {video_hash}")

    print("\nReport saved successfully!")
    print(f"Location: {REPORT_PATH}")


# -----------------------------------------
# 7. Run the report generator
# -----------------------------------------

if __name__ == "__main__":

    generate_evidence_report()
