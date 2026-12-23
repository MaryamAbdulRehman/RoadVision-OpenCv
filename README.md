# 🚦 RoadVision-AI
### Intelligent Traffic Monitoring & Vehicle Detection System

RoadVision-AI is a computer vision-based traffic monitoring system that analyzes CCTV footage to detect, track, classify, and monitor vehicles. It uses OpenCV and YOLO to process traffic videos and generates vehicle evidence records, traffic analytics, and downloadable reports through an interactive Streamlit dashboard.

## 📌 Project Overview

The system processes real-world traffic footage and extracts useful information, including vehicle detections, vehicle classes, traffic density, and evidence images.

It also provides an interactive dashboard where users can explore vehicle records, analyze traffic patterns, and download evidence reports.

## ✨ Key Features

- **Vehicle Detection:** Detects cars, trucks, buses, and motorcycles using YOLO.
- **Object Tracking:** Assigns tracking IDs to detected vehicles using centroid tracking.
- **Vehicle Classification:** Categorizes detected vehicles by type.
- **Vehicle Counting:** Calculates vehicle classification counts.
- **Traffic Density Analysis:** Analyzes traffic activity across video frames.
- **Speed Estimation:** Demonstrates vehicle speed estimation using video-based measurements.
- **CCTV Evidence Generation:** Saves vehicle evidence images and CSV records.
- **Evidence Reporting:** Generates JSON reports containing video metadata and evidence information.
- **Interactive Dashboard:** Displays project results through Streamlit.
- **Data Visualization:** Presents traffic analytics, vehicle statistics, and evidence records.
- **Download Center:** Supports downloading evidence data and reports.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image and video processing |
| YOLOv8 | Vehicle detection |
| NumPy | Numerical operations |
| Pandas | Data processing and CSV handling |
| Streamlit | Interactive dashboard |
| Matplotlib | Data visualization |
| JSON | Evidence report generation |
| SHA-256 | Video file integrity hashing |

## 📂 Project Structure

```text
RoadVision-OpenCv/
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── videos/
│       └── real_traffic.mp4
│
├── outputs/
│   ├── cctv_evidence/
│   │   ├── vehicle_evidence.csv
│   │   ├── evidence_report.json
│   │   └── [evidence images]
│   │
│   └── traffic_density_history.csv
│
├── .venv/
│
├── create_sample_video.py
├── centroid_tracker.py
├── yolo_vehicle_detection.py
├── vehicle_class_counting.py
├── traffic_density.py
├── speed_estimation.py
├── cctv_video_processing.py
├── evidence_report.py
│
└── README.md
```

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd RoadVision-OpenCv
```

### 2. Create a Virtual Environment

```powershell
py -3.11 -m venv .venv
```

### 3. Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

Install the required packages:

```powershell
pip install opencv-python numpy pandas matplotlib streamlit ultralytics
```

## ▶️ Running the Project

### Step 1: Vehicle Detection

```powershell
python yolo_vehicle_detection.py
```

### Step 2: Vehicle Classification and Counting

```powershell
python vehicle_class_counting.py
```

### Step 3: Traffic Density Analysis

```powershell
python traffic_density.py
```

### Step 4: Speed Estimation

```powershell
python speed_estimation.py
```

### Step 5: CCTV Evidence Generation

```powershell
python cctv_video_processing.py
```

### Step 6: Generate Evidence Report

```powershell
python evidence_report.py
```

### Step 7: Launch the Dashboard

```powershell
python -m streamlit run dashboard/app.py
```

Open the local URL displayed in your terminal to access the dashboard.

## 📊 Project Results

The current test video produced the following results:

| Metric | Result |
|---|---:|
| Video FPS | 23.98 |
| Video Resolution | 1920 × 1080 |
| Total Frames | 660 |
| Video Duration | 27.53 seconds |
| Vehicle Evidence Records | 235 |
| Car Records | 207 |
| Truck Records | 27 |
| Bus Records | 1 |
| Motorcycle Records | 0 |
| Traffic Density Frames | 660 |

**Note:** Evidence records are detection records and do not necessarily represent unique physical vehicles. Tracking IDs and counts may be affected by missed detections, occlusion, and ID changes.

## 📈 Dashboard Sections

The Streamlit dashboard contains four main sections:

1. **Dashboard:** Displays video information and overall project statistics.
2. **Vehicle Detection:** Explores vehicle evidence, classifications, and detection records.
3. **Traffic Analytics:** Visualizes vehicle counts, confidence distribution, frame activity, and traffic density.
4. **Evidence Reports:** Displays evidence images, report metadata, and download options.

## 🔐 Evidence Integrity

The project generates a SHA-256 hash for the processed video and includes it in the evidence report.

This hash can help identify whether the video file has changed between integrity checks. It does not independently prove the authenticity of the footage or the accuracy of detections.

## ⚠️ Current Limitations

- Vehicle speed estimation requires proper camera calibration for real-world accuracy.
- Vehicle tracking can produce ID changes when vehicles are occluded or missed.
- Traffic density thresholds are project-specific and are not calibrated traffic engineering standards.
- Detection performance depends on video quality, lighting, camera angle, and hardware.
- The current implementation is designed as a computer vision learning and demonstration project, not a certified traffic enforcement system.

## 🚀 Future Improvements

- License plate recognition (ANPR).
- More accurate vehicle tracking.
- Camera calibration for real-world speed estimation.
- Real-time CCTV stream processing.
- Advanced traffic congestion analysis.
- Database integration for long-term evidence storage.
- Improved dashboard reporting and filtering.

## 🎯 Project Goal

The goal of RoadVision-AI is to demonstrate how computer vision and deep learning can be applied to intelligent transportation systems through automated vehicle detection, tracking, traffic analytics, and CCTV evidence management.

## 👩‍💻 Author

Developed as a Computer Vision and AI portfolio project.