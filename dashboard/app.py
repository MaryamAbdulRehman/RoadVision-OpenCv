
import streamlit as st
import json
import csv
import zipfile
import io
import pandas as pd

from pathlib import Path
from collections import Counter
from datetime import datetime


# -----------------------------------------
# 1. Configure Streamlit
# -----------------------------------------

st.set_page_config(
    page_title="RoadVision-AI",
    page_icon="🚦",
    layout="wide"
)


# -----------------------------------------
# 2. Project paths
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

EVIDENCE_DIR = BASE_DIR / "outputs" / "cctv_evidence"

REPORT_PATH = EVIDENCE_DIR / "evidence_report.json"

CSV_PATH = EVIDENCE_DIR / "vehicle_evidence.csv"


# -----------------------------------------
# 3. Load JSON report
# -----------------------------------------

def load_evidence_report():

    if not REPORT_PATH.exists():
        return None

    try:

        with open(REPORT_PATH, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError) as error:

        st.error(f"Could not read evidence report: {error}")

        return None


# -----------------------------------------
# 4. Load CSV records
# -----------------------------------------

def load_vehicle_records():

    if not CSV_PATH.exists():
        return []

    try:

        with open(
            CSV_PATH,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            return list(reader)

    except (OSError, csv.Error) as error:

        st.error(f"Could not read vehicle CSV: {error}")

        return []


# -----------------------------------------
# 5. Load evidence images
# -----------------------------------------

def get_evidence_images():

    images = list(EVIDENCE_DIR.glob("vehicle_*.jpg"))

    images.sort(
        key=lambda image: int(image.stem.split("_")[-1])
    )

    return images


# -----------------------------------------
# 6. Create ZIP archive
# -----------------------------------------

def create_evidence_zip():

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        "w",
        compression=zipfile.ZIP_DEFLATED
    ) as zip_file:

        for image_path in get_evidence_images():

            zip_file.write(
                image_path,
                arcname=image_path.name
            )

    zip_buffer.seek(0)

    return zip_buffer.getvalue()


# -----------------------------------------
# 7. Download data functions
# -----------------------------------------

def get_csv_download_data():

    if CSV_PATH.exists():
        return CSV_PATH.read_bytes()

    return None


def get_report_download_data():

    if REPORT_PATH.exists():
        return REPORT_PATH.read_bytes()

    return None


# -----------------------------------------
# 8. Analytics helper functions
# -----------------------------------------

def get_class_counts(records):

    counts = Counter()

    for record in records:

        vehicle_class = record.get(
            "Vehicle_Class", "Unknown"
        ).lower()

        counts[vehicle_class] += 1

    return dict(counts)


def get_confidence_values(records):

    values = []

    for record in records:

        try:

            confidence = float(record["Confidence"])

            if 0 <= confidence <= 1:
                values.append(confidence)

        except (ValueError, KeyError, TypeError):
            continue

    return values


def get_time_counts(records):

    counts = Counter()

    for record in records:

        timestamp = record.get("Video_Timestamp", "")

        try:

            video_time = datetime.strptime(
                timestamp,
                "%H:%M:%S.%f"
            )

            second = (
                video_time.hour * 3600
                + video_time.minute * 60
                + video_time.second
            )

            counts[second] += 1

        except (ValueError, TypeError):

            continue

    return dict(sorted(counts.items()))


def get_frame_counts(records):

    counts = Counter()

    for record in records:

        try:

            frame_number = int(record["Frame_Number"])

            counts[frame_number] += 1

        except (ValueError, KeyError, TypeError):
            continue

    return dict(sorted(counts.items()))


def get_confidence_distribution(values):

    bins = {
        "0-20%": 0,
        "20-40%": 0,
        "40-60%": 0,
        "60-80%": 0,
        "80-100%": 0
    }

    for value in values:

        percentage = value * 100

        if percentage < 20:
            bins["0-20%"] += 1

        elif percentage < 40:
            bins["20-40%"] += 1

        elif percentage < 60:
            bins["40-60%"] += 1

        elif percentage < 80:
            bins["60-80%"] += 1

        else:
            bins["80-100%"] += 1

    return bins


# -----------------------------------------
# 9. Load project data
# -----------------------------------------

report = load_evidence_report()

vehicle_records = load_vehicle_records()


# -----------------------------------------
# 10. Main heading
# -----------------------------------------

st.title("🚦 RoadVision-AI")

st.write(
    "Intelligent Traffic Monitoring & Vehicle Detection System"
)

st.divider()


# -----------------------------------------
# 11. Sidebar navigation
# -----------------------------------------

st.sidebar.title("Navigation")

selected_page = st.sidebar.radio(
    "Select a page:",
    [
        "Dashboard",
        "Vehicle Detection",
        "Traffic Analytics",
        "Evidence Reports"
    ]
)

st.sidebar.divider()

st.sidebar.caption("RoadVision-AI | Version 1.0")

st.sidebar.caption("Computer Vision Project")


# -----------------------------------------
# 12. Dashboard overview
# -----------------------------------------

if selected_page == "Dashboard":

    st.header("Project Overview")

    st.write(
        "Welcome to the RoadVision-AI traffic monitoring dashboard."
    )

    if report is None:

        st.warning("Evidence report not found.")

    else:

        video = report["source_video"]
        evidence = report["evidence"]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Video FPS", video["fps"])

        with col2:
            st.metric(
                "Resolution",
                f'{video["width"]} × {video["height"]}'
            )

        with col3:
            st.metric("Total Frames", video["total_frames"])

        col4, col5, col6 = st.columns(3)

        with col4:
            st.metric(
                "Duration",
                f'{video["duration_seconds"]} sec'
            )

        with col5:
            st.metric(
                "Evidence Images",
                evidence["image_count"]
            )

        with col6:
            st.metric(
                "CSV Records",
                evidence["csv_record_count"]
            )

    st.divider()

    st.subheader("Available Project Features")

    st.success("YOLO Vehicle Detection")
    st.success("Vehicle Tracking")
    st.success("Vehicle Classification & Counting")
    st.success("Traffic Density Analysis")
    st.success("Speed Estimation")
    st.success("CCTV Evidence Generation")
    st.success("SHA-256 Integrity Verification")


# -----------------------------------------
# 13. Vehicle Detection page
# -----------------------------------------

elif selected_page == "Vehicle Detection":

    st.header("🚗 Vehicle Detection Analytics")

    if not vehicle_records:

        st.warning("No vehicle records found.")

    else:

        class_counts = get_class_counts(vehicle_records)

        confidence_values = get_confidence_values(
            vehicle_records
        )

        average_confidence = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values else 0
        )

        st.subheader("Detection Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Evidence Records",
                len(vehicle_records)
            )

        with col2:
            st.metric(
                "Vehicle Classes",
                len(class_counts)
            )

        with col3:
            st.metric(
                "Average YOLO Confidence",
                f"{average_confidence * 100:.2f}%"
            )

        st.divider()

        st.subheader("Vehicle Classification")

        class_columns = st.columns(4)

        display_classes = [
            ("car", "Cars"),
            ("truck", "Trucks"),
            ("bus", "Buses"),
            ("motorcycle", "Motorcycles")
        ]

        for index, (class_name, display_name) in enumerate(display_classes):

            with class_columns[index]:

                st.metric(
                    display_name,
                    class_counts.get(class_name, 0)
                )

        st.divider()

        st.subheader("Vehicle Class Distribution")

        st.bar_chart(class_counts)

        # Vehicle Evidence Viewer

        st.divider()

        st.header("🔍 Vehicle Evidence Viewer")

        vehicle_ids = sorted(
            {
                record.get("Vehicle_ID", "").strip()
                for record in vehicle_records
                if record.get("Vehicle_ID", "").strip()
            },
            key=lambda value: (
                0, int(value)
            ) if value.isdigit() else (1, value)
        )

        if not vehicle_ids:

            st.warning("No Vehicle IDs found.")

        else:

            selected_vehicle_id = st.selectbox(
                "Select Vehicle ID",
                vehicle_ids
            )

            selected_vehicle_records = [
                record
                for record in vehicle_records
                if record.get("Vehicle_ID", "").strip()
                == selected_vehicle_id
            ]

            st.subheader(
                f"Vehicle ID: {selected_vehicle_id}"
            )

            st.metric(
                "Evidence Records for This Vehicle",
                len(selected_vehicle_records)
            )

            st.dataframe(
                [
                    {
                        "Vehicle ID": record.get("Vehicle_ID", ""),
                        "Class": record.get("Vehicle_Class", ""),
                        "Confidence": record.get("Confidence", ""),
                        "Frame Number": record.get("Frame_Number", ""),
                        "Video Timestamp": record.get("Video_Timestamp", ""),
                        "Evidence Image": record.get("Evidence_Image", "")
                    }
                    for record in selected_vehicle_records
                ],
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Vehicle Evidence Image")

            available_images = [
                record.get("Evidence_Image", "").strip()
                for record in selected_vehicle_records
                if record.get("Evidence_Image", "").strip()
            ]

            available_images = list(
                dict.fromkeys(available_images)
            )

            if not available_images:

                st.warning("No linked evidence images found.")

            else:

                selected_image_name = st.selectbox(
                    "Select Evidence Image",
                    available_images
                )

                selected_image_path = (
                    EVIDENCE_DIR / Path(selected_image_name).name
                )

                matching_record = next(
                    (
                        record
                        for record in selected_vehicle_records
                        if record.get("Evidence_Image", "").strip()
                        == selected_image_name
                    ),
                    None
                )

                if selected_image_path.is_file():

                    image_col, details_col = st.columns([2, 1])

                    with image_col:

                        st.image(
                            str(selected_image_path),
                            caption=selected_image_name,
                            use_container_width=True
                        )

                        st.download_button(
                            label="⬇️ Download Selected Vehicle Image",
                            data=selected_image_path.read_bytes(),
                            file_name=selected_image_path.name,
                            mime="image/jpeg",
                            key="download_selected_vehicle_image"
                        )

                    with details_col:

                        st.write("Evidence Details")

                        if matching_record:

                            st.write(
                                "Vehicle ID:",
                                matching_record.get("Vehicle_ID", "")
                            )

                            st.write(
                                "Class:",
                                matching_record.get("Vehicle_Class", "")
                            )

                            st.write(
                                "Confidence:",
                                matching_record.get("Confidence", "")
                            )

                            st.write(
                                "Frame Number:",
                                matching_record.get("Frame_Number", "")
                            )

                            st.write(
                                "Video Timestamp:",
                                matching_record.get("Video_Timestamp", "")
                            )

        # All CSV records

        st.divider()

        st.subheader("All Vehicle Evidence Records")

        available_classes = sorted(class_counts.keys())

        selected_class = st.selectbox(
            "Filter by Vehicle Class",
            ["All"] + available_classes
        )

        if selected_class == "All":

            filtered_records = vehicle_records

        else:

            filtered_records = [
                record
                for record in vehicle_records
                if record.get("Vehicle_Class", "").lower()
                == selected_class
            ]

        st.caption(
            f"Showing {len(filtered_records)} of {len(vehicle_records)} records"
        )

        st.dataframe(
            [
                {
                    "Vehicle ID": record.get("Vehicle_ID", ""),
                    "Class": record.get("Vehicle_Class", ""),
                    "Confidence": record.get("Confidence", ""),
                    "Frame Number": record.get("Frame_Number", ""),
                    "Video Timestamp": record.get("Video_Timestamp", ""),
                    "Evidence Image": record.get("Evidence_Image", "")
                }
                for record in filtered_records
            ],
            use_container_width=True,
            hide_index=True
        )


# -----------------------------------------
# 14. Traffic Analytics page
# -----------------------------------------

elif selected_page == "Traffic Analytics":

    st.header("📊 Traffic Analytics Dashboard")

    st.write(
        "Analyze vehicle evidence records generated from CCTV footage."
    )

    if not vehicle_records:

        st.warning("No vehicle records available for analytics.")

    else:

        class_counts = get_class_counts(vehicle_records)

        confidence_values = get_confidence_values(
            vehicle_records
        )

        time_counts = get_time_counts(vehicle_records)

        frame_counts = get_frame_counts(vehicle_records)

        total_records = len(vehicle_records)

        # Analytics summary

        st.subheader("Analytics Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Evidence Records",
                total_records
            )

        with col2:
            st.metric(
                "Vehicle Classes",
                len(class_counts)
            )

        with col3:

            average_confidence = (
                sum(confidence_values) / len(confidence_values)
                if confidence_values else 0
            )

            st.metric(
                "Average Confidence",
                f"{average_confidence * 100:.2f}%"
            )

        st.divider()

        # Vehicle class comparison

        st.subheader("1. Vehicle Class Comparison")

        st.write(
            "Compare the number of evidence records for each vehicle class."
        )

        st.bar_chart(class_counts)

        # Evidence records over time

        st.divider()

        st.subheader("2. Evidence Records Over Video Time")

        st.write(
            "Shows how many evidence records were saved in each video second."
        )

        if time_counts:

            time_chart_data = pd.DataFrame(
                {
                    "Video Second": list(time_counts.keys()),
                    "Evidence Records": list(time_counts.values())
                }
            ).set_index("Video Second")

            st.bar_chart(
                time_chart_data,
                x_label="Video Time (seconds)",
                y_label="Evidence Records"
            )

        else:

            st.info("No valid video timestamps found.")

        # Confidence distribution

        st.divider()

        st.subheader("3. YOLO Confidence Distribution")

        st.write(
            "Confidence scores grouped into percentage ranges."
        )

        if confidence_values:

            confidence_bins = get_confidence_distribution(
                confidence_values
            )

            st.bar_chart(confidence_bins)

            st.caption(
                f"Valid confidence scores: {len(confidence_values)}"
            )

        else:

            st.info("No valid confidence scores found.")

        # Numeric frame-wise ordering

        st.divider()

        st.subheader("4. Evidence Records by Video Frame")

        st.write(
            "Shows how many saved evidence records are associated with each frame."
        )

        if frame_counts:

            # Keep frame numbers as integers.
            # Do not convert them into strings.
            frame_chart_data = pd.DataFrame(
                {
                    "Frame Number": list(frame_counts.keys()),
                    "Evidence Records": list(frame_counts.values())
                }
            )

            # Explicitly sort by numeric frame number.
            frame_chart_data = frame_chart_data.sort_values(
                by="Frame Number"
            )

            # Use numeric frame number as X-axis.
            frame_chart_data = frame_chart_data.set_index(
                "Frame Number"
            )

            st.bar_chart(
                frame_chart_data,
                x_label="Video Frame Number",
                y_label="Evidence Records"
            )

            busiest_frame = max(
                frame_counts,
                key=frame_counts.get
            )

            st.metric(
                "Frame with Most Evidence Records",
                f"Frame {busiest_frame}",
                f'{frame_counts[busiest_frame]} records'
            )

            with st.expander("View Numeric Frame Data"):

                st.dataframe(
                    frame_chart_data,
                    use_container_width=True
                )

        else:

            st.info("No valid frame numbers found.")

        # Traffic density limitation

        st.divider()

        st.subheader("5. Traffic Density Analysis")

        st.info(
            "Exact traffic density requires frame-wise active vehicle counts. "
            "The current evidence CSV contains selected vehicle evidence records, "
            "not every active vehicle in every frame. Therefore, density is not "
            "calculated from these records."
        )


# -----------------------------------------
# 15. Evidence Reports page
# -----------------------------------------

elif selected_page == "Evidence Reports":

    st.header("CCTV Evidence Reports")

    if report is None:

        st.warning("Evidence report is not available.")

    else:

        video = report["source_video"]
        evidence = report["evidence"]
        integrity = report["integrity"]

        st.subheader("Source Video Information")

        st.write("Filename:", video["filename"])

        st.write(
            "Resolution:",
            f'{video["width"]} × {video["height"]}'
        )

        st.write("FPS:", video["fps"])

        st.write("Total Frames:", video["total_frames"])

        st.write(
            "Duration:",
            f'{video["duration_seconds"]} seconds'
        )

        st.divider()

        st.subheader("Evidence Information")

        st.write("Evidence Images:", evidence["image_count"])

        st.write("CSV Records:", evidence["csv_record_count"])

        st.write("Evidence Folder:", evidence["folder"])

        st.divider()

        st.subheader("Digital Evidence Integrity")

        st.write("Algorithm:", integrity["hash_algorithm"])

        st.code(video["sha256"], language="text")

        st.success(
            "SHA-256 hash is recorded in the evidence report."
        )

        st.caption(
            f'Report Generated: {report["report_generated_at"]}'
        )

    # Evidence gallery

    st.divider()

    st.header("📸 CCTV Evidence Images Gallery")

    evidence_images = get_evidence_images()

    total_images = len(evidence_images)

    st.write(
        f"Total Available Evidence Images: {total_images}"
    )

    if total_images == 0:

        st.warning("No evidence images found.")

    else:

        images_per_page = 12

        total_pages = (
            total_images + images_per_page - 1
        ) // images_per_page

        selected_page_number = st.selectbox(
            "Select Gallery Page",
            range(1, total_pages + 1)
        )

        start_index = (
            selected_page_number - 1
        ) * images_per_page

        end_index = start_index + images_per_page

        current_images = evidence_images[start_index:end_index]

        st.caption(
            f"Showing {len(current_images)} images "
            f"on page {selected_page_number} of {total_pages}"
        )

        columns = st.columns(3)

        for index, image_path in enumerate(current_images):

            with columns[index % 3]:

                st.image(
                    str(image_path),
                    caption=image_path.name,
                    use_container_width=True
                )

    # Evidence download center

    st.divider()

    st.header("📥 Evidence Download Center")

    st.write(
        "Download CCTV evidence records, images and reports."
    )

    download_col1, download_col2 = st.columns(2)

    csv_data = get_csv_download_data()

    with download_col1:

        if csv_data is not None:

            st.download_button(
                label="📄 Download Evidence CSV",
                data=csv_data,
                file_name="vehicle_evidence.csv",
                mime="text/csv",
                key="download_evidence_csv"
            )

        else:

            st.warning("CSV file is not available.")

    json_data = get_report_download_data()

    with download_col2:

        if json_data is not None:

            st.download_button(
                label="📋 Download Evidence JSON Report",
                data=json_data,
                file_name="evidence_report.json",
                mime="application/json",
                key="download_evidence_json"
            )

        else:

            st.warning("JSON report is not available.")

    st.divider()

    st.subheader("Download All Evidence Images")

    if evidence_images:

        evidence_zip = create_evidence_zip()

        st.download_button(
            label="🗂️ Download All Evidence Images (ZIP)",
            data=evidence_zip,
            file_name="cctv_evidence_images.zip",
            mime="application/zip",
            key="download_evidence_zip"
        )

        st.caption(
            f"{len(evidence_images)} JPG images will be included."
        )

    else:

        st.warning("No evidence images available for download.")


# -----------------------------------------
# 16. End of dashboard
# -----------------------------------------
