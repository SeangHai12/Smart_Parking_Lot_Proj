from pathlib import Path
import tempfile
import time
import cv2
import numpy as np
import streamlit as st

from app.occupancy_calculation import calculate_occupancy_metrics
from app.parking_detection import ParkingSpaceManager, detect_parking_slots
from app.vehicle_detection import VehicleDetector
from app.visualization import draw_parking_overlay

st.set_page_config(
    page_title="Smart Parking System",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SLOTS_PATH = PROJECT_ROOT / "Dataset" / "slots.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "yolo11s.pt"
DEFAULT_CONF_THRESHOLD = 0.05
DEFAULT_OVERLAP_THRESHOLD = 0.25


@st.cache_resource
def get_detector() -> VehicleDetector:
    return VehicleDetector(
        model_path=str(DEFAULT_MODEL_PATH),
        conf_threshold=DEFAULT_CONF_THRESHOLD,
    )


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def load_initial_manager(slots_file: Path) -> ParkingSpaceManager:
    manager = ParkingSpaceManager(overlap_threshold=DEFAULT_OVERLAP_THRESHOLD)
    if slots_file.exists():
        try:
            manager.load_slots(slots_file)
        except Exception as exc:
            st.warning(f"Could not load {slots_file}: {exc}")
    return manager


def load_reference_frame(source_path: Path) -> np.ndarray | None:
    if source_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        return cv2.imread(str(source_path))

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        return None
    try:
        ok, frame = capture.read()
        return frame if ok else None
    finally:
        capture.release()


def main() -> None:
    st.title("Smart Parking System")
    st.caption(
        "Real-time vehicle detection, parking space classification, and occupancy analytics"
    )
    st.caption(
        "Parking-space boundaries are estimated from painted lines. "
        "Green spaces are Available, red spaces are Occupied, and cyan boxes "
        "show YOLO vehicle detections."
    )

    # --- Sidebar Configuration ---
    st.sidebar.header("Parking Source")
    slots_file = DEFAULT_SLOTS_PATH

    if "slot_manager" not in st.session_state:
        st.session_state.slot_manager = load_initial_manager(slots_file)
        st.session_state["loaded_slots_file"] = str(slots_file)
    elif str(slots_file) != st.session_state.get("loaded_slots_file"):
        st.session_state.slot_manager = load_initial_manager(slots_file)
        st.session_state["loaded_slots_file"] = str(slots_file)
    st.session_state.slot_manager.overlap_threshold = DEFAULT_OVERLAP_THRESHOLD

    # --- Local Dataset and Upload Source Selection ---
    dataset_dirs = [
        PROJECT_ROOT / "Datasets",
        PROJECT_ROOT / "datasets",
        PROJECT_ROOT / "Dataset",
        PROJECT_ROOT / "dataset",
    ]
    dataset_media_by_path = {
        str(path.resolve()).casefold(): str(path.resolve())
        for dataset_dir in dataset_dirs
        if dataset_dir.exists()
        for path in dataset_dir.glob("*")
        if path.is_file()
        and path.suffix.lower()
        in {
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }
    }
    dataset_media = sorted(dataset_media_by_path.values(), key=str.casefold)

    upload_option = "Upload a new image or video"
    source_options = dataset_media + [upload_option]
    source_option = st.sidebar.selectbox(
        "Choose image or video",
        source_options,
        help="Choose a file already stored in the project dataset folder, or upload one.",
    )

    selected_source: str | None = None

    if source_option == upload_option:
        uploaded_file = st.sidebar.file_uploader(
            "Upload Parking Video or Image",
            type=["mp4", "avi", "mov", "mkv", "jpg", "jpeg", "png", "bmp", "webp"],
        )
        if uploaded_file is not None:
            suffix = Path(uploaded_file.name).suffix
            upload_key = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state.get("upload_key") != upload_key:
                old_temp = st.session_state.get("temp_file_path")
                if old_temp:
                    Path(old_temp).unlink(missing_ok=True)
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp.write(uploaded_file.read())
                tmp.close()
                st.session_state["upload_key"] = upload_key
                st.session_state["temp_file_path"] = tmp.name
            selected_source = st.session_state["temp_file_path"]
    else:
        selected_source = source_option

    source_key = str(Path(selected_source).resolve()) if selected_source else ""
    manager: ParkingSpaceManager = st.session_state.slot_manager

    tab_monitor = st.container()

    # =========================================================
    # TAB 1: LIVE MONITORING
    # =========================================================
    with tab_monitor:
        if not selected_source:
            st.info(
                "Choose an image or video from a dataset folder, or upload one to start."
            )
            return

        source_path = Path(selected_source)
        is_image = source_path.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }

        if not manager.slots:
            automatic_layouts = st.session_state.setdefault(
                "automatic_slot_layouts", {}
            )
            if source_key not in automatic_layouts:
                reference_frame = load_reference_frame(source_path)
                if reference_frame is None:
                    st.error(f"Could not read a reference frame from {source_path}.")
                    return
                automatic_layouts[source_key] = detect_parking_slots(reference_frame)
            manager = ParkingSpaceManager(
                slots=automatic_layouts[source_key],
                overlap_threshold=DEFAULT_OVERLAP_THRESHOLD,
            )
            if not manager.slots:
                st.warning(
                    "Automatic parking-space detection found no usable line pattern. "
                    "Vehicle detections will still be shown, but occupancy rates "
                    "cannot be calculated."
                )

        col_start, col_stop = st.columns([1, 5])
        run_stream = col_start.button("Start Monitoring", type="primary")
        stop_stream = col_stop.button("Stop")

        if stop_stream:
            st.session_state["running"] = False
        if run_stream:
            st.session_state["running"] = True

        # Metric placeholders
        kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
        m_total = kpi1.empty()
        m_avail = kpi2.empty()
        m_occ = kpi3.empty()
        m_occupancy_rate = kpi4.empty()
        m_availability_rate = kpi5.empty()
        m_vehicles = kpi6.empty()

        frame_placeholder = st.empty()
        status_table_placeholder = st.empty()

        detector = get_detector()
        if is_image:
            frame = cv2.imread(str(source_path))
            if frame is None:
                st.error("Failed to read image file.")
                return
            detections = detector.detect(frame)
            m_vehicles.metric("Vehicles Detected", len(detections))
            statuses = manager.classify_slots(detections, DEFAULT_OVERLAP_THRESHOLD)
            metrics = (
                calculate_occupancy_metrics(statuses, detections)
                if manager.slots
                else None
            )
            annotated = draw_parking_overlay(
                frame,
                statuses,
                detections,
                metrics,
                show_vehicle_boxes=True,
                show_slot_labels=False,
            )

            if metrics is not None:
                m_total.metric("Total Spaces", metrics["total_slots"])
                m_avail.metric("Available Spaces", metrics["available_count"])
                m_occ.metric("Occupied Spaces", metrics["occupied_count"])
                m_occupancy_rate.metric(
                    "Occupancy Rate", f"{metrics['occupancy_rate']}%"
                )
                m_availability_rate.metric(
                    "Availability Rate", f"{metrics['availability_rate']}%"
                )
            else:
                m_total.metric("Total Spaces", "Not detected")
                m_avail.metric("Available Spaces", "Unavailable")
                m_occ.metric("Occupied Spaces", "Unavailable")
                m_occupancy_rate.metric("Occupancy Rate", "Unavailable")
                m_availability_rate.metric("Availability Rate", "Unavailable")

            frame_placeholder.image(
                bgr_to_rgb(annotated), channels="RGB", use_container_width=True
            )
            if statuses:
                status_table_placeholder.dataframe(
                    [
                        {
                            "Slot ID": s["id"],
                            "Status": s["status"],
                        }
                        for s in statuses
                    ],
                    use_container_width=True,
                )
            else:
                status_table_placeholder.info(
                    "No parking spaces were estimated for this image."
                )
        elif st.session_state.get("running", False):
            cap = cv2.VideoCapture(str(source_path))
            if not cap.isOpened():
                st.error(f"Unable to open video: {source_path}")
                return

            try:
                while cap.isOpened() and st.session_state.get("running", False):
                    ok, frame = cap.read()
                    if not ok:
                        break

                    last_detections = detector.detect(frame)
                    m_vehicles.metric("Vehicles Detected", len(last_detections))
                    last_statuses = manager.classify_slots(
                        last_detections, DEFAULT_OVERLAP_THRESHOLD
                    )

                    metrics = (
                        calculate_occupancy_metrics(
                            last_statuses, last_detections
                        )
                        if manager.slots
                        else None
                    )
                    annotated = draw_parking_overlay(
                        frame,
                        last_statuses,
                        last_detections,
                        metrics,
                        show_vehicle_boxes=True,
                        show_slot_labels=False,
                    )

                    if metrics is not None:
                        m_total.metric("Total Spaces", metrics["total_slots"])
                        m_avail.metric(
                            "Available Spaces", metrics["available_count"]
                        )
                        m_occ.metric("Occupied Spaces", metrics["occupied_count"])
                        m_occupancy_rate.metric(
                            "Occupancy Rate", f"{metrics['occupancy_rate']}%"
                        )
                        m_availability_rate.metric(
                            "Availability Rate", f"{metrics['availability_rate']}%"
                        )
                    else:
                        m_total.metric("Total Spaces", "Not detected")
                        m_avail.metric("Available Spaces", "Unavailable")
                        m_occ.metric("Occupied Spaces", "Unavailable")
                        m_occupancy_rate.metric("Occupancy Rate", "Unavailable")
                        m_availability_rate.metric("Availability Rate", "Unavailable")

                    frame_placeholder.image(
                        bgr_to_rgb(annotated), channels="RGB", use_container_width=True
                    )
                    if last_statuses:
                        status_table_placeholder.dataframe(
                            [
                                {
                                    "Slot ID": s["id"],
                                    "Status": s["status"],
                                }
                                for s in last_statuses
                            ],
                            use_container_width=True,
                        )
                    else:
                        status_table_placeholder.info(
                            "No parking spaces were estimated for this video."
                        )

                    time.sleep(0.01)
            finally:
                cap.release()
                st.session_state["running"] = False

if __name__ == "__main__":
    main()
