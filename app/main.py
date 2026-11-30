"""Smart Parking System package & CLI pipeline entry point."""

import argparse
from pathlib import Path
import sys
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from occupancy_calculation import calculate_occupancy_metrics
from parking_detection import ParkingSpaceManager
from vehicle_detection import VehicleDetector
from visualization import draw_parking_overlay


def resolve_project_path(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else PROJECT_ROOT / resolved


def run_image_pipeline(
    image_path: str | Path,
    slots_path: str | Path = "Dataset/slots.json",
    output_path: str | Path | None = None,
):
    frame = cv2.imread(str(resolve_project_path(image_path)))
    if frame is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    manager = ParkingSpaceManager(overlap_threshold=0.25)
    resolved_slots_path = resolve_project_path(slots_path)
    if resolved_slots_path.exists():
        manager.load_slots(resolved_slots_path)
    if not manager.slots:
        raise FileNotFoundError(
            f"No parking-space layout found. Create a slots JSON file at "
            f"{resolved_slots_path} before classifying spaces."
        )

    detector = VehicleDetector(
        model_path=str(resolve_project_path("models/yolo11s.pt")),
        conf_threshold=0.05,
    )
    detections = detector.detect(frame)
    statuses = manager.classify_slots(detections, 0.25)
    metrics = calculate_occupancy_metrics(statuses, detections)
    annotated = draw_parking_overlay(frame, statuses, detections, metrics)

    if output_path:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_file), annotated)

    return annotated, statuses, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Parking System CLI")
    parser.add_argument(
        "--image", required=True, help="Path to input parking lot image"
    )
    parser.add_argument(
        "--slots", default="Dataset/slots.json", help="Path to slots JSON"
    )
    parser.add_argument(
        "--output", default="output_annotated.jpg", help="Output image path"
    )
    args = parser.parse_args()

    _, _, metrics = run_image_pipeline(
        image_path=args.image,
        slots_path=args.slots,
        output_path=args.output,
    )
    print(f"Saved annotated result to {args.output}")
    print(f"Metrics: {metrics}")


if __name__ == "__main__":
    main()
