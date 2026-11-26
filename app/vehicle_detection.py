from pathlib import Path
from typing import Any
import numpy as np
import cv2
from ultralytics import YOLO

# COCO IDs grouped as road vehicles for detection; individual types are not exposed.
VEHICLE_CLASS_IDS = [2, 3, 5, 7]
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class VehicleDetector:
    """Wraps a YOLO model to detect vehicles in video frames or images."""

    def __init__(
        self,
        model_path: str | Path = PROJECT_ROOT / "models" / "yolo11s.pt",
        conf_threshold: float = 0.05,
        iou_threshold: float = 0.45,
        device: str | None = None,
    ) -> None:
        self.model = self._load_model(Path(model_path))
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device

    @staticmethod
    def _load_model(model_file: Path) -> YOLO:
        model_file.parent.mkdir(parents=True, exist_ok=True)
        load_target = str(model_file) if model_file.exists() else model_file.name
        model = YOLO(load_target)
        if not model_file.exists():
            downloaded = Path(model_file.name)
            if downloaded.exists() and downloaded.resolve() != model_file.resolve():
                downloaded.replace(model_file)
                model = YOLO(str(model_file))
        return model

    def _detect_with_model(
        self,
        model: YOLO,
        frame: np.ndarray,
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []

        def collect(source: np.ndarray, offset_x: int = 0, offset_y: int = 0) -> None:
            results = model.predict(
                source=source,
                conf=min(self.conf_threshold, 0.05),
                iou=self.iou_threshold,
                classes=VEHICLE_CLASS_IDS,
                device=self.device,
                imgsz=1280,
                verbose=False,
            )
            if not results:
                return
            boxes = results[0].boxes
            if boxes is None or len(boxes) == 0:
                return

            for coords, conf in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.conf.cpu().numpy(),
            ):
                x1, y1, x2, y2 = map(int, coords)
                candidates.append(
                    {
                        "bbox": (
                            x1 + offset_x,
                            y1 + offset_y,
                            x2 + offset_x,
                            y2 + offset_y,
                        ),
                        "confidence": float(conf),
                    }
                )

        collect(frame)

        height, width = frame.shape[:2]
        if width * height >= 30000:
            tile_size = 320
            step = 224
            for top in range(0, height, step):
                for left in range(0, width, step):
                    bottom = min(height, top + tile_size)
                    right = min(width, left + tile_size)
                    if right - left < 96 or bottom - top < 96:
                        continue
                    collect(frame[top:bottom, left:right], left, top)

        if not candidates:
            return []

        valid_candidates = []
        frame_area = max(1, width * height)
        for candidate in candidates:
            x1, y1, x2, y2 = candidate["bbox"]
            box_width = max(0, x2 - x1)
            box_height = max(0, y2 - y1)
            box_area = box_width * box_height
            if box_width < 4 or box_height < 4:
                continue
            if box_area > frame_area * 0.20:
                continue
            valid_candidates.append(candidate)

        if not valid_candidates:
            return []

        reference_areas = [
            (item["bbox"][2] - item["bbox"][0])
            * (item["bbox"][3] - item["bbox"][1])
            for item in valid_candidates
            if item["confidence"] >= max(0.15, self.conf_threshold)
        ]
        if len(reference_areas) >= 2:
            min_box_area = float(np.median(reference_areas)) * 0.35
            valid_candidates = [
                item
                for item in valid_candidates
                if (item["bbox"][2] - item["bbox"][0])
                * (item["bbox"][3] - item["bbox"][1])
                >= min_box_area
            ]

        if not valid_candidates:
            return []

        boxes = []
        confidences = []
        for candidate in valid_candidates:
            x1, y1, x2, y2 = candidate["bbox"]
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(candidate["confidence"])

        selected = cv2.dnn.NMSBoxes(
            boxes,
            confidences,
            score_threshold=self.conf_threshold,
            nms_threshold=self.iou_threshold,
        )
        if len(selected) == 0:
            return []

        return [
            valid_candidates[int(index)]
            for index in np.asarray(selected).reshape(-1)
        ]

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        return self._detect_with_model(self.model, frame)
