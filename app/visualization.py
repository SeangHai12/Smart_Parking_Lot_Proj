from typing import Any
import cv2
import numpy as np

# BGR colors for OpenCV
COLOR_AVAILABLE = (40, 180, 40)  # Green
COLOR_OCCUPIED = (45, 45, 220)  # Red
COLOR_TEXT_BG = (25, 25, 25)  # Dark slate
COLOR_WHITE = (255, 255, 255)
COLOR_VEHICLE_BOX = (255, 190, 0)  # Cyan-blue


def draw_parking_overlay(
    frame: np.ndarray,
    slot_statuses: list[dict[str, Any]],
    detections: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
    show_vehicle_boxes: bool = True,
    show_hud: bool = True,
    show_slot_labels: bool = True,
    alpha: float = 0.30,
) -> np.ndarray:
    """
    Render color-coded parking spaces (Green = Available, Red = Occupied)
    and optional vehicle detections onto a copy of `frame`.
    """
    alpha = min(1.0, max(0.0, float(alpha)))
    output = frame.copy()
    overlay = frame.copy()

    # 1. Draw translucent polygon fills for each parking slot
    for slot in slot_statuses:
        pts = np.asarray(slot["points"], dtype=np.int32).reshape((-1, 1, 2))
        is_occupied = slot.get("status") == "Occupied"
        fill_color = COLOR_OCCUPIED if is_occupied else COLOR_AVAILABLE
        cv2.fillPoly(overlay, [pts], fill_color)

    cv2.addWeighted(overlay, alpha, output, 1.0 - alpha, 0, output)

    # 2. Draw crisp borders and slot labels
    for slot in slot_statuses:
        pts_arr = np.asarray(slot["points"], dtype=np.int32)
        pts_poly = pts_arr.reshape((-1, 1, 2))
        is_occupied = slot.get("status") == "Occupied"
        border_color = COLOR_OCCUPIED if is_occupied else COLOR_AVAILABLE

        cv2.polylines(
            output, [pts_poly], isClosed=True, color=border_color, thickness=2
        )

        if show_slot_labels:
            anchor_x = int(np.min(pts_arr[:, 0]))
            anchor_y = int(np.min(pts_arr[:, 1]))
            tag = f"{slot['id']}: {'OCC' if is_occupied else 'AVAIL'}"

            (text_w, text_h), baseline = cv2.getTextSize(
                tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            box_x1 = max(0, anchor_x)
            box_y1 = max(0, anchor_y - text_h - baseline - 6)
            box_x2 = min(output.shape[1], box_x1 + text_w + 8)
            box_y2 = min(output.shape[0], box_y1 + text_h + baseline + 6)

            cv2.rectangle(output, (box_x1, box_y1), (box_x2, box_y2), border_color, -1)
            cv2.putText(
                output,
                tag,
                (box_x1 + 4, box_y2 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                COLOR_WHITE,
                1,
                cv2.LINE_AA,
            )

    # 3. Optional YOLO vehicle bounding boxes
    if show_vehicle_boxes and detections:
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(output, (x1, y1), (x2, y2), COLOR_VEHICLE_BOX, 2)
            cv2.putText(
                output,
                "Vehicle",
                (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                COLOR_VEHICLE_BOX,
                1,
                cv2.LINE_AA,
            )

    # 4. Optional top-left summary banner
    if show_hud and metrics:
        hud_text = (
            f"Available: {metrics['available_count']}/{metrics['total_slots']}  |  "
            f"Occupied: {metrics['occupied_count']}  |  "
            f"Occupancy: {metrics['occupancy_rate']}%"
        )
        cv2.rectangle(output, (12, 12), (560, 44), COLOR_TEXT_BG, -1)
        cv2.putText(
            output,
            hud_text,
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )

    return output
