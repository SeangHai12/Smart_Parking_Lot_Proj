from typing import Any


def calculate_occupancy_metrics(
    slot_statuses: list[dict[str, Any]],
    detections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Compute parking lot occupancy statistics from classified parking slots.

    Returns:
        {
            "total_slots": int,
            "available_count": int,
            "occupied_count": int,
            "occupancy_rate": float,       # 0.0 to 100.0
            "availability_rate": float,    # 0.0 to 100.0
            "detected_vehicles_total": int,
        }
    """
    total_slots = len(slot_statuses)
    occupied_slots = [s for s in slot_statuses if s.get("status") == "Occupied"]
    available_slots = [s for s in slot_statuses if s.get("status") == "Available"]

    occupied_count = len(occupied_slots)
    available_count = len(available_slots)

    if total_slots > 0:
        occupancy_rate = round((occupied_count / total_slots) * 100.0, 1)
        availability_rate = round((available_count / total_slots) * 100.0, 1)
    else:
        occupancy_rate = 0.0
        availability_rate = 0.0

    return {
        "total_slots": total_slots,
        "available_count": available_count,
        "occupied_count": occupied_count,
        "occupancy_rate": occupancy_rate,
        "availability_rate": availability_rate,
        "detected_vehicles_total": (
            len(detections) if detections is not None else occupied_count
        ),
    }
