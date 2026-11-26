import json
import math
from pathlib import Path
from typing import Any
import cv2
import numpy as np


def _polygon_area(pts: np.ndarray) -> float:
    return float(cv2.contourArea(pts.astype(np.float32)))


def _bbox_to_polygon(bbox: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    )


def _polygon_intersection_area(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Compute intersection area for convex or concave polygons."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return 0.0
    area_a = _polygon_area(poly_a)
    area_b = _polygon_area(poly_b)
    if area_a <= 1e-6 or area_b <= 1e-6:
        return 0.0

    if cv2.isContourConvex(poly_a.astype(np.float32)) and cv2.isContourConvex(
        poly_b.astype(np.float32)
    ):
        return _clip_polygon_intersection(poly_a, poly_b)

    # Rasterized fallback for concave polygons. It is exact to one pixel,
    # which is already finer than normal parking-slot coordinates.
    all_points = np.vstack((poly_a, poly_b))
    min_x = int(np.floor(np.min(all_points[:, 0])))
    min_y = int(np.floor(np.min(all_points[:, 1])))
    max_x = int(np.ceil(np.max(all_points[:, 0])))
    max_y = int(np.ceil(np.max(all_points[:, 1])))
    width = max(1, max_x - min_x + 1)
    height = max(1, max_y - min_y + 1)
    offset = np.array([min_x, min_y], dtype=np.float32)
    pts_a = (poly_a - offset).astype(np.int32).reshape((-1, 1, 2))
    pts_b = (poly_b - offset).astype(np.int32).reshape((-1, 1, 2))
    mask_a = np.zeros((height, width), dtype=np.uint8)
    mask_b = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask_a, [pts_a], 1)
    cv2.fillPoly(mask_b, [pts_b], 1)
    return float(np.count_nonzero(cv2.bitwise_and(mask_a, mask_b)))


def _clip_polygon_intersection(
    subject: np.ndarray, clip_polygon: np.ndarray
) -> float:
    """Sutherland-Hodgman clipping for two convex polygons."""
    clip_area = cv2.contourArea(clip_polygon.astype(np.float32))
    if abs(clip_area) <= 1e-6:
        return 0.0

    orientation = 1.0 if clip_area > 0 else -1.0
    output = [tuple(point) for point in subject.tolist()]

    clip_points = [tuple(point) for point in clip_polygon.tolist()]
    for clip_start, clip_end in zip(clip_points, clip_points[1:] + clip_points[:1]):

        if not output:
            break

        def inside(point: tuple[float, float]) -> bool:
            ax, ay = clip_start
            bx, by = clip_end
            px, py = point
            cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            return cross * orientation >= -1e-7

        def intersection(
            start: tuple[float, float], end: tuple[float, float]
        ) -> tuple[float, float]:
            sx, sy = start
            ex, ey = end
            ax, ay = clip_start
            bx, by = clip_end
            edge_x = bx - ax
            edge_y = by - ay
            segment_x = ex - sx
            segment_y = ey - sy
            denominator = segment_x * edge_y - segment_y * edge_x
            if abs(denominator) <= 1e-10:
                return end
            t = (
                (ax - sx) * edge_y - (ay - sy) * edge_x
            ) / denominator
            return (sx + t * segment_x, sy + t * segment_y)

        clipped: list[tuple[float, float]] = []
        previous = output[-1]
        previous_inside = inside(previous)
        for current in output:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    clipped.append(intersection(previous, current))
                clipped.append(current)
            elif previous_inside:
                clipped.append(intersection(previous, current))
            previous = current
            previous_inside = current_inside
        output = clipped

    if len(output) < 3:
        return 0.0
    return abs(float(cv2.contourArea(np.asarray(output, dtype=np.float32))))


def compute_slot_vehicle_overlap(
    slot_polygon: list[list[int]] | np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[float, float]:
    """
    Returns (slot_coverage_ratio, iou) where:
      - slot_coverage_ratio = intersection_area / slot_area
      - iou = intersection_area / (slot_area + box_area - intersection_area)
    """
    slot_pts = np.asarray(slot_polygon, dtype=np.float32)
    box_pts = _bbox_to_polygon(bbox)

    slot_area = _polygon_area(slot_pts)
    box_area = _polygon_area(box_pts)
    if slot_area <= 1e-6 or box_area <= 1e-6:
        return 0.0, 0.0

    inter_area = _polygon_intersection_area(slot_pts, box_pts)
    if inter_area <= 0.0:
        return 0.0, 0.0

    coverage = inter_area / slot_area
    union_area = max(slot_area + box_area - inter_area, 1e-6)
    iou = inter_area / union_area
    return float(min(coverage, 1.0)), float(min(iou, 1.0))


def _angle_distance(angle_a: float, angle_b: float) -> float:
    return abs((angle_a - angle_b + 90.0) % 180.0 - 90.0)


def _merge_line_intervals(
    intervals: list[tuple[float, float]], gap: float
) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1] + gap:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _fit_parking_grid(
    line_clusters: list[dict[str, Any]],
    direction: np.ndarray,
    normal: np.ndarray,
    frame_shape: tuple[int, ...],
    min_dimension: int,
) -> tuple[tuple[int, int, int, float, float], list[list[list[int]]]] | None:
    height, width = frame_shape[:2]
    minimum_spacing = max(6.0, min_dimension * 0.018)
    maximum_spacing = min_dimension * 0.28
    evaluated_models: set[tuple[int, float]] = set()
    best: tuple[
        tuple[int, int, int, float, float], list[list[list[int]]]
    ] | None = None

    for first_index, first in enumerate(line_clusters):
        for second in line_clusters[first_index + 1 :]:
            distance = second["rho"] - first["rho"]
            for divisor in range(1, 6):
                spacing = distance / divisor
                if not minimum_spacing <= spacing <= maximum_spacing:
                    continue
                model_key = (first_index, round(spacing, 1))
                if model_key in evaluated_models:
                    continue
                evaluated_models.add(model_key)

                tolerance = max(3.0, spacing * 0.12, min_dimension * 0.003)
                grid_lines: dict[int, dict[str, Any]] = {}
                for cluster in line_clusters:
                    grid_index = round((cluster["rho"] - first["rho"]) / spacing)
                    expected_rho = first["rho"] + grid_index * spacing
                    if abs(cluster["rho"] - expected_rho) > tolerance:
                        continue
                    current = grid_lines.get(grid_index)
                    if current is None or cluster["support"] > current["support"]:
                        grid_lines[grid_index] = cluster

                matched = sorted(grid_lines.items())
                adjacent_pairs = sum(
                    1
                    for (left_index, _), (right_index, _) in zip(
                        matched, matched[1:]
                    )
                    if right_index == left_index + 1
                )
                if len(matched) < 3 or adjacent_pairs < 2:
                    continue

                polygons: list[list[list[int]]] = []
                for (left_index, left_line), (right_index, right_line) in zip(
                    matched, matched[1:]
                ):
                    if right_index != left_index + 1:
                        continue
                    line_spacing = abs(right_line["rho"] - left_line["rho"])
                    for left_start, left_end in left_line["intervals"]:
                        for right_start, right_end in right_line["intervals"]:
                            start = max(left_start, right_start)
                            end = min(left_end, right_end)
                            depth = end - start
                            if (
                                depth < max(16.0, min_dimension * 0.055)
                                or not 1.15 <= depth / line_spacing <= 3.0
                            ):
                                continue

                            polygon = np.array(
                                [
                                    normal * left_line["rho"] + direction * start,
                                    normal * right_line["rho"] + direction * start,
                                    normal * right_line["rho"] + direction * end,
                                    normal * left_line["rho"] + direction * end,
                                ]
                            )
                            if (
                                np.any(polygon[:, 0] < -2)
                                or np.any(polygon[:, 0] > width + 2)
                                or np.any(polygon[:, 1] < -2)
                                or np.any(polygon[:, 1] > height + 2)
                            ):
                                continue
                            polygons.append(
                                np.rint(polygon).astype(int).tolist()
                            )

                if not polygons:
                    continue
                support = sum(
                    line["support"] for _, line in matched
                )
                score = (
                    len(polygons),
                    adjacent_pairs,
                    len(matched),
                    support,
                    -spacing,
                )
                if best is None or score > best[0]:
                    best = (score, polygons)

    return best


def detect_parking_slots(frame: np.ndarray) -> list[dict[str, Any]]:
    """Estimate parking-slot polygons from repeated painted line patterns."""
    height, width = frame.shape[:2]
    min_dimension = min(height, width)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 135)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(18, int(min_dimension * 0.06)),
        minLineLength=max(18, int(min_dimension * 0.055)),
        maxLineGap=max(8, int(min_dimension * 0.025)),
    )
    if lines is None:
        return []

    segments: list[tuple[int, int, int, int, float, float]] = []
    angle_weights = np.zeros(180, dtype=np.float64)
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        length = math.hypot(x2 - x1, y2 - y1)
        if length < max(16, min_dimension * 0.05):
            continue
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        segments.append((x1, y1, x2, y2, length, angle))
        for offset in range(-2, 3):
            angle_weights[int(round(angle + offset)) % 180] += (
                length * (3 - abs(offset)) / 3
            )

    angle_peaks: list[float] = []
    for index in np.argsort(angle_weights)[::-1]:
        angle = float(index)
        if all(_angle_distance(angle, peak) > 18 for peak in angle_peaks):
            angle_peaks.append(angle)
        if len(angle_peaks) >= 8:
            break

    angle_pairs = [
        (angle_a, angle_b)
        for index, angle_a in enumerate(angle_peaks)
        for angle_b in angle_peaks[index + 1 :]
        if 60 <= _angle_distance(angle_a, angle_b) <= 120
    ]
    if not angle_pairs:
        return []
    angle_a, angle_b = max(
        angle_pairs,
        key=lambda pair: (
            angle_weights[int(pair[0])] + angle_weights[int(pair[1])]
        ),
    )

    candidate_grids: list[
        tuple[tuple[int, int, int, float, float], list[list[list[int]]]]
    ] = []
    for angle in (angle_a, angle_b):
        radians = math.radians(angle)
        direction = np.array([math.cos(radians), math.sin(radians)])
        normal = np.array([-direction[1], direction[0]])
        projected_segments: list[tuple[float, float, float, float]] = []

        for x1, y1, x2, y2, length, segment_angle in segments:
            if _angle_distance(segment_angle, angle) > 12:
                continue
            start = np.array([x1, y1], dtype=np.float64)
            end = np.array([x2, y2], dtype=np.float64)
            midpoint = (start + end) / 2
            projected_segments.append(
                (
                    float(np.dot(midpoint, normal)),
                    min(float(np.dot(start, direction)), float(np.dot(end, direction))),
                    max(float(np.dot(start, direction)), float(np.dot(end, direction))),
                    length,
                )
            )
        projected_segments.sort()

        groups: list[list[tuple[float, float, float, float]]] = []
        position_tolerance = max(4.0, min_dimension * 0.012)
        for segment in projected_segments:
            if (
                not groups
                or segment[0] - groups[-1][-1][0] > position_tolerance
            ):
                groups.append([])
            groups[-1].append(segment)

        line_clusters: list[dict[str, Any]] = []
        for group in groups:
            total_length = sum(segment[3] for segment in group)
            if total_length < max(18.0, min_dimension * 0.09):
                continue
            rho = sum(segment[0] * segment[3] for segment in group) / total_length
            intervals = _merge_line_intervals(
                [(segment[1], segment[2]) for segment in group],
                max(3.0, min_dimension * 0.012),
            )
            line_clusters.append(
                {"rho": rho, "intervals": intervals, "support": total_length}
            )

        grid = _fit_parking_grid(
            line_clusters,
            direction,
            normal,
            frame.shape,
            min_dimension,
        )
        if grid is not None:
            candidate_grids.append(grid)

    if not candidate_grids:
        return []
    _, selected_candidates = max(candidate_grids, key=lambda grid: grid[0])
    selected_candidates.sort(
        key=lambda points: (
            sum(point[1] for point in points) / len(points),
            sum(point[0] for point in points) / len(points),
        )
    )
    return [
        {"id": f"P{index}", "points": points}
        for index, points in enumerate(selected_candidates, start=1)
    ]


class ParkingSpaceManager:
    """Manages parking slot definitions and classifies occupancy against detections."""

    def __init__(
        self,
        slots: list[dict[str, Any]] | None = None,
        overlap_threshold: float = 0.25,
    ) -> None:
        """
        Each slot dict has the form:
            {"id": "P1", "points": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]}
        """
        self.slots: list[dict[str, Any]] = slots or []
        self.overlap_threshold = overlap_threshold

    def add_slot(self, slot_id: str, points: list[list[int]]) -> None:
        self.slots.append({"id": slot_id, "points": points})

    def remove_slot(self, slot_id: str) -> None:
        self.slots = [s for s in self.slots if s["id"] != slot_id]

    def load_slots(self, filepath: str | Path) -> None:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Slot configuration not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("slots", []), list):
            raise ValueError("Slot configuration must contain a 'slots' list.")

        slots: list[dict[str, Any]] = []
        for index, slot in enumerate(data["slots"]):
            if not isinstance(slot, dict):
                raise ValueError(f"Slot at index {index} must be a JSON object.")
            if "id" not in slot or "points" not in slot:
                raise ValueError(
                    f"Slot at index {index} must contain 'id' and 'points'."
                )
            points = slot["points"]
            if (
                not isinstance(points, list)
                or len(points) < 3
                or any(
                    not isinstance(point, list)
                    or len(point) != 2
                    or not all(isinstance(value, (int, float)) for value in point)
                    for point in points
                )
            ):
                raise ValueError(
                    f"Slot at index {index} has invalid polygon points."
                )
            slots.append({"id": str(slot["id"]), "points": points})
        self.slots = slots

    def classify_slots(
        self,
        detections: list[dict[str, Any]],
        overlap_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Classify each defined parking space as 'Occupied' or 'Available'.

        Returns a list of slot status dicts:
            {
                "id": str,
                "points": list[list[int]],
                "status": "Occupied" | "Available",
                "overlap_score": float,
            }
        """
        threshold = (
            overlap_threshold
            if overlap_threshold is not None
            else self.overlap_threshold
        )
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("overlap_threshold must be between 0.0 and 1.0")
        threshold = float(threshold)

        slot_best_scores = [0.0] * len(self.slots)
        slot_matches: list[dict[str, Any] | None] = [None] * len(self.slots)
        valid_slots = [
            (index, slot)
            for index, slot in enumerate(self.slots)
            if "id" in slot and "points" in slot
        ]

        for det in detections:
            bbox = det["bbox"]
            x1, y1, x2, y2 = bbox
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            best_index: int | None = None
            best_score = 0.0
            best_match_key = (-1, -1, -1.0, -1.0)

            for index, slot in valid_slots:
                points = slot["points"]
                coverage, iou = compute_slot_vehicle_overlap(points, bbox)
                polygon = np.asarray(points, dtype=np.float32)
                center_distance = cv2.pointPolygonTest(
                    polygon,
                    (float(center[0]), float(center[1])),
                    True,
                )
                center_inside = (
                    center_distance >= 0
                )
                closed_polygon = np.vstack((polygon, polygon[:1]))
                edge_lengths = np.linalg.norm(np.diff(closed_polygon, axis=0), axis=1)
                center_near = center_distance >= -0.5 * float(np.min(edge_lengths))
                score = max(
                    coverage,
                    iou,
                    1.0 if center_inside else (0.5 if center_near else 0.0),
                )
                match_key = (
                    int(center_inside),
                    int(center_near),
                    coverage,
                    iou,
                )
                if match_key > best_match_key:
                    best_index = index
                    best_score = score
                    best_match_key = match_key

            if (
                best_index is not None
                and best_score >= threshold
                and best_score > slot_best_scores[best_index]
            ):
                slot_best_scores[best_index] = best_score
                slot_matches[best_index] = det

        statuses: list[dict[str, Any]] = []
        for index, slot in enumerate(self.slots):
            if "id" not in slot or "points" not in slot:
                continue
            best_score = slot_best_scores[index]
            is_occupied = slot_matches[index] is not None
            statuses.append(
                {
                    "id": str(slot["id"]),
                    "points": slot["points"],
                    "status": "Occupied" if is_occupied else "Available",
                    "overlap_score": round(best_score, 3),
                }
            )

        return statuses
