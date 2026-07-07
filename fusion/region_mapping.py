from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable

from .types import BBox, RegionInfo, UnifiedDetection


Point = tuple[float, float]
Polygon = list[Point]


@dataclass(frozen=True)
class RegionMappingConfig:
    """Configuration for image-space road region mapping."""

    path_top_y: float = 0.55
    path_top_width: float = 0.30
    path_bottom_width: float = 0.80
    far_y: float = 0.55
    mid_y: float = 0.78
    x_left: float = 0.40
    x_right: float = 0.60
    crosswalk_min_path_overlap: float = 0.20
    walkway_min_path_overlap: float = 0.25
    road_min_path_overlap: float = 0.25
    object_min_target_overlap: float = 0.20

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RegionMappingConfig":
        if not data:
            return cls()
        path_roi = data.get("path_roi", {}) or {}
        zones = data.get("zones", {}) or {}
        crosswalk = data.get("crosswalk", {}) or {}
        walkway = data.get("walkway", {}) or {}
        road = data.get("road", {}) or {}
        objects = data.get("objects", {}) or {}
        x_zones = data.get("x_zones", {}) or {}
        return cls(
            path_top_y=float(path_roi.get("top_y", cls.path_top_y)),
            path_top_width=float(path_roi.get("top_width", cls.path_top_width)),
            path_bottom_width=float(path_roi.get("bottom_width", cls.path_bottom_width)),
            far_y=float(zones.get("far_y", cls.far_y)),
            mid_y=float(zones.get("mid_y", cls.mid_y)),
            x_left=float(x_zones.get("left_max", cls.x_left)),
            x_right=float(x_zones.get("right_min", cls.x_right)),
            crosswalk_min_path_overlap=float(crosswalk.get("min_path_overlap", cls.crosswalk_min_path_overlap)),
            walkway_min_path_overlap=float(walkway.get("min_path_overlap", cls.walkway_min_path_overlap)),
            road_min_path_overlap=float(road.get("min_path_overlap", cls.road_min_path_overlap)),
            object_min_target_overlap=float(objects.get("min_target_overlap", cls.object_min_target_overlap)),
        )


def map_detections_to_regions(
    detections: Iterable[UnifiedDetection],
    image_shape: tuple[int, int] | tuple[int, int, int],
    config: RegionMappingConfig | dict[str, Any] | None = None,
) -> list[UnifiedDetection]:
    mapper_config = config if isinstance(config, RegionMappingConfig) else RegionMappingConfig.from_dict(config)
    return [map_detection_to_region(det, image_shape, mapper_config) for det in detections]


def map_detection_to_region(
    detection: UnifiedDetection,
    image_shape: tuple[int, int] | tuple[int, int, int],
    config: RegionMappingConfig | None = None,
) -> UnifiedDetection:
    cfg = config or RegionMappingConfig()
    h, w = _shape_hw(image_shape)
    bbox = _clip_bbox(detection.bbox, w, h)
    bbox_area = _bbox_area(bbox)
    bbox_center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
    bottom_center = ((bbox[0] + bbox[2]) / 2.0, bbox[3])
    path_roi = build_path_roi(w, h, cfg)
    path_area = max(1.0, polygon_area(path_roi))
    intersection = polygon_intersection_area(rect_to_polygon(bbox), path_roi)

    target_overlap_ratio = intersection / max(1.0, bbox_area)
    path_coverage_ratio = intersection / path_area
    anchor = bottom_center if detection.class_name not in {"road", "walkway"} else bbox_center
    point_in_path = point_in_polygon(anchor, path_roi)

    high_path_overlap = _is_high_path_overlap(
        detection.class_name,
        target_overlap_ratio=target_overlap_ratio,
        path_coverage_ratio=path_coverage_ratio,
        cfg=cfg,
    )
    in_path = bool(point_in_path or high_path_overlap)
    crossing_candidate = detection.class_name == "crosswalk" and high_path_overlap

    region = RegionInfo(
        x_zone=x_zone(anchor[0], w, cfg),
        y_zone=y_zone(anchor[1], h, cfg),
        path_zone="in_path" if in_path else ("side_path" if intersection > 0 else "out_of_path"),
        in_path=in_path,
        bottom_center=bottom_center,
        bbox_center=bbox_center,
        box_area_ratio=bbox_area / max(1.0, float(w * h)),
        path_overlap_ratio=target_overlap_ratio,
        ground_region=_ground_region_for_detection(detection.class_name, in_path),
        high_path_overlap=high_path_overlap,
        crossing_candidate=crossing_candidate,
        attributes={
            "image_width": float(w),
            "image_height": float(h),
            "path_coverage_ratio": path_coverage_ratio,
            "target_overlap_ratio": target_overlap_ratio,
            "intersection_area": intersection,
            "path_roi": [[float(x), float(y)] for x, y in path_roi],
            "anchor_point": [float(anchor[0]), float(anchor[1])],
        },
    )
    return replace(detection, bbox=bbox, region=region)


def build_path_roi(width: int, height: int, config: RegionMappingConfig | None = None) -> Polygon:
    cfg = config or RegionMappingConfig()
    top_y = cfg.path_top_y * height
    top_half = cfg.path_top_width * width / 2.0
    bottom_half = cfg.path_bottom_width * width / 2.0
    center_x = width / 2.0
    return [
        (center_x - top_half, top_y),
        (center_x + top_half, top_y),
        (center_x + bottom_half, float(height)),
        (center_x - bottom_half, float(height)),
    ]


def x_zone(x: float, width: int, config: RegionMappingConfig | None = None) -> str:
    cfg = config or RegionMappingConfig()
    ratio = x / max(1.0, float(width))
    if ratio < cfg.x_left:
        return "left"
    if ratio > cfg.x_right:
        return "right"
    return "center"


def y_zone(y: float, height: int, config: RegionMappingConfig | None = None) -> str:
    cfg = config or RegionMappingConfig()
    ratio = y / max(1.0, float(height))
    if ratio < cfg.far_y:
        return "far"
    if ratio < cfg.mid_y:
        return "mid"
    return "near"


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        crosses = (y1 > y) != (y2 > y)
        if crosses:
            x_at_y = (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-12) + x1
            if x <= x_at_y:
                inside = not inside
    return inside


def rect_to_polygon(bbox: BBox) -> Polygon:
    x1, y1, x2, y2 = bbox
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def polygon_area(polygon: Polygon) -> float:
    if len(polygon) < 3:
        return 0.0
    area = 0.0
    for i, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(i + 1) % len(polygon)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def polygon_intersection_area(subject: Polygon, clipper: Polygon) -> float:
    clipped = _clip_polygon(subject, clipper)
    return polygon_area(clipped)


def _clip_polygon(subject: Polygon, clipper: Polygon) -> Polygon:
    output = subject
    if not output:
        return []

    orientation = _polygon_orientation(clipper)
    for i in range(len(clipper)):
        edge_start = clipper[i]
        edge_end = clipper[(i + 1) % len(clipper)]
        input_list = output
        output = []
        if not input_list:
            break
        previous = input_list[-1]
        for current in input_list:
            current_inside = _is_inside_clip_edge(current, edge_start, edge_end, orientation)
            previous_inside = _is_inside_clip_edge(previous, edge_start, edge_end, orientation)
            if current_inside:
                if not previous_inside:
                    output.append(_line_intersection(previous, current, edge_start, edge_end))
                output.append(current)
            elif previous_inside:
                output.append(_line_intersection(previous, current, edge_start, edge_end))
            previous = current
    return output


def _polygon_orientation(polygon: Polygon) -> float:
    signed = 0.0
    for i, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(i + 1) % len(polygon)]
        signed += x1 * y2 - x2 * y1
    return 1.0 if signed >= 0 else -1.0


def _is_inside_clip_edge(point: Point, edge_start: Point, edge_end: Point, orientation: float) -> bool:
    cross = (edge_end[0] - edge_start[0]) * (point[1] - edge_start[1]) - (
        edge_end[1] - edge_start[1]
    ) * (point[0] - edge_start[0])
    return cross * orientation >= -1e-9


def _line_intersection(a1: Point, a2: Point, b1: Point, b2: Point) -> Point:
    x1, y1 = a1
    x2, y2 = a2
    x3, y3 = b1
    x4, y4 = b2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-12:
        return a2
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (px, py)


def _is_high_path_overlap(
    class_name: str,
    target_overlap_ratio: float,
    path_coverage_ratio: float,
    cfg: RegionMappingConfig,
) -> bool:
    if class_name == "crosswalk":
        return target_overlap_ratio >= cfg.crosswalk_min_path_overlap or path_coverage_ratio >= cfg.crosswalk_min_path_overlap
    if class_name == "walkway":
        return target_overlap_ratio >= cfg.walkway_min_path_overlap or path_coverage_ratio >= cfg.walkway_min_path_overlap
    if class_name == "road":
        return path_coverage_ratio >= cfg.road_min_path_overlap
    return target_overlap_ratio >= cfg.object_min_target_overlap


def _ground_region_for_detection(class_name: str, in_path: bool) -> str | None:
    if class_name == "road":
        return "vehicle_area"
    if class_name == "walkway":
        return "pedestrian_area"
    if class_name == "crosswalk":
        return "crossing_area"
    return "path_roi" if in_path else None


def _clip_bbox(bbox: BBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    x1 = min(max(0.0, x1), float(width))
    x2 = min(max(0.0, x2), float(width))
    y1 = min(max(0.0, y1), float(height))
    y2 = min(max(0.0, y2), float(height))
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def _bbox_area(bbox: BBox) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _shape_hw(image_shape: tuple[int, int] | tuple[int, int, int]) -> tuple[int, int]:
    if len(image_shape) < 2:
        raise ValueError(f"image_shape must contain at least height and width: {image_shape!r}")
    return int(image_shape[0]), int(image_shape[1])
