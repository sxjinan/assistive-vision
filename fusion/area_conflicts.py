from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable

from .region_mapping import RegionMappingConfig, build_path_roi, polygon_area, polygon_intersection_area, rect_to_polygon
from .types import BBox, UnifiedDetection


AREA_CLASSES = ("road", "walkway", "crosswalk")
DEFAULT_PRIORITIES = {
    "road": 10,
    "walkway": 20,
    "crosswalk": 30,
}


@dataclass(frozen=True)
class AreaConflictConfig:
    """Resolve overlapping ground-area semantics before temporal fusion.

    Segmentation-derived scores are treated as area evidence, not probabilities.
    The resolver therefore does not pick a global winner by confidence. Instead,
    it subtracts the path-ROI area already explained by higher-priority pedestrian
    semantics, then downstream events consume the remaining effective path area.
    """

    enabled: bool = True
    priorities: dict[str, int] | None = None
    min_coverer_target_overlap: float = 0.10
    min_coverer_path_coverage: float = 0.02

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AreaConflictConfig":
        if not data:
            return cls(priorities=dict(DEFAULT_PRIORITIES))
        raw_priorities = data.get("priorities", {}) or {}
        priorities = dict(DEFAULT_PRIORITIES)
        priorities.update({str(k).strip().lower(): int(v) for k, v in raw_priorities.items()})
        return cls(
            enabled=bool(data.get("enabled", cls.enabled)),
            priorities=priorities,
            min_coverer_target_overlap=float(data.get("min_coverer_target_overlap", cls.min_coverer_target_overlap)),
            min_coverer_path_coverage=float(data.get("min_coverer_path_coverage", cls.min_coverer_path_coverage)),
        )

    def priority_for(self, class_name: str) -> int:
        return (self.priorities or DEFAULT_PRIORITIES).get(str(class_name).strip().lower(), 0)


def resolve_area_conflicts(
    detections: Iterable[UnifiedDetection],
    image_shape: tuple[int, int] | tuple[int, int, int],
    config: AreaConflictConfig | dict[str, Any] | None = None,
    region_config: RegionMappingConfig | dict[str, Any] | None = None,
) -> list[UnifiedDetection]:
    resolver_config = config if isinstance(config, AreaConflictConfig) else AreaConflictConfig.from_dict(config)
    if not resolver_config.enabled:
        return list(detections)

    region_cfg = region_config if isinstance(region_config, RegionMappingConfig) else RegionMappingConfig.from_dict(region_config)
    h, w = _shape_hw(image_shape)
    path_roi = build_path_roi(w, h, region_cfg)
    path_area = max(1.0, polygon_area(path_roi))
    items = list(detections)
    area_indices = [idx for idx, det in enumerate(items) if det.class_name in AREA_CLASSES]
    if len(area_indices) <= 1:
        return items

    resolved = list(items)
    for idx in area_indices:
        det = items[idx]
        raw_path_area = _path_intersection_area(det.bbox, path_roi)
        bbox_area = max(1.0, _bbox_area(det.bbox))
        coverers: list[dict[str, Any]] = []
        covered_path_area = 0.0

        for other_idx in area_indices:
            if other_idx == idx:
                continue
            other = items[other_idx]
            if resolver_config.priority_for(other.class_name) <= resolver_config.priority_for(det.class_name):
                continue
            if not _is_valid_coverer(other, path_area, resolver_config):
                continue
            common = _bbox_intersection(det.bbox, other.bbox)
            if common is None:
                continue
            overlap_path_area = _path_intersection_area(common, path_roi)
            if overlap_path_area <= 0.0:
                continue
            covered_path_area += overlap_path_area
            coverers.append(
                {
                    "class_name": other.class_name,
                    "frame_id": other.frame_id,
                    "coverage_ratio": overlap_path_area / max(1.0, raw_path_area),
                    "overlap_path_area": overlap_path_area,
                }
            )

        covered_path_area = min(raw_path_area, covered_path_area)
        effective_path_area = max(0.0, raw_path_area - covered_path_area)
        effective_target_overlap = effective_path_area / bbox_area
        effective_path_coverage = effective_path_area / path_area
        effective_high = _is_effective_high_path_overlap(
            det.class_name,
            target_overlap_ratio=effective_target_overlap,
            path_coverage_ratio=effective_path_coverage,
            cfg=region_cfg,
        )
        effective_in_path = bool(effective_path_area > 0.0 and (det.region.in_path or effective_high))

        attributes = dict(det.region.attributes)
        attributes["area_conflict"] = {
            "raw_path_intersection_area": raw_path_area,
            "covered_path_area": covered_path_area,
            "effective_path_intersection_area": effective_path_area,
            "covered_path_ratio": covered_path_area / max(1.0, raw_path_area),
            "coverers": coverers,
        }
        attributes["effective_target_overlap_ratio"] = effective_target_overlap
        attributes["effective_path_coverage_ratio"] = effective_path_coverage
        attributes["effective_high_path_overlap"] = effective_high
        attributes["effective_in_path"] = effective_in_path

        region = replace(det.region, attributes=attributes)
        resolved[idx] = replace(det, region=region)

    return resolved


def _is_valid_coverer(det: UnifiedDetection, path_area: float, config: AreaConflictConfig) -> bool:
    attrs = det.region.attributes
    target_overlap = float(attrs.get("target_overlap_ratio", det.region.path_overlap_ratio))
    path_coverage = float(attrs.get("path_coverage_ratio", 0.0))
    return bool(
        det.region.in_path
        and (
            det.region.high_path_overlap
            or target_overlap >= config.min_coverer_target_overlap
            or path_coverage >= config.min_coverer_path_coverage
        )
        and path_coverage > 0.0
        and path_area > 0.0
    )


def _is_effective_high_path_overlap(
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
    return False


def _path_intersection_area(bbox: BBox, path_roi: list[tuple[float, float]]) -> float:
    return polygon_intersection_area(rect_to_polygon(bbox), path_roi)


def _bbox_intersection(a: BBox, b: BBox) -> BBox | None:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _bbox_area(bbox: BBox) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _shape_hw(image_shape: tuple[int, int] | tuple[int, int, int]) -> tuple[int, int]:
    if len(image_shape) < 2:
        raise ValueError(f"image_shape must contain at least height and width: {image_shape!r}")
    return int(image_shape[0]), int(image_shape[1])
