from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fusion import RegionInfo, SemanticEventBuilder, SemanticEventConfig, StableObject  # noqa: E402


def main() -> int:
    results = {
        "high_frequency_requires_two_fresh_hits": _case_high_frequency_requires_two_fresh_hits(),
        "intersection_high_frequency_requires_two_fresh_hits": _case_intersection_high_frequency_requires_two_fresh_hits(),
        "low_frequency_allows_single_hit": _case_low_frequency_allows_single_hit(),
        "stale_memory_does_not_count_as_new_hit": _case_stale_memory_does_not_count_as_new_hit(),
    }
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def _case_high_frequency_requires_two_fresh_hits() -> dict[str, Any]:
    builder = SemanticEventBuilder(SemanticEventConfig())
    stats = _stats(interval_sec=0.5)

    first = builder.update([_road(now=0.0)], now=0.0, model_stats=stats)
    first_types = _types(first)
    _assert("RoadAreaAhead" not in first_types, "high-frequency single road hit should remain pending")

    second = builder.update([_road(now=0.5, hits=2)], now=0.5, model_stats=stats)
    second_types = _types(second)
    _assert("RoadAreaAhead" in second_types, "second fresh road hit should confirm RoadAreaAhead")
    return {"first": first_types, "second": second_types}


def _case_low_frequency_allows_single_hit() -> dict[str, Any]:
    builder = SemanticEventBuilder(SemanticEventConfig())
    events = builder.update([_road(now=0.0)], now=0.0, model_stats=_stats(interval_sec=2.0))
    event_types = _types(events)
    _assert("RoadAreaAhead" in event_types, "low-frequency road hit should confirm from one observation")
    return {"events": event_types}


def _case_intersection_high_frequency_requires_two_fresh_hits() -> dict[str, Any]:
    builder = SemanticEventBuilder(SemanticEventConfig())
    stats = _stats(interval_sec=0.5)

    first = builder.update([_walkway(now=0.0), _far_crosswalk(now=0.0)], now=0.0, model_stats=stats)
    first_types = _types(first)
    _assert("IntersectionAhead" not in first_types, "high-frequency intersection hint should wait for a second hit")

    second = builder.update([_walkway(now=0.5, hits=2), _far_crosswalk(now=0.5, hits=2)], now=0.5, model_stats=stats)
    second_types = _types(second)
    _assert("IntersectionAhead" in second_types, "second fresh intersection hint should confirm")
    return {"first": first_types, "second": second_types}


def _case_stale_memory_does_not_count_as_new_hit() -> dict[str, Any]:
    builder = SemanticEventBuilder(SemanticEventConfig())
    stats = _stats(interval_sec=0.5)

    first = builder.update([_road(now=0.0)], now=0.0, model_stats=stats)
    second = builder.update([_road(now=0.0, missing_sec=0.5)], now=0.5, model_stats=stats)
    _assert("RoadAreaAhead" not in _types(first), "first high-frequency hit should stay pending")
    _assert("RoadAreaAhead" not in _types(second), "held temporal object should not create a fake second hit")
    return {"first": _types(first), "second": _types(second)}


def _road(now: float, hits: int = 1, missing_sec: float = 0.0) -> StableObject:
    region = RegionInfo(
        y_zone="mid",
        path_zone="in_path",
        in_path=True,
        box_area_ratio=0.20,
        path_overlap_ratio=0.40,
        high_path_overlap=True,
        ground_region="vehicle_area",
        attributes={"path_coverage_ratio": 0.35, "target_overlap_ratio": 0.40},
    )
    return StableObject(
        object_id=1,
        class_name="road",
        stable_bbox=(100, 500, 700, 900),
        stable_confidence=0.20,
        first_seen_time=0.0,
        last_seen_time=now,
        state="confirmed",
        frame_id=1,
        hits=hits,
        misses=0 if missing_sec <= 0 else 1,
        missing_sec=missing_sec,
        region=region,
        sources=["road_model"],
    )


def _far_road(now: float, hits: int = 1, missing_sec: float = 0.0) -> StableObject:
    region = RegionInfo(
        y_zone="far",
        path_zone="out_of_path",
        in_path=False,
        box_area_ratio=0.05,
        path_overlap_ratio=0.0,
        high_path_overlap=False,
        ground_region="vehicle_area",
        attributes={"path_coverage_ratio": 0.0, "target_overlap_ratio": 0.0},
    )
    return StableObject(
        object_id=2,
        class_name="road",
        stable_bbox=(250, 350, 650, 540),
        stable_confidence=0.05,
        first_seen_time=0.0,
        last_seen_time=now,
        state="confirmed",
        frame_id=1,
        hits=hits,
        misses=0 if missing_sec <= 0 else 1,
        missing_sec=missing_sec,
        region=region,
        sources=["road_model"],
    )


def _far_crosswalk(now: float, hits: int = 1, missing_sec: float = 0.0) -> StableObject:
    region = RegionInfo(
        y_zone="far",
        path_zone="out_of_path",
        in_path=False,
        box_area_ratio=0.05,
        path_overlap_ratio=0.0,
        high_path_overlap=False,
        ground_region="crossing_area",
        attributes={"path_coverage_ratio": 0.0, "target_overlap_ratio": 0.0},
    )
    return StableObject(
        object_id=4,
        class_name="crosswalk",
        stable_bbox=(250, 350, 650, 540),
        stable_confidence=0.50,
        first_seen_time=0.0,
        last_seen_time=now,
        state="confirmed",
        frame_id=1,
        hits=hits,
        misses=0 if missing_sec <= 0 else 1,
        missing_sec=missing_sec,
        region=region,
        sources=["traffic_crosswalk_model"],
    )


def _walkway(now: float, hits: int = 1, missing_sec: float = 0.0) -> StableObject:
    region = RegionInfo(
        y_zone="mid",
        path_zone="in_path",
        in_path=True,
        box_area_ratio=0.35,
        path_overlap_ratio=0.45,
        high_path_overlap=True,
        ground_region="pedestrian_area",
        attributes={"path_coverage_ratio": 0.8, "target_overlap_ratio": 0.45},
    )
    return StableObject(
        object_id=3,
        class_name="walkway",
        stable_bbox=(120, 520, 680, 1000),
        stable_confidence=0.35,
        first_seen_time=0.0,
        last_seen_time=now,
        state="confirmed",
        frame_id=1,
        hits=hits,
        misses=0 if missing_sec <= 0 else 1,
        missing_sec=missing_sec,
        region=region,
        sources=["road_model"],
    )


def _stats(interval_sec: float) -> dict[str, Any]:
    return {
        "road_model": {
            "avg_run_interval": float(interval_sec),
            "last_run_interval": float(interval_sec),
            "runs": 4,
        },
        "traffic_crosswalk_model": {
            "avg_run_interval": float(interval_sec),
            "last_run_interval": float(interval_sec),
            "runs": 4,
        },
    }


def _types(events: list[Any]) -> list[str]:
    return sorted(event.event_type for event in events)


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
