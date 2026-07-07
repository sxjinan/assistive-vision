from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fusion import (  # noqa: E402
    AreaConflictConfig,
    FusionStateMachine,
    RegionInfo,
    RegionMappingConfig,
    SemanticEvent,
    SemanticEventBuilder,
    SemanticEventConfig,
    StableObject,
    StateMachineConfig,
    TemporalMemory,
    TemporalMemoryConfig,
    UnifiedDetection,
    map_detections_to_regions,
    resolve_area_conflicts,
)


IMAGE_SHAPE = (1000, 800, 3)


def main() -> int:
    results = {
        "walkway_contains_road": _case_walkway_contains_road(),
        "road_contains_walkway": _case_road_contains_walkway(),
        "intersection_ahead": _case_intersection_ahead(),
        "road_only_no_intersection": _case_road_only_no_intersection(),
        "peripheral_obstacle_info": _case_peripheral_obstacle_info(),
        "obstacle_cluster_threshold_4": _case_obstacle_cluster_threshold(4),
        "obstacle_cluster_threshold_5": _case_obstacle_cluster_threshold(5),
        "peripheral_person_info": _case_peripheral_person_info(),
        "side_crosswalk_red_stop": _case_side_crosswalk_red_stop(),
        "center_spanning_crosswalk_front": _case_center_spanning_crosswalk_front(),
        "large_center_crosswalk_front": _case_large_center_crosswalk_front(),
        "direct_green_waits": _case_direct_green_waits(),
        "red_to_green_crossing_state_hold": _case_crossing_state_hold(),
        "red_to_green_near_risk_holds_ready": _case_red_to_green_near_risk_holds_ready(),
        "red_to_green_shadows_stale_red_without_permission_candidate": _case_red_to_green_shadows_stale_red_without_permission_candidate(),
    }
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def _run_area_events(raw: list[dict[str, Any]], followup_time: float | None = None) -> dict[str, Any]:
    detections = [
        UnifiedDetection(
            frame_id=1,
            timestamp=0.0,
            source_model="road_model",
            source_type="segmentation_region",
            class_name=item["class_name"],
            confidence=item["confidence"],
            bbox=tuple(item["bbox"]),
        )
        for item in raw
    ]
    region_cfg = RegionMappingConfig()
    mapped = map_detections_to_regions(detections, IMAGE_SHAPE, region_cfg)
    resolved = resolve_area_conflicts(mapped, IMAGE_SHAPE, AreaConflictConfig(), region_cfg)
    temporal = TemporalMemory(
        TemporalMemoryConfig(
            classes={
                "road": _temporal_class(min_confidence=0.0),
                "walkway": _temporal_class(min_confidence=0.0),
                "crosswalk": _temporal_class(min_confidence=0.0),
                "red_light": _temporal_class(min_confidence=0.0),
                "obstacle": _temporal_class(min_confidence=0.0),
                "person": _temporal_class(min_confidence=0.0),
            }
        )
    )
    stable = temporal.update(resolved, now=0.0)
    events = SemanticEventBuilder(SemanticEventConfig()).update(stable, now=0.0)
    fsm = FusionStateMachine(StateMachineConfig())
    snapshot = fsm.update(events, frame_id=1, now=0.0)
    followup_snapshot = fsm.update([], frame_id=2, now=followup_time) if followup_time is not None else None
    return {
        "events": sorted(event.event_type for event in events),
        "event_attributes": {event.event_type: event.attributes for event in events},
        "state": snapshot.state,
        "followup_state": followup_snapshot.state if followup_snapshot is not None else None,
        "road_effective_path_coverage": [
            obj.region.attributes.get("effective_path_coverage_ratio")
            for obj in stable
            if obj.class_name == "road"
        ],
        "transitions": fsm.transition_log(),
    }


def _temporal_class(min_confidence: float) -> Any:
    from fusion.temporal_memory import TemporalClassConfig

    return TemporalClassConfig(confirm_hits=1, min_confidence=min_confidence, hold_sec=2.0)


def _case_walkway_contains_road() -> dict[str, Any]:
    result = _run_area_events(
        [
            {"class_name": "walkway", "confidence": 0.30, "bbox": [120, 500, 680, 1000]},
            {"class_name": "road", "confidence": 0.05, "bbox": [310, 780, 500, 1000]},
        ]
    )
    _assert("RoadAreaAhead" not in result["events"], "embedded road should not become RoadAreaAhead")
    _assert(result["state"] == "CRUISE", "walkway-dominant path should remain CRUISE")
    return result


def _case_road_contains_walkway() -> dict[str, Any]:
    result = _run_area_events(
        [
            {"class_name": "road", "confidence": 0.35, "bbox": [100, 500, 700, 1000]},
            {"class_name": "walkway", "confidence": 0.04, "bbox": [355, 820, 445, 1000]},
        ],
        followup_time=3.2,
    )
    _assert("RoadAreaAhead" in result["events"], "large remaining road area should still become RoadAreaAhead")
    _assert(result["state"] == "CRUISE", "road-dominant path should first be confirmed through walkway-missing hold")
    _assert(result["followup_state"] == "CAUTION", "road-dominant path should enter CAUTION after missing hold")
    return result


def _case_intersection_ahead() -> dict[str, Any]:
    result = _run_area_events(
        [
            {"class_name": "walkway", "confidence": 0.35, "bbox": [120, 520, 680, 1000]},
            {"class_name": "crosswalk", "confidence": 0.50, "bbox": [250, 350, 650, 540]},
        ]
    )
    _assert("IntersectionAhead" in result["events"], "far crosswalk with usable walkway should become IntersectionAhead")
    _assert(result["state"] == "APPROACH_CROSSWALK", "IntersectionAhead should enter approach state")
    return result


def _case_road_only_no_intersection() -> dict[str, Any]:
    result = _run_area_events(
        [
            {"class_name": "walkway", "confidence": 0.35, "bbox": [120, 520, 680, 1000]},
            {"class_name": "road", "confidence": 0.08, "bbox": [250, 350, 650, 540]},
        ]
    )
    _assert("IntersectionAhead" not in result["events"], "road-only evidence should not become IntersectionAhead")
    return result


def _case_peripheral_obstacle_info() -> dict[str, Any]:
    result = _run_area_events(
        [
            {"class_name": "walkway", "confidence": 0.30, "bbox": [120, 500, 680, 1000]},
            {"class_name": "obstacle", "confidence": 0.30, "bbox": [0, 780, 60, 1000]},
        ]
    )
    _assert("ObstacleNearby" in result["events"], "side obstacle should become low-priority ObstacleNearby")
    _assert("ObstacleNearInPath" not in result["events"], "side obstacle should not become path-near obstacle")
    _assert("ObstacleAheadInPath" not in result["events"], "side obstacle should not become path-ahead obstacle")
    _assert(result["state"] == "CRUISE", "peripheral obstacle should not force CAUTION")
    return result


def _case_peripheral_person_info() -> dict[str, Any]:
    result = _run_area_events(
        [
            {"class_name": "walkway", "confidence": 0.30, "bbox": [120, 500, 680, 1000]},
            {"class_name": "person", "confidence": 0.30, "bbox": [0, 780, 60, 1000]},
        ]
    )
    _assert("PersonNearby" in result["events"], "side person should become low-priority PersonNearby")
    _assert("PersonNearInPath" not in result["events"], "side person should not become path-near person")
    _assert("PersonAheadInPath" not in result["events"], "side person should not become path-ahead person")
    _assert(result["state"] == "CRUISE", "peripheral person should not force CAUTION")
    return result


def _case_obstacle_cluster_threshold(count: int) -> dict[str, Any]:
    objects = [
        StableObject(
            object_id=idx + 1,
            class_name="obstacle",
            stable_bbox=(0.0, 780.0, 55.0, 980.0),
            stable_confidence=0.30,
            first_seen_time=0.0,
            last_seen_time=0.0,
            state="confirmed",
            region=RegionInfo(x_zone="left" if idx < 2 else "right", y_zone="near", in_path=False),
        )
        for idx in range(count)
    ]
    events = SemanticEventBuilder(SemanticEventConfig(crowded_obstacle_min_count=5)).update(objects, now=0.0)
    result = {
        "events": sorted(event.event_type for event in events),
        "event_attributes": {event.event_type: event.attributes for event in events},
    }
    has_cluster = "ObstacleClusterNearby" in result["events"]
    if count >= 5:
        _assert(has_cluster, "five peripheral obstacles should become ObstacleClusterNearby")
        attrs = result["event_attributes"]["ObstacleClusterNearby"]
        _assert(attrs.get("obstacle_count") == count, "cluster event should record obstacle count")
    else:
        _assert(not has_cluster, "fewer than five peripheral obstacles should not become ObstacleClusterNearby")
    return result


def _case_side_crosswalk_red_stop() -> dict[str, Any]:
    result = _run_area_events(
        [
            {"class_name": "walkway", "confidence": 0.30, "bbox": [120, 500, 680, 1000]},
            {"class_name": "crosswalk", "confidence": 0.80, "bbox": [690, 650, 795, 880]},
            {"class_name": "red_light", "confidence": 0.70, "bbox": [590, 300, 620, 350]},
        ]
    )
    _assert("CrosswalkNearSide" in result["events"], "side near crosswalk should become directional crosswalk evidence")
    _assert("WaitAtCrosswalk" in result["events"], "side near crosswalk plus red should create a wait event")
    _assert(result["state"] == "WAIT_RED_LIGHT", "side near crosswalk plus red should stop the user")
    return result


def _case_center_spanning_crosswalk_front() -> dict[str, Any]:
    crosswalk = StableObject(
        object_id=1,
        class_name="crosswalk",
        stable_bbox=(80.0, 650.0, 520.0, 900.0),
        stable_confidence=0.80,
        first_seen_time=0.0,
        last_seen_time=0.0,
        state="confirmed",
        region=RegionInfo(
            x_zone="left",
            y_zone="near",
            in_path=False,
            box_area_ratio=0.10,
            attributes={"image_width": 800.0, "image_height": 1000.0},
        ),
    )
    events = SemanticEventBuilder(SemanticEventConfig()).update([crosswalk], now=0.0)
    result = {"events": sorted(event.event_type for event in events)}
    _assert("CrosswalkNearSide" not in result["events"], "center-spanning crosswalk should not be side guidance")
    _assert("CrosswalkAhead" in result["events"], "center-spanning crosswalk should become forward crosswalk evidence")
    return result


def _case_large_center_crosswalk_front() -> dict[str, Any]:
    crosswalk = StableObject(
        object_id=1,
        class_name="crosswalk",
        stable_bbox=(20.0, 310.0, 414.0, 444.0),
        stable_confidence=0.90,
        first_seen_time=0.0,
        last_seen_time=0.0,
        state="confirmed",
        region=RegionInfo(
            x_zone="center",
            y_zone="far",
            in_path=False,
            box_area_ratio=0.12,
            attributes={"image_width": 544.0, "image_height": 960.0},
        ),
    )
    events = SemanticEventBuilder(SemanticEventConfig()).update([crosswalk], now=0.0)
    result = {"events": sorted(event.event_type for event in events)}
    _assert("CrosswalkAhead" in result["events"], "large center-spanning crosswalk should become forward evidence")
    _assert("IntersectionAhead" not in result["events"], "large center-spanning crosswalk should not stay only as intersection preview")
    return result


def _case_crossing_state_hold() -> dict[str, Any]:
    fsm = FusionStateMachine(StateMachineConfig(crossing_min_hold_sec=1.5))
    states = []
    sequence = [
        (0.0, _red_wait_events(0.0)),
        (0.5, _crossing_events(0.5)),
        (1.0, _crossing_events(1.0)),
        (1.5, _crossing_events(1.5)),
    ]
    for frame_id, (now, events) in enumerate(sequence, start=1):
        snapshot = fsm.update(events, frame_id=frame_id, now=now)
        states.append(snapshot.state)
    transitions = fsm.transition_log()
    _assert(
        states == ["WAIT_RED_LIGHT", "READY_TO_CROSS", "READY_TO_CROSS", "CROSSING"],
        "red-to-green sequence should confirm before entering CROSSING",
    )
    _assert(
        not any(item["state_before"] == "CROSSING" and item["state_after"] == "READY_TO_CROSS" for item in transitions),
        "transition log should not contain CROSSING -> READY_TO_CROSS bounce",
    )
    return {"states": states, "transitions": transitions}


def _case_direct_green_waits() -> dict[str, Any]:
    fsm = FusionStateMachine(StateMachineConfig(crossing_min_hold_sec=1.5))
    states = []
    reasons = []
    for frame_id, now in enumerate((0.0, 0.5, 1.0, 1.5), start=1):
        snapshot = fsm.update(_crossing_events(now), frame_id=frame_id, now=now)
        states.append(snapshot.state)
        reasons.append(snapshot.reason)
    _assert(
        states == ["APPROACH_CROSSWALK", "APPROACH_CROSSWALK", "APPROACH_CROSSWALK", "APPROACH_CROSSWALK"],
        "direct green should not enter READY_TO_CROSS without a prior red",
    )
    _assert(
        all(reason == "direct_green_wait_for_red_to_green" for reason in reasons),
        "direct green should be held for the next red-to-green cycle",
    )
    return {"states": states, "reasons": reasons, "transitions": fsm.transition_log()}


def _case_red_to_green_near_risk_holds_ready() -> dict[str, Any]:
    fsm = FusionStateMachine(StateMachineConfig(crossing_min_hold_sec=1.5))
    states = []
    reasons = []
    sequence = [
        (0.0, _red_wait_events(0.0)),
        (0.5, _crossing_events(0.5, near_obstacle=True)),
        (1.0, _crossing_events(1.0, near_obstacle=True)),
        (1.5, _crossing_events(1.5, near_obstacle=True)),
    ]
    for frame_id, (now, events) in enumerate(sequence, start=1):
        snapshot = fsm.update(events, frame_id=frame_id, now=now)
        states.append(snapshot.state)
        reasons.append(snapshot.reason)
    _assert(
        states == ["WAIT_RED_LIGHT", "READY_TO_CROSS", "READY_TO_CROSS", "READY_TO_CROSS"],
        "near obstacle should prevent READY_TO_CROSS from advancing to CROSSING",
    )
    _assert(
        reasons[-1] == "ready_blocked_by_near_risk",
        "ready state should explain the near-risk hold",
    )
    return {"states": states, "reasons": reasons, "transitions": fsm.transition_log()}


def _case_red_to_green_shadows_stale_red_without_permission_candidate() -> dict[str, Any]:
    fsm = FusionStateMachine(
        StateMachineConfig(crossing_min_hold_sec=1.5, red_to_green_confirm_count=3, signal_current_sec=0.3)
    )
    states = []
    reasons = []
    stale_red_events = _red_wait_events(0.0)
    sequence = [
        (0.0, stale_red_events),
        (0.5, stale_red_events + _green_without_permission_events(0.5)),
        (1.0, stale_red_events + _green_without_permission_events(1.0)),
        (1.5, stale_red_events + _green_without_permission_events(1.5, near_obstacle=True)),
        (2.0, _red_wait_events(2.0) + _green_without_permission_events(1.5, near_obstacle=True)),
    ]
    for frame_id, (now, events) in enumerate(sequence, start=1):
        snapshot = fsm.update(events, frame_id=frame_id, now=now)
        states.append(snapshot.state)
        reasons.append(snapshot.reason)
    _assert(
        states[-1] == "READY_TO_CROSS",
        "confirmed green should shadow a stale red event even without CrossingPermittedCandidate",
    )
    _assert(
        reasons[-1] == "ready_blocked_by_near_risk",
        "near risk should hold READY_TO_CROSS instead of reverting to red wait",
    )
    return {"states": states, "reasons": reasons, "transitions": fsm.transition_log()}


def _red_wait_events(now: float) -> list[SemanticEvent]:
    region = RegionInfo(in_path=True, high_path_overlap=True, crossing_candidate=True)
    return [
        _event("CrosswalkInPath", "caution", now, region),
        _event("CrosswalkAhead", "caution", now, region),
        _event("WalkwayAvailable", "info", now, region),
        _event("PathLikelyClear", "info", now, region),
        _event("PedestrianRedLight", "critical", now, region),
        _event("WaitAtCrosswalk", "critical", now, region),
    ]


def _crossing_events(now: float, near_obstacle: bool = False) -> list[SemanticEvent]:
    region = RegionInfo(in_path=True, high_path_overlap=True, crossing_candidate=True)
    events = [
        _event("CrosswalkInPath", "caution", now, region),
        _event("CrosswalkAhead", "caution", now, region),
        _event("WalkwayAvailable", "info", now, region),
        _event("PathLikelyClear", "info", now, region),
        _event("PedestrianGreenLight", "info", now, region),
        _event("CrossingPermittedCandidate", "info", now, region),
    ]
    if near_obstacle:
        events.append(_event("ObstacleNearInPath", "warning", now, region))
    return events


def _green_without_permission_events(now: float, near_obstacle: bool = False) -> list[SemanticEvent]:
    region = RegionInfo(in_path=True, high_path_overlap=True, crossing_candidate=True)
    events = [
        _event("CrosswalkInPath", "caution", now, region),
        _event("CrosswalkAhead", "caution", now, region),
        _event("WalkwayAvailable", "info", now, region),
        _event("PathLikelyClear", "info", now, region),
        _event("PedestrianGreenLight", "info", now, region),
    ]
    if near_obstacle:
        events.append(_event("ObstacleNearInPath", "warning", now, region))
    return events


def _event(event_type: str, severity: str, now: float, region: RegionInfo) -> SemanticEvent:
    return SemanticEvent(
        event_type=event_type,
        severity=severity,
        confidence=1.0,
        sources=["synthetic"],
        created_at=now,
        ttl_sec=2.0,
        region=region,
    )


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
