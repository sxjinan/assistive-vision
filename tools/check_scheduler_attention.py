from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fusion import ModelScheduler, RegionInfo, SchedulerConfig, SemanticEvent  # noqa: E402
from runtime.stream_runner import _weighted_forced_model  # noqa: E402


def main() -> int:
    results = {
        "none": _case("CRUISE", [], 3.5, "none", "obstacle_yolo_model"),
        "crosswalk_candidate": _case(
            "CRUISE",
            [_event("CrosswalkAhead", _region(y_zone="far", box_area_ratio=0.02))],
            0.75,
            "crosswalk_candidate_fresh",
            "traffic_crosswalk_model",
        ),
        "crosswalk_candidate_stale": _case(
            "CRUISE",
            [_event("CrosswalkAhead", _region(y_zone="far", box_area_ratio=0.02), created_at=-5.0, ttl_sec=10.0)],
            1.2,
            "crosswalk_candidate",
            "traffic_crosswalk_model",
        ),
        "intersection_candidate": _case(
            "CRUISE",
            [_event("IntersectionAhead", _region(y_zone="far", box_area_ratio=0.03))],
            0.75,
            "crosswalk_candidate_fresh",
            "traffic_crosswalk_model",
        ),
        "crosswalk_near": _case(
            "CRUISE",
            [_event("CrosswalkInPath", _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50))],
            0.5,
            "crosswalk_near_fresh",
            "traffic_crosswalk_model",
        ),
        "signal_only": _case(
            "CRUISE",
            [_event("PedestrianGreenLight", _region(y_zone="far"))],
            0.6,
            "signal_only_fresh",
            "traffic_crosswalk_model",
        ),
        "crosswalk_signal": _case(
            "CRUISE",
            [
                _event("CrosswalkAhead", _region(y_zone="far", box_area_ratio=0.02)),
                _event("PedestrianGreenLight", _region(y_zone="far")),
            ],
            0.35,
            "crosswalk_signal_fresh",
            "traffic_crosswalk_model",
        ),
        "crossing_signal_review": _case(
            "CROSSING",
            [
                _event("CrosswalkInPath", _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50)),
                _event("PedestrianGreenLight", _region(y_zone="far")),
            ],
            1.5,
            "crosswalk_signal_fresh",
            "traffic_crosswalk_model",
            expected_reason="crossing_signal_review",
        ),
        "crossing_urgent_signal_review_sequence": _crossing_urgent_signal_review_sequence(),
        "path_unclear": _case(
            "CRUISE",
            [_event("PathUnclear", _region(y_zone="mid", box_area_ratio=0.10, path_overlap_ratio=0.50))],
            3.5,
            "none",
            "road_model",
        ),
        "k1_road_area_attention": _k1_road_attention_case(),
        "obstacle_near": _case(
            "WAIT_RED_LIGHT",
            [_event("ObstacleNearInPath", _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50))],
            0.3,
            "none",
            "obstacle_yolo_model",
        ),
        "crossing_review_sequence": _crossing_review_sequence(),
        "no_starvation_sequence": _no_starvation_sequence(),
        "caution_no_starvation_sequence": _caution_no_starvation_sequence(),
        "forced_patterns": _forced_patterns(),
    }
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def _case(
    state: str,
    events: list[SemanticEvent],
    expected_period: float,
    expected_level: str,
    expected_selected_model: str,
    expected_reason: str | None = None,
) -> dict[str, Any]:
    scheduler = ModelScheduler(SchedulerConfig.from_dict({"traffic_attention": {"enabled": True}}))
    decision = scheduler.decide(state, events, now=0.0)
    attention = decision.attributes["traffic_attention"]
    _assert(abs(decision.traffic_crosswalk_period - expected_period) < 1e-6, f"{expected_level} period mismatch")
    _assert(attention["level"] == expected_level, f"{expected_level} attention level mismatch")
    _assert(decision.selected_model == expected_selected_model, f"{expected_level} selected_model mismatch: {decision.selected_model}")
    if expected_reason is not None:
        _assert(decision.reason == expected_reason, f"{expected_level} reason mismatch: {decision.reason}")
    return {
        "period": decision.traffic_crosswalk_period,
        "road_period": decision.road_period,
        "model_periods": decision.attributes["model_periods"],
        "models_due": decision.attributes["models_due"],
        "attention": attention,
        "road_attention": decision.attributes["road_attention"],
        "selected_model": decision.selected_model,
        "selected_execution_lane": decision.attributes["selected_execution_lane"],
        "reason": decision.reason,
    }


def _k1_road_attention_case() -> dict[str, Any]:
    scheduler = ModelScheduler(
        SchedulerConfig.from_dict(
            {
                "periods_sec": {
                    "CAUTION": {
                        "road": [12.0, 18.0],
                        "traffic_crosswalk": [1.0, 2.0],
                        "obstacle_yolo": [0.25, 0.6],
                    }
                },
                "road_attention": {
                    "enabled": True,
                    "risk_period_sec": 6.0,
                    "critical_period_sec": 4.0,
                },
            }
        )
    )
    decision = scheduler.decide(
        "CAUTION",
        [_event("RoadAreaAhead", _region(y_zone="mid", box_area_ratio=0.06, path_overlap_ratio=0.30))],
        now=0.0,
    )
    road_attention = decision.attributes["road_attention"]
    _assert(abs(decision.road_period - 6.0) < 1e-6, f"road attention period mismatch: {decision.road_period}")
    _assert(road_attention["level"] == "road_area", f"road attention level mismatch: {road_attention}")
    _assert(decision.selected_model == "road_model", f"road attention selected_model mismatch: {decision.selected_model}")
    return {
        "road_period": decision.road_period,
        "model_periods": decision.attributes["model_periods"],
        "road_attention": road_attention,
        "selected_model": decision.selected_model,
        "reason": decision.reason,
    }


def _crossing_review_sequence() -> dict[str, Any]:
    scheduler = ModelScheduler(SchedulerConfig.from_dict({"crossing_signal_review_period_sec": 1.5}))
    events = [
        _event("CrosswalkInPath", _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50)),
        _event("PedestrianGreenLight", _region(y_zone="far")),
    ]
    decisions: list[dict[str, Any]] = []
    for idx in range(16):
        now = idx * 0.5
        decision = scheduler.decide("CROSSING", events, now=now)
        selected = decision.selected_model
        if selected:
            scheduler.mark_started(selected)
            scheduler.mark_success(selected, started_at=now, finished_at=now)
        decisions.append(
            {
                "frame": idx + 1,
                "timestamp": now,
                "selected_model": selected,
                "reason": decision.reason,
                "review_due": decision.attributes.get("crossing_signal_review_due"),
            }
        )
    traffic_times = [row["timestamp"] for row in decisions if row["selected_model"] == "traffic_crosswalk_model"]
    _assert(len(traffic_times) >= 3, "crossing should review traffic signal repeatedly")
    gaps = [b - a for a, b in zip(traffic_times, traffic_times[1:])]
    _assert(all(gap <= 1.6 for gap in gaps), f"crossing signal review gap too long: {gaps}")
    _assert(
        any(row["selected_model"] == "obstacle_yolo_model" for row in decisions),
        "crossing should still run obstacle safety scans",
    )
    return {"traffic_times": traffic_times, "sample": decisions[:10]}


def _crossing_urgent_signal_review_sequence() -> dict[str, Any]:
    scheduler = ModelScheduler(
        SchedulerConfig.from_dict(
            {
                "crossing_signal_review_period_sec": 1.0,
                "periods_sec": {
                    "CROSSING": {
                        "road": [12.0, 18.0],
                        "traffic_crosswalk": [0.5, 1.0],
                        "obstacle_yolo": [0.25, 0.5],
                    }
                },
            }
        )
    )
    events = [
        _event("CrosswalkInPath", _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50)),
        _event("PedestrianGreenLight", _region(y_zone="far")),
        _event("CrossingPermittedCandidate", _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50)),
        _event("ObstacleNearInPath", _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50)),
    ]
    decisions: list[dict[str, Any]] = []
    for idx in range(16):
        now = idx * 0.5
        decision = scheduler.decide("CROSSING", events, now=now)
        selected = decision.selected_model
        if selected:
            scheduler.mark_started(selected)
            scheduler.mark_success(selected, started_at=now, finished_at=now)
        decisions.append(
            {
                "frame": idx + 1,
                "timestamp": now,
                "selected_model": selected,
                "reason": decision.reason,
                "review_due": decision.attributes.get("crossing_signal_review_due"),
            }
        )
    traffic_times = [row["timestamp"] for row in decisions if row["selected_model"] == "traffic_crosswalk_model"]
    obstacle_times = [row["timestamp"] for row in decisions if row["selected_model"] == "obstacle_yolo_model"]
    _assert(len(traffic_times) >= 4, "urgent crossing should still review traffic signal repeatedly")
    _assert(len(obstacle_times) >= len(traffic_times), "urgent crossing should keep obstacle scanning as the majority or tie")
    gaps = [b - a for a, b in zip(traffic_times, traffic_times[1:])]
    _assert(all(gap <= 1.1 for gap in gaps), f"urgent crossing signal review gap too long: {gaps}")
    return {"traffic_times": traffic_times, "obstacle_times": obstacle_times, "sample": decisions[:12]}


def _no_starvation_sequence() -> dict[str, Any]:
    scheduler = ModelScheduler(SchedulerConfig.from_dict({}))
    counts: Counter[str] = Counter()
    decisions: list[dict[str, Any]] = []
    for idx in range(45):
        now = idx * (20.0 / 30.0)
        decision = scheduler.decide("CRUISE", [], now=now)
        selected = decision.selected_model
        if selected:
            counts[selected] += 1
            scheduler.mark_started(selected)
            scheduler.mark_success(selected, started_at=now, finished_at=now)
        decisions.append(
            {
                "frame": idx + 1,
                "timestamp": now,
                "selected_model": selected,
                "reason": decision.reason,
            }
        )
    _assert(counts["traffic_crosswalk_model"] > 0, "traffic/crosswalk model starved during cruise sequence")
    _assert(counts["road_model"] > 0, "road model should run during cruise sequence")
    _assert(counts["obstacle_yolo_model"] > 0, "obstacle model should run during cruise sequence")
    return {
        "counts": dict(counts),
        "traffic_frames": [row["frame"] for row in decisions if row["selected_model"] == "traffic_crosswalk_model"],
        "sample": decisions[:8],
    }


def _caution_no_starvation_sequence() -> dict[str, Any]:
    scheduler = ModelScheduler(
        SchedulerConfig.from_dict(
            {
                "periods_sec": {
                    "CAUTION": {
                        "road": [12.0, 18.0],
                        "traffic_crosswalk": [1.0, 2.0],
                        "obstacle_yolo": [0.25, 0.6],
                    }
                }
            }
        )
    )
    near_obstacle_region = _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50)
    counts: Counter[str] = Counter()
    decisions: list[dict[str, Any]] = []
    for idx in range(180):
        now = idx * (10.0 / 30.0)
        events = [_event("ObstacleNearInPath", near_obstacle_region, created_at=now)]
        decision = scheduler.decide("CAUTION", events, now=now)
        selected = decision.selected_model
        if selected:
            counts[selected] += 1
            scheduler.mark_started(selected)
            scheduler.mark_success(selected, started_at=now, finished_at=now)
        decisions.append(
            {
                "frame": idx + 1,
                "timestamp": now,
                "selected_model": selected,
                "reason": decision.reason,
            }
        )
    _assert(counts["traffic_crosswalk_model"] > 0, "traffic/crosswalk model starved during caution sequence")
    _assert(counts["road_model"] > 0, "road model starved during caution sequence")
    _assert(counts["obstacle_yolo_model"] > counts["traffic_crosswalk_model"], "caution should still prioritize obstacles")
    traffic_times = [row["timestamp"] for row in decisions if row["selected_model"] == "traffic_crosswalk_model"]
    road_times = [row["timestamp"] for row in decisions if row["selected_model"] == "road_model"]
    traffic_gaps = [b - a for a, b in zip(traffic_times, traffic_times[1:])]
    road_gaps = [b - a for a, b in zip(road_times, road_times[1:])]
    _assert(all(gap <= 5.5 for gap in traffic_gaps), f"traffic review gap too long in caution: {traffic_gaps}")
    _assert(all(gap <= 31.0 for gap in road_gaps), f"road review gap too long in caution: {road_gaps}")
    return {
        "counts": dict(counts),
        "traffic_times": traffic_times,
        "road_times": road_times,
        "sample": decisions[:12],
    }


def _forced_patterns() -> dict[str, Any]:
    enabled = {"road_model", "traffic_crosswalk_model"}
    enabled_three = {"road_model", "traffic_crosswalk_model", "obstacle_yolo_model"}
    candidate_events = [_event("CrosswalkAhead", _region(y_zone="far", box_area_ratio=0.02))]
    signal_pair_events = [
        _event("CrosswalkAhead", _region(y_zone="far", box_area_ratio=0.02)),
        _event("PedestrianRedLight", _region(y_zone="far")),
    ]
    road_area_events = [_event("RoadAreaAhead", _region(y_zone="mid", box_area_ratio=0.06, path_overlap_ratio=0.30))]
    road_area_decision = ModelScheduler(SchedulerConfig.from_dict({})).decide("CAUTION", road_area_events, now=0.0)
    urgent_crossing_events = [
        _event("CrosswalkInPath", _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50)),
        _event("PedestrianGreenLight", _region(y_zone="far")),
        _event("CrossingPermittedCandidate", _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50)),
        _event("ObstacleNearInPath", _region(y_zone="near", box_area_ratio=0.10, path_overlap_ratio=0.50)),
    ]
    urgent_crossing_decision = ModelScheduler(SchedulerConfig.from_dict({})).decide("CROSSING", urgent_crossing_events, now=0.0)
    candidate = [_weighted_forced_model(enabled, "CRUISE", candidate_events, idx) for idx in range(5)]
    signal_pair = [_weighted_forced_model(enabled, "CRUISE", signal_pair_events, idx) for idx in range(5)]
    road_area = [
        _weighted_forced_model(enabled_three, "CAUTION", road_area_events, idx, decision=road_area_decision)
        for idx in range(5)
    ]
    urgent_crossing = [
        _weighted_forced_model(enabled_three, "CROSSING", urgent_crossing_events, idx, decision=urgent_crossing_decision)
        for idx in range(5)
    ]
    _assert(candidate.count("traffic_crosswalk_model") == 2, "candidate forced pattern should run traffic twice per 5 slots")
    _assert(signal_pair.count("traffic_crosswalk_model") == 4, "crosswalk+signal forced pattern should run traffic four times per 5 slots")
    _assert(road_area.count("road_model") == 2, "road-area forced pattern should run road twice per 5 slots")
    _assert(urgent_crossing.count("traffic_crosswalk_model") == 2, "urgent crossing forced pattern should run traffic twice per 5 slots")
    _assert(urgent_crossing.count("obstacle_yolo_model") == 3, "urgent crossing forced pattern should keep obstacle scans three times per 5 slots")
    return {
        "candidate": candidate,
        "crosswalk_signal": signal_pair,
        "road_area": road_area,
        "urgent_crossing": urgent_crossing,
    }


def _event(event_type: str, region: RegionInfo, created_at: float = 0.0, ttl_sec: float = 2.0) -> SemanticEvent:
    return SemanticEvent(
        event_type=event_type,
        severity="info",
        confidence=1.0,
        sources=["synthetic"],
        created_at=created_at,
        ttl_sec=ttl_sec,
        region=region,
    )


def _region(y_zone: str, box_area_ratio: float = 0.0, path_overlap_ratio: float = 0.0) -> RegionInfo:
    return RegionInfo(
        y_zone=y_zone,
        in_path=path_overlap_ratio > 0.0,
        box_area_ratio=box_area_ratio,
        path_overlap_ratio=path_overlap_ratio,
        high_path_overlap=path_overlap_ratio >= 0.35,
        attributes={"path_coverage_ratio": box_area_ratio if path_overlap_ratio > 0.0 else 0.0},
    )


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
