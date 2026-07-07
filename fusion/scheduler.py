from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from .types import FUSION_STATES, ModelRuntimeStats, SchedulerDecision, SemanticEvent


ROAD_FAST_EVENTS = {
    "ObstacleNearInPath",
    "ObstacleAheadInPath",
    "PersonNearInPath",
    "PersonAheadInPath",
    "PathUnclear",
    "OffWalkwayRisk",
    "RoadAreaAhead",
}

TRAFFIC_FAST_EVENTS = {
    "IntersectionAhead",
    "CrosswalkAhead",
    "CrosswalkInPath",
    "CrosswalkNearSide",
    "PedestrianRedLight",
    "PedestrianGreenLight",
    "SignalUnknown",
    "UnsignalizedCrosswalk",
    "CrossingPermittedCandidate",
    "WaitAtCrosswalk",
}

OBSTACLE_FAST_EVENTS = {
    "ObstacleNearInPath",
    "ObstacleAheadInPath",
    "ObstacleClusterNearby",
    "PersonNearInPath",
    "PersonAheadInPath",
}

SAFETY_URGENT_EVENTS = {
    "ObstacleNearInPath",
    "PersonNearInPath",
}

CROSSWALK_ATTENTION_EVENTS = {
    "IntersectionAhead",
    "CrosswalkAhead",
    "CrosswalkInPath",
    "CrosswalkNearSide",
    "UnsignalizedCrosswalk",
    "WaitAtCrosswalk",
    "CrossingPermittedCandidate",
}

SIGNAL_ATTENTION_EVENTS = {
    "PedestrianRedLight",
    "PedestrianGreenLight",
    "SignalUnknown",
    "WaitAtCrosswalk",
    "CrossingPermittedCandidate",
}

CROSSWALK_SIGNAL_EVENTS = {
    "WaitAtCrosswalk",
    "CrossingPermittedCandidate",
}

NEAR_CROSSWALK_EVENTS = {
    "CrosswalkInPath",
    "CrosswalkNearSide",
    "WaitAtCrosswalk",
    "CrossingPermittedCandidate",
}

ROAD_ATTENTION_EVENTS = {
    "RoadAreaAhead",
    "PathUnclear",
    "OffWalkwayRisk",
}


@dataclass(frozen=True)
class PeriodRange:
    fast_sec: float
    slow_sec: float

    @classmethod
    def from_raw(cls, raw: Any, default: tuple[float, float]) -> "PeriodRange":
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            a, b = float(raw[0]), float(raw[1])
            return cls(fast_sec=min(a, b), slow_sec=max(a, b))
        if isinstance(raw, (int, float)):
            value = float(raw)
            return cls(fast_sec=value, slow_sec=value)
        return cls(fast_sec=float(default[0]), slow_sec=float(default[1]))


@dataclass(frozen=True)
class StatePeriods:
    road: PeriodRange
    traffic_crosswalk: PeriodRange
    obstacle_yolo: PeriodRange


@dataclass(frozen=True)
class TrafficAttentionConfig:
    enabled: bool = True
    candidate_period_sec: float = 1.20
    near_period_sec: float = 0.70
    signal_period_sec: float = 0.80
    crosswalk_signal_period_sec: float = 0.35
    fresh_window_sec: float = 2.50
    fresh_candidate_period_sec: float = 0.75
    fresh_near_period_sec: float = 0.50
    fresh_signal_period_sec: float = 0.60
    fresh_crosswalk_signal_period_sec: float = 0.35
    near_box_area_ratio: float = 0.08
    near_path_overlap_ratio: float = 0.35
    near_path_coverage_ratio: float = 0.10

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "TrafficAttentionConfig":
        if isinstance(data, cls):
            return data
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", cls.enabled)),
            candidate_period_sec=float(data.get("candidate_period_sec", cls.candidate_period_sec)),
            near_period_sec=float(data.get("near_period_sec", cls.near_period_sec)),
            signal_period_sec=float(data.get("signal_period_sec", cls.signal_period_sec)),
            crosswalk_signal_period_sec=float(
                data.get("crosswalk_signal_period_sec", cls.crosswalk_signal_period_sec)
            ),
            fresh_window_sec=float(data.get("fresh_window_sec", cls.fresh_window_sec)),
            fresh_candidate_period_sec=float(
                data.get("fresh_candidate_period_sec", cls.fresh_candidate_period_sec)
            ),
            fresh_near_period_sec=float(data.get("fresh_near_period_sec", cls.fresh_near_period_sec)),
            fresh_signal_period_sec=float(data.get("fresh_signal_period_sec", cls.fresh_signal_period_sec)),
            fresh_crosswalk_signal_period_sec=float(
                data.get("fresh_crosswalk_signal_period_sec", cls.fresh_crosswalk_signal_period_sec)
            ),
            near_box_area_ratio=float(data.get("near_box_area_ratio", cls.near_box_area_ratio)),
            near_path_overlap_ratio=float(data.get("near_path_overlap_ratio", cls.near_path_overlap_ratio)),
            near_path_coverage_ratio=float(data.get("near_path_coverage_ratio", cls.near_path_coverage_ratio)),
        )


@dataclass(frozen=True)
class RoadAttentionConfig:
    enabled: bool = True
    risk_period_sec: float = 6.0
    critical_period_sec: float = 4.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RoadAttentionConfig":
        if isinstance(data, cls):
            return data
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", cls.enabled)),
            risk_period_sec=float(data.get("risk_period_sec", cls.risk_period_sec)),
            critical_period_sec=float(data.get("critical_period_sec", cls.critical_period_sec)),
        )


@dataclass(frozen=True)
class TrafficAttentionDecision:
    level: str
    period_sec: float | None
    reason: str
    crosswalk_present: bool = False
    signal_present: bool = False
    crosswalk_near: bool = False
    fresh: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "period_sec": self.period_sec,
            "reason": self.reason,
            "crosswalk_present": self.crosswalk_present,
            "signal_present": self.signal_present,
            "crosswalk_near": self.crosswalk_near,
            "fresh": self.fresh,
        }


@dataclass(frozen=True)
class RoadAttentionDecision:
    level: str
    period_sec: float | None
    reason: str
    road_area_present: bool = False
    path_unclear: bool = False
    off_walkway: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "period_sec": self.period_sec,
            "reason": self.reason,
            "road_area_present": self.road_area_present,
            "path_unclear": self.path_unclear,
            "off_walkway": self.off_walkway,
        }


@dataclass(frozen=True)
class SchedulerConfig:
    infer_time_guard_factor: float = 1.20
    no_queue: bool = True
    one_model_per_loop: bool = True
    crossing_signal_review_period_sec: float = 1.50
    periods_sec: dict[str, StatePeriods] = field(default_factory=dict)
    traffic_attention: TrafficAttentionConfig = field(default_factory=TrafficAttentionConfig)
    road_attention: RoadAttentionConfig = field(default_factory=RoadAttentionConfig)
    execution_lanes: dict[str, str] = field(default_factory=lambda: _default_execution_lanes())

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SchedulerConfig":
        if not data:
            return cls(periods_sec=_default_periods())
        periods: dict[str, StatePeriods] = {}
        raw_periods = data.get("periods_sec", {}) or {}
        for state in FUSION_STATES:
            raw_state = raw_periods.get(state, {}) or {}
            defaults = _default_periods().get(state, _default_periods()["CRUISE"])
            periods[state] = StatePeriods(
                road=PeriodRange.from_raw(raw_state.get("road"), (defaults.road.fast_sec, defaults.road.slow_sec)),
                traffic_crosswalk=PeriodRange.from_raw(
                    raw_state.get("traffic_crosswalk", raw_state.get("traffic_crosswalk_model")),
                    (defaults.traffic_crosswalk.fast_sec, defaults.traffic_crosswalk.slow_sec),
                ),
                obstacle_yolo=PeriodRange.from_raw(
                    raw_state.get("obstacle_yolo", raw_state.get("obstacle_yolo_model")),
                    (defaults.obstacle_yolo.fast_sec, defaults.obstacle_yolo.slow_sec),
                ),
            )
        execution_lanes = _default_execution_lanes()
        execution_lanes.update({str(k): str(v) for k, v in (data.get("execution_lanes", {}) or {}).items()})
        return cls(
            infer_time_guard_factor=float(data.get("infer_time_guard_factor", cls.infer_time_guard_factor)),
            no_queue=bool(data.get("no_queue", cls.no_queue)),
            one_model_per_loop=bool(data.get("one_model_per_loop", cls.one_model_per_loop)),
            crossing_signal_review_period_sec=float(
                data.get("crossing_signal_review_period_sec", cls.crossing_signal_review_period_sec)
            ),
            periods_sec=periods,
            traffic_attention=TrafficAttentionConfig.from_dict(data.get("traffic_attention")),
            road_attention=RoadAttentionConfig.from_dict(data.get("road_attention")),
            execution_lanes=execution_lanes,
        )

    def periods_for_state(self, state: str) -> StatePeriods:
        return self.periods_sec.get(state) or self.periods_sec.get("CRUISE") or _default_periods()["CRUISE"]


def traffic_attention_for_events(
    state: str,
    active_events: Iterable[SemanticEvent] | None = None,
    config: TrafficAttentionConfig | dict[str, Any] | None = None,
    now: float | None = None,
) -> TrafficAttentionDecision:
    cfg = config if isinstance(config, TrafficAttentionConfig) else TrafficAttentionConfig.from_dict(config)
    if not cfg.enabled:
        return TrafficAttentionDecision(level="disabled", period_sec=None, reason="traffic_attention_disabled")

    events = [event for event in (active_events or [])]
    event_types = {event.event_type for event in events}
    has_combined_event = bool(event_types & CROSSWALK_SIGNAL_EVENTS)
    crosswalk_present = bool(event_types & CROSSWALK_ATTENTION_EVENTS) or has_combined_event
    signal_present = bool(event_types & SIGNAL_ATTENTION_EVENTS) or has_combined_event
    crosswalk_near = any(_crosswalk_event_is_near(event, cfg) for event in events)
    fresh = _has_fresh_traffic_event(events, cfg, now)

    if crosswalk_present and signal_present:
        period = cfg.crosswalk_signal_period_sec
        reason = "crosswalk_and_signal_detected"
        level = "crosswalk_signal"
        if fresh:
            period = min(period, cfg.fresh_crosswalk_signal_period_sec)
            reason = "fresh_crosswalk_and_signal_detected"
            level = "crosswalk_signal_fresh"
        return TrafficAttentionDecision(
            level=level,
            period_sec=period,
            reason=reason,
            crosswalk_present=True,
            signal_present=True,
            crosswalk_near=crosswalk_near,
            fresh=fresh,
        )
    if crosswalk_near:
        period = cfg.near_period_sec
        reason = "crosswalk_near_or_large"
        level = "crosswalk_near"
        if fresh:
            period = min(period, cfg.fresh_near_period_sec)
            reason = "fresh_crosswalk_near_or_large"
            level = "crosswalk_near_fresh"
        return TrafficAttentionDecision(
            level=level,
            period_sec=period,
            reason=reason,
            crosswalk_present=True,
            signal_present=signal_present,
            crosswalk_near=True,
            fresh=fresh,
        )
    if signal_present:
        period = cfg.signal_period_sec
        reason = "signal_without_confirmed_crosswalk"
        level = "signal_only"
        if fresh:
            period = min(period, cfg.fresh_signal_period_sec)
            reason = "fresh_signal_without_confirmed_crosswalk"
            level = "signal_only_fresh"
        return TrafficAttentionDecision(
            level=level,
            period_sec=period,
            reason=reason,
            crosswalk_present=False,
            signal_present=True,
            crosswalk_near=False,
            fresh=fresh,
        )
    if crosswalk_present:
        period = cfg.candidate_period_sec
        reason = "intersection_or_crosswalk_candidate_detected"
        level = "crosswalk_candidate"
        if fresh:
            period = min(period, cfg.fresh_candidate_period_sec)
            reason = "fresh_intersection_or_crosswalk_candidate_detected"
            level = "crosswalk_candidate_fresh"
        return TrafficAttentionDecision(
            level=level,
            period_sec=period,
            reason=reason,
            crosswalk_present=True,
            signal_present=False,
            crosswalk_near=False,
            fresh=fresh,
        )
    if state in {"READY_TO_CROSS", "CROSSING"}:
        return TrafficAttentionDecision(
            level="state_guard",
            period_sec=cfg.near_period_sec,
            reason="crossing_state_without_current_signal_pair",
            crosswalk_present=False,
            signal_present=False,
            crosswalk_near=False,
        )
    return TrafficAttentionDecision(level="none", period_sec=None, reason="no_crosswalk_or_signal")


def road_attention_for_events(
    state: str,
    active_events: Iterable[SemanticEvent] | None = None,
    config: RoadAttentionConfig | dict[str, Any] | None = None,
) -> RoadAttentionDecision:
    cfg = config if isinstance(config, RoadAttentionConfig) else RoadAttentionConfig.from_dict(config)
    if not cfg.enabled:
        return RoadAttentionDecision(level="disabled", period_sec=None, reason="road_attention_disabled")

    event_types = {event.event_type for event in (active_events or [])}
    road_area_present = "RoadAreaAhead" in event_types
    path_unclear = "PathUnclear" in event_types
    off_walkway = "OffWalkwayRisk" in event_types

    if off_walkway:
        return RoadAttentionDecision(
            level="critical",
            period_sec=cfg.critical_period_sec,
            reason="off_walkway_risk_detected",
            road_area_present=road_area_present,
            path_unclear=path_unclear,
            off_walkway=True,
        )
    if path_unclear:
        return RoadAttentionDecision(
            level="path_unclear",
            period_sec=cfg.risk_period_sec,
            reason="path_unclear_detected",
            road_area_present=road_area_present,
            path_unclear=True,
            off_walkway=False,
        )
    if road_area_present:
        return RoadAttentionDecision(
            level="road_area",
            period_sec=cfg.risk_period_sec,
            reason="road_area_ahead_detected",
            road_area_present=True,
            path_unclear=False,
            off_walkway=False,
        )
    return RoadAttentionDecision(level="none", period_sec=None, reason="no_road_attention_event")


def _crosswalk_event_is_near(event: SemanticEvent, cfg: TrafficAttentionConfig) -> bool:
    if event.event_type not in CROSSWALK_ATTENTION_EVENTS:
        return False
    if event.event_type == "IntersectionAhead":
        return False
    if event.event_type in NEAR_CROSSWALK_EVENTS:
        return True

    region = event.region
    attrs = region.attributes or {}
    path_overlap = max(
        float(region.path_overlap_ratio or 0.0),
        _safe_float(attrs.get("effective_target_overlap_ratio")),
        _safe_float(attrs.get("target_overlap_ratio")),
    )
    path_coverage = max(
        _safe_float(attrs.get("effective_path_coverage_ratio")),
        _safe_float(attrs.get("path_coverage_ratio")),
    )
    return (
        region.y_zone == "near"
        or float(region.box_area_ratio or 0.0) >= cfg.near_box_area_ratio
        or path_overlap >= cfg.near_path_overlap_ratio
        or path_coverage >= cfg.near_path_coverage_ratio
    )


def _has_fresh_traffic_event(
    events: Iterable[SemanticEvent],
    cfg: TrafficAttentionConfig,
    now: float | None,
) -> bool:
    if now is None or cfg.fresh_window_sec <= 0:
        return False
    attention_events = CROSSWALK_ATTENTION_EVENTS | SIGNAL_ATTENTION_EVENTS
    for event in events:
        if event.event_type not in attention_events:
            continue
        age = float(now) - float(event.created_at)
        if 0.0 <= age <= cfg.fresh_window_sec:
            return True
    return False


def _safe_float(value: Any) -> float:
    try:
        if value is None:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


class ModelScheduler:
    """Time-based scheduler for the road and traffic/crosswalk models."""

    def __init__(self, config: SchedulerConfig | dict[str, Any] | None = None):
        self.config = config if isinstance(config, SchedulerConfig) else SchedulerConfig.from_dict(config)
        self.road_stats = ModelRuntimeStats("road_model")
        self.traffic_stats = ModelRuntimeStats("traffic_crosswalk_model")
        self.obstacle_stats = ModelRuntimeStats("obstacle_yolo_model")
        self._due_since: dict[str, float] = {}
        self.last_decision: SchedulerDecision | None = None

    def decide(
        self,
        state: str,
        active_events: Iterable[SemanticEvent] | None = None,
        now: float | None = None,
    ) -> SchedulerDecision:
        if state not in FUSION_STATES:
            raise ValueError(f"invalid scheduler state: {state}")

        current_time = time.time() if now is None else float(now)
        events = [event for event in (active_events or []) if event.is_active(current_time)]
        event_types = {event.event_type for event in events}
        traffic_attention = traffic_attention_for_events(state, events, self.config.traffic_attention, now=current_time)
        road_attention = road_attention_for_events(state, events, self.config.road_attention)

        road_period = self._period_for_model("road", state, event_types, traffic_attention, road_attention)
        traffic_period = self._period_for_model("traffic_crosswalk", state, event_types, traffic_attention, road_attention)
        obstacle_period = self._period_for_model("obstacle_yolo", state, event_types, traffic_attention, road_attention)
        road_period = self._apply_runtime_guard(road_period, self.road_stats)
        traffic_period = self._apply_runtime_guard(traffic_period, self.traffic_stats)
        obstacle_period = self._apply_runtime_guard(obstacle_period, self.obstacle_stats)

        road_due = self._is_due(self.road_stats, road_period, current_time)
        traffic_due = self._is_due(self.traffic_stats, traffic_period, current_time)
        obstacle_due = self._is_due(self.obstacle_stats, obstacle_period, current_time)
        due_models = {
            "road_model": road_due,
            "traffic_crosswalk_model": traffic_due,
            "obstacle_yolo_model": obstacle_due,
        }
        self._update_due_since(due_models, current_time)
        selected_model = self._select_model(
            state,
            event_types,
            road_due=road_due,
            traffic_due=traffic_due,
            obstacle_due=obstacle_due,
            now=current_time,
            periods={
                "road_model": road_period,
                "traffic_crosswalk_model": traffic_period,
                "obstacle_yolo_model": obstacle_period,
            },
        )

        run_road = road_due
        run_traffic = traffic_due
        run_obstacle = obstacle_due
        if self.config.one_model_per_loop and selected_model:
            run_road = selected_model == "road_model"
            run_traffic = selected_model == "traffic_crosswalk_model"
            run_obstacle = selected_model == "obstacle_yolo_model"
        elif self.config.one_model_per_loop:
            run_road = False
            run_traffic = False
            run_obstacle = False

        decision = SchedulerDecision(
            timestamp=current_time,
            state=state,
            run_road_model=run_road,
            run_traffic_crosswalk_model=run_traffic,
            selected_model=selected_model,
            road_period=road_period,
            traffic_crosswalk_period=traffic_period,
            reason=self._reason(
                state,
                event_types,
                selected_model,
                road_due=road_due,
                traffic_due=traffic_due,
                obstacle_due=obstacle_due,
                now=current_time,
            ),
            attributes={
                "active_events": sorted(event_types),
                "road_due": road_due,
                "traffic_crosswalk_due": traffic_due,
                "obstacle_due": obstacle_due,
                "run_obstacle_yolo_model": run_obstacle,
                "model_periods": {
                    "road_model": road_period,
                    "traffic_crosswalk_model": traffic_period,
                    "obstacle_yolo_model": obstacle_period,
                },
                "models_due": {
                    "road_model": road_due,
                    "traffic_crosswalk_model": traffic_due,
                    "obstacle_yolo_model": obstacle_due,
                },
                "models_to_run": {
                    "road_model": run_road,
                    "traffic_crosswalk_model": run_traffic,
                    "obstacle_yolo_model": run_obstacle,
                },
                "execution_lanes": dict(self.config.execution_lanes),
                "selected_execution_lane": self.config.execution_lanes.get(selected_model or ""),
                "road_stats": self.road_stats.to_dict(),
                "traffic_crosswalk_stats": self.traffic_stats.to_dict(),
                "obstacle_yolo_stats": self.obstacle_stats.to_dict(),
                "one_model_per_loop": self.config.one_model_per_loop,
                "no_queue": self.config.no_queue,
                "traffic_attention": traffic_attention.to_dict(),
                "traffic_attention_level": traffic_attention.level,
                "traffic_attention_reason": traffic_attention.reason,
                "road_attention": road_attention.to_dict(),
                "road_attention_level": road_attention.level,
                "road_attention_reason": road_attention.reason,
                "crossing_signal_review_period_sec": float(self.config.crossing_signal_review_period_sec),
                "crossing_signal_review_due": self._crossing_signal_review_due(
                    state, event_types, traffic_due, current_time
                ),
            },
        )
        # A model that was scheduled this loop is no longer waiting. Without
        # this reset, short-period models can dominate the starvation guard.
        if run_road:
            self._due_since.pop("road_model", None)
        if run_traffic:
            self._due_since.pop("traffic_crosswalk_model", None)
        if run_obstacle:
            self._due_since.pop("obstacle_yolo_model", None)
        self.last_decision = decision
        return decision

    def mark_started(self, model_name: str) -> None:
        stats = self._stats_for_model(model_name)
        stats.idle = False

    def mark_success(self, model_name: str, started_at: float, finished_at: float) -> None:
        self._stats_for_model(model_name).update_success(started_at, finished_at)

    def mark_failure(self, model_name: str, now: float | None = None) -> None:
        self._stats_for_model(model_name).update_failure(time.time() if now is None else float(now))

    def _period_for_model(
        self,
        model: str,
        state: str,
        event_types: set[str],
        traffic_attention: TrafficAttentionDecision | None = None,
        road_attention: RoadAttentionDecision | None = None,
    ) -> float:
        periods = self.config.periods_for_state(state)
        if model == "road":
            period_range = periods.road
            period = period_range.fast_sec if self._road_should_be_fast(state, event_types) else period_range.slow_sec
            if road_attention is not None and road_attention.period_sec is not None:
                period = min(period, road_attention.period_sec)
            return period
        if model == "traffic_crosswalk":
            period_range = periods.traffic_crosswalk
            period = period_range.fast_sec if self._traffic_should_be_fast(state, event_types) else period_range.slow_sec
            if traffic_attention is not None and traffic_attention.period_sec is not None:
                period = traffic_attention.period_sec
            if state == "CROSSING" and self.config.crossing_signal_review_period_sec > 0:
                period = max(period, float(self.config.crossing_signal_review_period_sec))
            return period
        if model == "obstacle_yolo":
            period_range = periods.obstacle_yolo
            return period_range.fast_sec if self._obstacle_should_be_fast(state, event_types) else period_range.slow_sec
        raise ValueError(f"unknown model period target: {model}")

    def _road_should_be_fast(self, state: str, event_types: set[str]) -> bool:
        if state in {"AVOID_OBSTACLE", "READY_TO_CROSS", "CROSSING"}:
            return True
        return bool(event_types & ROAD_FAST_EVENTS)

    def _traffic_should_be_fast(self, state: str, event_types: set[str]) -> bool:
        if state in {"APPROACH_CROSSWALK", "WAIT_SIGNAL", "WAIT_RED_LIGHT", "READY_TO_CROSS", "CROSSING"}:
            return True
        return bool(event_types & TRAFFIC_FAST_EVENTS)

    def _obstacle_should_be_fast(self, state: str, event_types: set[str]) -> bool:
        if state in {"CAUTION", "AVOID_OBSTACLE", "READY_TO_CROSS", "CROSSING"}:
            return True
        return bool(event_types & OBSTACLE_FAST_EVENTS)

    def _apply_runtime_guard(self, period: float, stats: ModelRuntimeStats) -> float:
        infer_time = stats.avg_infer_time or stats.last_infer_time
        if infer_time <= 0:
            return period
        return max(period, infer_time * self.config.infer_time_guard_factor)

    def _is_due(self, stats: ModelRuntimeStats, period: float, now: float) -> bool:
        if self.config.no_queue and not stats.idle:
            return False
        if stats.runs + stats.failures <= 0:
            return True
        return now - stats.last_run_time >= period

    def _update_due_since(self, due_models: dict[str, bool], now: float) -> None:
        for name, due in due_models.items():
            if due:
                self._due_since.setdefault(name, float(now))
            else:
                self._due_since.pop(name, None)

    def _select_model(
        self,
        state: str,
        event_types: set[str],
        road_due: bool,
        traffic_due: bool,
        obstacle_due: bool,
        now: float,
        periods: dict[str, float],
    ) -> str | None:
        due_models = {
            "road_model": road_due,
            "traffic_crosswalk_model": traffic_due,
            "obstacle_yolo_model": obstacle_due,
        }
        due_names = [name for name, due in due_models.items() if due]
        if not due_names:
            return None
        if len(due_names) == 1:
            return due_names[0]

        if (
            state == "CROSSING"
            and traffic_due
            and self._crossing_signal_review_due(state, event_types, traffic_due, now)
        ):
            return "traffic_crosswalk_model"

        starved = self._starved_due_model(due_models, periods, now)
        if starved:
            return starved

        preferred = self._preferred_model(state, event_types)
        if preferred in due_models and due_models[preferred]:
            return preferred

        return due_names[0]

    def _preferred_model(self, state: str, event_types: set[str]) -> str:
        if event_types & SAFETY_URGENT_EVENTS:
            return "obstacle_yolo_model"
        if event_types & {"ObstacleAheadInPath", "ObstacleClusterNearby", "PersonAheadInPath"}:
            return "obstacle_yolo_model"
        if event_types & {"OffWalkwayRisk", "PathUnclear", "RoadAreaAhead"}:
            return "road_model"
        if state in {"AVOID_OBSTACLE", "CAUTION"}:
            return "obstacle_yolo_model"
        if state in {"APPROACH_CROSSWALK", "WAIT_SIGNAL", "WAIT_RED_LIGHT"}:
            return "traffic_crosswalk_model"
        if state in {"READY_TO_CROSS", "CROSSING"}:
            if event_types & OBSTACLE_FAST_EVENTS:
                return "obstacle_yolo_model"
            return "traffic_crosswalk_model"
        if event_types & TRAFFIC_FAST_EVENTS and not (event_types & ROAD_FAST_EVENTS):
            return "traffic_crosswalk_model"
        return "obstacle_yolo_model"

    def _starved_due_model(self, due_models: dict[str, bool], periods: dict[str, float], now: float) -> str | None:
        best_name: str | None = None
        best_ratio = 0.0
        for name in ("traffic_crosswalk_model", "obstacle_yolo_model", "road_model"):
            if not due_models.get(name):
                continue
            due_since = self._due_since.get(name)
            if due_since is None:
                continue
            period = max(0.001, float(periods.get(name, 1.0)))
            ratio = (now - float(due_since)) / period
            if ratio >= 1.5 and ratio > best_ratio:
                best_name = name
                best_ratio = ratio
        return best_name

    def _reason(
        self,
        state: str,
        event_types: set[str],
        selected_model: str | None,
        road_due: bool,
        traffic_due: bool,
        obstacle_due: bool,
        now: float,
    ) -> str:
        if selected_model is None:
            return "no_model_due"
        if (
            state == "CROSSING"
            and selected_model == "traffic_crosswalk_model"
            and self._crossing_signal_review_due(state, event_types, traffic_due, now)
        ):
            return "crossing_signal_review"
        if state == "CROSSING" and selected_model == "obstacle_yolo_model":
            return "crossing_safety_scan"
        due_count = sum(1 for due in (road_due, traffic_due, obstacle_due) if due)
        if due_count > 1:
            preferred = self._preferred_model(state, event_types)
            if selected_model == preferred:
                return f"multiple_due:{preferred}_preferred"
            return f"multiple_due:{selected_model}_starvation_guard"
        if selected_model == "road_model":
            return "road_model_due"
        if selected_model == "traffic_crosswalk_model":
            return "traffic_crosswalk_model_due"
        return "obstacle_yolo_model_due"

    def _crossing_signal_review_due(
        self,
        state: str,
        event_types: set[str],
        traffic_due: bool,
        now: float,
    ) -> bool:
        if state != "CROSSING" or not traffic_due:
            return False
        period = float(self.config.crossing_signal_review_period_sec)
        if period <= 0:
            return False
        if self.traffic_stats.runs + self.traffic_stats.failures <= 0:
            return True
        return float(now) - float(self.traffic_stats.last_run_time) >= period

    def _stats_for_model(self, model_name: str) -> ModelRuntimeStats:
        if model_name in {"road", "road_model"}:
            return self.road_stats
        if model_name in {"traffic_crosswalk", "traffic_crosswalk_model", "yolo", "yolov5"}:
            return self.traffic_stats
        if model_name in {"obstacle", "obstacle_yolo", "obstacle_yolo_model"}:
            return self.obstacle_stats
        raise ValueError(f"unknown model stats target: {model_name}")


def _default_periods() -> dict[str, StatePeriods]:
    def state(road: tuple[float, float], traffic: tuple[float, float], obstacle: tuple[float, float]) -> StatePeriods:
        return StatePeriods(
            road=PeriodRange.from_raw(road, road),
            traffic_crosswalk=PeriodRange.from_raw(traffic, traffic),
            obstacle_yolo=PeriodRange.from_raw(obstacle, obstacle),
        )

    return {
        "INIT": state((0.8, 1.5), (2.0, 3.5), (0.4, 0.8)),
        "CRUISE": state((0.8, 1.5), (2.0, 3.5), (0.4, 0.8)),
        "CAUTION": state((0.5, 1.0), (1.5, 3.0), (0.25, 0.6)),
        "AVOID_OBSTACLE": state((0.5, 1.0), (2.0, 3.5), (0.2, 0.4)),
        "APPROACH_CROSSWALK": state((0.8, 1.2), (0.35, 0.8), (0.5, 1.0)),
        "WAIT_SIGNAL": state((1.0, 1.5), (0.3, 0.6), (0.5, 1.0)),
        "WAIT_RED_LIGHT": state((1.0, 1.5), (0.3, 0.6), (0.5, 1.0)),
        "READY_TO_CROSS": state((0.6, 1.0), (0.3, 0.6), (0.3, 0.6)),
        "CROSSING": state((0.6, 1.0), (0.4, 0.8), (0.25, 0.5)),
        "RECOVER": state((0.8, 1.5), (1.5, 2.5), (0.4, 0.8)),
    }


def _default_execution_lanes() -> dict[str, str]:
    return {
        "road_model": "arm",
        "traffic_crosswalk_model": "dpu_yolo",
        "obstacle_yolo_model": "dpu_yolo",
    }
