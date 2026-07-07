from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from .types import FUSION_STATES, FusionStateSnapshot, SemanticEvent


CROSSWALK_EVENTS = {
    "IntersectionAhead",
    "CrosswalkAhead",
    "CrosswalkInPath",
    "UnsignalizedCrosswalk",
    "WaitAtCrosswalk",
    "CrossingPermittedCandidate",
}
AT_FEET_EVENTS = {"CrosswalkInPath", "WaitAtCrosswalk", "CrossingPermittedCandidate"}
RED_EVENTS = {"PedestrianRedLight", "WaitAtCrosswalk"}
RED_LIGHT_EVENTS = {"PedestrianRedLight"}
GREEN_EVENTS = {"PedestrianGreenLight", "CrossingPermittedCandidate"}
UNKNOWN_SIGNAL_EVENTS = {"SignalUnknown"}
WALKWAY_TRUE_EVENTS = {"WalkwayAvailable", "PathLikelyClear"}
WALKWAY_FALSE_EVENTS = {"OffWalkwayRisk", "PathUnclear", "RoadAreaAhead"}


@dataclass(frozen=True)
class StateMachineConfig:
    initial_state: str = "CRUISE"
    red_over_green: bool = True

    # Legacy config keys are still accepted so older YAML files and tests keep
    # loading, but the decision logic below follows the PYNQ state machine.
    green_requires_crosswalk: bool = True
    green_requires_path_clear: bool = True
    safety_overrides_crossing: bool = True
    recover_to_cruise_sec: float = 0.5

    fusion_crosswalk_ttl_sec: float = 2.5
    crosswalk_at_feet_y2: float = 0.82
    max_direct_green_age_sec: float = 8.0
    allow_direct_green_crossing: bool = False
    ready_to_cross_hold_sec: float = 0.8
    crossing_min_hold_sec: float = 4.0
    walkway_stale_sec: float = 18.0
    walkway_missing_sec: float = 3.0
    red_light_grace_sec: float = 6.0
    signal_current_sec: float = 1.2
    green_confirm_required: int = 2
    green_confirm_required_at_feet: int = 1
    red_to_green_stale_red_sec: float = 1.0
    red_to_green_confirm_count: int = 3

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "StateMachineConfig":
        if not data:
            return cls()
        defaults = cls()
        return cls(
            initial_state=str(data.get("initial_state", defaults.initial_state)),
            red_over_green=bool(data.get("red_over_green", defaults.red_over_green)),
            green_requires_crosswalk=bool(
                data.get("green_requires_crosswalk", defaults.green_requires_crosswalk)
            ),
            green_requires_path_clear=bool(
                data.get("green_requires_path_clear", defaults.green_requires_path_clear)
            ),
            safety_overrides_crossing=bool(
                data.get("safety_overrides_crossing", defaults.safety_overrides_crossing)
            ),
            recover_to_cruise_sec=float(data.get("recover_to_cruise_sec", defaults.recover_to_cruise_sec)),
            fusion_crosswalk_ttl_sec=float(
                data.get(
                    "fusion_crosswalk_ttl_sec",
                    data.get("fusion_crosswalk_ttl", defaults.fusion_crosswalk_ttl_sec),
                )
            ),
            crosswalk_at_feet_y2=float(data.get("crosswalk_at_feet_y2", defaults.crosswalk_at_feet_y2)),
            max_direct_green_age_sec=float(
                data.get("max_direct_green_age_sec", defaults.max_direct_green_age_sec)
            ),
            allow_direct_green_crossing=bool(
                data.get("allow_direct_green_crossing", defaults.allow_direct_green_crossing)
            ),
            ready_to_cross_hold_sec=float(
                data.get("ready_to_cross_hold_sec", defaults.ready_to_cross_hold_sec)
            ),
            crossing_min_hold_sec=float(data.get("crossing_min_hold_sec", defaults.crossing_min_hold_sec)),
            walkway_stale_sec=float(data.get("walkway_stale_sec", defaults.walkway_stale_sec)),
            walkway_missing_sec=float(data.get("walkway_missing_sec", defaults.walkway_missing_sec)),
            red_light_grace_sec=float(data.get("red_light_grace_sec", defaults.red_light_grace_sec)),
            signal_current_sec=float(data.get("signal_current_sec", defaults.signal_current_sec)),
            green_confirm_required=int(data.get("green_confirm_required", defaults.green_confirm_required)),
            green_confirm_required_at_feet=int(
                data.get("green_confirm_required_at_feet", defaults.green_confirm_required_at_feet)
            ),
            red_to_green_stale_red_sec=float(
                data.get("red_to_green_stale_red_sec", defaults.red_to_green_stale_red_sec)
            ),
            red_to_green_confirm_count=int(
                data.get("red_to_green_confirm_count", defaults.red_to_green_confirm_count)
            ),
        )


@dataclass
class StateTransition:
    timestamp: float
    state_before: str
    state_after: str
    reason: str
    trigger_events: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "state_before": self.state_before,
            "state_after": self.state_after,
            "reason": self.reason,
            "trigger_events": self.trigger_events,
        }


class FusionStateMachine:
    """PYNQ-derived navigation state machine adapted to SemanticEvent input."""

    def __init__(self, config: StateMachineConfig | dict[str, Any] | None = None):
        self.config = config if isinstance(config, StateMachineConfig) else StateMachineConfig.from_dict(config)
        initial_state = _canonical_state(self.config.initial_state)
        if initial_state not in FUSION_STATES:
            raise ValueError(f"invalid initial state: {self.config.initial_state}")

        self.state = initial_state
        self.previous_state = initial_state
        self.state_since: float | None = None
        self.last_state_change = 0.0
        self.reason = "initialized"
        self.transitions: list[StateTransition] = []

        self.last_crosswalk_time: float | None = None
        self.crosswalk_confirm_count = 0
        self.green_first_seen_time: float | None = None
        self.green_confirm_count = 0
        self.last_light_state: str | None = None
        self.last_red_light_time: float | None = None
        self.last_walkway_time: float | None = None
        self.last_walkway_value = "unknown"
        self.walkway_false_since: float | None = None

        self._last_signals: dict[str, Any] = {}
        self._last_crosswalk_signal: dict[str, Any] = {}
        self._last_walkway_signal: dict[str, Any] = {}

    @property
    def current_state(self) -> str:
        return self.state

    def update(
        self,
        active_events: Iterable[SemanticEvent],
        frame_id: int = 0,
        now: float | None = None,
    ) -> FusionStateSnapshot:
        current_time = time.time() if now is None else float(now)
        if self.state_since is None:
            self.state_since = current_time
        events = [event for event in active_events if event.is_active(current_time)]

        signals, crosswalk_signal, walkway_signal = self._build_signals(events, current_time)
        next_state, reason = self._decide_state(signals, walkway_signal, current_time)
        self._transition(next_state, reason, events, current_time)

        if signals.get("red_light"):
            self.last_light_state = "red"
        elif signals.get("green_light") and self.state in {"READY_TO_CROSS", "CROSSING"}:
            self.last_light_state = "green"
        signals["last_light_state"] = self.last_light_state

        self._last_signals = signals
        self._last_crosswalk_signal = crosswalk_signal
        self._last_walkway_signal = walkway_signal
        return self.snapshot(frame_id, current_time, events)

    def snapshot(
        self,
        frame_id: int = 0,
        now: float | None = None,
        active_events: Iterable[SemanticEvent] | None = None,
    ) -> FusionStateSnapshot:
        current_time = time.time() if now is None else float(now)
        events = list(active_events or [])
        state_age = 0.0
        if self.state_since is not None:
            state_age = max(0.0, current_time - self.state_since)
        return FusionStateSnapshot(
            frame_id=frame_id,
            timestamp=current_time,
            state=self.state,
            reason=self.reason,
            state_age_sec=state_age,
            active_events=events,
            attributes={
                "last_transition": self.transitions[-1].to_dict() if self.transitions else None,
                "transition_count": len(self.transitions),
                "signals": self._last_signals,
                "crosswalk_signal": self._last_crosswalk_signal,
                "walkway_signal": self._last_walkway_signal,
            },
        )

    def transition_log(self) -> list[dict[str, Any]]:
        return [transition.to_dict() for transition in self.transitions]

    def reset(self) -> None:
        self.state = _canonical_state(self.config.initial_state)
        self.previous_state = self.state
        self.state_since = None
        self.last_state_change = 0.0
        self.reason = "reset"
        self.transitions.clear()
        self.last_crosswalk_time = None
        self.crosswalk_confirm_count = 0
        self.green_first_seen_time = None
        self.green_confirm_count = 0
        self.last_light_state = None
        self.last_red_light_time = None
        self.last_walkway_time = None
        self.last_walkway_value = "unknown"
        self.walkway_false_since = None
        self._last_signals = {}
        self._last_crosswalk_signal = {}
        self._last_walkway_signal = {}

    def _build_signals(
        self,
        events: list[SemanticEvent],
        now: float,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        event_types = {event.event_type for event in events}
        crosswalk_signal = self._update_crosswalk_signal(events, now)
        walkway_signal = self._update_walkway_signal(events, now)

        red_light_raw = self._has_current_event(events, RED_EVENTS, now)
        green_light = self._has_current_event(events, GREEN_EVENTS, now)
        green_light_active = bool(event_types & GREEN_EVENTS)
        signal_unknown = self._has_current_event(events, UNKNOWN_SIGNAL_EVENTS, now)
        crosswalk_ahead = bool(crosswalk_signal.get("active"))
        crosswalk_at_feet = bool(crosswalk_signal.get("at_feet"))

        if green_light and crosswalk_ahead:
            if self.green_first_seen_time is None:
                self.green_first_seen_time = now
                self.green_confirm_count = 1
            else:
                self.green_confirm_count += 1
        else:
            self.green_first_seen_time = None
            self.green_confirm_count = 0
        green_age = 0.0 if self.green_first_seen_time is None else max(0.0, now - self.green_first_seen_time)
        red_observed_age = _latest_event_age(events, RED_LIGHT_EVENTS, now)
        stale_red_shadowed_by_confirmed_green = bool(
            red_light_raw
            and (green_light or (self.state in {"READY_TO_CROSS", "CROSSING"} and green_light_active))
            and (
                self.green_confirm_count >= max(1, int(self.config.red_to_green_confirm_count))
                or self.state in {"READY_TO_CROSS", "CROSSING"}
            )
        )
        red_light = bool(red_light_raw and not stale_red_shadowed_by_confirmed_green)
        if red_light:
            self.last_red_light_time = now
        red_light_age = None if self.last_red_light_time is None else max(0.0, now - self.last_red_light_time)
        red_light_recent = red_light_age is not None and red_light_age <= self.config.red_light_grace_sec
        red_light_grace_hold = bool(
            crosswalk_ahead
            and not red_light
            and not green_light
            and self.last_light_state == "red"
            and red_light_recent
        )
        red_to_green = bool(green_light and self.last_light_state == "red")
        signal_conflict = bool(
            (signal_unknown and crosswalk_ahead)
            or (red_light and green_light and not self.config.red_over_green)
        )

        signals: dict[str, Any] = {
            "red_light": bool(red_light),
            "red_light_raw": bool(red_light_raw),
            "green_light": bool(green_light),
            "green_light_active": bool(green_light_active),
            "green_candidate": bool(green_light and not red_to_green),
            "red_to_green": red_to_green,
            "signal_known": bool(red_light or green_light or red_light_grace_hold),
            "signal_conflict": signal_conflict,
            "signal_unknown": bool(signal_unknown),
            "stale_red_shadowed_by_confirmed_green": stale_red_shadowed_by_confirmed_green,
            "red_observed_age_sec": red_observed_age,
            "red_light_recent": bool(red_light_recent),
            "red_light_grace_hold": bool(red_light_grace_hold),
            "last_red_light_time": self.last_red_light_time,
            "red_light_age_sec": red_light_age,
            "crosswalk_ahead": crosswalk_ahead,
            "crosswalk_current": bool(crosswalk_signal.get("current")),
            "crosswalk_at_feet": crosswalk_at_feet,
            "crosswalk_confirm_count": int(crosswalk_signal.get("confirm_count") or 0),
            "green_first_seen_time": self.green_first_seen_time,
            "green_age_sec": green_age,
            "green_confirm_count": int(self.green_confirm_count),
            "last_light_state": self.last_light_state,
            "on_walkway": walkway_signal.get("value"),
            "walkway_confidence": walkway_signal.get("confidence"),
            "walkway_missing_duration": walkway_signal.get("missing_duration_sec"),
            "event_types": sorted(event_types),
            **self._build_object_signals(events),
        }
        return signals, crosswalk_signal, walkway_signal

    def _decide_state(
        self,
        signals: dict[str, Any],
        walkway_signal: dict[str, Any],
        state_time: float,
    ) -> tuple[str, str]:
        crosswalk = bool(signals.get("crosswalk_ahead"))
        red = bool(signals.get("red_light"))
        green = bool(signals.get("green_light"))
        conflict = bool(signals.get("signal_conflict"))
        walkway_value = str(walkway_signal.get("value") or "unknown")
        walkway_false_long = (
            walkway_value == "false"
            and float(walkway_signal.get("missing_duration_sec") or 0.0) >= self.config.walkway_missing_sec
        )
        walkway_true = walkway_value == "true"
        state = _canonical_state(self.state)
        state_age = 0.0 if self.state_since is None else max(0.0, state_time - self.state_since)

        if state == "CROSSING":
            if state_age >= self.config.crossing_min_hold_sec and not crosswalk and walkway_true:
                return "CRUISE", "crossing_finished_walkway_recovered"
            if not crosswalk and walkway_value == "unknown":
                return "CAUTION", "crossing_context_unclear"
            return "CROSSING", "continue_crossing"
        if red:
            return "WAIT_RED_LIGHT", "red_light"
        if state == "READY_TO_CROSS":
            if bool(signals.get("urgent_obstacle_ahead")) or bool(signals.get("urgent_person_ahead")):
                return "READY_TO_CROSS", "ready_blocked_by_near_risk"
            if state_age >= self.config.ready_to_cross_hold_sec and crosswalk:
                return "CROSSING", "ready_hold_elapsed"
            if not crosswalk and walkway_true:
                return "CRUISE", "ready_but_left_intersection"
            if not crosswalk:
                return "CAUTION", "ready_context_lost"
            return "READY_TO_CROSS", "ready_hold"
        if conflict:
            return "CAUTION", "signal_conflict_or_ambiguous"
        if green and crosswalk:
            return self._green_target(signals)
        if crosswalk and bool(signals.get("red_light_grace_hold")):
            return "WAIT_RED_LIGHT", "red_light_grace_hold"

        if state == "INIT":
            return "CRUISE", "init_to_cruise"
        if state == "CRUISE":
            if crosswalk:
                return "APPROACH_CROSSWALK", "crosswalk_confirmed"
            if walkway_false_long:
                return "CAUTION", "walkway_missing"
            return "CRUISE", "cruise"
        if state == "APPROACH_CROSSWALK":
            if crosswalk:
                return "APPROACH_CROSSWALK", "crosswalk_context"
            if walkway_true:
                return "CRUISE", "crosswalk_lost_walkway_recovered"
            if walkway_false_long:
                return "CAUTION", "walkway_missing_near_intersection"
            return "APPROACH_CROSSWALK", "intersection_context_hold"
        if state == "WAIT_RED_LIGHT":
            if crosswalk:
                return "CAUTION", "red_lost_without_green"
            if walkway_true:
                return "CRUISE", "left_intersection"
            return "CAUTION", "red_lost_unclear"
        if state == "CAUTION":
            if crosswalk:
                return "APPROACH_CROSSWALK", "crosswalk_context_recovered"
            if walkway_true:
                return "CRUISE", "walkway_recovered"
            return "CAUTION", "caution_hold"
        if state == "RECOVER":
            return "CRUISE", "legacy_recover_exit"
        if state == "AVOID_OBSTACLE":
            return "CAUTION", "legacy_avoid_exit"
        return "CRUISE", "fallback"

    def _green_target(self, signals: dict[str, Any]) -> tuple[str, str]:
        if bool(signals.get("red_to_green")):
            if bool(signals.get("crosswalk_at_feet")):
                return "READY_TO_CROSS", "red_to_green"
            return "APPROACH_CROSSWALK", "red_to_green_wait_until_crosswalk"
        if not self.config.allow_direct_green_crossing:
            return "APPROACH_CROSSWALK", "direct_green_wait_for_red_to_green"
        green_age = float(signals.get("green_age_sec") or 0.0)
        if green_age > self.config.max_direct_green_age_sec and not bool(signals.get("crosswalk_at_feet")):
            return "CAUTION", "direct_green_too_old"
        confirm_required = (
            self.config.green_confirm_required_at_feet
            if bool(signals.get("crosswalk_at_feet"))
            else self.config.green_confirm_required
        )
        confirm_required = max(1, int(confirm_required))
        if int(signals.get("green_confirm_count") or 0) >= confirm_required and (
            bool(signals.get("crosswalk_at_feet")) or green_age <= self.config.max_direct_green_age_sec
        ):
            if confirm_required <= 1:
                return "READY_TO_CROSS", "direct_green_at_feet"
            return "READY_TO_CROSS", "direct_green_confirmed"
        return "APPROACH_CROSSWALK", "green_candidate_confirming"

    def _update_crosswalk_signal(self, events: list[SemanticEvent], now: float) -> dict[str, Any]:
        candidates = [event for event in events if event.event_type in CROSSWALK_EVENTS]
        observed_times = [_event_observed_at(event, now) for event in candidates]
        latest_observed = max(observed_times) if observed_times else None
        current = latest_observed is not None and (
            self.last_crosswalk_time is None or latest_observed > self.last_crosswalk_time + 1e-6
        )
        if current:
            self.last_crosswalk_time = latest_observed
            self.crosswalk_confirm_count += 1
        elif self.last_crosswalk_time is None or now - self.last_crosswalk_time > self.config.fusion_crosswalk_ttl_sec:
            self.crosswalk_confirm_count = 0

        age = None if self.last_crosswalk_time is None else max(0.0, now - self.last_crosswalk_time)
        active = bool(current or (age is not None and age <= self.config.fusion_crosswalk_ttl_sec))
        current_candidates = [
            event
            for event in candidates
            if latest_observed is not None and abs(_event_observed_at(event, now) - latest_observed) <= 1e-6
        ]
        best_event = max(current_candidates or candidates, key=_event_score, default=None)
        at_feet = any(_crosswalk_event_at_feet(event, self.config.crosswalk_at_feet_y2) for event in current_candidates)
        coverage = max((_event_path_coverage(event) for event in current_candidates), default=0.0)
        if coverage >= 0.10:
            at_feet = True
        return {
            "current": bool(current),
            "active": bool(active),
            "age_sec": age,
            "confirm_count": int(self.crosswalk_confirm_count),
            "at_feet": bool(at_feet),
            "coverage": float(coverage),
            "best_event": _compact_event(best_event),
            "latest_observed_at": latest_observed,
        }

    def _update_walkway_signal(self, events: list[SemanticEvent], now: float) -> dict[str, Any]:
        candidates: list[tuple[float, int, str, SemanticEvent]] = []
        for event in events:
            if event.event_type in WALKWAY_TRUE_EVENTS:
                candidates.append((_event_observed_at(event, now), 1, "true", event))
            elif event.event_type in WALKWAY_FALSE_EVENTS:
                candidates.append((_event_observed_at(event, now), 2, "false", event))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        latest = candidates[0] if candidates else None
        if latest is not None:
            observed_at, _, value, _ = latest
            if self.last_walkway_time is None or observed_at > self.last_walkway_time + 1e-6:
                self.last_walkway_time = observed_at
                self.last_walkway_value = value

        age = None if self.last_walkway_time is None else max(0.0, now - self.last_walkway_time)
        if age is None:
            value = "unknown"
            reason = "no_road_event"
        elif age > self.config.walkway_stale_sec:
            value = "unknown"
            reason = "road_event_stale"
        else:
            value = self.last_walkway_value
            reason = "fresh_or_recent"

        if value == "false":
            if self.walkway_false_since is None:
                self.walkway_false_since = now
            missing_duration = max(0.0, now - self.walkway_false_since)
        else:
            self.walkway_false_since = None
            missing_duration = 0.0

        latest_event = latest[3] if latest is not None else None
        confidence = float(latest_event.confidence) if latest_event is not None else 0.0
        if latest_event is not None:
            confidence = max(confidence, _event_path_coverage(latest_event))
        return {
            "value": value,
            "confidence": confidence,
            "age_sec": age,
            "available": latest is not None,
            "reason": reason,
            "missing_duration_sec": missing_duration,
            "latest_event": _compact_event(latest_event),
        }

    def _build_object_signals(self, events: list[SemanticEvent]) -> dict[str, Any]:
        by_type = {event.event_type: event for event in events}
        near_person = by_type.get("PersonAheadInPath")
        urgent_person = by_type.get("PersonNearInPath")
        near_obstacle = by_type.get("ObstacleAheadInPath")
        urgent_obstacle = by_type.get("ObstacleNearInPath")
        return {
            "front_person_count": int(bool(near_person or urgent_person)),
            "front_obstacle_count": int(bool(near_obstacle or urgent_obstacle)),
            "near_person_ahead": bool(near_person or urgent_person),
            "urgent_person_ahead": bool(urgent_person),
            "person_crowd_ahead": False,
            "near_obstacle_ahead": bool(near_obstacle or urgent_obstacle),
            "urgent_obstacle_ahead": bool(urgent_obstacle),
            "obstacle_crowd_ahead": False,
            "tree_near_in_path": False,
            "tree_far_or_side": "RoadsideTreesNearby" in by_type,
            "stairs_ahead": "StairsAhead" in by_type,
            "best": {
                "near_person": _compact_event(near_person),
                "urgent_person": _compact_event(urgent_person),
                "near_obstacle": _compact_event(near_obstacle),
                "urgent_obstacle": _compact_event(urgent_obstacle),
                "tree_near": None,
                "tree_far_or_side": _compact_event(by_type.get("RoadsideTreesNearby")),
                "stairs": _compact_event(by_type.get("StairsAhead")),
            },
        }

    def _has_current_event(self, events: list[SemanticEvent], event_types: set[str], now: float) -> bool:
        return any(
            event.event_type in event_types
            and now - _event_observed_at(event, now) <= self.config.signal_current_sec
            for event in events
        )

    def _transition(self, next_state: str, reason: str, events: list[SemanticEvent], now: float) -> None:
        next_state = _canonical_state(next_state)
        if next_state not in FUSION_STATES:
            raise ValueError(f"invalid next state: {next_state}")
        if next_state == self.state:
            self.reason = reason
            return
        transition = StateTransition(
            timestamp=now,
            state_before=self.state,
            state_after=next_state,
            reason=reason,
            trigger_events=sorted(event.event_type for event in events),
        )
        self.transitions.append(transition)
        self.previous_state = self.state
        self.state = next_state
        self.state_since = now
        self.last_state_change = now
        self.reason = reason


def _canonical_state(state: str) -> str:
    return "WAIT_RED_LIGHT" if state == "WAIT_SIGNAL" else str(state)


def _event_observed_at(event: SemanticEvent, now: float) -> float:
    attrs = event.attributes or {}
    adaptive = attrs.get("adaptive_confirmation")
    if isinstance(adaptive, dict):
        observed_at = _safe_float(adaptive.get("observed_at"))
        if observed_at is not None:
            return observed_at
    observed_at = _safe_float(attrs.get("object_last_seen_time"))
    if observed_at is not None:
        return observed_at
    return float(getattr(event, "created_at", now))


def _latest_event_age(events: list[SemanticEvent], event_types: set[str], now: float) -> float | None:
    observed = [
        _event_observed_at(event, now)
        for event in events
        if event.event_type in event_types
    ]
    if not observed:
        return None
    return max(0.0, float(now) - max(observed))


def _crosswalk_event_at_feet(event: SemanticEvent, min_y2: float) -> bool:
    if event.event_type in AT_FEET_EVENTS:
        return True
    region = event.region
    if region.y_zone == "near":
        return True
    return _event_path_coverage(event) >= 0.10


def _event_path_coverage(event: SemanticEvent) -> float:
    region = event.region
    attrs = region.attributes or {}
    return max(
        _safe_float(attrs.get("effective_path_coverage_ratio")) or 0.0,
        _safe_float(attrs.get("path_coverage_ratio")) or 0.0,
    )


def _event_score(event: SemanticEvent | None) -> float:
    if event is None:
        return 0.0
    return (
        float(event.confidence)
        + float(event.region.box_area_ratio or 0.0)
        + float(event.region.path_overlap_ratio or 0.0)
        + _event_path_coverage(event)
    )


def _compact_event(event: SemanticEvent | None) -> dict[str, Any] | None:
    if event is None:
        return None
    attrs = event.attributes or {}
    return {
        "event_type": event.event_type,
        "severity": event.severity,
        "confidence": float(event.confidence),
        "sources": list(event.sources),
        "observed_at": _event_observed_at(event, event.created_at),
        "region": event.region.to_dict(),
        "message_hint": event.message_hint,
        "object_id": attrs.get("object_id"),
        "object_class": attrs.get("object_class"),
    }


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
