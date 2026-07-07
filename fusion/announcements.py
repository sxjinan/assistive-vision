from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AnnouncementConfig:
    enabled: bool = True
    global_min_gap_sec: float = 1.5
    interrupt_min_gap_sec: float = 0.8
    interrupt_priority_margin: int = 20
    critical_repeat_cooldown_sec: float = 8.0
    action_repeat_cooldown_sec: float = 30.0
    warning_repeat_cooldown_sec: float = 8.0
    info_repeat_cooldown_sec: float = 16.0
    low_value_repeat_cooldown_sec: float = 25.0
    ambient_repeat_cooldown_sec: float = 300.0
    walkway_confirm_repeat_cooldown_sec: float = 90.0
    post_crossing_signal_suppress_sec: float = 8.0
    post_action_low_priority_suppress_sec: float = 3.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AnnouncementConfig":
        if not data:
            return cls()
        known = {field for field in cls.__dataclass_fields__}
        values = {key: value for key, value in data.items() if key in known}
        return cls(**values)


@dataclass
class AnnouncementCandidate:
    key: str
    text: str
    priority: int
    category: str
    source: str
    reason: str
    prompt_keys: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class AnnouncementDecision:
    timestamp: float
    state: str
    previous_state: str | None
    candidate: str
    candidate_key: str
    candidate_priority: int
    candidate_category: str
    candidate_source: str
    spoken: str
    spoken_key: str
    spoken_prompt_keys: tuple[str, ...]
    reason: str
    suppressed_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "announcement": self.spoken,
            "spoken_announcement": self.spoken,
            "spoken_announcement_key": self.spoken_key,
            "spoken_prompt_keys": list(self.spoken_prompt_keys),
            "announcement_candidate": self.candidate,
            "announcement_candidate_key": self.candidate_key,
            "announcement_priority": self.candidate_priority,
            "announcement_category": self.candidate_category,
            "announcement_source": self.candidate_source,
            "announcement_reason": self.reason,
            "announcement_suppressed_reason": self.suppressed_reason,
            "announcement_previous_state": self.previous_state,
        }


class AnnouncementManager:
    """Turns per-frame semantic events into a sparse, user-facing speech stream."""

    def __init__(self, config: AnnouncementConfig | None = None):
        self.config = config or AnnouncementConfig()
        self.previous_state: str | None = None
        self.last_spoken_at: float | None = None
        self.last_spoken_key: str = ""
        self.last_spoken_priority: int = 0
        self.last_spoken_by_key: dict[str, float] = {}
        self.last_crossing_exit_at: float | None = None

    def update(self, state: str, events: list[dict[str, Any]], now: float) -> AnnouncementDecision:
        previous_state = self.previous_state
        now = float(now)
        if previous_state == "CROSSING" and state != "CROSSING":
            self.last_crossing_exit_at = now
        candidate = self._select_candidate(state, previous_state, events)
        spoken = ""
        spoken_key = ""
        spoken_prompt_keys: tuple[str, ...] = ()
        reason = "no_candidate"
        suppressed_reason = ""

        if candidate is not None:
            reason = candidate.reason
            suppressed_reason = self._suppression_reason(candidate, now, state, previous_state)
            if self.config.enabled and not suppressed_reason:
                spoken = candidate.text
                spoken_key = candidate.key
                spoken_prompt_keys = candidate.prompt_keys or (candidate.key,)
                self.last_spoken_at = now
                self.last_spoken_key = candidate.key
                self.last_spoken_priority = int(candidate.priority)
                self.last_spoken_by_key[candidate.key] = now

        self.previous_state = state
        return AnnouncementDecision(
            timestamp=now,
            state=state,
            previous_state=previous_state,
            candidate=candidate.text if candidate else "",
            candidate_key=candidate.key if candidate else "",
            candidate_priority=candidate.priority if candidate else 0,
            candidate_category=candidate.category if candidate else "",
            candidate_source=candidate.source if candidate else "",
            spoken=spoken,
            spoken_key=spoken_key,
            spoken_prompt_keys=spoken_prompt_keys,
            reason=reason,
            suppressed_reason=suppressed_reason,
        )

    def _select_candidate(
        self,
        state: str,
        previous_state: str | None,
        events: list[dict[str, Any]],
    ) -> AnnouncementCandidate | None:
        event_types = {str(event.get("event_type") or "") for event in events}
        candidates: list[AnnouncementCandidate] = []

        state_candidate = _state_transition_candidate(state, previous_state, events, event_types)
        if state_candidate is not None:
            candidates.append(state_candidate)

        candidates.extend(_event_candidates(events, event_types, state))
        if not candidates and state == "CRUISE" and previous_state in {None, "INIT", "CAUTION", "APPROACH_CROSSWALK"}:
            candidates.append(
                AnnouncementCandidate(
                    key="cruise_clear",
                    text="沿人行道继续直行",
                    priority=18,
                    category="low_value",
                    source="state",
                    reason="state_background",
                )
            )
        if not candidates and state == "CRUISE" and event_types & {"WalkwayAvailable", "PathLikelyClear"}:
            candidates.append(
                AnnouncementCandidate(
                    key="walkway_confirm",
                    text="当前在人行道上，请继续前行",
                    priority=14,
                    category="confirm",
                    source="event",
                    reason="walkway_background_confirm",
                )
            )

        if not candidates:
            return None
        return max(candidates, key=lambda item: (item.priority, _source_rank(item.source)))

    def _suppression_reason(
        self,
        candidate: AnnouncementCandidate,
        now: float,
        state: str,
        previous_state: str | None,
    ) -> str:
        if not self.config.enabled:
            return "disabled"
        if _is_mandatory_red_to_green_candidate(candidate, state, previous_state):
            return ""
        now = float(now)
        if self._post_crossing_signal_suppressed(candidate, now):
            return "post_crossing_signal_guard"
        if self._post_action_low_priority_suppressed(candidate, now):
            return "post_action_low_priority_guard"
        if candidate.category == "confirm" and self.last_spoken_at is not None:
            if now - self.last_spoken_at < self.config.walkway_confirm_repeat_cooldown_sec:
                return "confirm_cooldown"
        last_key_at = self.last_spoken_by_key.get(candidate.key)
        if last_key_at is not None and now - last_key_at < self._repeat_cooldown(candidate):
            return "repeat_cooldown"
        if self.last_spoken_at is None:
            return ""

        elapsed = now - self.last_spoken_at
        min_gap = self._min_gap(candidate)
        can_interrupt = (
            candidate.priority >= self.last_spoken_priority + self.config.interrupt_priority_margin
            and elapsed >= self.config.interrupt_min_gap_sec
        )
        if elapsed < min_gap and not can_interrupt:
            return "global_cooldown"
        return ""

    def _min_gap(self, candidate: AnnouncementCandidate) -> float:
        if candidate.priority >= 90:
            return min(self.config.global_min_gap_sec, 1.0)
        if candidate.priority >= 75:
            return min(self.config.global_min_gap_sec, 1.2)
        if candidate.category == "low_value":
            return max(self.config.global_min_gap_sec, 3.0)
        if candidate.category == "ambient":
            return max(self.config.global_min_gap_sec, 3.0)
        return self.config.global_min_gap_sec

    def _repeat_cooldown(self, candidate: AnnouncementCandidate) -> float:
        if candidate.category == "critical":
            return self.config.critical_repeat_cooldown_sec
        if candidate.category == "action":
            return self.config.action_repeat_cooldown_sec
        if candidate.category == "warning":
            return self.config.warning_repeat_cooldown_sec
        if candidate.category == "low_value":
            return self.config.low_value_repeat_cooldown_sec
        if candidate.category == "ambient":
            return self.config.ambient_repeat_cooldown_sec
        if candidate.category == "confirm":
            return self.config.walkway_confirm_repeat_cooldown_sec
        return self.config.info_repeat_cooldown_sec

    def _post_crossing_signal_suppressed(self, candidate: AnnouncementCandidate, now: float) -> bool:
        if self.last_crossing_exit_at is None:
            return False
        if now - self.last_crossing_exit_at > self.config.post_crossing_signal_suppress_sec:
            return False
        return _is_crosswalk_entry_signal_candidate(candidate.key)

    def _post_action_low_priority_suppressed(self, candidate: AnnouncementCandidate, now: float) -> bool:
        if self.last_spoken_key != "crossing_permitted" or self.last_spoken_at is None:
            return False
        if now - self.last_spoken_at > self.config.post_action_low_priority_suppress_sec:
            return False
        return candidate.category in {"info", "low_value", "ambient", "confirm"}


def _state_transition_candidate(
    state: str,
    previous_state: str | None,
    events: list[dict[str, Any]],
    event_types: set[str],
) -> AnnouncementCandidate | None:
    if previous_state == state:
        return None
    if state in {"WAIT_SIGNAL", "WAIT_RED_LIGHT"}:
        return _red_signal_candidate(events, event_types, state, source="state", reason="state_transition")
    if state == "READY_TO_CROSS":
        if event_types & {"ObstacleNearInPath", "PersonNearInPath"}:
            return AnnouncementCandidate(
                "green_near_risk",
                "绿灯已亮，但正前方近处有行人或障碍物，请先停下确认",
                97,
                "critical",
                "state",
                "state_transition",
            )
        return AnnouncementCandidate("crossing_permitted", "绿灯，可以通行，请沿斑马线直行，注意车辆声音", 90, "action", "state", "state_transition")
    if state == "APPROACH_CROSSWALK":
        return _approach_crosswalk_candidate(event_types, source="state", reason="state_transition", events=events)
    if state == "CAUTION":
        if event_types & {"RoadAreaAhead", "PathUnclear"}:
            if _road_area_clear_passable(events, event_types):
                return AnnouncementCandidate(
                    "road_area_clear_pass",
                    "前方短距离经过车行区域，前方仍有人行区域，可以放慢脚步通过，注意车辆声音",
                    74,
                    "warning",
                    "state",
                    "state_transition",
                )
            return AnnouncementCandidate("road_risk", "前方接近车行区域，请放慢脚步，停下确认方向", 72, "warning", "state", "state_transition")
        if event_types & {"ObstacleAheadInPath", "PersonAheadInPath"}:
            return AnnouncementCandidate("caution", "正前方有行人或障碍物，请放慢脚步", 72, "warning", "state", "state_transition")
        return AnnouncementCandidate("caution", "前方环境不明确，请放慢脚步，必要时停下", 68, "warning", "state", "state_transition")
    if state == "AVOID_OBSTACLE":
        return AnnouncementCandidate("avoid_obstacle", "正前方有障碍物，请停下或向侧方避让", 92, "critical", "state", "state_transition")
    if state == "CROSSING":
        return AnnouncementCandidate("crossing_started", "开始过马路，请沿斑马线直行，注意车辆声音", 66, "warning", "state", "state_transition")
    return None


def _is_mandatory_red_to_green_candidate(
    candidate: AnnouncementCandidate,
    state: str,
    previous_state: str | None,
) -> bool:
    if state != "READY_TO_CROSS":
        return False
    if previous_state not in {"WAIT_SIGNAL", "WAIT_RED_LIGHT"}:
        return False
    if candidate.source != "state" or candidate.reason != "state_transition":
        return False
    return candidate.key in {"crossing_permitted", "green_near_risk"}


def _event_candidates(events: list[dict[str, Any]], event_types: set[str], state: str) -> list[AnnouncementCandidate]:
    candidates: list[AnnouncementCandidate] = []
    red_active = bool(event_types & {"WaitAtCrosswalk", "PedestrianRedLight"})
    green_active = bool(event_types & {"PedestrianGreenLight", "CrossingPermittedCandidate"})
    stale_red_shadowed_by_crossing = state in {"READY_TO_CROSS", "CROSSING"} and green_active
    effective_red_active = red_active and not stale_red_shadowed_by_crossing
    in_crossing_flow = state in {"READY_TO_CROSS", "CROSSING"}
    signal_unknown = "SignalUnknown" in event_types
    crossing_permitted = state == "READY_TO_CROSS"
    green_visible = bool(event_types & {"PedestrianGreenLight", "CrossingPermittedCandidate"})
    signal_known = bool(effective_red_active or crossing_permitted or green_visible)

    if state in {"WAIT_SIGNAL", "WAIT_RED_LIGHT"} and green_visible and red_active:
        candidates.append(_green_confirming_after_red_candidate(event_types))
        return candidates

    if effective_red_active or state in {"WAIT_SIGNAL", "WAIT_RED_LIGHT"}:
        candidates.append(_red_signal_candidate(events, event_types, state, source="event", reason="event_priority"))
        return candidates

    if green_visible and not crossing_permitted and state != "CROSSING" and event_types & {
        "IntersectionAhead",
        "CrosswalkAhead",
        "CrosswalkInPath",
        "CrosswalkNearSide",
        "UnsignalizedCrosswalk",
        "CrossingPermittedCandidate",
    }:
        candidates.append(_direct_green_wait_candidate(events, event_types, state, source="event", reason="event_priority"))

    approach_candidate = _approach_crosswalk_candidate(event_types, source="event", reason="event_priority", events=events) if state == "APPROACH_CROSSWALK" else None
    if approach_candidate is not None:
        candidates.append(approach_candidate)

    if "ObstacleNearInPath" in event_types:
        candidates.append(AnnouncementCandidate("obstacle_near", "正前方近处有障碍物，请停下或向侧方避让", 94, "critical", "event", "event_priority"))
    if "PersonNearInPath" in event_types:
        candidates.append(AnnouncementCandidate("person_near", "正前方近处有人，请放慢脚步，保持距离", 93, "critical", "event", "event_priority"))
    if "OffWalkwayRisk" in event_types:
        candidates.append(AnnouncementCandidate("off_walkway", "可能偏离人行区域，请停下，回到人行道方向", 91, "critical", "event", "event_priority"))

    if not signal_unknown and crossing_permitted and state != "CROSSING":
        candidates.append(AnnouncementCandidate("crossing_permitted", "绿灯，可以通行，请沿斑马线直行，注意车辆声音", 90, "action", "event", "event_priority"))
    if signal_unknown and not signal_known and not in_crossing_flow:
        candidates.append(AnnouncementCandidate("signal_unknown", "信号灯不明确，请停下等待，不要进入斑马线", 82, "warning", "event", "event_priority"))

    if "ObstacleAheadInPath" in event_types:
        candidates.append(AnnouncementCandidate("obstacle_ahead", "正前方有障碍物，请放慢脚步，必要时停下避让", 76, "warning", "event", "event_priority"))
    if "PersonAheadInPath" in event_types:
        if state in {"READY_TO_CROSS", "CROSSING"}:
            candidates.append(AnnouncementCandidate("person_ahead", "正前方有人，请放慢脚步，保持距离", 78, "warning", "event", "event_priority"))
        else:
            candidates.append(AnnouncementCandidate("person_ahead", "正前方有人，请放慢脚步，保持距离", 70, "warning", "event", "event_priority"))
    if "PathUnclear" in event_types:
        candidates.append(AnnouncementCandidate("road_risk", "前方人行区域不明确，请停下确认方向", 66, "warning", "event", "event_priority"))
    if "UnsignalizedCrosswalk" in event_types and not signal_known and not in_crossing_flow:
        candidates.append(AnnouncementCandidate("unsignalized_crosswalk", "斑马线前信号不明确，请停下等待，不要进入斑马线", 84, "warning", "event", "event_priority"))
    if "CrosswalkInPath" in event_types and not signal_known and not in_crossing_flow:
        candidates.append(AnnouncementCandidate("crosswalk_in_path", "已到斑马线前，请停下等待信号", 82, "warning", "event", "event_priority"))
    if "CrosswalkNearSide" in event_types and not signal_known and state not in {"READY_TO_CROSS", "CROSSING"}:
        side_key, side_phrase = _crosswalk_position(events)
        key = f"crosswalk_near_{side_key}" if side_key in {"left", "right"} else "crosswalk_near_side"
        guidance = _crosswalk_side_guidance(side_key, side_phrase)
        candidates.append(AnnouncementCandidate(key, f"{guidance}，请放慢脚步，靠近入口", 83, "warning", "event", "event_priority"))
    if "CrosswalkAhead" in event_types and not signal_known and state not in {"READY_TO_CROSS", "CROSSING"}:
        candidates.append(AnnouncementCandidate("crosswalk_ahead", "前方有斑马线，请放慢脚步，靠近入口", 80, "warning", "event", "event_priority"))
    if "IntersectionAhead" in event_types and not signal_known and state not in {"READY_TO_CROSS", "CROSSING"}:
        candidates.append(AnnouncementCandidate("intersection_ahead", "前方可能有路口，请放慢脚步，准备停下", 78, "warning", "event", "event_priority"))
    if "RoadAreaAhead" in event_types:
        if _road_area_clear_passable(events, event_types):
            candidates.append(
                AnnouncementCandidate(
                    "road_area_clear_pass",
                    "前方短距离经过车行区域，前方仍有人行区域，可以放慢脚步通过，注意车辆声音",
                    74,
                    "warning",
                    "event",
                    "event_priority",
                )
            )
        else:
            candidates.append(AnnouncementCandidate("road_risk", "前方接近车行区域，请放慢脚步，停下确认方向", 52, "warning", "event", "event_priority"))
    if "ObstacleClusterNearby" in event_types:
        key, text = _obstacle_cluster_guidance(events)
        candidates.append(AnnouncementCandidate(key, text, 64, "warning", "event", "event_priority"))
    if "ObstacleNearby" in event_types:
        candidates.append(_nearby_obstacle_candidate(events))
    if "PersonNearby" in event_types:
        priority = 60 if state in {"CRUISE", "READY_TO_CROSS", "CROSSING"} else 44
        candidates.append(AnnouncementCandidate("person_nearby", "附近有人，请放慢脚步，保持距离", priority, "info", "event", "event_priority"))
    if "RoadsideTreesNearby" in event_types:
        candidates.append(AnnouncementCandidate("roadside_trees", "道路两侧有行道树", 24, "ambient", "event", "event_priority"))
    return candidates


def _direct_green_wait_candidate(
    events: list[dict[str, Any]],
    event_types: set[str],
    state: str,
    source: str,
    reason: str,
) -> AnnouncementCandidate:
    if _red_signal_is_near_stop(events, event_types, state):
        return AnnouncementCandidate(
            "direct_green_wait_next_cycle",
            "前方路口绿灯，但无法确认剩余时间，请停下等待下一轮红转绿",
            89,
            "warning",
            source,
            reason,
        )
    return AnnouncementCandidate(
        "direct_green_wait_next_cycle",
        "前方路口绿灯，但无法确认剩余时间，请放慢脚步，靠近后等待下一轮红转绿",
        87,
        "warning",
        source,
        reason,
    )


def _green_confirming_after_red_candidate(event_types: set[str]) -> AnnouncementCandidate:
    if event_types & {"ObstacleNearInPath", "PersonNearInPath"}:
        return AnnouncementCandidate(
            "green_confirming_near_risk",
            "检测到绿灯，正在确认，正前方近处有行人或障碍物，请先停下确认",
            97,
            "critical",
            "event",
            "green_confirming_after_red",
        )
    return AnnouncementCandidate(
        "green_confirming_after_red",
        "检测到绿灯，正在确认，请继续等待",
        88,
        "warning",
        "event",
        "green_confirming_after_red",
    )


def _red_signal_candidate(
    events: list[dict[str, Any]],
    event_types: set[str],
    state: str,
    source: str,
    reason: str,
) -> AnnouncementCandidate:
    if _red_signal_is_near_stop(events, event_types, state):
        return _wait_signal_candidate(event_types, source=source, reason=reason, events=events)
    if event_types & {"ObstacleNearInPath", "PersonNearInPath"}:
        return AnnouncementCandidate(
            "red_light_ahead_near_risk",
            "正前方近处有行人或障碍物，请停下或避让，前方路口红灯",
            94,
            "critical",
            source,
            reason,
        )
    if event_types & {"ObstacleAheadInPath", "PersonAheadInPath"}:
        return AnnouncementCandidate(
            "red_light_ahead_path_risk",
            "正前方有行人或障碍物，请放慢脚步，前方路口红灯，准备停下",
            90,
            "action",
            source,
            reason,
        )
    if event_types & {"ObstacleNearby", "PersonNearby"}:
        return AnnouncementCandidate(
            "red_light_ahead_risk",
            "附近有行人或障碍物，请放慢脚步，前方路口红灯，准备停下",
            88,
            "warning",
            source,
            reason,
        )
    return AnnouncementCandidate("red_light_ahead", "前方路口红灯，请放慢脚步", 86, "warning", source, reason)


def _red_signal_is_near_stop(events: list[dict[str, Any]], event_types: set[str], state: str) -> bool:
    if "WaitAtCrosswalk" in event_types or "CrosswalkNearSide" in event_types:
        return True
    if state == "READY_TO_CROSS":
        return True
    return _any_event_region_is_near_stop(events, {"WaitAtCrosswalk", "CrosswalkNearSide", "CrosswalkInPath", "CrosswalkAhead"})


def _any_event_region_is_near_stop(events: list[dict[str, Any]], target_types: set[str]) -> bool:
    for event in events:
        if str(event.get("event_type") or "") not in target_types:
            continue
        if _region_is_near_stop(_event_region(event)):
            return True
    return False


def _event_region(event: dict[str, Any]) -> dict[str, Any]:
    region = event.get("region")
    if isinstance(region, dict):
        return region
    attributes = event.get("attributes")
    if isinstance(attributes, dict):
        object_region = attributes.get("object_region")
        if isinstance(object_region, dict):
            return object_region
    return {}


def _region_is_near_stop(region: dict[str, Any]) -> bool:
    if not region:
        return False
    y_zone = str(region.get("y_zone") or "")
    if y_zone == "near":
        return True
    bottom_center = region.get("bottom_center")
    if isinstance(bottom_center, (list, tuple)) and len(bottom_center) >= 2:
        try:
            if float(bottom_center[1]) >= 0.82:
                return True
        except (TypeError, ValueError):
            pass
    try:
        path_overlap = float(region.get("path_overlap_ratio") or 0.0)
    except (TypeError, ValueError):
        path_overlap = 0.0
    return bool(region.get("in_path") and y_zone == "mid" and path_overlap >= 0.35)


def _wait_signal_candidate(
    event_types: set[str],
    source: str,
    reason: str,
    events: list[dict[str, Any]] | None = None,
) -> AnnouncementCandidate:
    side_key, side_phrase = _crosswalk_position(events or [])
    if side_key in {"left", "right"}:
        key = f"wait_red_{side_key}_crosswalk"
        guidance = _crosswalk_side_guidance(side_key, side_phrase)
        if event_types & {"ObstacleNearInPath", "PersonNearInPath"}:
            return AnnouncementCandidate(key, f"红灯，请停下等待，{guidance}，正前方有行人或障碍物", 97, "critical", source, reason)
        if "ObstacleClusterNearby" in event_types:
            return AnnouncementCandidate(key, f"红灯，请停下等待，{guidance}，附近障碍物较多", 96, "critical", source, reason)
        if event_types & {"ObstacleAheadInPath", "PersonAheadInPath", "ObstacleNearby", "PersonNearby"}:
            return AnnouncementCandidate(key, f"红灯，请停下等待，{guidance}，附近有行人或障碍物", 96, "critical", source, reason)
        return AnnouncementCandidate(key, f"红灯，请停下等待，{guidance}", 96, "critical", source, reason)
    if event_types & {"ObstacleNearInPath", "PersonNearInPath"}:
        return AnnouncementCandidate("wait_red_near_risk", "红灯，请停下等待，正前方有行人或障碍物", 97, "critical", source, reason)
    if "ObstacleClusterNearby" in event_types:
        return AnnouncementCandidate("wait_red", "红灯，请停下等待，附近障碍物较多", 96, "critical", source, reason)
    if event_types & {"ObstacleAheadInPath", "PersonAheadInPath", "ObstacleNearby", "PersonNearby"}:
        return AnnouncementCandidate("wait_red", "红灯，请停下等待，附近有行人或障碍物", 96, "critical", source, reason)
    return AnnouncementCandidate("wait_red", "红灯，请停下等待", 96, "critical", source, reason)


def _approach_crosswalk_candidate(
    event_types: set[str],
    source: str,
    reason: str,
    events: list[dict[str, Any]] | None = None,
) -> AnnouncementCandidate | None:
    if not event_types & {"IntersectionAhead", "CrosswalkAhead", "CrosswalkInPath", "UnsignalizedCrosswalk"}:
        return None

    if "UnsignalizedCrosswalk" in event_types:
        key = "unsignalized_crosswalk"
        prefix = "前方斑马线信号不明确"
        base_text = "斑马线前信号不明确，请停下等待，不要进入斑马线"
        base_priority = 86
    elif event_types & {"CrosswalkInPath", "CrosswalkAhead"}:
        key = "crosswalk_ahead"
        prefix = "前方有斑马线"
        base_text = "前方有斑马线，请放慢脚步，靠近入口"
        base_priority = 84
    else:
        key = "intersection_ahead"
        prefix = "前方可能有路口"
        base_text = "前方可能有路口，请放慢脚步，准备停下"
        base_priority = 82

    if event_types & {"ObstacleNearInPath", "PersonNearInPath"}:
        return AnnouncementCandidate(
            f"{key}_near_risk",
            f"{prefix}，正前方有行人或障碍物，请停下避让",
            95,
            "critical",
            source,
            reason,
        )
    if "ObstacleClusterNearby" in event_types:
        cluster_key, cluster_text = _obstacle_cluster_guidance(events or [])
        return AnnouncementCandidate(
            f"{key}_{cluster_key}",
            f"{prefix}，{cluster_text}",
            88,
            "warning",
            source,
            reason,
            prompt_keys=(key, cluster_key),
        )
    if event_types & {"ObstacleAheadInPath", "PersonAheadInPath"}:
        return AnnouncementCandidate(
            key,
            f"{prefix}，正前方有行人或障碍物，请放慢脚步",
            86,
            "warning",
            source,
            reason,
        )
    if event_types & {"ObstacleNearby", "PersonNearby"}:
        return AnnouncementCandidate(
            key,
            f"{prefix}，附近有行人或障碍物，请放慢脚步",
            84,
            "warning",
            source,
            reason,
        )
    return AnnouncementCandidate(key, base_text, base_priority, "warning", source, reason)


def _crosswalk_position(events: list[dict[str, Any]]) -> tuple[str, str]:
    crosswalk_event_types = {
        "WaitAtCrosswalk",
        "CrosswalkNearSide",
        "CrosswalkInPath",
        "CrosswalkAhead",
        "UnsignalizedCrosswalk",
        "CrossingPermittedCandidate",
    }
    if any(_event_is_front_crosswalk(event) for event in events if str(event.get("event_type") or "") in crosswalk_event_types):
        return "front", "前方"

    best_event: dict[str, Any] | None = None
    best_score = -1.0
    event_rank = {
        "WaitAtCrosswalk": 5.0,
        "CrosswalkNearSide": 4.0,
        "CrosswalkInPath": 3.0,
        "CrosswalkAhead": 2.0,
        "UnsignalizedCrosswalk": 1.0,
        "CrossingPermittedCandidate": 1.0,
    }
    for event in events:
        event_type = str(event.get("event_type") or "")
        if event_type not in event_rank:
            continue
        region = _event_region(event)
        score = event_rank[event_type]
        y_zone = str(region.get("y_zone") or "")
        if y_zone == "near":
            score += 2.0
        elif y_zone == "mid":
            score += 1.0
        try:
            score += min(float(region.get("box_area_ratio") or 0.0), 1.0)
        except (TypeError, ValueError):
            pass
        if score > best_score:
            best_score = score
            best_event = event

    region = _event_region(best_event or {})
    x_zone = str(region.get("x_zone") or "")
    if x_zone == "left":
        return "left", "左前方"
    if x_zone == "right":
        return "right", "右前方"
    return "front", "前方"


def _event_is_front_crosswalk(event: dict[str, Any]) -> bool:
    region = _event_region(event)
    if not region:
        return False
    if region.get("in_path") or region.get("high_path_overlap") or region.get("crossing_candidate"):
        return True
    large_forward_span = _event_bbox_is_large_forward_span(event, region)
    if not _region_crosswalk_is_close_enough(region) and not large_forward_span:
        return False
    if large_forward_span:
        return True
    if str(region.get("x_zone") or "") in {"center", "middle"}:
        return True
    if _region_overlap_value(region) >= 0.08:
        return True
    if _region_path_coverage_value(region) >= 0.04:
        return True
    return _event_bbox_spans_forward_band(event, region)


def _region_crosswalk_is_close_enough(region: dict[str, Any]) -> bool:
    y_zone = str(region.get("y_zone") or "")
    if y_zone in {"mid", "near"}:
        return True
    bottom_center = region.get("bottom_center")
    if not isinstance(bottom_center, (list, tuple)) or len(bottom_center) < 2:
        return False
    attrs = region.get("attributes")
    if not isinstance(attrs, dict):
        attrs = {}
    image_height = _safe_float(attrs.get("image_height"))
    if image_height <= 0:
        return False
    return _safe_float(bottom_center[1]) / image_height >= 0.62


def _region_overlap_value(region: dict[str, Any]) -> float:
    attrs = region.get("attributes")
    if not isinstance(attrs, dict):
        attrs = {}
    return max(
        _safe_float(region.get("path_overlap_ratio")),
        _safe_float(attrs.get("effective_target_overlap_ratio")),
        _safe_float(attrs.get("target_overlap_ratio")),
    )


def _region_path_coverage_value(region: dict[str, Any]) -> float:
    attrs = region.get("attributes")
    if not isinstance(attrs, dict):
        attrs = {}
    return max(_safe_float(attrs.get("effective_path_coverage_ratio")), _safe_float(attrs.get("path_coverage_ratio")))


def _event_bbox_spans_forward_band(event: dict[str, Any], region: dict[str, Any]) -> bool:
    bbox = _event_object_bbox(event)
    width = _event_image_width(event, region)
    if bbox is None or width <= 0:
        return False
    x1, _y1, x2, _y2 = bbox
    left = x1 / width
    right = x2 / width
    return bool(left <= 0.50 <= right or (left <= 0.42 and right >= 0.58))


def _event_bbox_is_large_forward_span(event: dict[str, Any], region: dict[str, Any]) -> bool:
    bbox = _event_object_bbox(event)
    width = _event_image_width(event, region)
    if bbox is None or width <= 0 or not _event_bbox_spans_forward_band(event, region):
        return False
    x1, _y1, x2, _y2 = bbox
    width_ratio = max(0.0, x2 - x1) / width
    return bool(width_ratio >= 0.65 and _safe_float(region.get("box_area_ratio")) >= 0.10)


def _event_object_bbox(event: dict[str, Any]) -> tuple[float, float, float, float] | None:
    attrs = event.get("attributes")
    if not isinstance(attrs, dict):
        return None
    bbox = attrs.get("object_bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None
    return (x1, y1, x2, y2)


def _event_image_width(event: dict[str, Any], region: dict[str, Any]) -> float:
    attrs = region.get("attributes")
    if isinstance(attrs, dict):
        width = _safe_float(attrs.get("image_width"))
        if width > 0:
            return width
    event_attrs = event.get("attributes")
    if isinstance(event_attrs, dict):
        object_region = event_attrs.get("object_region")
        if isinstance(object_region, dict):
            object_attrs = object_region.get("attributes")
            if isinstance(object_attrs, dict):
                width = _safe_float(object_attrs.get("image_width"))
                if width > 0:
                    return width
    return 0.0


def _safe_float(value: Any) -> float:
    try:
        if value is None:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _road_area_clear_passable(events: list[dict[str, Any]], event_types: set[str]) -> bool:
    if "RoadAreaAhead" not in event_types:
        return False
    if event_types & {"PathUnclear", "OffWalkwayRisk"}:
        return False
    if not event_types & {"WalkwayAvailable", "PathLikelyClear"}:
        return False
    if event_types & {"ObstacleNearInPath", "ObstacleAheadInPath", "PersonNearInPath", "PersonAheadInPath"}:
        return False
    if _has_close_vehicle_event(events):
        return False

    road_event = _best_event(events, {"RoadAreaAhead"})
    road_region = _event_region(road_event)
    if not road_region:
        return False
    road_area = _safe_float(road_region.get("box_area_ratio"))
    path_coverage = _region_path_coverage_value(road_region)
    target_overlap = _region_overlap_value(road_region)
    small_visual_area = 0.0 < road_area <= 0.08
    small_path_cut = 0.0 < path_coverage <= 0.12 and target_overlap <= 0.35
    if not (small_visual_area or small_path_cut):
        return False

    walkway_event = _best_event(events, {"WalkwayAvailable", "PathLikelyClear"})
    walkway_region = _event_region(walkway_event)
    if walkway_region:
        return bool(walkway_region.get("in_path") or _region_path_coverage_value(walkway_region) >= 0.08)
    return True


def _has_close_vehicle_event(events: list[dict[str, Any]]) -> bool:
    for event in events:
        event_type = str(event.get("event_type") or "")
        if event_type not in {"ObstacleNearby", "ObstacleNearInPath", "ObstacleAheadInPath"}:
            continue
        region = _event_region(event)
        if str(region.get("y_zone") or "") not in {"near", "mid"} and not _region_is_near_stop(region):
            continue
        if event_type in {"ObstacleNearInPath", "ObstacleAheadInPath"}:
            return True
        if _event_is_vehicle_like(event):
            return True
    return False


def _event_is_vehicle_like(event: dict[str, Any]) -> bool:
    attrs = event.get("attributes")
    if not isinstance(attrs, dict):
        attrs = {}
    values = [
        attrs.get("object_raw_class_name"),
        attrs.get("raw_class_name"),
        attrs.get("sidewalk_hazard_class"),
        attrs.get("object_class"),
    ]
    for value in values:
        text = str(value or "").lower().replace("_", " ")
        if any(token in text for token in ("vehicle", "car", "bus", "truck", "van", "motor", "bike", "bicycle")):
            return True
    return False


def _crosswalk_side_guidance(side_key: str, side_phrase: str) -> str:
    if side_key in {"left", "right"}:
        return f"斑马线在{side_phrase}，过马路请从斑马线上通行"
    return "前方有斑马线，过马路请从斑马线上通行"


def _nearby_obstacle_candidate(events: list[dict[str, Any]]) -> AnnouncementCandidate:
    side_key, _side_phrase = _event_position(events, {"ObstacleNearby"})
    if side_key == "left":
        return AnnouncementCandidate("obstacle_nearby_left", "左前方有障碍物，请放慢脚步，不要向左偏移", 42, "info", "event", "event_priority")
    if side_key == "right":
        return AnnouncementCandidate("obstacle_nearby_right", "右前方有障碍物，请放慢脚步，不要向右偏移", 42, "info", "event", "event_priority")
    if side_key == "front":
        return AnnouncementCandidate("obstacle_nearby_front", "正前方附近有障碍物，请放慢脚步，必要时停下确认方向", 44, "info", "event", "event_priority")
    return AnnouncementCandidate("obstacle_nearby", "附近有障碍物，请放慢脚步，不要突然转向", 42, "info", "event", "event_priority")


def _obstacle_cluster_guidance(events: list[dict[str, Any]]) -> tuple[str, str]:
    event = _best_event(events, {"ObstacleClusterNearby"})
    attrs = event.get("attributes") if isinstance(event, dict) else {}
    if not isinstance(attrs, dict):
        attrs = {}
    left = _safe_int(attrs.get("left_count"))
    right = _safe_int(attrs.get("right_count"))
    center = _safe_int(attrs.get("center_count"))
    total = _safe_int(attrs.get("obstacle_count"))

    if left > 0 and right > 0:
        return "obstacle_cluster_both", "前方两侧有障碍物，请放慢脚步，沿中间空隙通行，注意行人"
    if left >= max(right, center) and left > 0:
        return "obstacle_cluster_left", "左前方障碍物较多，请放慢脚步，不要向左偏移"
    if right >= max(left, center) and right > 0:
        return "obstacle_cluster_right", "右前方障碍物较多，请放慢脚步，不要向右偏移"
    if center > 0 or total > 0:
        return "obstacle_cluster_front", "正前方障碍物较多，请放慢脚步，必要时停下确认方向"
    return "obstacle_cluster_nearby", "附近障碍物较多，请放慢脚步，不要突然转向"


def _event_position(events: list[dict[str, Any]], target_types: set[str]) -> tuple[str, str]:
    event = _best_event(events, target_types)
    region = _event_region(event)
    x_zone = str(region.get("x_zone") or "")
    if x_zone == "left":
        return "left", "左前方"
    if x_zone == "right":
        return "right", "右前方"
    if x_zone in {"center", "middle"} or region.get("in_path"):
        return "front", "正前方"
    return "unknown", "附近"


def _best_event(events: list[dict[str, Any]], target_types: set[str]) -> dict[str, Any]:
    best_event: dict[str, Any] = {}
    best_score = -1.0
    for event in events:
        if str(event.get("event_type") or "") not in target_types:
            continue
        region = _event_region(event)
        score = _region_priority(region)
        try:
            score += float(event.get("confidence") or 0.0) * 0.1
        except (TypeError, ValueError):
            pass
        if score > best_score:
            best_score = score
            best_event = event
    return best_event


def _region_priority(region: dict[str, Any]) -> float:
    if not region:
        return 0.0
    score = 0.0
    y_zone = str(region.get("y_zone") or "")
    if y_zone == "near":
        score += 3.0
    elif y_zone == "mid":
        score += 2.0
    elif y_zone == "far":
        score += 1.0
    if region.get("in_path"):
        score += 2.0
    try:
        score += min(float(region.get("box_area_ratio") or 0.0), 1.0)
    except (TypeError, ValueError):
        pass
    return score


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _source_rank(source: str) -> int:
    return {"state": 2, "event": 1}.get(source, 0)


def _is_crosswalk_entry_signal_candidate(key: str) -> bool:
    key = str(key or "")
    if key in {"signal_unknown", "unsignalized_crosswalk", "crosswalk_in_path"}:
        return True
    return key.startswith("crosswalk_near_")
