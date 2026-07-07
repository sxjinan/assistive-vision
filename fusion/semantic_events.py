from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from .types import RegionInfo, SemanticEvent, StableObject, bbox_to_list


@dataclass(frozen=True)
class EventRuleConfig:
    ttl_sec: float = 2.0
    min_confidence: float = 0.0


@dataclass(frozen=True)
class AdaptiveEventRuleConfig:
    source_model: str = "road_model"
    window_sec: float = 1.2
    min_hits_high: int = 2
    min_hits_mid: int = 2
    min_hits_low: int = 1
    min_hits_unknown: int = 1
    strong_single_hit: bool = False
    strong_confidence: float = 0.0
    strong_box_area_ratio: float = 0.0
    strong_path_overlap_ratio: float = 0.0
    strong_path_coverage_ratio: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, default: "AdaptiveEventRuleConfig") -> "AdaptiveEventRuleConfig":
        if not data:
            return default
        return cls(
            source_model=str(data.get("source_model", default.source_model)),
            window_sec=float(data.get("window_sec", default.window_sec)),
            min_hits_high=int(data.get("min_hits_high", default.min_hits_high)),
            min_hits_mid=int(data.get("min_hits_mid", default.min_hits_mid)),
            min_hits_low=int(data.get("min_hits_low", default.min_hits_low)),
            min_hits_unknown=int(data.get("min_hits_unknown", default.min_hits_unknown)),
            strong_single_hit=bool(data.get("strong_single_hit", default.strong_single_hit)),
            strong_confidence=float(data.get("strong_confidence", default.strong_confidence)),
            strong_box_area_ratio=float(data.get("strong_box_area_ratio", default.strong_box_area_ratio)),
            strong_path_overlap_ratio=float(data.get("strong_path_overlap_ratio", default.strong_path_overlap_ratio)),
            strong_path_coverage_ratio=float(data.get("strong_path_coverage_ratio", default.strong_path_coverage_ratio)),
        )


@dataclass(frozen=True)
class AdaptiveEventConfirmationConfig:
    enabled: bool = True
    high_frequency_interval_sec: float = 0.8
    low_frequency_interval_sec: float = 1.5
    evidence_retention_sec: float = 6.0
    rules: dict[str, AdaptiveEventRuleConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.rules:
            object.__setattr__(self, "rules", _default_adaptive_rules())

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AdaptiveEventConfirmationConfig":
        defaults = _default_adaptive_rules()
        if not data:
            return cls(rules=defaults)
        rules = dict(defaults)
        for event_type, raw in (data.get("rules", {}) or {}).items():
            event_type = str(event_type)
            default = rules.get(event_type, AdaptiveEventRuleConfig())
            rules[event_type] = AdaptiveEventRuleConfig.from_dict(raw or {}, default)
        return cls(
            enabled=bool(data.get("enabled", cls.enabled)),
            high_frequency_interval_sec=float(data.get("high_frequency_interval_sec", cls.high_frequency_interval_sec)),
            low_frequency_interval_sec=float(data.get("low_frequency_interval_sec", cls.low_frequency_interval_sec)),
            evidence_retention_sec=float(data.get("evidence_retention_sec", cls.evidence_retention_sec)),
            rules=rules,
        )

    def rule_for(self, event_type: str) -> AdaptiveEventRuleConfig | None:
        if not self.enabled:
            return None
        return self.rules.get(event_type)


@dataclass
class _EventEvidence:
    observed_at: float
    confidence: float
    strong: bool


@dataclass(frozen=True)
class SemanticEventConfig:
    """Configuration for converting stable objects into semantic events."""

    default_ttl_sec: float = 2.0
    crosswalk_ttl_sec: float = 4.0
    signal_ttl_sec: float = 3.0
    red_light_ttl_sec: float = 5.0
    safety_ttl_sec: float = 2.5
    path_ttl_sec: float = 2.0
    intersection_ttl_sec: float = 3.0
    require_confirmed: bool = True
    peripheral_obstacle_event: bool = True
    peripheral_obstacle_include_mid: bool = True
    crowded_obstacle_event: bool = True
    crowded_obstacle_min_count: int = 5
    peripheral_person_event: bool = True
    peripheral_person_include_mid: bool = True
    intersection_ahead_event: bool = True
    intersection_require_walkway: bool = True
    intersection_max_missing_sec: float = 1.5
    intersection_min_confidence: float = 0.035
    intersection_min_box_area_ratio: float = 0.01
    adaptive_confirmation: AdaptiveEventConfirmationConfig = field(default_factory=AdaptiveEventConfirmationConfig)
    rules: dict[str, EventRuleConfig] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SemanticEventConfig":
        if not data:
            return cls()
        rules: dict[str, EventRuleConfig] = {}
        for event_type, raw in (data.get("rules", {}) or {}).items():
            raw = raw or {}
            rules[str(event_type)] = EventRuleConfig(
                ttl_sec=float(raw.get("ttl_sec", EventRuleConfig.ttl_sec)),
                min_confidence=float(raw.get("min_confidence", EventRuleConfig.min_confidence)),
            )
        return cls(
            default_ttl_sec=float(data.get("default_ttl_sec", cls.default_ttl_sec)),
            crosswalk_ttl_sec=float(data.get("crosswalk_ttl_sec", cls.crosswalk_ttl_sec)),
            signal_ttl_sec=float(data.get("signal_ttl_sec", cls.signal_ttl_sec)),
            red_light_ttl_sec=float(data.get("red_light_ttl_sec", cls.red_light_ttl_sec)),
            safety_ttl_sec=float(data.get("safety_ttl_sec", cls.safety_ttl_sec)),
            path_ttl_sec=float(data.get("path_ttl_sec", cls.path_ttl_sec)),
            intersection_ttl_sec=float(data.get("intersection_ttl_sec", cls.intersection_ttl_sec)),
            require_confirmed=bool(data.get("require_confirmed", cls.require_confirmed)),
            peripheral_obstacle_event=bool(data.get("peripheral_obstacle_event", cls.peripheral_obstacle_event)),
            peripheral_obstacle_include_mid=bool(data.get("peripheral_obstacle_include_mid", cls.peripheral_obstacle_include_mid)),
            crowded_obstacle_event=bool(data.get("crowded_obstacle_event", cls.crowded_obstacle_event)),
            crowded_obstacle_min_count=int(data.get("crowded_obstacle_min_count", cls.crowded_obstacle_min_count)),
            peripheral_person_event=bool(data.get("peripheral_person_event", cls.peripheral_person_event)),
            peripheral_person_include_mid=bool(data.get("peripheral_person_include_mid", cls.peripheral_person_include_mid)),
            intersection_ahead_event=bool(data.get("intersection_ahead_event", cls.intersection_ahead_event)),
            intersection_require_walkway=bool(data.get("intersection_require_walkway", cls.intersection_require_walkway)),
            intersection_max_missing_sec=float(data.get("intersection_max_missing_sec", cls.intersection_max_missing_sec)),
            intersection_min_confidence=float(data.get("intersection_min_confidence", cls.intersection_min_confidence)),
            intersection_min_box_area_ratio=float(data.get("intersection_min_box_area_ratio", cls.intersection_min_box_area_ratio)),
            adaptive_confirmation=AdaptiveEventConfirmationConfig.from_dict(data.get("adaptive_confirmation")),
            rules=rules,
        )

    def ttl_for(self, event_type: str) -> float:
        if event_type in self.rules:
            return self.rules[event_type].ttl_sec
        if event_type in {"CrosswalkAhead", "CrosswalkInPath", "CrosswalkNearSide", "UnsignalizedCrosswalk"}:
            return self.crosswalk_ttl_sec
        if event_type in {"PedestrianRedLight", "WaitAtCrosswalk"}:
            return self.red_light_ttl_sec
        if "Light" in event_type or event_type in {"SignalUnknown", "CrossingPermittedCandidate"}:
            return self.signal_ttl_sec
        if event_type.startswith(("Obstacle", "Person", "Vehicle")):
            return self.safety_ttl_sec
        if event_type == "IntersectionAhead":
            return self.intersection_ttl_sec
        if event_type in {"WalkwayAvailable", "RoadAreaAhead", "PathLikelyClear", "PathUnclear", "OffWalkwayRisk"}:
            return self.path_ttl_sec
        return self.default_ttl_sec


class SemanticEventBuilder:
    """Build and maintain active semantic events from stable objects."""

    def __init__(self, config: SemanticEventConfig | dict[str, Any] | None = None):
        self.config = config if isinstance(config, SemanticEventConfig) else SemanticEventConfig.from_dict(config)
        self._active_events: dict[str, SemanticEvent] = {}
        self._evidence: dict[str, list[_EventEvidence]] = {}
        self._last_observed_at: dict[str, float] = {}

    def update(
        self,
        stable_objects: Iterable[StableObject],
        now: float | None = None,
        model_stats: dict[str, Any] | None = None,
    ) -> list[SemanticEvent]:
        current_time = time.time() if now is None else float(now)
        objects = [obj for obj in stable_objects if self._object_is_usable(obj)]
        generated = self._build_events(objects, current_time)

        for event in generated:
            if not self._event_is_confirmed(event, current_time, model_stats or {}):
                continue
            existing = self._active_events.get(event.event_type)
            if existing:
                existing.refresh(current_time, event.confidence)
                existing.severity = max_severity(existing.severity, event.severity)
                existing.sources = sorted(set(existing.sources) | set(event.sources))
                existing.region = event.region
                existing.message_hint = event.message_hint or existing.message_hint
                existing.attributes.update(event.attributes)
            else:
                self._active_events[event.event_type] = event

        self._expire_events(current_time)
        return self.active_events(current_time)

    def active_events(self, now: float | None = None) -> list[SemanticEvent]:
        current_time = time.time() if now is None else float(now)
        self._expire_events(current_time)
        return sorted(self._active_events.values(), key=lambda event: (severity_rank(event.severity), event.event_type), reverse=True)

    def reset(self) -> None:
        self._active_events.clear()
        self._evidence.clear()
        self._last_observed_at.clear()

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        return {"events": [event.to_dict() for event in self.active_events(now)]}

    def _object_is_usable(self, obj: StableObject) -> bool:
        if self.config.require_confirmed and obj.state != "confirmed":
            return False
        return obj.state != "expired"

    def _build_events(self, objects: list[StableObject], now: float) -> list[SemanticEvent]:
        events: list[SemanticEvent] = []
        crosswalks = [obj for obj in objects if obj.class_name == "crosswalk"]
        red_lights = [obj for obj in objects if obj.class_name == "red_light"]
        green_lights = [obj for obj in objects if obj.class_name == "green_light"]
        unknown_lights = [obj for obj in objects if obj.class_name in {"unknown_light", "yellow_light"}]
        obstacles = [obj for obj in objects if obj.class_name == "obstacle"]
        persons = [obj for obj in objects if obj.class_name == "person"]
        walkways = [obj for obj in objects if obj.class_name == "walkway"]
        roads = [obj for obj in objects if obj.class_name == "road"]

        crosswalk_candidates = [obj for obj in crosswalks if _is_crosswalk_candidate(obj)]
        crosswalk_candidate_ids = {id(obj) for obj in crosswalk_candidates}
        near_side_crosswalks = [
            obj
            for obj in crosswalks
            if id(obj) not in crosswalk_candidate_ids and _is_near_side_crosswalk_candidate(obj)
        ]
        walkway_available = any(_is_walkway_available(obj) for obj in walkways)
        road_in_path = any(_is_road_in_path(obj) for obj in roads)
        intersection_candidates = [obj for obj in crosswalks if _is_intersection_ahead_candidate(obj, self.config)]
        path_blocked_near = any(_is_near_in_path(obj) for obj in obstacles + persons)
        obstacle_risk = any(obj.region.in_path for obj in obstacles)
        person_risk = any(obj.region.in_path for obj in persons)

        peripheral_obstacles: list[StableObject] = []
        for obj in obstacles:
            if _is_low_priority_environment_obstacle(obj) and not obj.region.in_path:
                if _is_tree_or_vegetation(obj):
                    events.append(self._event("RoadsideTreesNearby", "info", obj, now, "道路两边有行道树"))
                continue
            if _is_near_in_path(obj):
                events.append(self._event("ObstacleNearInPath", "critical", obj, now, "前方近距离障碍物"))
            elif _is_mid_in_path(obj):
                events.append(self._event("ObstacleAheadInPath", "warning", obj, now, "前方路径内有障碍物"))
            elif self.config.peripheral_obstacle_event and _is_peripheral_obstacle(obj, self.config):
                peripheral_obstacles.append(obj)
                events.append(self._event("ObstacleNearby", "info", obj, now, "周边有障碍物"))
        cluster_event = self._obstacle_cluster_event(peripheral_obstacles, now)
        if cluster_event is not None:
            events.append(cluster_event)

        for obj in persons:
            if _is_near_in_path(obj):
                events.append(self._event("PersonNearInPath", "warning", obj, now, "前方近距离有人"))
            elif _is_mid_in_path(obj):
                events.append(self._event("PersonAheadInPath", "warning", obj, now, "前方路径内有人"))
            elif self.config.peripheral_person_event and _is_peripheral_person(obj, self.config):
                events.append(self._event("PersonNearby", "info", obj, now, "周边有人"))

        for obj in walkways:
            if _is_walkway_available(obj):
                events.append(self._event("WalkwayAvailable", "info", obj, now, "检测到人行区域候选"))

        for obj in roads:
            if _is_road_in_path(obj) and not crosswalk_candidates:
                severity = "critical" if obj.region.y_zone == "near" and not walkway_available else "warning"
                event_type = "OffWalkwayRisk" if severity == "critical" else "RoadAreaAhead"
                events.append(self._event(event_type, severity, obj, now, "前方车行区域风险"))

        if (
            self.config.intersection_ahead_event
            and intersection_candidates
            and not crosswalk_candidates
            and (walkway_available or not self.config.intersection_require_walkway)
        ):
            source = max(intersection_candidates, key=_intersection_score)
            events.append(self._event("IntersectionAhead", "caution", source, now, "前方疑似路口，注意观察斑马线和信号灯"))

        for obj in crosswalk_candidates:
            events.append(self._event("CrosswalkAhead", "caution", obj, now, "接近斑马线"))
            if obj.region.in_path or obj.region.y_zone == "near":
                events.append(self._event("CrosswalkInPath", "caution", obj, now, "斑马线位于当前路径"))

        for obj in near_side_crosswalks:
            events.append(self._event("CrosswalkNearSide", "caution", obj, now, "侧前方近距离斑马线"))

        for obj in red_lights:
            events.append(self._event("PedestrianRedLight", "critical", obj, now, "检测到红灯候选"))
        for obj in green_lights:
            events.append(self._event("PedestrianGreenLight", "info", obj, now, "检测到绿灯候选"))
        for obj in unknown_lights:
            events.append(self._event("SignalUnknown", "warning", obj, now, "信号灯状态不明确"))

        stop_crosswalk_candidates = crosswalk_candidates + near_side_crosswalks
        if stop_crosswalk_candidates:
            best_crosswalk = max(stop_crosswalk_candidates, key=lambda obj: obj.stable_confidence)
            if red_lights:
                events.append(self._event("WaitAtCrosswalk", "critical", best_crosswalk, now, "斑马线前红灯等待"))
            elif unknown_lights:
                events.append(self._event("SignalUnknown", "warning", best_crosswalk, now, "斑马线处信号不明确"))
            elif crosswalk_candidates:
                best_front_crosswalk = max(crosswalk_candidates, key=lambda obj: obj.stable_confidence)
                if green_lights and not path_blocked_near:
                    events.append(self._event("CrossingPermittedCandidate", "info", best_front_crosswalk, now, "绿灯和斑马线成立，路径暂无近场风险"))
                elif not green_lights:
                    events.append(self._event("UnsignalizedCrosswalk", "caution", best_front_crosswalk, now, "检测到无明确信号的斑马线"))

        if path_blocked_near:
            # Safety events are already explicit above. PathLikelyClear should not
            # coexist with near-path risks in the same update pass.
            pass
        elif walkway_available and not obstacle_risk and not person_risk:
            source = walkways[0]
            events.append(self._event("PathLikelyClear", "info", source, now, "当前路径较清晰"))
        elif not walkway_available and not crosswalk_candidates and road_in_path:
            source = roads[0]
            events.append(self._event("PathUnclear", "warning", source, now, "路径不明确且车行区域占比高"))

        return dedupe_events(events)

    def _event(self, event_type: str, severity: str, obj: StableObject, now: float, hint: str) -> SemanticEvent:
        ttl = self.config.ttl_for(event_type)
        attributes = {
            "object_id": obj.object_id,
            "object_bbox": bbox_to_list(obj.stable_bbox),
            "object_class": obj.class_name,
            "object_state": obj.state,
            "object_sources": list(obj.sources),
            "object_hits": obj.hits,
            "object_last_seen_time": obj.last_seen_time,
            "object_missing_sec": obj.missing_sec,
            "object_region": obj.region.to_dict(),
        }
        last_detection = obj.attributes.get("last_detection")
        if isinstance(last_detection, dict):
            det_attrs = last_detection.get("attributes")
            if isinstance(det_attrs, dict):
                raw_class_name = det_attrs.get("raw_class_name")
                hazard_class = det_attrs.get("sidewalk_hazard_class")
                if raw_class_name:
                    attributes["object_raw_class_name"] = raw_class_name
                if hazard_class:
                    attributes["sidewalk_hazard_class"] = hazard_class
        return SemanticEvent(
            event_type=event_type,
            severity=severity,
            confidence=obj.stable_confidence,
            sources=[obj.class_name],
            created_at=now,
            ttl_sec=ttl,
            region=obj.region,
            message_hint=hint,
            attributes=attributes,
        )

    def _obstacle_cluster_event(self, obstacles: list[StableObject], now: float) -> SemanticEvent | None:
        if not self.config.crowded_obstacle_event:
            return None
        min_count = max(1, int(self.config.crowded_obstacle_min_count))
        if len(obstacles) < min_count:
            return None
        representative = max(obstacles, key=_cluster_obstacle_score)
        left_count = sum(1 for obj in obstacles if obj.region.x_zone == "left")
        right_count = sum(1 for obj in obstacles if obj.region.x_zone == "right")
        center_count = sum(1 for obj in obstacles if obj.region.x_zone not in {"left", "right"})
        return SemanticEvent(
            event_type="ObstacleClusterNearby",
            severity="warning",
            confidence=max((obj.stable_confidence for obj in obstacles), default=representative.stable_confidence),
            sources=["obstacle"],
            created_at=now,
            ttl_sec=self.config.ttl_for("ObstacleClusterNearby"),
            region=representative.region,
            message_hint="周边障碍物较多",
            attributes={
                "obstacle_count": len(obstacles),
                "left_count": left_count,
                "right_count": right_count,
                "center_count": center_count,
                "representative_object_id": representative.object_id,
                "representative_region": representative.region.to_dict(),
            },
        )

    def _event_is_confirmed(self, event: SemanticEvent, now: float, model_stats: dict[str, Any]) -> bool:
        rule = self.config.adaptive_confirmation.rule_for(event.event_type)
        if rule is None:
            event.attributes["adaptive_confirmation"] = {"applied": False, "status": "not_configured"}
            return True

        source_model = _event_source_model(event, rule)
        model_interval = _model_interval_sec(model_stats, source_model)
        frequency = _frequency_band(
            model_interval,
            self.config.adaptive_confirmation.high_frequency_interval_sec,
            self.config.adaptive_confirmation.low_frequency_interval_sec,
        )
        required_hits = _required_hits_for_frequency(rule, frequency)
        observed_at = _event_observed_at(event, now)
        strong = _event_is_strong(event, rule)
        fresh = self._record_evidence(event.event_type, observed_at, event.confidence, strong, rule, model_interval, now)
        window_sec = _adaptive_window_sec(rule, model_interval, required_hits)
        evidence = self._recent_evidence(event.event_type, observed_at, window_sec)
        hit_count = len(evidence)
        has_existing = event.event_type in self._active_events and self._active_events[event.event_type].is_active(now)
        confirmed = has_existing or hit_count >= required_hits or (rule.strong_single_hit and strong)

        event.attributes["adaptive_confirmation"] = {
            "applied": True,
            "status": "confirmed" if confirmed else "pending",
            "frequency": frequency,
            "source_model": source_model,
            "model_interval_sec": model_interval,
            "required_hits": required_hits,
            "hit_count": hit_count,
            "window_sec": window_sec,
            "strong": strong,
            "fresh_observation": fresh,
            "observed_at": observed_at,
        }
        return confirmed

    def _record_evidence(
        self,
        event_type: str,
        observed_at: float,
        confidence: float,
        strong: bool,
        rule: AdaptiveEventRuleConfig,
        model_interval: float | None,
        now: float,
    ) -> bool:
        last_observed = self._last_observed_at.get(event_type)
        fresh = last_observed is None or observed_at > last_observed + 1e-6
        if fresh:
            self._last_observed_at[event_type] = observed_at
            self._evidence.setdefault(event_type, []).append(_EventEvidence(observed_at, confidence, strong))
        retention = max(self.config.adaptive_confirmation.evidence_retention_sec, _adaptive_window_sec(rule, model_interval, 2))
        cutoff = now - retention
        self._evidence[event_type] = [item for item in self._evidence.get(event_type, []) if item.observed_at >= cutoff]
        return fresh

    def _recent_evidence(self, event_type: str, observed_at: float, window_sec: float) -> list[_EventEvidence]:
        cutoff = observed_at - window_sec
        return [item for item in self._evidence.get(event_type, []) if item.observed_at >= cutoff]

    def _expire_events(self, now: float) -> None:
        for event_type, event in list(self._active_events.items()):
            if not event.is_active(now):
                del self._active_events[event_type]


def dedupe_events(events: Iterable[SemanticEvent]) -> list[SemanticEvent]:
    by_type: dict[str, SemanticEvent] = {}
    for event in events:
        existing = by_type.get(event.event_type)
        if existing is None:
            by_type[event.event_type] = event
            continue
        if severity_rank(event.severity) > severity_rank(existing.severity) or event.confidence > existing.confidence:
            by_type[event.event_type] = event
    return list(by_type.values())


def severity_rank(severity: str) -> int:
    return {"info": 0, "caution": 1, "warning": 2, "critical": 3}.get(severity, -1)


def max_severity(a: str, b: str) -> str:
    return a if severity_rank(a) >= severity_rank(b) else b


def _default_adaptive_rules() -> dict[str, AdaptiveEventRuleConfig]:
    return {
        "RoadAreaAhead": AdaptiveEventRuleConfig(
            source_model="road_model",
            window_sec=1.4,
            min_hits_high=2,
            min_hits_mid=2,
            min_hits_low=1,
            min_hits_unknown=1,
        ),
        "PathUnclear": AdaptiveEventRuleConfig(
            source_model="road_model",
            window_sec=1.4,
            min_hits_high=2,
            min_hits_mid=2,
            min_hits_low=1,
            min_hits_unknown=1,
        ),
        "IntersectionAhead": AdaptiveEventRuleConfig(
            source_model="traffic_crosswalk_model",
            window_sec=1.4,
            min_hits_high=2,
            min_hits_mid=2,
            min_hits_low=1,
            min_hits_unknown=1,
        ),
        "OffWalkwayRisk": AdaptiveEventRuleConfig(
            source_model="road_model",
            window_sec=1.0,
            min_hits_high=1,
            min_hits_mid=1,
            min_hits_low=1,
            min_hits_unknown=1,
            strong_single_hit=True,
        ),
        "ObstacleAheadInPath": AdaptiveEventRuleConfig(
            source_model="road_model",
            window_sec=1.2,
            min_hits_high=2,
            min_hits_mid=2,
            min_hits_low=1,
            min_hits_unknown=1,
            strong_single_hit=True,
            strong_box_area_ratio=0.02,
            strong_path_overlap_ratio=0.50,
            strong_path_coverage_ratio=0.04,
        ),
        "PersonAheadInPath": AdaptiveEventRuleConfig(
            source_model="road_model",
            window_sec=1.2,
            min_hits_high=2,
            min_hits_mid=2,
            min_hits_low=1,
            min_hits_unknown=1,
            strong_single_hit=True,
            strong_box_area_ratio=0.02,
            strong_path_overlap_ratio=0.50,
            strong_path_coverage_ratio=0.04,
        ),
        "ObstacleNearInPath": AdaptiveEventRuleConfig(
            source_model="road_model",
            window_sec=0.8,
            min_hits_high=1,
            min_hits_mid=1,
            min_hits_low=1,
            min_hits_unknown=1,
            strong_single_hit=True,
        ),
        "PersonNearInPath": AdaptiveEventRuleConfig(
            source_model="road_model",
            window_sec=0.8,
            min_hits_high=1,
            min_hits_mid=1,
            min_hits_low=1,
            min_hits_unknown=1,
            strong_single_hit=True,
        ),
        "PathLikelyClear": AdaptiveEventRuleConfig(
            source_model="road_model",
            window_sec=1.4,
            min_hits_high=2,
            min_hits_mid=2,
            min_hits_low=1,
            min_hits_unknown=1,
            strong_single_hit=True,
            strong_path_coverage_ratio=0.45,
            strong_path_overlap_ratio=0.45,
        ),
    }


def _event_source_model(event: SemanticEvent, rule: AdaptiveEventRuleConfig) -> str:
    sources = event.attributes.get("object_sources")
    if isinstance(sources, list):
        for source in sources:
            if source in {"road_model", "traffic_crosswalk_model", "obstacle_yolo_model"}:
                return str(source)
    if event.event_type in {
        "CrosswalkAhead",
        "CrosswalkInPath",
        "CrosswalkNearSide",
        "PedestrianRedLight",
        "PedestrianGreenLight",
        "SignalUnknown",
        "UnsignalizedCrosswalk",
        "WaitAtCrosswalk",
        "CrossingPermittedCandidate",
    }:
        return "traffic_crosswalk_model"
    return rule.source_model


def _model_interval_sec(model_stats: dict[str, Any], source_model: str) -> float | None:
    raw = model_stats.get(source_model)
    if not isinstance(raw, dict):
        return None
    for key in ("avg_run_interval", "last_run_interval"):
        value = raw.get(key)
        try:
            if value is not None and float(value) > 0:
                return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _frequency_band(interval: float | None, high_sec: float, low_sec: float) -> str:
    if interval is None:
        return "unknown"
    if interval <= high_sec:
        return "high"
    if interval >= low_sec:
        return "low"
    return "mid"


def _required_hits_for_frequency(rule: AdaptiveEventRuleConfig, frequency: str) -> int:
    if frequency == "high":
        return max(1, rule.min_hits_high)
    if frequency == "mid":
        return max(1, rule.min_hits_mid)
    if frequency == "low":
        return max(1, rule.min_hits_low)
    return max(1, rule.min_hits_unknown)


def _event_observed_at(event: SemanticEvent, now: float) -> float:
    try:
        return float(event.attributes.get("object_last_seen_time", now))
    except (TypeError, ValueError):
        return now


def _adaptive_window_sec(rule: AdaptiveEventRuleConfig, model_interval: float | None, required_hits: int) -> float:
    if model_interval is None:
        return max(0.1, rule.window_sec)
    return max(0.1, rule.window_sec, model_interval * max(1, required_hits) * 1.25)


def _event_is_strong(event: SemanticEvent, rule: AdaptiveEventRuleConfig) -> bool:
    if rule.strong_confidence > 0 and event.confidence >= rule.strong_confidence:
        return True
    if rule.strong_box_area_ratio > 0 and event.region.box_area_ratio >= rule.strong_box_area_ratio:
        return True
    if rule.strong_path_overlap_ratio > 0 and _path_overlap(event.region) >= rule.strong_path_overlap_ratio:
        return True
    if rule.strong_path_coverage_ratio > 0 and _path_coverage(event.region) >= rule.strong_path_coverage_ratio:
        return True
    return False


def _path_overlap(region: RegionInfo) -> float:
    attrs = region.attributes or {}
    return max(
        _to_float(region.path_overlap_ratio),
        _to_float(attrs.get("effective_target_overlap_ratio")),
        _to_float(attrs.get("target_overlap_ratio")),
    )


def _path_coverage(region: RegionInfo) -> float:
    attrs = region.attributes or {}
    return max(_to_float(attrs.get("effective_path_coverage_ratio")), _to_float(attrs.get("path_coverage_ratio")))


def _to_float(value: Any) -> float:
    try:
        if value is None:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _bottom_y_ratio(region: RegionInfo) -> float:
    bottom_center = region.bottom_center
    if bottom_center is None or len(bottom_center) < 2:
        return 0.0
    height = _region_image_height(region)
    if height <= 0:
        return 0.0
    return float(bottom_center[1]) / height


def _region_image_height(region: RegionInfo) -> float:
    attrs = region.attributes or {}
    image_height = _to_float(attrs.get("image_height"))
    if image_height > 0:
        return image_height
    path_roi = attrs.get("path_roi")
    if not isinstance(path_roi, list):
        return 0.0
    values: list[float] = []
    for point in path_roi:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            try:
                values.append(float(point[1]))
            except (TypeError, ValueError):
                pass
    return max(values, default=0.0)


def _region_image_width(region: RegionInfo) -> float:
    attrs = region.attributes or {}
    image_width = _to_float(attrs.get("image_width"))
    if image_width > 0:
        return image_width
    path_roi = attrs.get("path_roi")
    if not isinstance(path_roi, list):
        return 0.0
    values: list[float] = []
    for point in path_roi:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            try:
                values.append(float(point[0]))
            except (TypeError, ValueError):
                pass
    if not values:
        return 0.0
    return max(values) + max(0.0, min(values))


def _is_crosswalk_candidate(obj: StableObject) -> bool:
    return _crosswalk_is_front_like(obj)


def _is_near_side_crosswalk_candidate(obj: StableObject) -> bool:
    if obj.class_name != "crosswalk":
        return False
    region = obj.region
    if _crosswalk_is_front_like(obj):
        return False
    if region.x_zone not in {"left", "right"}:
        return False
    if not _crosswalk_is_strict_side(obj):
        return False
    return bool(
        region.y_zone == "near"
        or _bottom_y_ratio(region) >= 0.70
        or float(region.box_area_ratio or 0.0) >= 0.045
    )


def _crosswalk_is_front_like(obj: StableObject) -> bool:
    region = obj.region
    close_enough = (
        region.y_zone in {"mid", "near"}
        or _bottom_y_ratio(region) >= 0.62
        or _crosswalk_is_large_forward_span(obj)
    )
    return bool(
        region.crossing_candidate
        or _effective_in_path(obj)
        or _effective_high_path_overlap(obj)
        or (
            close_enough
            and (
                _effective_target_overlap(obj) >= 0.08
                or _path_coverage(region) >= 0.04
                or _crosswalk_spans_forward_band(obj)
            )
        )
    )


def _crosswalk_is_strict_side(obj: StableObject) -> bool:
    width = _region_image_width(obj.region)
    if width <= 0:
        return True
    x1, _y1, x2, _y2 = obj.stable_bbox
    if obj.region.x_zone == "left":
        return float(x2) < 0.50 * width
    if obj.region.x_zone == "right":
        return float(x1) > 0.50 * width
    return False


def _crosswalk_spans_forward_band(obj: StableObject) -> bool:
    width = _region_image_width(obj.region)
    if width <= 0:
        return False
    x1, _y1, x2, _y2 = obj.stable_bbox
    left = float(x1) / width
    right = float(x2) / width
    return bool(left <= 0.50 <= right or (left <= 0.42 and right >= 0.58))


def _crosswalk_is_large_forward_span(obj: StableObject) -> bool:
    width = _region_image_width(obj.region)
    if width <= 0 or not _crosswalk_spans_forward_band(obj):
        return False
    x1, _y1, x2, _y2 = obj.stable_bbox
    width_ratio = max(0.0, float(x2 - x1)) / width
    return bool(width_ratio >= 0.65 and float(obj.region.box_area_ratio or 0.0) >= 0.10)


def _is_walkway_available(obj: StableObject) -> bool:
    return bool(_effective_in_path(obj) and (_effective_high_path_overlap(obj) or _effective_target_overlap(obj) > 0.15))


def _is_road_in_path(obj: StableObject) -> bool:
    return bool(_effective_in_path(obj) and (_effective_high_path_overlap(obj) or _effective_target_overlap(obj) > 0.15))


def _is_intersection_ahead_candidate(obj: StableObject, config: SemanticEventConfig) -> bool:
    if obj.class_name != "crosswalk":
        return False
    if obj.missing_sec > config.intersection_max_missing_sec:
        return False
    if obj.region.y_zone not in {"far", "mid"}:
        return False
    return bool(
        obj.stable_confidence >= config.intersection_min_confidence
        or obj.region.box_area_ratio >= config.intersection_min_box_area_ratio
    )


def _intersection_score(obj: StableObject) -> float:
    region = obj.region
    source_bonus = 0.10 if obj.class_name == "crosswalk" else 0.0
    freshness = max(0.0, 1.0 - float(obj.missing_sec or 0.0))
    return (
        float(obj.stable_confidence or 0.0)
        + float(region.box_area_ratio or 0.0)
        + 0.03 * min(float(obj.hits or 0), 10.0)
        + 0.05 * freshness
        + source_bonus
    )


def _is_near_in_path(obj: StableObject) -> bool:
    return bool(obj.region.in_path and obj.region.y_zone == "near")


def _is_mid_in_path(obj: StableObject) -> bool:
    return bool(obj.region.in_path and obj.region.y_zone == "mid")


def _is_peripheral_obstacle(obj: StableObject, config: SemanticEventConfig) -> bool:
    if obj.region.in_path:
        return False
    if obj.region.y_zone == "near":
        return True
    return bool(config.peripheral_obstacle_include_mid and obj.region.y_zone == "mid")


def _cluster_obstacle_score(obj: StableObject) -> float:
    region = obj.region
    score = float(obj.stable_confidence or 0.0)
    if region.y_zone == "near":
        score += 3.0
    elif region.y_zone == "mid":
        score += 2.0
    elif region.y_zone == "far":
        score += 1.0
    score += min(float(region.box_area_ratio or 0.0), 1.0)
    return score


def _is_low_priority_environment_obstacle(obj: StableObject) -> bool:
    attrs = obj.attributes.get("last_detection")
    if not isinstance(attrs, dict):
        return False
    det_attrs = attrs.get("attributes")
    if not isinstance(det_attrs, dict):
        return False
    return bool(
        det_attrs.get("environment_obstacle")
        and det_attrs.get("hazard_priority") == "low"
        and det_attrs.get("requires_near_or_in_path")
    )


def _is_tree_or_vegetation(obj: StableObject) -> bool:
    attrs = obj.attributes.get("last_detection")
    if not isinstance(attrs, dict):
        return False
    det_attrs = attrs.get("attributes")
    if not isinstance(det_attrs, dict):
        return False
    return str(det_attrs.get("sidewalk_hazard_class") or "") == "tree_or_vegetation"


def _is_peripheral_person(obj: StableObject, config: SemanticEventConfig) -> bool:
    if obj.region.in_path:
        return False
    if obj.region.y_zone == "near":
        return True
    return bool(config.peripheral_person_include_mid and obj.region.y_zone == "mid")


def _effective_in_path(obj: StableObject) -> bool:
    return bool(obj.region.attributes.get("effective_in_path", obj.region.in_path))


def _effective_high_path_overlap(obj: StableObject) -> bool:
    return bool(obj.region.attributes.get("effective_high_path_overlap", obj.region.high_path_overlap))


def _effective_target_overlap(obj: StableObject) -> float:
    return float(obj.region.attributes.get("effective_target_overlap_ratio", obj.region.path_overlap_ratio))
