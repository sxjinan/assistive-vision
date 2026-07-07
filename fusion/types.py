from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


BBox = tuple[float, float, float, float]
Point = tuple[float, float]

DETECTION_CLASSES = (
    "road",
    "walkway",
    "crosswalk",
    "red_light",
    "green_light",
    "unknown_light",
    "yellow_light",
    "obstacle",
    "person",
)

EVENT_SEVERITIES = ("info", "caution", "warning", "critical")

FUSION_STATES = (
    "INIT",
    "CRUISE",
    "CAUTION",
    "APPROACH_CROSSWALK",
    "WAIT_SIGNAL",
    "WAIT_RED_LIGHT",
    "READY_TO_CROSS",
    "CROSSING",
    "AVOID_OBSTACLE",
    "RECOVER",
)


def bbox_to_list(bbox: BBox) -> list[float]:
    return [float(v) for v in bbox]


def coerce_bbox(raw: list[float] | tuple[float, ...]) -> BBox:
    if len(raw) != 4:
        raise ValueError(f"bbox must have 4 values, got {len(raw)}")
    x1, y1, x2, y2 = raw
    return (float(x1), float(y1), float(x2), float(y2))


@dataclass
class RegionInfo:
    """Image-space region description shared by downstream fusion layers."""

    x_zone: str = "unknown"
    y_zone: str = "unknown"
    path_zone: str = "unknown"
    in_path: bool = False
    bottom_center: Point | None = None
    bbox_center: Point | None = None
    box_area_ratio: float = 0.0
    path_overlap_ratio: float = 0.0
    mask_area_ratio: float | None = None
    ground_region: str | None = None
    high_path_overlap: bool = False
    crossing_candidate: bool = False
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.bottom_center is not None:
            data["bottom_center"] = [float(v) for v in self.bottom_center]
        if self.bbox_center is not None:
            data["bbox_center"] = [float(v) for v in self.bbox_center]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RegionInfo":
        if not data:
            return cls()
        out = dict(data)
        if out.get("bottom_center") is not None:
            out["bottom_center"] = tuple(float(v) for v in out["bottom_center"])
        if out.get("bbox_center") is not None:
            out["bbox_center"] = tuple(float(v) for v in out["bbox_center"])
        return cls(**out)


@dataclass
class UnifiedDetection:
    """Model-agnostic detection object used by the fusion pipeline."""

    frame_id: int
    timestamp: float
    source_model: str
    source_type: str
    class_name: str
    bbox: BBox
    confidence: float
    class_id: int | None = None
    track_id: int | str | None = None
    region: RegionInfo = field(default_factory=RegionInfo)
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.bbox = coerce_bbox(self.bbox)
        self.confidence = float(self.confidence)
        self.class_name = str(self.class_name).strip().lower()

    @property
    def is_area_class(self) -> bool:
        return self.class_name in {"road", "walkway", "crosswalk"}

    @property
    def is_object_class(self) -> bool:
        return self.class_name in {
            "red_light",
            "green_light",
            "unknown_light",
            "yellow_light",
            "obstacle",
            "person",
        }

    @property
    def is_safety_critical(self) -> bool:
        return self.class_name in {"red_light", "unknown_light", "obstacle", "person"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": int(self.frame_id),
            "timestamp": float(self.timestamp),
            "source_model": self.source_model,
            "source_type": self.source_type,
            "class_name": self.class_name,
            "bbox": bbox_to_list(self.bbox),
            "confidence": float(self.confidence),
            "class_id": self.class_id,
            "track_id": self.track_id,
            "region": self.region.to_dict(),
            "attributes": self.attributes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnifiedDetection":
        out = dict(data)
        out["bbox"] = coerce_bbox(out["bbox"])
        out["region"] = RegionInfo.from_dict(out.get("region"))
        return cls(**out)


@dataclass
class StableObject:
    """Time-smoothed memory item derived from one or more detections."""

    object_id: int | str
    class_name: str
    stable_bbox: BBox
    stable_confidence: float
    first_seen_time: float
    last_seen_time: float
    state: str = "tentative"
    frame_id: int | None = None
    hits: int = 1
    misses: int = 0
    age_sec: float = 0.0
    missing_sec: float = 0.0
    region: RegionInfo = field(default_factory=RegionInfo)
    sources: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.stable_bbox = coerce_bbox(self.stable_bbox)
        self.stable_confidence = float(self.stable_confidence)
        self.class_name = str(self.class_name).strip().lower()

    def update_timing(self, now: float) -> None:
        self.age_sec = max(0.0, float(now) - float(self.first_seen_time))
        self.missing_sec = max(0.0, float(now) - float(self.last_seen_time))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["stable_bbox"] = bbox_to_list(self.stable_bbox)
        data["region"] = self.region.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StableObject":
        out = dict(data)
        out["stable_bbox"] = coerce_bbox(out["stable_bbox"])
        out["region"] = RegionInfo.from_dict(out.get("region"))
        return cls(**out)


@dataclass
class SemanticEvent:
    """Intermediate semantic event consumed by the state machine."""

    event_type: str
    severity: str
    confidence: float
    sources: list[str]
    created_at: float
    ttl_sec: float
    region: RegionInfo = field(default_factory=RegionInfo)
    message_hint: str = ""
    expires_at: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.confidence = float(self.confidence)
        self.ttl_sec = float(self.ttl_sec)
        if self.expires_at is None:
            self.expires_at = float(self.created_at) + self.ttl_sec
        if self.severity not in EVENT_SEVERITIES:
            raise ValueError(f"invalid event severity: {self.severity}")

    def is_active(self, now: float) -> bool:
        return float(now) <= float(self.expires_at or 0.0)

    def refresh(self, now: float, confidence: float | None = None) -> None:
        if confidence is not None:
            self.confidence = max(self.confidence, float(confidence))
        self.expires_at = float(now) + self.ttl_sec

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["region"] = self.region.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SemanticEvent":
        out = dict(data)
        out["region"] = RegionInfo.from_dict(out.get("region"))
        return cls(**out)


@dataclass
class FusionStateSnapshot:
    """Serializable snapshot of current fusion status."""

    frame_id: int
    timestamp: float
    state: str
    reason: str = ""
    state_age_sec: float = 0.0
    active_events: list[SemanticEvent] = field(default_factory=list)
    stable_objects: list[StableObject] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state not in FUSION_STATES:
            raise ValueError(f"invalid fusion state: {self.state}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": int(self.frame_id),
            "timestamp": float(self.timestamp),
            "state": self.state,
            "reason": self.reason,
            "state_age_sec": float(self.state_age_sec),
            "active_events": [event.to_dict() for event in self.active_events],
            "stable_objects": [obj.to_dict() for obj in self.stable_objects],
            "attributes": self.attributes,
        }


@dataclass
class ModelRuntimeStats:
    """Moving runtime statistics used by the model scheduler."""

    model_name: str
    last_start_time: float = 0.0
    last_run_time: float = 0.0
    last_run_interval: float = 0.0
    avg_run_interval: float = 0.0
    last_infer_time: float = 0.0
    avg_infer_time: float = 0.0
    runs: int = 0
    failures: int = 0
    idle: bool = True
    attributes: dict[str, Any] = field(default_factory=dict)

    def update_success(self, started_at: float, finished_at: float, alpha: float = 0.2) -> None:
        started_at = float(started_at)
        if self.runs > 0:
            interval = max(0.0, started_at - self.last_start_time)
            self.last_run_interval = interval
            self.avg_run_interval = interval if self.avg_run_interval <= 0 else alpha * interval + (1.0 - alpha) * self.avg_run_interval
        self.last_start_time = started_at
        infer_time = max(0.0, float(finished_at) - float(started_at))
        self.last_run_time = float(finished_at)
        self.last_infer_time = infer_time
        self.avg_infer_time = infer_time if self.runs == 0 else alpha * infer_time + (1.0 - alpha) * self.avg_infer_time
        self.runs += 1
        self.idle = True

    def update_failure(self, now: float) -> None:
        self.last_run_time = float(now)
        self.failures += 1
        self.idle = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SchedulerDecision:
    """Decision produced by the dual-model scheduler for one loop."""

    timestamp: float
    state: str
    run_road_model: bool
    run_traffic_crosswalk_model: bool
    selected_model: str | None
    road_period: float
    traffic_crosswalk_period: float
    reason: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state not in FUSION_STATES:
            raise ValueError(f"invalid scheduler state: {self.state}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
