from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from .types import BBox, StableObject, UnifiedDetection, bbox_to_list, coerce_bbox


@dataclass(frozen=True)
class TemporalClassConfig:
    confirm_hits: int = 1
    min_confidence: float = 0.25
    hold_sec: float = 2.0


@dataclass(frozen=True)
class TemporalMemoryConfig:
    bbox_ema_alpha: float = 0.70
    confidence_ema_alpha: float = 0.80
    iou_match_threshold: float = 0.30
    default_hold_sec: float = 2.0
    classes: dict[str, TemporalClassConfig] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "TemporalMemoryConfig":
        if not data:
            return cls()
        class_cfg: dict[str, TemporalClassConfig] = {}
        for class_name, raw in (data.get("classes", {}) or {}).items():
            raw = raw or {}
            class_cfg[str(class_name).strip().lower()] = TemporalClassConfig(
                confirm_hits=int(raw.get("confirm_hits", TemporalClassConfig.confirm_hits)),
                min_confidence=float(raw.get("min_confidence", TemporalClassConfig.min_confidence)),
                hold_sec=float(raw.get("hold_sec", TemporalClassConfig.hold_sec)),
            )
        return cls(
            bbox_ema_alpha=float(data.get("bbox_ema_alpha", cls.bbox_ema_alpha)),
            confidence_ema_alpha=float(data.get("confidence_ema_alpha", cls.confidence_ema_alpha)),
            iou_match_threshold=float(data.get("iou_match_threshold", cls.iou_match_threshold)),
            default_hold_sec=float(data.get("default_hold_sec", cls.default_hold_sec)),
            classes=class_cfg,
        )

    def for_class(self, class_name: str) -> TemporalClassConfig:
        return self.classes.get(class_name, TemporalClassConfig(hold_sec=self.default_hold_sec))


class TemporalMemory:
    """Lightweight time-based object memory for low-FPS board inference.

    The memory intentionally avoids heavyweight trackers. It matches detections
    by class and IoU, smooths bbox/confidence with EMA, and keeps safety-relevant
    objects alive for a short TTL when a single inference pass misses them.
    """

    def __init__(self, config: TemporalMemoryConfig | dict[str, Any] | None = None):
        self.config = config if isinstance(config, TemporalMemoryConfig) else TemporalMemoryConfig.from_dict(config)
        self._objects: dict[int, StableObject] = {}
        self._next_id = 1

    def update(self, detections: Iterable[UnifiedDetection], now: float | None = None) -> list[StableObject]:
        current_time = time.time() if now is None else float(now)
        accepted = [det for det in detections if self._accept_detection(det)]
        accepted.sort(key=lambda det: det.confidence, reverse=True)

        matched_object_ids: set[int] = set()
        for det in accepted:
            match_id = self._find_best_match(det, matched_object_ids)
            if match_id is None:
                match_id = self._create_object(det, current_time)
            else:
                self._update_object(self._objects[match_id], det, current_time)
            matched_object_ids.add(match_id)

        for object_id, obj in list(self._objects.items()):
            if object_id not in matched_object_ids:
                obj.misses += 1
                obj.update_timing(current_time)
            self._refresh_state(obj, current_time)

        self._expire_objects(current_time)
        return self.active_objects(current_time)

    def active_objects(self, now: float | None = None) -> list[StableObject]:
        current_time = time.time() if now is None else float(now)
        active: list[StableObject] = []
        for obj in self._objects.values():
            obj.update_timing(current_time)
            if obj.state != "expired":
                active.append(obj)
        active.sort(key=lambda obj: (obj.class_name, str(obj.object_id)))
        return active

    def reset(self) -> None:
        self._objects.clear()
        self._next_id = 1

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        return {"stable_objects": [obj.to_dict() for obj in self.active_objects(now)]}

    def _accept_detection(self, det: UnifiedDetection) -> bool:
        cfg = self.config.for_class(det.class_name)
        return det.confidence >= cfg.min_confidence

    def _find_best_match(self, det: UnifiedDetection, matched_object_ids: set[int]) -> int | None:
        best_id: int | None = None
        best_iou = 0.0
        for object_id, obj in self._objects.items():
            if object_id in matched_object_ids:
                continue
            if obj.state == "expired":
                continue
            if obj.class_name != det.class_name:
                continue
            score = bbox_iou(obj.stable_bbox, det.bbox)
            if score > best_iou:
                best_iou = score
                best_id = object_id
        if best_id is not None and best_iou >= self.config.iou_match_threshold:
            return best_id
        return None

    def _create_object(self, det: UnifiedDetection, now: float) -> int:
        object_id = self._next_id
        self._next_id += 1
        obj = StableObject(
            object_id=object_id,
            class_name=det.class_name,
            stable_bbox=det.bbox,
            stable_confidence=det.confidence,
            first_seen_time=now,
            last_seen_time=now,
            state="tentative",
            frame_id=det.frame_id,
            hits=1,
            misses=0,
            region=det.region,
            sources=[det.source_model],
            attributes={
                "source_type": det.source_type,
                "class_config": self._class_config_dict(det.class_name),
                "last_detection": det.to_dict(),
            },
        )
        self._refresh_state(obj, now)
        self._objects[object_id] = obj
        return object_id

    def _update_object(self, obj: StableObject, det: UnifiedDetection, now: float) -> None:
        previous_bbox = obj.stable_bbox
        obj.stable_bbox = ema_bbox(obj.stable_bbox, det.bbox, self.config.bbox_ema_alpha)
        obj.stable_confidence = ema_float(obj.stable_confidence, det.confidence, self.config.confidence_ema_alpha)
        obj.last_seen_time = now
        obj.frame_id = det.frame_id
        obj.hits += 1
        obj.misses = 0
        obj.region = det.region
        if det.source_model not in obj.sources:
            obj.sources.append(det.source_model)
        obj.attributes["source_type"] = det.source_type
        obj.attributes["class_config"] = self._class_config_dict(det.class_name)
        obj.attributes["last_detection"] = det.to_dict()
        obj.attributes["stable_bbox_before"] = bbox_to_list(previous_bbox)
        obj.attributes["stable_bbox_after"] = bbox_to_list(obj.stable_bbox)
        self._refresh_state(obj, now)

    def _refresh_state(self, obj: StableObject, now: float) -> None:
        obj.update_timing(now)
        class_cfg = self.config.for_class(obj.class_name)
        if obj.missing_sec > class_cfg.hold_sec:
            obj.state = "expired"
        elif obj.hits >= class_cfg.confirm_hits:
            obj.state = "confirmed"
        else:
            obj.state = "tentative"
        obj.attributes["hold_sec"] = class_cfg.hold_sec
        obj.attributes["missing_sec"] = obj.missing_sec

    def _expire_objects(self, now: float) -> None:
        for object_id, obj in list(self._objects.items()):
            self._refresh_state(obj, now)
            if obj.state == "expired":
                del self._objects[object_id]

    def _class_config_dict(self, class_name: str) -> dict[str, Any]:
        cfg = self.config.for_class(class_name)
        return {
            "confirm_hits": cfg.confirm_hits,
            "min_confidence": cfg.min_confidence,
            "hold_sec": cfg.hold_sec,
        }


def bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = coerce_bbox(a)
    bx1, by1, bx2, by2 = coerce_bbox(b)
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def ema_bbox(old: BBox, new: BBox, alpha: float) -> BBox:
    old = coerce_bbox(old)
    new = coerce_bbox(new)
    return tuple(ema_float(o, n, alpha) for o, n in zip(old, new))  # type: ignore[return-value]


def ema_float(old: float, new: float, alpha: float) -> float:
    alpha = min(1.0, max(0.0, float(alpha)))
    return alpha * float(new) + (1.0 - alpha) * float(old)
