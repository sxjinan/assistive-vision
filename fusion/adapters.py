from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from .types import RegionInfo, UnifiedDetection, coerce_bbox


AREA_CLASSES = {"road", "walkway", "crosswalk"}

SIDEWALK_HAZARD_CLASS_MAP = {
    "person": "person",
    "vehicle or bike": "obstacle",
    "path obstacle": "obstacle",
    "bike or motor": "obstacle",
    "car low priority": "obstacle",
    "cone or warning column": "obstacle",
    "roadblock or barrier": "obstacle",
    "pole or bollard": "obstacle",
    "trash can": "obstacle",
    "dog": "obstacle",
    "tree or vegetation": "obstacle",
}

SIDEWALK_HAZARD_LOW_PRIORITY_CLASSES = {"tree or vegetation"}
SIDEWALK_HAZARD_DYNAMIC_CLASSES = {"dog"}

TRAFFIC_CLASS_MAP = {
    "zebra cross": "crosswalk",
    "r signal": "red_light",
    "g signal": "green_light",
    "y signal": "yellow_light",
}

PEDESTRIAN_KEYS = {"person", "pedestrian"}
WALKWAY_KEYS = {"sidewalk", "walkway", "footpath", "path", "pavement", "curb", "curb ramp"}
ROAD_KEYS = {"road", "street", "lane", "drivable", "vehicle area", "motor vehicle"}
CROSSWALK_KEYS = {"crosswalk", "zebra", "zebra crossing", "crossing"}

OBSTACLE_KEYS = {
    "obstacle",
    "car",
    "truck",
    "bus",
    "vehicle",
    "van",
    "motorcycle",
    "motorbike",
    "bicycle",
    "bike",
    "bench",
    "chair",
    "fire hydrant",
    "hydrant",
    "potted plant",
    "backpack",
    "suitcase",
    "umbrella",
    "barrier",
    "barricade",
    "cone",
    "box",
    "cart",
    "trash",
    "trash can",
    "ashcan",
    "pole",
    "street light",
    "streetlight",
    "fence",
    "railing",
    "sign",
    "signboard",
}


def load_detection_json(path: str | Path) -> list[dict[str, Any]]:
    """Load raw detections from a JSON file.

    Accepted formats:
    - a plain list of detection dictionaries
    - {"detections": [...]} or {"results": [...]} wrappers
    """

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("detections", "results", "predictions"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    raise ValueError(f"unsupported detection JSON format: {path}")


def detections_to_unified(
    detections: Iterable[Any],
    frame_id: int,
    timestamp: float | None = None,
    source_model: str | None = None,
    source_type: str | None = None,
    class_semantics: dict[str, str] | None = None,
) -> list[UnifiedDetection]:
    ts = time.time() if timestamp is None else float(timestamp)
    out: list[UnifiedDetection] = []
    for raw in detections:
        try:
            out.append(
                detection_to_unified(
                    raw,
                    frame_id=frame_id,
                    timestamp=ts,
                    source_model=source_model,
                    source_type=source_type,
                    class_semantics=class_semantics,
                )
            )
        except ValueError:
            # Keep the adapter tolerant: one malformed detection should not kill
            # an offline conversion or board-side logging pass.
            continue
    return out


def detection_to_unified(
    raw: Any,
    frame_id: int,
    timestamp: float | None = None,
    source_model: str | None = None,
    source_type: str | None = None,
    class_semantics: dict[str, str] | None = None,
) -> UnifiedDetection:
    data = _as_mapping(raw)
    raw_class = _first_present(data, "class_name", "name", "label", "class", default="")
    meta = _meta_from_data(data)
    class_name = normalize_class_name(str(raw_class), meta=meta)
    bbox = _extract_bbox(data)
    confidence = float(_first_present(data, "confidence", "conf", "score", default=1.0))
    class_id = _first_present(data, "class_id", "cls", "label_id", default=None)
    track_id = _first_present(data, "track_id", "id", default=None)
    raw_source = str(_first_present(data, "source", "source_model", default="unknown"))
    obstacle_family = _sidewalk_hazard_class_family(str(raw_class))
    resolved_source_model = source_model or infer_source_model(raw_source, class_name, raw_class_name=str(raw_class))
    resolved_source_type = source_type or infer_source_type(raw_source, resolved_source_model, class_name, meta)

    attributes = {
        "raw_class_name": str(raw_class),
        "raw_source": raw_source,
    }
    if obstacle_family:
        attributes.update(obstacle_family)
    if meta:
        attributes["meta"] = meta
    if class_semantics and class_name in class_semantics:
        attributes["semantic_role"] = class_semantics[class_name]

    return UnifiedDetection(
        frame_id=int(frame_id),
        timestamp=time.time() if timestamp is None else float(timestamp),
        source_model=resolved_source_model,
        source_type=resolved_source_type,
        class_name=class_name,
        bbox=bbox,
        confidence=confidence,
        class_id=int(class_id) if class_id is not None and str(class_id).strip() != "" else None,
        track_id=track_id,
        region=RegionInfo(),
        attributes=attributes,
    )


def normalize_class_name(raw_class_name: str, meta: dict[str, Any] | None = None) -> str:
    name = _clean_name(raw_class_name)
    meta = meta or {}
    traffic_state = _clean_name(str(meta.get("traffic_light_state", "")))

    if name in SIDEWALK_HAZARD_CLASS_MAP:
        return SIDEWALK_HAZARD_CLASS_MAP[name]
    if name in TRAFFIC_CLASS_MAP:
        return TRAFFIC_CLASS_MAP[name]

    if traffic_state in {"red", "wait_on", "wait on", "stop"}:
        return "red_light"
    if traffic_state == "green":
        return "green_light"
    if traffic_state == "yellow":
        return "yellow_light"
    if traffic_state in {"unknown", "off", "unlit"}:
        return "unknown_light"

    if any(key in name for key in CROSSWALK_KEYS):
        return "crosswalk"
    if "traffic light" in name or "traffic_light" in name or name.endswith(" light"):
        if "red" in name or "wait" in name:
            return "red_light"
        if "green" in name:
            return "green_light"
        if "yellow" in name:
            return "yellow_light"
        return "unknown_light"
    if name in PEDESTRIAN_KEYS or any(key == name for key in PEDESTRIAN_KEYS):
        return "person"
    if name in WALKWAY_KEYS or any(key in name for key in WALKWAY_KEYS):
        return "walkway"
    if name in ROAD_KEYS or any(key in name for key in ROAD_KEYS):
        return "road"
    if name in OBSTACLE_KEYS or any(key in name for key in OBSTACLE_KEYS):
        return "obstacle"
    if name in {"red_light", "green_light", "yellow_light", "unknown_light"}:
        return name
    if name in AREA_CLASSES:
        return name
    return name.replace(" ", "_") or "unknown"


def infer_source_model(raw_source: str, class_name: str, raw_class_name: str | None = None) -> str:
    source = _clean_name(raw_source)
    raw_name = _clean_name(raw_class_name or "")
    if "segformer" in source or class_name in {"road", "walkway"}:
        return "road_model"
    if raw_name in SIDEWALK_HAZARD_CLASS_MAP or any(key in source for key in {"obstacle", "sidewalk", "hazard", "tw0521"}):
        if class_name in {"obstacle", "person"}:
            return "obstacle_yolo_model"
    if "yolo" in source or class_name in {"crosswalk", "red_light", "green_light", "yellow_light", "unknown_light"}:
        return "traffic_crosswalk_model"
    return "unknown_model"


def infer_source_type(
    raw_source: str,
    source_model: str,
    class_name: str,
    meta: dict[str, Any] | None = None,
) -> str:
    source = _clean_name(raw_source)
    meta = meta or {}
    if "segformer" in source or "segformer_label" in meta or source_model == "road_model":
        return "segmentation_region" if class_name in AREA_CLASSES else "object_detection"
    if "yolo" in source or source_model in {"traffic_crosswalk_model", "obstacle_yolo_model"}:
        return "object_detection"
    return "segmentation_region" if class_name in AREA_CLASSES else "object_detection"


def unified_to_jsonable(detections: Iterable[UnifiedDetection]) -> list[dict[str, Any]]:
    return [det.to_dict() for det in detections]


def write_unified_json(path: str | Path, detections: Iterable[UnifiedDetection]) -> None:
    payload = {"detections": unified_to_jsonable(detections)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _as_mapping(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    data: dict[str, Any] = {}
    for key in ("class_name", "confidence", "bbox", "class_id", "source", "meta"):
        if hasattr(raw, key):
            data[key] = getattr(raw, key)
    if data:
        return data
    raise ValueError(f"unsupported detection object: {type(raw)!r}")


def _meta_from_data(data: dict[str, Any]) -> dict[str, Any]:
    meta = data.get("meta")
    return dict(meta) if isinstance(meta, dict) else {}


def _first_present(data: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = data.get(key)
        if value is not None:
            return value
    return default


def _extract_bbox(data: dict[str, Any]) -> tuple[float, float, float, float]:
    raw_bbox = data.get("bbox")
    if raw_bbox is None:
        raw_bbox = data.get("box")
    if raw_bbox is None:
        keys = ("x1", "y1", "x2", "y2")
        if all(key in data for key in keys):
            raw_bbox = [data[key] for key in keys]
    if raw_bbox is None:
        raise ValueError("detection missing bbox")
    return coerce_bbox(tuple(float(v) for v in raw_bbox))


def _sidewalk_hazard_class_family(raw_class_name: str) -> dict[str, Any]:
    name = _clean_name(raw_class_name)
    if name not in SIDEWALK_HAZARD_CLASS_MAP:
        return {}

    attributes: dict[str, Any] = {
        "source_family": "sidewalk_obstacle_yolo",
        "sidewalk_hazard_class": name.replace(" ", "_"),
    }
    if name in SIDEWALK_HAZARD_LOW_PRIORITY_CLASSES:
        attributes.update(
            {
                "hazard_priority": "low",
                "environment_obstacle": True,
                "requires_near_or_in_path": True,
            }
        )
    if name in SIDEWALK_HAZARD_DYNAMIC_CLASSES:
        attributes["dynamic_hazard"] = True
    return attributes


def _clean_name(name: str) -> str:
    return name.strip().lower().replace("-", " ").replace("_", " ")
