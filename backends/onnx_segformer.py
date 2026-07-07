from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np


@dataclass
class OnnxSegFormerConfig:
    model: Path
    labels_config: Path | None = None
    providers: list[str] = field(default_factory=lambda: ["CPUExecutionProvider"])
    num_threads: int = 2
    input_size: int = 256
    image_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    image_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    min_area_ratio: float = 0.01
    min_component_pixels: int = 400
    max_components_per_label: int = 2
    source: str = "onnx_segformer"

    @classmethod
    def from_dict(cls, data: dict[str, Any], project_root: Path) -> "OnnxSegFormerConfig":
        model = _resolve_path(data.get("model") or data.get("model_path"), project_root)
        labels_raw = data.get("labels_config") or data.get("config_json") or data.get("id2label")
        labels_config = _resolve_path(labels_raw, project_root) if labels_raw else None
        return cls(
            model=model,
            labels_config=labels_config,
            providers=[str(item) for item in data.get("providers", ["CPUExecutionProvider"])],
            num_threads=int(data.get("num_threads", 2)),
            input_size=int(data.get("input_size", 256)),
            image_mean=tuple(float(v) for v in data.get("image_mean", [0.485, 0.456, 0.406])),  # type: ignore[arg-type]
            image_std=tuple(float(v) for v in data.get("image_std", [0.229, 0.224, 0.225])),  # type: ignore[arg-type]
            min_area_ratio=float(data.get("min_area_ratio", 0.01)),
            min_component_pixels=int(data.get("min_component_pixels", 400)),
            max_components_per_label=int(data.get("max_components_per_label", 2)),
            source=str(data.get("raw_source") or data.get("source") or "onnx_segformer"),
        )


class OnnxSegFormerBackend:
    def __init__(self, cfg: OnnxSegFormerConfig):
        self.cfg = cfg
        import onnxruntime as ort  # type: ignore

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = max(1, int(cfg.num_threads))
        available = set(ort.get_available_providers())
        providers = [provider for provider in cfg.providers if provider in available]
        if not providers:
            providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else list(available)
        self.session = ort.InferenceSession(str(cfg.model), sess_options=session_options, providers=providers)
        self.providers = providers
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.id2label = _load_id2label(cfg.labels_config)

    def infer(self, frame: np.ndarray) -> list[dict[str, Any]]:
        tensor = self._preprocess(frame)
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        seg = self._segmentation_from_outputs(outputs)
        if seg.shape != frame.shape[:2]:
            seg = cv2.resize(seg.astype(np.int32), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        return self._mask_to_detections(seg.astype(np.int32), frame.shape[:2])

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        size = max(1, int(self.cfg.input_size))
        resized = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array(self.cfg.image_mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(self.cfg.image_std, dtype=np.float32).reshape(1, 1, 3)
        normalized = (rgb - mean) / std
        return np.transpose(normalized, (2, 0, 1))[None, ...].astype(np.float32)

    def _segmentation_from_outputs(self, outputs: list[np.ndarray]) -> np.ndarray:
        if not outputs:
            raise RuntimeError("onnx_segformer returned no outputs")
        output = outputs[0]
        if output.ndim == 4:
            if output.shape[1] > 1:
                return np.argmax(output[0], axis=0).astype(np.int32)
            return output[0, 0].astype(np.int32)
        if output.ndim == 3:
            if output.shape[0] == 1:
                return output[0].astype(np.int32)
            return np.argmax(output, axis=0).astype(np.int32)
        if output.ndim == 2:
            return output.astype(np.int32)
        raise RuntimeError(f"unsupported onnx_segformer output shape: {output.shape}")

    def _mask_to_detections(self, seg: np.ndarray, shape: tuple[int, int]) -> list[dict[str, Any]]:
        h, w = shape
        total_pixels = float(max(1, h * w))
        detections: list[dict[str, Any]] = []
        area_by_label: list[tuple[str, int, np.ndarray, str, int]] = []

        for class_id, label in self.id2label.items():
            role = _role_for_label(label)
            if role is None:
                continue
            mask = (seg == class_id).astype(np.uint8)
            area = int(mask.sum())
            if area < max(self.cfg.min_component_pixels, int(total_pixels * self.cfg.min_area_ratio)):
                continue
            area_by_label.append((label, area, mask, role, class_id))

        area_by_label.sort(key=lambda item: item[1], reverse=True)
        for label, _, mask, role, class_id in area_by_label:
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            components: list[tuple[int, tuple[float, float, float, float], float]] = []
            for comp_id in range(1, num_labels):
                comp_area = int(stats[comp_id, cv2.CC_STAT_AREA])
                if comp_area < self.cfg.min_component_pixels:
                    continue
                x = int(stats[comp_id, cv2.CC_STAT_LEFT])
                y = int(stats[comp_id, cv2.CC_STAT_TOP])
                ww = int(stats[comp_id, cv2.CC_STAT_WIDTH])
                hh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
                bbox = (float(x), float(y), float(x + ww), float(y + hh))
                confidence = min(0.99, float(comp_area / total_pixels))
                components.append((comp_area, bbox, confidence))

            components.sort(key=lambda item: item[0], reverse=True)
            for comp_area, bbox, confidence in components[: self.cfg.max_components_per_label]:
                detections.append(
                    {
                        "class_name": role,
                        "confidence": confidence,
                        "bbox": list(bbox),
                        "class_id": class_id,
                        "source": self.cfg.source,
                        "meta": {
                            "segformer_label": label,
                            "segformer_area": comp_area,
                            "providers": list(self.providers),
                        },
                    }
                )

        detections.sort(key=lambda det: float(det["confidence"]), reverse=True)
        return detections


def _resolve_path(raw: Any, root: Path) -> Path:
    if not raw:
        raise ValueError("missing onnx_segformer path")
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = (root / path).resolve()
    return path


def _load_id2label(path: Path | None) -> dict[int, str]:
    if path is None:
        return _ade20k_minimal_id2label()
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("id2label", data) if isinstance(data, dict) else data
    if isinstance(raw, dict):
        return {int(k): str(v).strip().lower() for k, v in raw.items()}
    if isinstance(raw, list):
        return {idx: str(value).strip().lower() for idx, value in enumerate(raw)}
    return _ade20k_minimal_id2label()


def _ade20k_minimal_id2label() -> dict[int, str]:
    return {
        6: "road",
        11: "sidewalk",
        12: "person",
        20: "car",
        32: "fence",
        38: "railing",
        43: "signboard",
        52: "path",
        53: "stairs",
        69: "bench",
        80: "bus",
        83: "truck",
        87: "streetlight",
    }


def _role_for_label(label: str) -> str | None:
    label = label.strip().lower()
    if label in {"sidewalk", "path", "footpath", "walkway", "pavement"}:
        return "walkway"
    if label in {"road", "street"}:
        return "road"
    if label in {"stairs", "step", "stair", "stairway"}:
        return "stairs"
    if label in {"person", "pedestrian"}:
        return "person"
    if label in {
        "car",
        "truck",
        "bus",
        "bicycle",
        "motorbike",
        "motorcycle",
        "bench",
        "pole",
        "street light",
        "streetlight",
        "fence",
        "railing",
        "sign",
        "signboard",
        "trash can",
        "ashcan",
        "hydrant",
        "fire hydrant",
        "barricade",
        "barrier",
        "cone",
    }:
        return "obstacle"
    return None
