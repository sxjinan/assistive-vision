from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2  # type: ignore


@dataclass(frozen=True)
class K1SpacemitYoloConfig:
    worker_binary: Path
    model: Path
    labels: Path
    preset: str
    provider: str = "spacemit"
    conf_thres: float = 0.25
    iou_thres: float = 0.45
    max_det: int = 300
    warmup: int = 0
    repeat: int = 1
    project_dir: Path | None = None
    run_name: str = "k1_spacemit_yolo"
    raw_source: str = "k1_spacemit_yolo_int8"
    class_map: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], project_root: Path, output_dir: Path) -> "K1SpacemitYoloConfig":
        preset = str(data.get("preset") or _infer_preset(data))
        raw_model = data.get("model") or data.get("onnx") or data.get("int8_onnx")
        if not raw_model:
            raise ValueError("K1 SpacemiT YOLO config requires model/onnx/int8_onnx")
        raw_labels = data.get("labels")
        if not raw_labels:
            raise ValueError("K1 SpacemiT YOLO config requires labels")
        return cls(
            worker_binary=_resolve_path(
                data.get("worker_binary", "tools/k1_runtime/build/k1_yolo_int8_worker"),
                project_root,
            ),
            model=_resolve_path(raw_model, project_root),
            labels=_resolve_path(raw_labels, project_root),
            preset=preset,
            provider=str(data.get("provider", "spacemit")),
            conf_thres=float(data.get("conf_thres", 0.25)),
            iou_thres=float(data.get("iou_thres", 0.45)),
            max_det=int(data.get("max_det", 300)),
            warmup=int(data.get("warmup", 0)),
            repeat=max(1, int(data.get("repeat", 1))),
            project_dir=_resolve_path(data["project_dir"], project_root)
            if data.get("project_dir")
            else (output_dir / "k1_spacemit_runs"),
            run_name=str(data.get("run_name", f"k1_{preset}")),
            raw_source=str(data.get("raw_source", f"k1_spacemit_{preset}_int8")),
            class_map={str(k): str(v) for k, v in (data.get("class_map", {}) or {}).items()},
        )


class K1SpacemitYoloBackend:
    """Resident K1 Muse Pro ONNX Runtime/SpaceMIT YOLO worker.

    The C++ worker keeps one INT8 ONNX session alive and decodes YOLOv5 raw
    heads on CPU. This Python wrapper adapts its JSONL protocol to the mainline
    raw detection format.
    """

    def __init__(self, config: K1SpacemitYoloConfig):
        self.config = config
        self._worker: subprocess.Popen[str] | None = None
        self._worker_stderr: Any | None = None

    def infer_image(self, image_path: str | Path) -> list[dict[str, Any]]:
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"image not found: {image_path}")
        worker = self._ensure_worker()
        request_id = uuid4().hex
        request = {"id": request_id, "image_path": str(image_path.resolve())}
        assert worker.stdin is not None
        assert worker.stdout is not None
        worker.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        worker.stdin.flush()
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError(f"K1 SpacemiT YOLO worker stopped unexpectedly; see {self._worker_log_path()}")
        response = json.loads(line)
        if response.get("id") != request_id:
            raise RuntimeError(f"unexpected K1 worker response id: {response}")
        if not response.get("ok"):
            raise RuntimeError(f"K1 SpacemiT YOLO worker failed: {response.get('error')}")
        return [self._worker_detection_to_raw(item, image_path, response) for item in response.get("detections", [])]

    def infer_frame(self, frame: Any, frame_id: int, temp_dir: str | Path, keep_temp: bool = False) -> list[dict[str, Any]]:
        temp_root = Path(temp_dir)
        temp_root.mkdir(parents=True, exist_ok=True)
        temp_image = temp_root / f"{self.config.run_name}_frame_{int(frame_id):06d}.jpg"
        if not cv2.imwrite(str(temp_image), frame):
            raise RuntimeError(f"failed to write temporary K1 YOLO frame: {temp_image}")
        try:
            return self.infer_image(temp_image)
        finally:
            if not keep_temp:
                temp_image.unlink(missing_ok=True)

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if self._worker is not None and self._worker.poll() is None:
            return self._worker
        cfg = self.config
        if not cfg.worker_binary.exists():
            raise FileNotFoundError(f"K1 YOLO worker binary not found: {cfg.worker_binary}")
        cfg.project_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(cfg.worker_binary),
            "--server",
            "--preset",
            cfg.preset,
            "--provider",
            cfg.provider,
            "--model",
            str(cfg.model),
            "--labels",
            str(cfg.labels),
            "--conf",
            str(cfg.conf_thres),
            "--iou",
            str(cfg.iou_thres),
            "--max-det",
            str(cfg.max_det),
            "--warmup",
            str(cfg.warmup),
            "--repeat",
            str(cfg.repeat),
        ]
        env = os.environ.copy()
        self._worker_log_path().parent.mkdir(parents=True, exist_ok=True)
        self._worker_stderr = self._worker_log_path().open("a", encoding="utf-8", errors="replace")
        self._worker = subprocess.Popen(
            cmd,
            cwd=str(cfg.worker_binary.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._worker_stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        return self._worker

    def _worker_detection_to_raw(
        self,
        item: dict[str, Any],
        image_path: Path,
        response: dict[str, Any],
    ) -> dict[str, Any]:
        raw_name = str(item.get("class_name", f"class_{item.get('class_id')}"))
        class_name = self.config.class_map.get(raw_name, raw_name)
        return {
            "class_name": class_name,
            "confidence": float(item.get("confidence", 0.0)),
            "bbox": [float(v) for v in item.get("bbox", [0, 0, 0, 0])],
            "class_id": int(item["class_id"]) if item.get("class_id") is not None else None,
            "source": self.config.raw_source,
            "meta": {
                "raw_class_name": raw_name,
                "image_path": str(image_path),
                "runner": "k1_spacemit_ort_worker",
                "preset": response.get("preset"),
                "provider": response.get("provider"),
                "timing_ms": response.get("timing_ms", {}),
                "raw_start_output": response.get("raw_start_output"),
            },
        }

    def _worker_log_path(self) -> Path:
        return (self.config.project_dir or Path(".")) / self.config.run_name / "k1_worker_stderr.txt"

    def close(self) -> None:
        if self._worker is not None and self._worker.poll() is None:
            try:
                assert self._worker.stdin is not None
                self._worker.stdin.write(json.dumps({"id": uuid4().hex, "cmd": "shutdown"}) + "\n")
                self._worker.stdin.flush()
            except Exception:
                pass
            try:
                self._worker.terminate()
            except Exception:
                pass
        if self._worker_stderr is not None:
            try:
                self._worker_stderr.close()
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()


def _infer_preset(data: dict[str, Any]) -> str:
    name = str(data.get("name") or data.get("run_name") or data.get("raw_source") or "").lower()
    if "obstacle" in name:
        return "obstacle_yolo"
    return "traffic_crosswalk"


def _resolve_path(raw: str | Path, root: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (root / path).resolve()
