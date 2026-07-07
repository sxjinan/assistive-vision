from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2  # type: ignore
import yaml


@dataclass(frozen=True)
class TrafficYoloV5Config:
    repo_dir: Path
    weights: Path
    data: Path
    python: str = sys.executable
    image_size: int = 640
    conf_thres: float = 0.25
    iou_thres: float = 0.45
    device: str = "cpu"
    project_dir: Path | None = None
    run_name: str = "traffic_yolov5"
    use_compat_stubs: bool = False
    runner: str = "persistent"
    raw_source: str = "yolov5_best_pt"
    class_map: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], project_root: Path, output_dir: Path) -> "TrafficYoloV5Config":
        repo_dir = _resolve_path(data["isolated_repo"], project_root)
        return cls(
            repo_dir=repo_dir,
            weights=_resolve_path(data["weights"], project_root),
            data=_resolve_path(data.get("data", repo_dir / "data" / "crosswalk.yaml"), project_root),
            python=str(data.get("python", sys.executable)),
            image_size=int(data.get("image_size", 640)),
            conf_thres=float(data.get("conf_thres", 0.25)),
            iou_thres=float(data.get("iou_thres", 0.45)),
            device=str(data.get("device", "cpu")),
            project_dir=_resolve_path(data["project_dir"], project_root)
            if data.get("project_dir")
            else (output_dir / "yolov5_runs"),
            run_name=str(data.get("run_name", "traffic_yolov5")),
            use_compat_stubs=bool(data.get("use_compat_stubs", False)),
            runner=str(data.get("runner", "persistent")),
            raw_source=str(data.get("raw_source", "yolov5_best_pt")),
            class_map={str(k): str(v) for k, v in (data.get("class_map", {}) or {}).items()},
        )


class TrafficYoloV5Backend:
    """Run the isolated YOLOv5 traffic/crosswalk model.

    The default path starts a long-lived worker process in the configured
    YOLOv5/PyTorch environment, so `best.pt` is loaded once and reused across
    frames. The older detect.py subprocess path remains available by setting
    `runner: detect_subprocess` in the config.
    """

    def __init__(self, config: TrafficYoloV5Config):
        self.config = config
        self.labels = _load_names(config.data)
        self.class_map = config.class_map or _default_traffic_class_map()
        self._worker: subprocess.Popen[str] | None = None
        self._worker_stderr: Any | None = None

    def infer_image(self, image_path: str | Path) -> list[dict[str, Any]]:
        image_path = Path(image_path).resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"image not found: {image_path}")
        if self.config.runner == "persistent":
            return self._infer_image_persistent(image_path)
        width, height = _image_size(image_path)
        save_dir = self._run_detect(image_path)
        label_path = save_dir / "labels" / f"{image_path.stem}.txt"
        return self._parse_label_file(label_path, width=width, height=height)

    def infer_frame(self, frame: Any, frame_id: int, temp_dir: str | Path, keep_temp: bool = False) -> list[dict[str, Any]]:
        temp_root = Path(temp_dir)
        temp_root.mkdir(parents=True, exist_ok=True)
        temp_image = temp_root / f"{self.config.run_name}_frame_{int(frame_id):06d}.jpg"
        if not cv2.imwrite(str(temp_image), frame):
            raise RuntimeError(f"failed to write temporary YOLOv5 frame: {temp_image}")
        try:
            return self.infer_image(temp_image)
        finally:
            if not keep_temp:
                temp_image.unlink(missing_ok=True)

    def _run_detect(self, image_path: Path) -> Path:
        cfg = self.config
        detect_py = cfg.repo_dir / "detect.py"
        if not detect_py.exists():
            raise FileNotFoundError(f"detect.py not found: {detect_py}")
        cfg.project_dir.mkdir(parents=True, exist_ok=True)
        save_dir = cfg.project_dir / cfg.run_name
        label_path = save_dir / "labels" / f"{image_path.stem}.txt"
        if label_path.exists():
            label_path.unlink()
        cmd = [
            cfg.python,
            str(detect_py),
            "--weights",
            str(cfg.weights),
            "--source",
            str(image_path),
            "--data",
            str(cfg.data),
            "--imgsz",
            str(cfg.image_size),
            "--conf-thres",
            str(cfg.conf_thres),
            "--iou-thres",
            str(cfg.iou_thres),
            "--device",
            cfg.device,
            "--save-txt",
            "--save-conf",
            "--nosave",
            "--project",
            str(cfg.project_dir),
            "--name",
            cfg.run_name,
            "--exist-ok",
        ]
        env = os.environ.copy()
        if cfg.use_compat_stubs:
            stub_dir = Path(__file__).resolve().parents[1] / "compat" / "yolov5_stubs"
            env["PYTHONPATH"] = str(stub_dir) + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("YOLOv5_AUTOINSTALL", "false")
        result = subprocess.run(
            cmd,
            cwd=str(cfg.repo_dir),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            env=env,
        )
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "detect_stdout.txt").write_text(result.stdout, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            raise RuntimeError(f"YOLOv5 detect.py failed with code {result.returncode}; see {save_dir / 'detect_stdout.txt'}")
        return save_dir

    def _infer_image_persistent(self, image_path: Path) -> list[dict[str, Any]]:
        worker = self._ensure_worker()
        request_id = uuid4().hex
        request = {"id": request_id, "image_path": str(image_path)}
        assert worker.stdin is not None
        assert worker.stdout is not None
        worker.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        worker.stdin.flush()
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError(f"persistent YOLOv5 worker stopped unexpectedly; see {self._worker_log_path()}")
        response = json.loads(line)
        if response.get("id") != request_id:
            raise RuntimeError(f"unexpected YOLOv5 worker response id: {response}")
        if not response.get("ok"):
            raise RuntimeError(f"persistent YOLOv5 worker failed: {response.get('error')}")
        return [self._worker_detection_to_raw(item, image_path) for item in response.get("detections", [])]

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if self._worker is not None and self._worker.poll() is None:
            return self._worker
        cfg = self.config
        cfg.project_dir.mkdir(parents=True, exist_ok=True)
        worker_script = Path(__file__).resolve().with_name("yolov5_persistent_worker.py")
        cmd = [
            cfg.python,
            str(worker_script),
            "--repo-dir",
            str(cfg.repo_dir),
            "--weights",
            str(cfg.weights),
            "--data",
            str(cfg.data),
            "--imgsz",
            str(cfg.image_size),
            "--conf-thres",
            str(cfg.conf_thres),
            "--iou-thres",
            str(cfg.iou_thres),
            "--device",
            cfg.device,
        ]
        env = os.environ.copy()
        if cfg.use_compat_stubs:
            stub_dir = Path(__file__).resolve().parents[1] / "compat" / "yolov5_stubs"
            env["PYTHONPATH"] = str(stub_dir) + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("YOLOv5_AUTOINSTALL", "false")
        self._worker_log_path().parent.mkdir(parents=True, exist_ok=True)
        self._worker_stderr = self._worker_log_path().open("a", encoding="utf-8", errors="replace")
        self._worker = subprocess.Popen(
            cmd,
            cwd=str(cfg.repo_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._worker_stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        return self._worker

    def _worker_detection_to_raw(self, item: dict[str, Any], image_path: Path) -> dict[str, Any]:
        raw_name = str(item.get("raw_class_name", f"class_{item.get('class_id')}"))
        class_name = self.class_map.get(raw_name, raw_name)
        return {
            "class_name": class_name,
            "confidence": float(item.get("confidence", 0.0)),
            "bbox": [float(v) for v in item.get("bbox", [0, 0, 0, 0])],
            "class_id": int(item["class_id"]) if item.get("class_id") is not None else None,
            "source": self.config.raw_source,
            "meta": {
                "raw_class_name": raw_name,
                "image_path": str(image_path),
                "runner": "persistent_worker",
            },
        }

    def _worker_log_path(self) -> Path:
        return (self.config.project_dir or Path(".")) / self.config.run_name / "persistent_worker_stderr.txt"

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

    def _parse_label_file(self, label_path: Path, width: int, height: int) -> list[dict[str, Any]]:
        detections: list[dict[str, Any]] = []
        if not label_path.exists():
            return detections
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = int(float(parts[0]))
            xc, yc, bw, bh = [float(v) for v in parts[1:5]]
            confidence = float(parts[5]) if len(parts) >= 6 else 1.0
            raw_name = self.labels[class_id] if 0 <= class_id < len(self.labels) else f"class_{class_id}"
            class_name = self.class_map.get(raw_name, raw_name)
            x1 = (xc - bw / 2.0) * width
            y1 = (yc - bh / 2.0) * height
            x2 = (xc + bw / 2.0) * width
            y2 = (yc + bh / 2.0) * height
            detections.append(
                {
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2],
                    "class_id": class_id,
                    "source": self.config.raw_source,
                    "meta": {
                        "raw_class_name": raw_name,
                        "label_file": str(label_path),
                    },
                }
            )
        return detections


def _load_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = data.get("names", [])
    if isinstance(names, dict):
        return [str(names[idx]) for idx in sorted(names)]
    return [str(name) for name in names]


def _default_traffic_class_map() -> dict[str, str]:
    return {
        "Zebra_Cross": "crosswalk",
        "R_Signal": "red_light",
        "G_Signal": "green_light",
    }


def _image_size(image_path: Path) -> tuple[int, int]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"failed to load image: {image_path}")
    height, width = image.shape[:2]
    return int(width), int(height)


def _resolve_path(raw: str | Path, root: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (root / path).resolve()
