from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import cv2  # type: ignore
import numpy as np
import yaml

try:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore
except Exception:  # pragma: no cover - optional display dependency
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore
    ImageFont = None  # type: ignore

from backends import (
    K1SpacemitYoloBackend,
    K1SpacemitYoloConfig,
    ObstacleYoloV5Backend,
    ObstacleYoloV5Config,
    OnnxSegFormerBackend,
    OnnxSegFormerConfig,
    PynqVartYoloBackend,
    PynqVartYoloConfig,
    TrafficYoloV5Backend,
    TrafficYoloV5Config,
    resolve_hf_model_id,
)
from fusion import (
    AnnouncementConfig,
    AnnouncementManager,
    AreaConflictConfig,
    FusionStateMachine,
    ModelScheduler,
    RegionMappingConfig,
    SchedulerConfig,
    SemanticEvent,
    SemanticEventBuilder,
    SemanticEventConfig,
    StateMachineConfig,
    TemporalMemory,
    TemporalMemoryConfig,
    UnifiedDetection,
    map_detections_to_regions,
    resolve_area_conflicts,
    traffic_attention_for_events,
)
from fusion.adapters import detections_to_unified
from runtime.audio import AudioPlaybackConfig, AudioPlayer
from runtime.execution_channels import ExecutionRouter


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class StreamRunConfig:
    cfg: dict[str, Any]
    output_dir: Path
    enabled_models: set[str] = field(default_factory=lambda: {"road_model", "traffic_crosswalk_model", "obstacle_yolo_model"})
    max_frames: int | None = None
    frame_stride: int = 1
    start_frame: int = 0
    timestamp_mode: str = "wall"
    camera_index: int = 0
    camera_json: str | None = None
    camera_width: int = 1920
    camera_height: int = 1080
    camera_device: str | None = None
    camera_fps: int = 30
    camera_pixel_format: str = "MJPG"
    camera_warmup_reads: int = 5
    gst_pipeline: str | None = None
    keep_temp_frames: bool = False
    display: bool = False
    display_backend: str = "window"
    display_fullscreen: bool = False
    display_window_width: int | None = None
    display_window_height: int | None = None
    display_gain: float = 1.0
    display_beta: int = 0
    display_debug_overlay: bool = False
    display_force_full_repaint: bool = True
    display_max_road_box_area_ratio: float = 0.85
    display_gst_sink: str = "auto"
    display_gst_pipeline: str | None = None
    display_gst_scale: str = "stretch"
    framebuffer_device: str = "/dev/fb0"
    framebuffer_scale: str = "fit"
    kms_device: str = "/dev/dri/card1"
    kms_helper: str = "board_deploy/k1_muse_pro/kms_display_raw"
    kms_width: int = 800
    kms_height: int = 480
    kms_scale: str = "stretch"
    print_each_frame: bool = True
    save_annotated_video: bool = False
    annotated_video_name: str = "annotated.mp4"
    annotation_source: str = "detections"
    sync_playback: bool = False
    force_model_every_frame: bool = False
    run_all_models_every_frame: bool = False
    fill_idle_frames_with_model: bool = False
    scheduler_uses_wall_infer_time: bool = True
    async_road: bool = True
    audio_enabled: bool = False
    audio_device: str = "auto"
    audio_card: int = -1
    audio_volume: int = 12
    audio_timeout_sec: float = 12.0
    audio_espeak_voice: str = "cmn-latn-pinyin"
    audio_espeak_speed: int = 130
    audio_startup_text: str = ""
    audio_expire_sec: float = 8.0
    audio_wav_gain: float = 0.25
    audio_caption_delay_sec: float = 0.2
    audio_prompt_manifest: str = "assets/audio_prompts/manifest.json"
    audio_prefer_prompt_assets: bool = True
    navigation_enabled: bool = False
    target_distance_m: float | None = None
    target_status_json: str | None = None


@dataclass
class StreamRunResult:
    summary: dict[str, Any]
    output_dir: Path


@dataclass
class AsyncRoadJob:
    frame: Any
    frame_id: int
    timestamp: float
    keep_temp_frames: bool = False


@dataclass
class AsyncRoadCompleted:
    result: Any
    started_at: float
    finished_at: float
    source_frame_id: int
    source_timestamp: float


class AsyncRoadRunner:
    def __init__(self, execution_router: ExecutionRouter):
        self.execution_router = execution_router
        self._jobs: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._results: queue.Queue[AsyncRoadCompleted] = queue.Queue()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._busy = False
        self._thread = threading.Thread(target=self._run, name="async-road-worker", daemon=True)
        self._thread.start()

    def submit(self, frame: Any, frame_id: int, timestamp: float, keep_temp_frames: bool = False) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True
        job = AsyncRoadJob(
            frame=np.ascontiguousarray(frame.copy()),
            frame_id=int(frame_id),
            timestamp=float(timestamp),
            keep_temp_frames=bool(keep_temp_frames),
        )
        try:
            self._jobs.put_nowait(job)
        except queue.Full:
            with self._lock:
                self._busy = False
            return False
        return True

    def drain(self) -> list[AsyncRoadCompleted]:
        completed: list[AsyncRoadCompleted] = []
        while True:
            try:
                item = self._results.get_nowait()
            except queue.Empty:
                break
            with self._lock:
                self._busy = False
            completed.append(item)
        return completed

    def close(self, timeout_sec: float = 30.0) -> None:
        self._stop.set()
        try:
            self._jobs.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=max(0.1, float(timeout_sec)))
        if self._thread.is_alive():
            print("[stream] async road worker did not stop before timeout; exiting anyway.", file=sys.stderr)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if job is None:
                break
            started_at = time.time()
            result = self.execution_router.run_model(
                "road_model",
                frame=job.frame,
                frame_id=job.frame_id,
                timestamp=job.timestamp,
                keep_temp_frames=job.keep_temp_frames,
            )
            finished_at = time.time()
            self._results.put(
                AsyncRoadCompleted(
                    result=result,
                    started_at=started_at,
                    finished_at=finished_at,
                    source_frame_id=job.frame_id,
                    source_timestamp=job.timestamp,
                )
            )


class CachedModelBackends:
    def __init__(self, cfg: dict[str, Any], output_dir: Path):
        self.cfg = cfg
        self.output_dir = output_dir
        self._road_backend: Any | None = None
        self._traffic_backend: Any | None = None
        self._obstacle_backend: Any | None = None
        self._pynq_yolo_backend: PynqVartYoloBackend | None = None

    def close(self) -> None:
        for backend in (self._road_backend, self._traffic_backend, self._obstacle_backend, self._pynq_yolo_backend):
            close = getattr(backend, "close", None)
            if callable(close):
                close()
        self._road_backend = None
        self._traffic_backend = None
        self._obstacle_backend = None
        self._pynq_yolo_backend = None

    def infer_road(self, frame: Any) -> list[Any]:
        if self._road_backend is None:
            self._road_backend = self._create_road_backend()
        return self._road_backend.infer(frame)

    def infer_traffic(self, frame: Any, frame_id: int, keep_temp_frames: bool = False) -> list[dict[str, Any]]:
        if self._uses_pynq_vart_yolo("traffic_crosswalk"):
            return self._get_pynq_yolo_backend().infer_traffic(frame, frame_id=frame_id)
        if self._uses_k1_spacemit_yolo("traffic_crosswalk"):
            if self._traffic_backend is None:
                model_cfg = dict(self.cfg["models"]["traffic_crosswalk"])
                backend_cfg = K1SpacemitYoloConfig.from_dict(model_cfg, project_root=PROJECT_ROOT, output_dir=self.output_dir)
                self._traffic_backend = K1SpacemitYoloBackend(backend_cfg)
            return self._traffic_backend.infer_frame(
                frame,
                frame_id=frame_id,
                temp_dir=self.output_dir / "runtime_temp_frames",
                keep_temp=keep_temp_frames,
            )
        if self._traffic_backend is None:
            model_cfg = dict(self.cfg["models"]["traffic_crosswalk"])
            backend_cfg = TrafficYoloV5Config.from_dict(model_cfg, project_root=PROJECT_ROOT, output_dir=self.output_dir)
            self._traffic_backend = TrafficYoloV5Backend(backend_cfg)
        return self._traffic_backend.infer_frame(
            frame,
            frame_id=frame_id,
            temp_dir=self.output_dir / "runtime_temp_frames",
            keep_temp=keep_temp_frames,
        )

    def infer_obstacle(self, frame: Any, frame_id: int, keep_temp_frames: bool = False) -> list[dict[str, Any]]:
        if self._uses_pynq_vart_yolo("obstacle"):
            return self._get_pynq_yolo_backend().infer_obstacle(frame, frame_id=frame_id)
        if self._uses_k1_spacemit_yolo("obstacle"):
            if self._obstacle_backend is None:
                model_cfg = dict(self.cfg["models"]["obstacle"])
                backend_cfg = K1SpacemitYoloConfig.from_dict(model_cfg, project_root=PROJECT_ROOT, output_dir=self.output_dir)
                self._obstacle_backend = K1SpacemitYoloBackend(backend_cfg)
            return self._obstacle_backend.infer_frame(
                frame,
                frame_id=frame_id,
                temp_dir=self.output_dir / "runtime_temp_frames",
                keep_temp=keep_temp_frames,
            )
        if self._obstacle_backend is None:
            model_cfg = dict(self.cfg["models"]["obstacle"])
            backend_cfg = ObstacleYoloV5Config.from_dict(model_cfg, project_root=PROJECT_ROOT, output_dir=self.output_dir)
            self._obstacle_backend = ObstacleYoloV5Backend(backend_cfg)
        return self._obstacle_backend.infer_frame(
            frame,
            frame_id=frame_id,
            temp_dir=self.output_dir / "runtime_temp_frames",
            keep_temp=keep_temp_frames,
        )

    def dpu_yolo_backend_kind(self) -> str:
        if self._uses_k1_spacemit_yolo("traffic_crosswalk") or self._uses_k1_spacemit_yolo("obstacle"):
            return "k1_spacemit_ort"
        if self._uses_pynq_vart_yolo("traffic_crosswalk") or self._uses_pynq_vart_yolo("obstacle"):
            return "pynq_vart_yolo"
        return "yolov5_pt_compat"

    def road_backend_kind(self) -> str:
        model_cfg = self.cfg.get("models", {}).get("road", {})
        if isinstance(model_cfg, dict) and str(model_cfg.get("backend", "")) in {"onnx_segformer", "k1_onnx_segformer"}:
            return "onnx_segformer_cpu"
        return "hf_segformer"

    def _uses_pynq_vart_yolo(self, section: str) -> bool:
        model_cfg = self.cfg.get("models", {}).get(section, {})
        if not isinstance(model_cfg, dict):
            return False
        backend = str(model_cfg.get("backend", ""))
        runtime = self.cfg.get("runtime", {}) if isinstance(self.cfg, dict) else {}
        runtime_backend = str(runtime.get("dpu_yolo_backend", "")) if isinstance(runtime, dict) else ""
        return backend in {"dpu_yolo_xmodel", "pynq_vart_yolo"} or runtime_backend == "vart_xmodel"

    def _uses_k1_spacemit_yolo(self, section: str) -> bool:
        model_cfg = self.cfg.get("models", {}).get(section, {})
        if not isinstance(model_cfg, dict):
            return False
        backend = str(model_cfg.get("backend", ""))
        runtime = self.cfg.get("runtime", {}) if isinstance(self.cfg, dict) else {}
        runtime_backend = str(runtime.get("dpu_yolo_backend", "")) if isinstance(runtime, dict) else ""
        return backend in {"k1_spacemit_ort", "k1_spacemit_yolo", "spacemit_ort_yolo"} or runtime_backend == "k1_spacemit_ort"

    def _get_pynq_yolo_backend(self) -> PynqVartYoloBackend:
        if self._pynq_yolo_backend is None:
            backend_cfg = PynqVartYoloConfig.from_app_config(self.cfg, project_root=PROJECT_ROOT)
            self._pynq_yolo_backend = PynqVartYoloBackend(backend_cfg)
        return self._pynq_yolo_backend

    def _create_road_backend(self) -> Any:
        road_model_cfg = self.cfg.get("models", {}).get("road", {})
        if isinstance(road_model_cfg, dict) and str(road_model_cfg.get("backend", "")) in {"onnx_segformer", "k1_onnx_segformer"}:
            backend_cfg = OnnxSegFormerConfig.from_dict(road_model_cfg, project_root=PROJECT_ROOT)
            return OnnxSegFormerBackend(backend_cfg)

        legacy_root = (PROJECT_ROOT.parent / "assistive_vision").resolve()
        if str(legacy_root) not in sys.path:
            sys.path.insert(0, str(legacy_root))

        from detectors import create_backend  # type: ignore

        road_cfg_path = (PROJECT_ROOT / self.cfg["models"]["road"]["reference_config"]).resolve()
        with road_cfg_path.open("r", encoding="utf-8") as f:
            road_cfg = yaml.safe_load(f) or {}
        backend_cfg = dict(road_cfg.get("backend", {}))
        if backend_cfg.get("type") in {"hf_segformer", "segformer"}:
            backend_cfg["model_id"] = resolve_hf_model_id(
                str(backend_cfg.get("model_id", "nvidia/segformer-b0-finetuned-ade-512-512")),
                self.cfg.get("models", {}).get("road", {}),
            )
        return create_backend(backend_cfg)


class StreamingFusionEngine:
    def __init__(self, run_cfg: StreamRunConfig):
        self.run_cfg = run_cfg
        cfg = run_cfg.cfg
        self.region_cfg = RegionMappingConfig.from_dict(cfg.get("region", {}))
        self.area_conflict_cfg = AreaConflictConfig.from_dict(cfg.get("area_conflicts", {}))
        self.temporal = TemporalMemory(TemporalMemoryConfig.from_dict(cfg.get("temporal", {})))
        self.event_builder = SemanticEventBuilder(SemanticEventConfig.from_dict(cfg.get("semantic_events", {})))
        self.fsm = FusionStateMachine(StateMachineConfig.from_dict(cfg.get("state_machine", {})))
        self.scheduler = ModelScheduler(SchedulerConfig.from_dict(cfg.get("scheduler", {})))
        self.backends = CachedModelBackends(cfg, run_cfg.output_dir)
        self.execution_router = ExecutionRouter.from_config(cfg, self.backends)
        self.state = "INIT"
        self.active_events: list[SemanticEvent] = []
        self.last_forced_model: str | None = None
        self.force_slot_index = 0
        self.async_road_runner = AsyncRoadRunner(self.execution_router) if self._use_async_road() else None

    def process_frame(self, frame: Any, frame_id: int, timestamp: float) -> dict[str, Any]:
        (
            async_raw_detections,
            async_model_errors,
            async_models_completed,
            async_execution_records,
        ) = self._drain_async_road_results()
        decision = self.scheduler.decide(self.state, self.active_events, now=timestamp)
        models_to_run = _models_to_run(
            decision=decision,
            enabled_models=self.run_cfg.enabled_models,
            state=self.state,
            active_events=self.active_events,
            force_model_every_frame=self.run_cfg.force_model_every_frame,
            run_all_models_every_frame=self.run_cfg.run_all_models_every_frame,
            fill_idle_frames_with_model=self.run_cfg.fill_idle_frames_with_model,
            last_forced_model=self.last_forced_model,
            force_slot_index=self.force_slot_index,
        )
        if (self.run_cfg.force_model_every_frame or self.run_cfg.fill_idle_frames_with_model) and models_to_run:
            self.last_forced_model = models_to_run[-1]
            self.force_slot_index += 1
        raw_detections: list[Any] = list(async_raw_detections)
        model_errors: list[str] = list(async_model_errors)
        actual_models_run: list[str] = list(async_models_completed)
        execution_records: list[dict[str, Any]] = list(async_execution_records)
        async_models_submitted: list[str] = []

        if self.async_road_runner is not None and "road_model" in models_to_run:
            models_to_run = [model_name for model_name in models_to_run if model_name != "road_model"]
            if self.async_road_runner.submit(
                frame,
                frame_id=frame_id,
                timestamp=timestamp,
                keep_temp_frames=self.run_cfg.keep_temp_frames,
            ):
                self.scheduler.mark_started("road_model")
                async_models_submitted.append("road_model")

        for model_to_run in models_to_run:
            started_at = timestamp
            self.scheduler.mark_started(model_to_run)
            result = self.execution_router.run_model(
                model_to_run,
                frame=frame,
                frame_id=frame_id,
                timestamp=timestamp,
                keep_temp_frames=self.run_cfg.keep_temp_frames,
            )
            execution_records.append(result.to_dict())
            if result.success:
                raw_detections.extend(result.detections)
                finished_at = timestamp + result.elapsed_sec if self.run_cfg.scheduler_uses_wall_infer_time else timestamp
                self.scheduler.mark_success(model_to_run, started_at=started_at, finished_at=finished_at)
                actual_models_run.append(model_to_run)
            else:
                model_errors.append(f"{model_to_run}: {result.error}")
                failure_time = timestamp + max(0.0, result.elapsed_sec) if self.run_cfg.scheduler_uses_wall_infer_time else timestamp
                self.scheduler.mark_failure(model_to_run, now=failure_time)

        unified = detections_to_unified(
            raw_detections,
            frame_id=frame_id,
            timestamp=timestamp,
            class_semantics=self.run_cfg.cfg.get("classes", {}),
        )
        filtered_road_object_count = _road_object_detection_count(unified)
        unified = _filter_road_object_detections(unified)
        mapped = map_detections_to_regions(unified, frame.shape, self.region_cfg)
        resolved = resolve_area_conflicts(mapped, frame.shape, self.area_conflict_cfg, self.region_cfg)
        display_detections, display_suppressed_large_road_count = _display_detections(resolved, frame.shape, self.run_cfg)
        stable = self.temporal.update(resolved, now=timestamp)
        events = self.event_builder.update(stable, now=timestamp, model_stats=self._model_stats_context())
        cluster_event = _detection_obstacle_cluster_event(display_detections, self.run_cfg.cfg, timestamp)
        if cluster_event is not None and not any(event.event_type == cluster_event.event_type for event in events):
            events = [*events, cluster_event]
        snapshot = self.fsm.update(events, frame_id=frame_id, now=timestamp)
        self.state = snapshot.state
        self.active_events = events

        return {
            "frame_id": int(frame_id),
            "timestamp": float(timestamp),
            "actual_model_run": "+".join(actual_models_run) if actual_models_run else None,
            "actual_models_run": actual_models_run,
            "execution_records": execution_records,
            "async_models_submitted": async_models_submitted,
            "async_models_completed": async_models_completed,
            "model_error": "; ".join(model_errors) if model_errors else None,
            "model_errors": model_errors,
            "raw_detection_count": len(raw_detections),
            "filtered_road_object_count": filtered_road_object_count,
            "region_mapped_detection_count": len(resolved),
            "display_detection_count": len(display_detections),
            "display_suppressed_large_road_count": display_suppressed_large_road_count,
            "unified_detections": [det.to_dict() for det in unified],
            "region_mapped_detections": [det.to_dict() for det in resolved],
            "display_detections": [det.to_dict() for det in display_detections],
            "stable_objects": [obj.to_dict() for obj in stable],
            "semantic_events": [event.to_dict() for event in events],
            "state_snapshot": snapshot.to_dict(),
            "scheduler_decision": decision.to_dict(),
        }

    def transition_log(self) -> list[dict[str, Any]]:
        return self.fsm.transition_log()

    def close(self) -> None:
        if self.async_road_runner is not None:
            self.async_road_runner.close()
        self.backends.close()

    def _use_async_road(self) -> bool:
        if not self.run_cfg.async_road:
            return False
        enabled = set(self.run_cfg.enabled_models)
        return "road_model" in enabled and enabled != {"road_model"}

    def _drain_async_road_results(self) -> tuple[list[Any], list[str], list[str], list[dict[str, Any]]]:
        if self.async_road_runner is None:
            return [], [], [], []
        raw_detections: list[Any] = []
        model_errors: list[str] = []
        models_completed: list[str] = []
        execution_records: list[dict[str, Any]] = []
        for completed in self.async_road_runner.drain():
            result = completed.result
            record = result.to_dict()
            record.update(
                {
                    "async_result": True,
                    "source_frame_id": completed.source_frame_id,
                    "source_timestamp": completed.source_timestamp,
                    "started_at": completed.started_at,
                    "finished_at": completed.finished_at,
                }
            )
            execution_records.append(record)
            if result.success:
                raw_detections.extend(result.detections)
                started_at = completed.started_at if self.run_cfg.scheduler_uses_wall_infer_time else completed.source_timestamp
                finished_at = completed.finished_at if self.run_cfg.scheduler_uses_wall_infer_time else completed.source_timestamp
                self.scheduler.mark_success("road_model", started_at=started_at, finished_at=finished_at)
                models_completed.append("road_model")
            else:
                model_errors.append(f"road_model: {result.error}")
                failure_time = completed.finished_at if self.run_cfg.scheduler_uses_wall_infer_time else completed.source_timestamp
                self.scheduler.mark_failure("road_model", now=failure_time)
        return raw_detections, model_errors, models_completed, execution_records

    def _model_stats_context(self) -> dict[str, Any]:
        return {
            "road_model": self.scheduler.road_stats.to_dict(),
            "traffic_crosswalk_model": self.scheduler.traffic_stats.to_dict(),
            "obstacle_yolo_model": self.scheduler.obstacle_stats.to_dict(),
        }


def run_video_stream(video_path: str | Path, run_cfg: StreamRunConfig) -> StreamRunResult:
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if run_cfg.start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(run_cfg.start_frame))
    source_info = {"type": "video", "path": str(path), "fps": fps}
    try:
        return _run_capture_loop(cap, run_cfg, source_info=source_info)
    finally:
        cap.release()


def run_camera_stream(run_cfg: StreamRunConfig) -> StreamRunResult:
    if run_cfg.camera_json or run_cfg.gst_pipeline or run_cfg.camera_device:
        pipeline = build_camera_pipeline(
            camera_json=run_cfg.camera_json,
            width=run_cfg.camera_width,
            height=run_cfg.camera_height,
            camera_device=run_cfg.camera_device,
            fps=run_cfg.camera_fps,
            pixel_format=run_cfg.camera_pixel_format,
            gst_pipeline=run_cfg.gst_pipeline,
        )
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        source_info = {"type": "camera", "backend": "gstreamer", "pipeline": pipeline}
    else:
        cap = cv2.VideoCapture(int(run_cfg.camera_index))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(run_cfg.camera_width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(run_cfg.camera_height))
        source_info = {"type": "camera", "backend": "opencv_index", "camera_index": int(run_cfg.camera_index)}

    if not cap.isOpened():
        raise RuntimeError(f"failed to open camera source: {source_info}")
    try:
        for _ in range(max(0, int(run_cfg.camera_warmup_reads))):
            cap.read()
        return _run_capture_loop(cap, run_cfg, source_info=source_info)
    finally:
        cap.release()


def build_camera_pipeline(
    camera_json: str | None,
    width: int = 1920,
    height: int = 1080,
    camera_device: str | None = None,
    fps: int = 30,
    pixel_format: str = "MJPG",
    gst_pipeline: str | None = None,
) -> str:
    if gst_pipeline:
        return gst_pipeline
    if camera_device:
        fmt = str(pixel_format or "MJPG").upper()
        if fmt in {"MJPG", "MJPEG", "JPEG"}:
            return (
                f"v4l2src device={camera_device} ! "
                f"image/jpeg,width={int(width)},height={int(height)},framerate={int(fps)}/1 ! "
                "jpegdec ! videoconvert ! video/x-raw,format=BGR ! "
                "appsink drop=1 max-buffers=1 sync=false"
            )
        return (
            f"v4l2src device={camera_device} ! "
            f"video/x-raw,format={fmt},width={int(width)},height={int(height)},framerate={int(fps)}/1 ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=1 max-buffers=1 sync=false"
        )
    if not camera_json:
        raise ValueError("camera_json or camera_device is required when gst_pipeline is not provided")
    return (
        f"spacemitsrc location={camera_json} close-dmabuf=1 ! "
        f"video/x-raw,format=NV12,width={int(width)},height={int(height)} ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=1 max-buffers=1 sync=false"
    )


class FramebufferDisplay:
    def __init__(self, device: str = "/dev/fb0", scale: str = "fit"):
        self.device = str(device)
        self.scale = str(scale or "fit").lower()
        fb_name = Path(self.device).name
        self.sysfs_dir = Path("/sys/class/graphics") / fb_name
        self.width, self.height = self._read_virtual_size()
        self.bits_per_pixel = self._read_int(self.sysfs_dir / "bits_per_pixel")
        if self.bits_per_pixel not in {16, 24, 32}:
            raise RuntimeError(f"unsupported framebuffer bpp: {self.bits_per_pixel}")
        self.bytes_per_pixel = self.bits_per_pixel // 8
        self.row_bytes = self.width * self.bytes_per_pixel
        self.stride = self._read_int(self.sysfs_dir / "stride", default=self.row_bytes)
        if self.stride < self.row_bytes:
            raise RuntimeError(f"invalid framebuffer stride {self.stride}, expected at least {self.row_bytes}")
        self._row_padding = b"\x00" * (self.stride - self.row_bytes)
        self._fb = open(self.device, "r+b", buffering=0)

    def write(self, frame: Any) -> None:
        canvas = self._compose_canvas(frame)
        encoded = self._encode_canvas(canvas)
        self._fb.seek(0)
        if self.stride == self.row_bytes:
            self._fb.write(encoded.tobytes())
            return
        for row in encoded:
            self._fb.write(row.tobytes())
            self._fb.write(self._row_padding)

    def close(self) -> None:
        self._fb.close()

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": "framebuffer",
            "device": self.device,
            "width": self.width,
            "height": self.height,
            "bits_per_pixel": self.bits_per_pixel,
            "stride": self.stride,
            "scale": self.scale,
        }

    def _read_virtual_size(self) -> tuple[int, int]:
        path = self.sysfs_dir / "virtual_size"
        try:
            text = path.read_text(encoding="utf-8").strip()
            width_text, height_text = text.split(",", 1)
            return int(width_text), int(height_text)
        except Exception as exc:
            raise RuntimeError(f"failed to read framebuffer virtual size from {path}") from exc

    @staticmethod
    def _read_int(path: Path, default: int | None = None) -> int:
        try:
            return int(path.read_text(encoding="utf-8").strip().split()[0])
        except FileNotFoundError:
            if default is not None:
                return int(default)
            raise
        except Exception as exc:
            raise RuntimeError(f"failed to read framebuffer integer from {path}") from exc

    def _compose_canvas(self, frame: Any) -> Any:
        source = np.asarray(frame)
        if source.ndim != 3 or source.shape[2] < 3:
            raise ValueError("framebuffer display requires a BGR image frame")
        source = np.ascontiguousarray(source[:, :, :3])
        if self.scale == "stretch":
            return cv2.resize(source, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        src_h, src_w = source.shape[:2]
        scale = min(self.width / max(1, src_w), self.height / max(1, src_h))
        target_w = max(1, min(self.width, int(round(src_w * scale))))
        target_h = max(1, min(self.height, int(round(src_h * scale))))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(source, (target_w, target_h), interpolation=interpolation)
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        x0 = (self.width - target_w) // 2
        y0 = (self.height - target_h) // 2
        canvas[y0 : y0 + target_h, x0 : x0 + target_w] = resized
        return canvas

    def _encode_canvas(self, bgr: Any) -> Any:
        if self.bits_per_pixel == 32:
            bgra = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            bgra[:, :, :3] = bgr
            bgra[:, :, 3] = 255
            return np.ascontiguousarray(bgra)
        if self.bits_per_pixel == 24:
            return np.ascontiguousarray(bgr)
        blue = bgr[:, :, 0].astype(np.uint16)
        green = bgr[:, :, 1].astype(np.uint16)
        red = bgr[:, :, 2].astype(np.uint16)
        rgb565 = ((red >> 3) << 11) | ((green >> 2) << 5) | (blue >> 3)
        return np.ascontiguousarray(rgb565)


class KmsDisplay:
    def __init__(
        self,
        device: str = "/dev/dri/card1",
        helper: str = "board_deploy/k1_muse_pro/kms_display_raw",
        width: int = 800,
        height: int = 480,
        scale: str = "stretch",
    ):
        self.device = str(device)
        self.helper = str(helper)
        self.width = int(width)
        self.height = int(height)
        self.scale = str(scale or "stretch").lower()
        helper_path = Path(self.helper).expanduser()
        if not helper_path.is_absolute():
            helper_path = PROJECT_ROOT / helper_path
        self.helper_path = helper_path
        if not self.helper_path.exists():
            raise FileNotFoundError(f"KMS display helper not found: {self.helper_path}")
        command = [
            str(self.helper_path),
            "--device",
            self.device,
            "--width",
            str(self.width),
            "--height",
            str(self.height),
        ]
        self._proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=sys.stderr, bufsize=0)

    def write(self, frame: Any) -> None:
        if self._proc.poll() is not None:
            raise RuntimeError(f"KMS display helper exited with code {self._proc.returncode}")
        if self._proc.stdin is None:
            raise RuntimeError("KMS display helper stdin is closed")
        canvas = self._compose_canvas(frame)
        bgra = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        bgra[:, :, :3] = canvas
        bgra[:, :, 3] = 255
        try:
            self._proc.stdin.write(np.ascontiguousarray(bgra).tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError(f"KMS display helper exited with code {self._proc.poll()}") from exc

    def close(self) -> None:
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
        try:
            self._proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": "kms",
            "device": self.device,
            "helper": str(self.helper_path),
            "width": self.width,
            "height": self.height,
            "scale": self.scale,
        }

    def _compose_canvas(self, frame: Any) -> Any:
        source = np.asarray(frame)
        if source.ndim != 3 or source.shape[2] < 3:
            raise ValueError("KMS display requires a BGR image frame")
        source = np.ascontiguousarray(source[:, :, :3])
        if self.scale == "stretch":
            return cv2.resize(source, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        src_h, src_w = source.shape[:2]
        scale = min(self.width / max(1, src_w), self.height / max(1, src_h))
        target_w = max(1, min(self.width, int(round(src_w * scale))))
        target_h = max(1, min(self.height, int(round(src_h * scale))))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(source, (target_w, target_h), interpolation=interpolation)
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        x0 = (self.width - target_w) // 2
        y0 = (self.height - target_h) // 2
        canvas[y0 : y0 + target_h, x0 : x0 + target_w] = resized
        return canvas


def _wayland_display_available() -> bool:
    if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
        return True
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime_dir and hasattr(os, "getuid"):
        runtime_dir = f"/run/user/{os.getuid()}"
    wayland_display = os.environ.get("WAYLAND_DISPLAY", "wayland-0")
    if not wayland_display:
        return False
    display_path = Path(wayland_display)
    if not display_path.is_absolute() and runtime_dir:
        display_path = Path(runtime_dir) / wayland_display
    return display_path.exists()


def _resolve_gst_sink(sink: str | None) -> str:
    sink_text = str(sink or "auto").strip()
    if not sink_text or sink_text.lower() in {"auto", "default"}:
        sink_text = "waylandsink" if _wayland_display_available() else "ximagesink"
    sink_name = sink_text.split(maxsplit=1)[0]
    if sink_name == "ximagesink":
        if "handle-events=" not in sink_text:
            sink_text = f"{sink_text} handle-events=false"
        if "force-aspect-ratio=" not in sink_text:
            sink_text = f"{sink_text} force-aspect-ratio=false"
    if sink_name == "waylandsink" and "fullscreen=" not in sink_text:
        sink_text = f"{sink_text} fullscreen=true"
    return sink_text


class GStreamerDisplay:
    def __init__(
        self,
        width: int = 800,
        height: int = 480,
        fps: int = 30,
        sink: str = "ximagesink",
        pipeline: str | None = None,
        scale: str = "stretch",
    ):
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1, int(fps))
        self.sink = _resolve_gst_sink(sink)
        self.scale = str(scale or "stretch").lower()
        self.pipeline = str(pipeline).strip() if pipeline else self._build_pipeline()
        self._writer = cv2.VideoWriter(
            self.pipeline,
            cv2.CAP_GSTREAMER,
            0,
            float(self.fps),
            (self.width, self.height),
            True,
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"failed to open GStreamer display pipeline: {self.pipeline}")

    def write(self, frame: Any) -> None:
        canvas = self._compose_canvas(frame)
        self._writer.write(canvas)

    def close(self) -> None:
        self._writer.release()

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": "gst",
            "pipeline": self.pipeline,
            "sink": self.sink,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "scale": self.scale,
        }

    def _build_pipeline(self) -> str:
        sink_text = self.sink.strip() or "ximagesink"
        if "sync=" not in sink_text:
            sink_text = f"{sink_text} sync=false"
        return (
            "appsrc is-live=true block=false format=time do-timestamp=true ! "
            f"video/x-raw,format=BGR,width={self.width},height={self.height},framerate={self.fps}/1 ! "
            "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
            "videoconvert ! "
            "videoscale ! "
            f"video/x-raw,width={self.width},height={self.height} ! "
            f"{sink_text}"
        )

    def _compose_canvas(self, frame: Any) -> Any:
        source = np.asarray(frame)
        if source.ndim != 3 or source.shape[2] < 3:
            raise ValueError("GStreamer display requires a BGR image frame")
        source = np.ascontiguousarray(source[:, :, :3])
        if self.scale == "stretch":
            return cv2.resize(source, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        src_h, src_w = source.shape[:2]
        scale = min(self.width / max(1, src_w), self.height / max(1, src_h))
        target_w = max(1, min(self.width, int(round(src_w * scale))))
        target_h = max(1, min(self.height, int(round(src_h * scale))))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(source, (target_w, target_h), interpolation=interpolation)
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        x0 = (self.width - target_w) // 2
        y0 = (self.height - target_h) // 2
        canvas[y0 : y0 + target_h, x0 : x0 + target_w] = resized
        return canvas


def _open_display_sink(run_cfg: StreamRunConfig) -> Any | None:
    if not run_cfg.display:
        return None
    backend = str(run_cfg.display_backend or "window").lower()
    if backend in {"window", "opencv"}:
        return None
    if backend in {"gst", "gstreamer"}:
        try:
            return GStreamerDisplay(
                width=int(run_cfg.display_window_width or run_cfg.camera_width or 800),
                height=int(run_cfg.display_window_height or run_cfg.camera_height or 480),
                fps=int(run_cfg.camera_fps or 30),
                sink=run_cfg.display_gst_sink,
                pipeline=run_cfg.display_gst_pipeline,
                scale=run_cfg.display_gst_scale,
            )
        except Exception as exc:
            raise RuntimeError(
                "GStreamer display backend failed. Refusing to fall back to the OpenCV/Qt window backend because "
                "that path can crash on the K1 DSI desktop. Try '~/run_display.sh wayland' from the local DSI "
                "terminal, '~/run_display.sh x11' for an X11 session, or '~/run_display.sh headless' for non-GUI checks."
            ) from exc
    if backend in {"framebuffer", "fb", "fbdev"}:
        return FramebufferDisplay(device=run_cfg.framebuffer_device, scale=run_cfg.framebuffer_scale)
    if backend in {"kms", "drm", "drm_kms"}:
        return KmsDisplay(
            device=run_cfg.kms_device,
            helper=run_cfg.kms_helper,
            width=run_cfg.kms_width,
            height=run_cfg.kms_height,
            scale=run_cfg.kms_scale,
        )
    raise ValueError(f"unsupported display backend: {run_cfg.display_backend}")


def _run_capture_loop(cap: Any, run_cfg: StreamRunConfig, source_info: dict[str, Any]) -> StreamRunResult:
    run_cfg.output_dir.mkdir(parents=True, exist_ok=True)
    engine = StreamingFusionEngine(run_cfg)
    timeline_path = run_cfg.output_dir / "timeline.jsonl"
    frames_path = run_cfg.output_dir / "frame_results.jsonl"
    detections_path = run_cfg.output_dir / "unified_detections.jsonl"
    srt_path = run_cfg.output_dir / "timeline.srt"
    announcements_path = run_cfg.output_dir / "announcements.jsonl"
    announcements_srt_path = run_cfg.output_dir / "announcements.srt"

    processed_count = 0
    read_count = max(0, int(run_cfg.start_frame))
    video_fps = float(source_info.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 0.0)
    model_run_counts = {"road_model": 0, "traffic_crosswalk_model": 0, "obstacle_yolo_model": 0}
    last_actual_model_run: str | None = None
    annotated_writer: Any | None = None
    annotated_video_path = run_cfg.output_dir / run_cfg.annotated_video_name
    timeline_rows: list[dict[str, Any]] = []
    announcement_rows: list[dict[str, Any]] = []
    announcement_manager = AnnouncementManager(AnnouncementConfig.from_dict(run_cfg.cfg.get("announcements", {})))
    audio_player: AudioPlayer | None = None
    audio_info: dict[str, Any] = {"enabled": False}
    if run_cfg.audio_enabled:
        try:
            audio_player = AudioPlayer(
                AudioPlaybackConfig(
                    enabled=True,
                    device=run_cfg.audio_device,
                    card=run_cfg.audio_card,
                    volume=run_cfg.audio_volume,
                    timeout_sec=run_cfg.audio_timeout_sec,
                    espeak_voice=run_cfg.audio_espeak_voice,
                    espeak_speed=run_cfg.audio_espeak_speed,
                    expire_sec=run_cfg.audio_expire_sec,
                    wav_gain=run_cfg.audio_wav_gain,
                    prompt_manifest=run_cfg.audio_prompt_manifest,
                    prefer_prompt_assets=run_cfg.audio_prefer_prompt_assets,
                )
            )
            audio_info = audio_player.to_dict()
            if run_cfg.audio_startup_text:
                audio_player.submit(run_cfg.audio_startup_text, priority=70, category="info", expire_sec=run_cfg.audio_expire_sec)
        except Exception as exc:
            audio_info = {"enabled": False, "error": str(exc)}
            print(f"[audio] disabled after init failure: {exc}", file=sys.stderr)
    display_sink = _open_display_sink(run_cfg)
    display_info = display_sink.to_dict() if display_sink is not None else ({"backend": "window"} if run_cfg.display else {"backend": "none"})
    if run_cfg.display and display_sink is None:
        display_info.update(
            {
                "fullscreen": bool(run_cfg.display_fullscreen),
                "width": run_cfg.display_window_width,
                "height": run_cfg.display_window_height,
                "debug_overlay": bool(run_cfg.display_debug_overlay),
                "force_full_repaint": bool(run_cfg.display_force_full_repaint),
                "max_road_box_area_ratio": float(run_cfg.display_max_road_box_area_ratio),
            }
        )
    display_window_name = "assistive_vision_dual_model"
    display_window_initialized = False
    capture_probe_previous: Any | None = None
    capture_frame_hashes: set[str] = set()
    capture_frame_diff_values: list[float] = []
    active_caption_text = ""
    active_caption_start = 0.0
    active_caption_until = 0.0
    last_navigation_spoken_key = ""
    last_navigation_spoken_at: float | None = None
    started_wall = time.time()
    target_distance_provider = TargetDistanceProvider(
        enabled=run_cfg.navigation_enabled,
        fixed_distance_m=run_cfg.target_distance_m,
        status_json=run_cfg.target_status_json,
    )

    with timeline_path.open("w", encoding="utf-8") as timeline_f, frames_path.open("w", encoding="utf-8") as frames_f, detections_path.open(
        "w", encoding="utf-8"
    ) as det_f, announcements_path.open("w", encoding="utf-8") as announcements_f:
        while True:
            if run_cfg.max_frames is not None and processed_count >= run_cfg.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            read_count += 1
            if run_cfg.frame_stride > 1 and (read_count - max(0, int(run_cfg.start_frame)) - 1) % run_cfg.frame_stride != 0:
                continue
            processed_count += 1

            capture_probe, capture_probe_previous = _capture_frame_probe(frame, capture_probe_previous)
            if capture_probe.get("capture_frame_hash"):
                capture_frame_hashes.add(str(capture_probe["capture_frame_hash"]))
            if capture_probe.get("capture_frame_diff_mean") is not None:
                capture_frame_diff_values.append(float(capture_probe["capture_frame_diff_mean"]))
            source_frame_index = int(read_count - 1)
            timestamp = _frame_timestamp(run_cfg, processed_count, source_frame_index, started_wall, video_fps)
            frame_result = engine.process_frame(frame, frame_id=processed_count, timestamp=timestamp)
            frame_result.update(capture_probe)
            frame_result["runtime_sec"] = max(0.0, time.time() - started_wall)
            frame_result["source_frame_index"] = source_frame_index
            for actual_model in frame_result.get("actual_models_run", []):
                if actual_model in model_run_counts:
                    model_run_counts[actual_model] += 1
                    last_actual_model_run = actual_model
            timeline_row = _timeline_row(frame_result)
            announcement = announcement_manager.update(
                state=timeline_row["state"],
                events=frame_result["semantic_events"],
                now=float(timeline_row["timestamp"]),
            )
            timeline_row.update(announcement.to_dict())
            now_ts = float(timeline_row["timestamp"])
            navigation_status = target_distance_provider.status()
            if navigation_status:
                _apply_navigation_status_to_timeline(timeline_row, navigation_status)
            target_distance_m = target_distance_provider.distance_m()
            if target_distance_m is not None:
                timeline_row["target_distance_m"] = float(target_distance_m)
                spoken_base = str(timeline_row.get("spoken_announcement") or "").strip()
                if spoken_base:
                    timeline_row["spoken_announcement_base"] = spoken_base
                    timeline_row["spoken_announcement"] = _append_target_distance(spoken_base, target_distance_m)
            navigation_speech = _navigation_speech_candidate(navigation_status)
            if navigation_speech:
                timeline_row["navigation_speech_candidate"] = navigation_speech["text"]
                timeline_row["navigation_speech_candidate_key"] = navigation_speech["key"]
                timeline_row["navigation_speech_priority"] = navigation_speech["priority"]
                navigation_suppressed_reason = _navigation_suppressed_reason(
                    timeline_row=timeline_row,
                    now=now_ts,
                    visual_last_spoken_at=announcement_manager.last_spoken_at,
                    navigation_speech=navigation_speech,
                    last_navigation_spoken_key=last_navigation_spoken_key,
                    last_navigation_spoken_at=last_navigation_spoken_at,
                )
                timeline_row["navigation_suppressed_reason"] = navigation_suppressed_reason
                if not navigation_suppressed_reason:
                    _apply_navigation_speech_to_timeline(timeline_row, navigation_speech)
                    last_navigation_spoken_key = str(navigation_speech["key"])
                    last_navigation_spoken_at = now_ts
            spoken_text = str(timeline_row.get("spoken_announcement") or "").strip()
            if spoken_text:
                caption_delay = float(run_cfg.audio_caption_delay_sec) if audio_player is not None else 0.0
                active_caption_text = spoken_text
                active_caption_start = now_ts + max(0.0, caption_delay)
                active_caption_until = active_caption_start + _announcement_display_duration(spoken_text)
            if active_caption_text and active_caption_start <= now_ts <= active_caption_until:
                timeline_row["display_spoken_caption"] = active_caption_text
                timeline_row["display_spoken_caption_start"] = active_caption_start
                timeline_row["display_spoken_caption_until"] = active_caption_until
            elif active_caption_text and now_ts < active_caption_start:
                timeline_row["display_spoken_caption"] = ""
                timeline_row["display_spoken_caption_start"] = active_caption_start
                timeline_row["display_spoken_caption_until"] = active_caption_until
            else:
                active_caption_text = ""
                active_caption_start = 0.0
                active_caption_until = 0.0
                timeline_row["display_spoken_caption"] = ""
                timeline_row["display_spoken_caption_start"] = None
                timeline_row["display_spoken_caption_until"] = None
            frame_result["timeline_row"] = timeline_row
            annotated_frame = _annotate_frame(frame, frame_result, run_cfg)
            if run_cfg.sync_playback:
                _sleep_to_video_time(started_wall, timestamp)
            if timeline_row.get("spoken_announcement"):
                speech_expire_sec = _announcement_audio_expire_sec(timeline_row, run_cfg.audio_expire_sec)
                timeline_row["speech_expire_sec"] = speech_expire_sec
                if audio_player is not None:
                    timeline_row["speech"] = audio_player.submit(
                        str(timeline_row.get("spoken_announcement") or ""),
                        priority=int(timeline_row.get("announcement_priority") or 0),
                        category=str(timeline_row.get("announcement_category") or "info"),
                        expire_sec=speech_expire_sec,
                        prompt_key=str(timeline_row.get("spoken_announcement_key") or ""),
                        prompt_keys=timeline_row.get("spoken_prompt_keys") or None,
                    )
                else:
                    timeline_row["speech"] = {
                        "enabled": False,
                        "action": "audio_disabled",
                        "submitted_text": timeline_row.get("spoken_announcement"),
                    }
            timeline_rows.append(timeline_row)
            frames_f.write(json.dumps(frame_result, ensure_ascii=False) + "\n")
            timeline_f.write(json.dumps(timeline_row, ensure_ascii=False) + "\n")
            if timeline_row.get("spoken_announcement"):
                announcement_rows.append(timeline_row)
                announcements_f.write(json.dumps(timeline_row, ensure_ascii=False) + "\n")
            for det in frame_result["unified_detections"]:
                det_f.write(json.dumps(det, ensure_ascii=False) + "\n")
            _write_json(run_cfg.output_dir / "latest.txt", timeline_row)
            if run_cfg.save_annotated_video:
                if annotated_writer is None:
                    annotated_writer = _open_annotated_writer(annotated_video_path, annotated_frame, video_fps, run_cfg.frame_stride)
                annotated_writer.write(annotated_frame)
            if run_cfg.print_each_frame:
                print(json.dumps(timeline_row, ensure_ascii=False))
            if display_sink is not None:
                display_sink.write(annotated_frame)
            elif run_cfg.display:
                display_frame = _window_display_frame(annotated_frame, run_cfg)
                if run_cfg.display_force_full_repaint:
                    display_frame = _force_full_window_repaint(display_frame, int(frame_result["frame_id"]))
                if not display_window_initialized:
                    cv2.namedWindow(display_window_name, cv2.WINDOW_NORMAL)
                    window_width = int(run_cfg.display_window_width or display_frame.shape[1])
                    window_height = int(run_cfg.display_window_height or display_frame.shape[0])
                    cv2.resizeWindow(display_window_name, window_width, window_height)
                    cv2.moveWindow(display_window_name, 0, 0)
                    if run_cfg.display_fullscreen:
                        cv2.setWindowProperty(display_window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    display_window_initialized = True
                cv2.imshow(display_window_name, display_frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

    engine.close()
    if audio_player is not None:
        audio_player.drain(timeout_sec=max(run_cfg.audio_timeout_sec, run_cfg.audio_expire_sec) + 2.0)
        audio_player.stop()
    if display_sink is not None:
        display_sink.close()
    elif run_cfg.display:
        cv2.destroyAllWindows()
    if annotated_writer is not None:
        annotated_writer.release()
    _write_timeline_srt(srt_path, timeline_rows, video_fps=video_fps, frame_stride=run_cfg.frame_stride)
    _write_announcements_srt(announcements_srt_path, announcement_rows)

    summary = {
        "source": source_info,
        "display": display_info,
        "audio": audio_info,
        "navigation": {
            "enabled": bool(run_cfg.navigation_enabled),
            "target_status_json": str(run_cfg.target_status_json or "") if run_cfg.navigation_enabled else "",
            "target_distance_m": run_cfg.target_distance_m if run_cfg.navigation_enabled else None,
        },
        "frame_count": processed_count,
        "read_count": read_count,
        "start_frame": int(run_cfg.start_frame),
        "frame_stride": int(run_cfg.frame_stride),
        "enabled_models": sorted(run_cfg.enabled_models),
        "timestamp_mode": run_cfg.timestamp_mode,
        "model_run_counts": model_run_counts,
        "last_actual_model_run": last_actual_model_run,
        "force_model_every_frame": bool(run_cfg.force_model_every_frame),
        "run_all_models_every_frame": bool(run_cfg.run_all_models_every_frame),
        "fill_idle_frames_with_model": bool(run_cfg.fill_idle_frames_with_model),
        "scheduler_uses_wall_infer_time": bool(run_cfg.scheduler_uses_wall_infer_time),
        "async_road": bool(run_cfg.async_road),
        "annotated_video": str(annotated_video_path) if run_cfg.save_annotated_video else None,
        "timeline_srt": str(srt_path),
        "announcements_jsonl": str(announcements_path),
        "announcements_srt": str(announcements_srt_path),
        "spoken_announcement_count": len(announcement_rows),
        "capture_frame_hash_unique_count": len(capture_frame_hashes),
        "capture_frame_diff": _float_stats(capture_frame_diff_values),
        "transitions": engine.transition_log(),
    }
    latest = _read_latest(run_cfg.output_dir / "latest.txt")
    if latest:
        summary["final_state"] = latest.get("state")
        summary["final_selected_model"] = last_actual_model_run
        summary["final_frame_actual_model_run"] = latest.get("actual_model_run")
        summary["final_scheduler_selected_model"] = latest.get("scheduler_selected_model")
        summary["final_events"] = latest.get("events", [])
    _write_json(run_cfg.output_dir / "summary.json", summary)
    return StreamRunResult(summary=summary, output_dir=run_cfg.output_dir)


def _frame_timestamp(run_cfg: StreamRunConfig, processed_count: int, source_frame_index: int, started_wall: float, video_fps: float) -> float:
    if run_cfg.timestamp_mode == "video" and video_fps > 0:
        first_frame = max(0, int(run_cfg.start_frame))
        return max(0.0, (int(source_frame_index) - first_frame) / video_fps)
    return time.time()


def _select_enabled_model(decision: Any, enabled_models: Iterable[str]) -> str | None:
    enabled = set(enabled_models)
    if not enabled:
        return None
    models_due = _decision_models_due(decision)
    if enabled == {"road_model"}:
        return "road_model" if bool(models_due.get("road_model")) else None
    if enabled == {"traffic_crosswalk_model"}:
        return "traffic_crosswalk_model" if bool(models_due.get("traffic_crosswalk_model")) else None
    if enabled == {"obstacle_yolo_model"}:
        return "obstacle_yolo_model" if bool(models_due.get("obstacle_yolo_model")) else None
    selected = decision.selected_model
    if selected in enabled:
        return selected
    for model_name in ("obstacle_yolo_model", "traffic_crosswalk_model", "road_model"):
        if model_name in enabled and bool(models_due.get(model_name)):
            return model_name
    return None


def _models_to_run(
    decision: Any,
    enabled_models: Iterable[str],
    state: str,
    active_events: Iterable[SemanticEvent],
    force_model_every_frame: bool,
    run_all_models_every_frame: bool,
    fill_idle_frames_with_model: bool = False,
    last_forced_model: str | None = None,
    force_slot_index: int = 0,
) -> list[str]:
    enabled = set(enabled_models)
    ordered = [name for name in ("road_model", "traffic_crosswalk_model", "obstacle_yolo_model") if name in enabled]
    if run_all_models_every_frame:
        return ordered
    if force_model_every_frame:
        forced = _forced_model(
            enabled,
            state,
            active_events,
            decision=decision,
            last_forced_model=last_forced_model,
            force_slot_index=force_slot_index,
        )
        return [forced] if forced else []
    selected = _select_enabled_model(decision, enabled)
    if selected:
        return [selected]
    if fill_idle_frames_with_model:
        filled = _forced_model(
            enabled,
            state,
            active_events,
            decision=decision,
            last_forced_model=last_forced_model,
            force_slot_index=force_slot_index,
        )
        return [filled] if filled else []
    return []


def _forced_model(
    enabled_models: Iterable[str],
    state: str,
    active_events: Iterable[SemanticEvent],
    decision: Any | None = None,
    last_forced_model: str | None = None,
    force_slot_index: int = 0,
) -> str | None:
    enabled = set(enabled_models)
    if len(enabled) == 1:
        return next(iter(enabled))
    if not enabled:
        return None
    # In forced-frame debug mode, keep the state/event ratio visible instead of
    # letting alternating due periods collapse the behavior into 1:1.
    weighted = _weighted_forced_model(enabled, state, active_events, force_slot_index, decision=decision)
    if weighted:
        return weighted
    if decision is not None:
        road_due = bool(decision.attributes.get("road_due"))
        traffic_due = bool(decision.attributes.get("traffic_crosswalk_due"))
        due_models = []
        if road_due and "road_model" in enabled:
            due_models.append("road_model")
        if traffic_due and "traffic_crosswalk_model" in enabled:
            due_models.append("traffic_crosswalk_model")
        if len(due_models) == 1:
            return due_models[0]
        if len(due_models) > 1:
            selected = decision.selected_model
            if selected in due_models:
                return selected
            return due_models[0]
        if len(due_models) == 0 and len(enabled) > 1:
            selected = decision.selected_model
            if selected in enabled:
                return selected
    event_types = {event.event_type for event in active_events}
    if event_types & {"ObstacleNearInPath", "PersonNearInPath", "ObstacleAheadInPath", "PersonAheadInPath"}:
        return "obstacle_yolo_model" if "obstacle_yolo_model" in enabled else ("road_model" if "road_model" in enabled else "traffic_crosswalk_model")
    if state in {"APPROACH_CROSSWALK", "WAIT_SIGNAL", "WAIT_RED_LIGHT"}:
        return "traffic_crosswalk_model" if "traffic_crosswalk_model" in enabled else "road_model"
    if state in {"CAUTION", "AVOID_OBSTACLE"}:
        return "obstacle_yolo_model" if "obstacle_yolo_model" in enabled else ("road_model" if "road_model" in enabled else "traffic_crosswalk_model")
    if event_types & {"IntersectionAhead", "CrosswalkAhead", "CrosswalkInPath", "PedestrianGreenLight", "PedestrianRedLight"}:
        return "traffic_crosswalk_model" if "traffic_crosswalk_model" in enabled else "road_model"
    return "road_model" if "road_model" in enabled else "traffic_crosswalk_model"


def _weighted_forced_model(
    enabled_models: set[str],
    state: str,
    active_events: Iterable[SemanticEvent],
    force_slot_index: int,
    decision: Any | None = None,
) -> str | None:
    if "obstacle_yolo_model" in enabled_models and "road_model" in enabled_models and "traffic_crosswalk_model" in enabled_models:
        return _weighted_forced_model_three(enabled_models, state, active_events, force_slot_index, decision=decision)
    if "road_model" not in enabled_models:
        if "traffic_crosswalk_model" in enabled_models:
            return "traffic_crosswalk_model"
        return "obstacle_yolo_model" if "obstacle_yolo_model" in enabled_models else None
    if "traffic_crosswalk_model" not in enabled_models:
        return "road_model"

    events = list(active_events)
    event_types = {event.event_type for event in events}
    attention_level = _decision_traffic_attention_level(decision) or traffic_attention_for_events(state, events).level
    road_attention_level = _decision_road_attention_level(decision)
    road_attention_active = road_attention_level in {"road_area", "path_unclear", "critical"}
    road_override = state in {"CAUTION", "AVOID_OBSTACLE"} or bool(
        event_types
        & {
            "ObstacleNearInPath",
            "ObstacleAheadInPath",
            "PersonNearInPath",
            "PersonAheadInPath",
            "PathUnclear",
            "OffWalkwayRisk",
        }
    )

    if road_override and attention_level not in {"crosswalk_signal", "crosswalk_signal_fresh"}:
        pattern = ["road_model", "road_model", "traffic_crosswalk_model", "road_model", "road_model"]
    elif road_attention_active and attention_level not in {"crosswalk_signal", "crosswalk_signal_fresh"}:
        pattern = ["road_model", "traffic_crosswalk_model", "road_model", "road_model", "traffic_crosswalk_model"]
    elif attention_level in {"crosswalk_signal", "crosswalk_signal_fresh"}:
        pattern = ["traffic_crosswalk_model", "traffic_crosswalk_model", "traffic_crosswalk_model", "traffic_crosswalk_model", "road_model"]
    elif attention_level in {"crosswalk_near", "crosswalk_near_fresh", "signal_only", "signal_only_fresh", "state_guard"}:
        pattern = ["traffic_crosswalk_model", "road_model", "traffic_crosswalk_model", "traffic_crosswalk_model", "road_model"]
    elif attention_level in {"crosswalk_candidate", "crosswalk_candidate_fresh"}:
        pattern = ["road_model", "traffic_crosswalk_model", "road_model", "traffic_crosswalk_model", "road_model"]
    elif state in {"APPROACH_CROSSWALK", "WAIT_SIGNAL", "WAIT_RED_LIGHT", "READY_TO_CROSS", "CROSSING"}:
        pattern = ["traffic_crosswalk_model", "road_model", "traffic_crosswalk_model", "road_model", "traffic_crosswalk_model"]
    else:
        pattern = ["road_model", "road_model", "road_model", "road_model", "traffic_crosswalk_model"]
    return pattern[int(force_slot_index) % len(pattern)]


def _weighted_forced_model_three(
    enabled_models: set[str],
    state: str,
    active_events: Iterable[SemanticEvent],
    force_slot_index: int,
    decision: Any | None = None,
) -> str | None:
    events = list(active_events)
    event_types = {event.event_type for event in events}
    attention_level = _decision_traffic_attention_level(decision) or traffic_attention_for_events(state, events).level
    road_attention_level = _decision_road_attention_level(decision)
    road_attention_active = road_attention_level in {"road_area", "path_unclear", "critical"}
    safety_override = bool(
        event_types
        & {
            "ObstacleNearInPath",
            "ObstacleAheadInPath",
            "PersonNearInPath",
            "PersonAheadInPath",
        }
    )
    if safety_override and state == "CROSSING" and attention_level in {"crosswalk_signal", "crosswalk_signal_fresh"}:
        pattern = ["obstacle_yolo_model", "traffic_crosswalk_model", "obstacle_yolo_model", "obstacle_yolo_model", "traffic_crosswalk_model"]
    elif safety_override:
        pattern = ["obstacle_yolo_model", "obstacle_yolo_model", "road_model", "obstacle_yolo_model", "traffic_crosswalk_model"]
    elif road_attention_active and attention_level not in {"crosswalk_signal", "crosswalk_signal_fresh"}:
        pattern = ["road_model", "obstacle_yolo_model", "road_model", "traffic_crosswalk_model", "obstacle_yolo_model"]
    elif attention_level in {"crosswalk_signal", "crosswalk_signal_fresh"}:
        pattern = ["traffic_crosswalk_model", "traffic_crosswalk_model", "obstacle_yolo_model", "traffic_crosswalk_model", "road_model"]
    elif attention_level in {"crosswalk_near", "crosswalk_near_fresh", "signal_only", "signal_only_fresh", "state_guard"}:
        pattern = ["traffic_crosswalk_model", "obstacle_yolo_model", "traffic_crosswalk_model", "road_model", "traffic_crosswalk_model"]
    elif attention_level in {"crosswalk_candidate", "crosswalk_candidate_fresh"}:
        pattern = ["obstacle_yolo_model", "traffic_crosswalk_model", "road_model", "obstacle_yolo_model", "traffic_crosswalk_model"]
    elif state in {"APPROACH_CROSSWALK", "WAIT_SIGNAL", "WAIT_RED_LIGHT"}:
        pattern = ["traffic_crosswalk_model", "obstacle_yolo_model", "traffic_crosswalk_model", "road_model", "traffic_crosswalk_model"]
    elif state in {"READY_TO_CROSS", "CROSSING"}:
        pattern = ["obstacle_yolo_model", "traffic_crosswalk_model", "obstacle_yolo_model", "traffic_crosswalk_model", "road_model"]
    elif state in {"CAUTION", "AVOID_OBSTACLE"}:
        pattern = ["obstacle_yolo_model", "obstacle_yolo_model", "road_model", "obstacle_yolo_model", "traffic_crosswalk_model"]
    else:
        pattern = ["obstacle_yolo_model", "road_model", "obstacle_yolo_model", "obstacle_yolo_model", "traffic_crosswalk_model"]
    for offset in range(len(pattern)):
        model_name = pattern[(int(force_slot_index) + offset) % len(pattern)]
        if model_name in enabled_models:
            return model_name
    return None


def _decision_models_due(decision: Any) -> dict[str, bool]:
    attrs = getattr(decision, "attributes", None)
    if attrs is None and isinstance(decision, dict):
        attrs = decision.get("attributes")
    if not isinstance(attrs, dict):
        return {}
    raw = attrs.get("models_due")
    if isinstance(raw, dict):
        return {str(k): bool(v) for k, v in raw.items()}
    return {
        "road_model": bool(attrs.get("road_due")),
        "traffic_crosswalk_model": bool(attrs.get("traffic_crosswalk_due")),
        "obstacle_yolo_model": bool(attrs.get("obstacle_due")),
    }


def _decision_traffic_attention_level(decision: Any | None) -> str | None:
    if decision is None:
        return None
    attrs = getattr(decision, "attributes", None)
    if attrs is None and isinstance(decision, dict):
        attrs = decision.get("attributes")
    if not isinstance(attrs, dict):
        return None
    attention = attrs.get("traffic_attention")
    if isinstance(attention, dict) and attention.get("level"):
        return str(attention["level"])
    level = attrs.get("traffic_attention_level")
    return str(level) if level else None


def _decision_road_attention_level(decision: Any | None) -> str | None:
    if decision is None:
        return None
    attrs = getattr(decision, "attributes", None)
    if attrs is None and isinstance(decision, dict):
        attrs = decision.get("attributes")
    if not isinstance(attrs, dict):
        return None
    attention = attrs.get("road_attention")
    if isinstance(attention, dict) and attention.get("level"):
        return str(attention["level"])
    level = attrs.get("road_attention_level")
    return str(level) if level else None


def _timeline_row(frame_result: dict[str, Any]) -> dict[str, Any]:
    snapshot = frame_result["state_snapshot"]
    decision = frame_result["scheduler_decision"]
    decision_attrs = decision.get("attributes", {})
    semantic_events = frame_result["semantic_events"]
    event_hints = _event_hints(semantic_events)
    execution_records = frame_result.get("execution_records", [])
    execution_channels = [record.get("channel_name") for record in execution_records if record.get("channel_name")]
    execution_backend_kinds = [record.get("backend_kind") for record in execution_records if record.get("backend_kind")]
    return {
        "frame_id": frame_result["frame_id"],
        "source_frame_index": frame_result.get("source_frame_index"),
        "timestamp": frame_result["timestamp"],
        "runtime_sec": frame_result.get("runtime_sec"),
        "state": snapshot["state"],
        "state_reason": snapshot["reason"],
        "events": [event["event_type"] for event in semantic_events],
        "event_hints": event_hints,
        "raw_announcement": event_hints[0] if event_hints else _state_hint(snapshot["state"]),
        "announcement": "",
        "spoken_announcement": "",
        "announcement_candidate": "",
        "actual_model_run": frame_result["actual_model_run"],
        "async_models_submitted": frame_result.get("async_models_submitted", []),
        "async_models_completed": frame_result.get("async_models_completed", []),
        "actual_execution_channels": "+".join(execution_channels) if execution_channels else None,
        "actual_backend_kinds": "+".join(execution_backend_kinds) if execution_backend_kinds else None,
        "model_error": frame_result["model_error"],
        "raw_detection_count": frame_result["raw_detection_count"],
        "filtered_road_object_count": frame_result.get("filtered_road_object_count", 0),
        "region_mapped_detection_count": frame_result.get("region_mapped_detection_count", frame_result["raw_detection_count"]),
        "display_detection_count": frame_result.get("display_detection_count", frame_result["raw_detection_count"]),
        "display_suppressed_large_road_count": frame_result.get("display_suppressed_large_road_count", 0),
        "capture_frame_hash": frame_result.get("capture_frame_hash"),
        "capture_frame_diff_mean": frame_result.get("capture_frame_diff_mean"),
        "capture_frame_changed": frame_result.get("capture_frame_changed"),
        "capture_probe_size": frame_result.get("capture_probe_size"),
        "scheduler_selected_model": decision["selected_model"],
        "scheduler_reason": decision["reason"],
        "scheduler_model_periods": decision_attrs.get("model_periods"),
        "scheduler_models_due": decision_attrs.get("models_due"),
        "scheduler_models_to_run": decision_attrs.get("models_to_run"),
        "road_period": decision.get("road_period"),
        "traffic_crosswalk_period": decision.get("traffic_crosswalk_period"),
        "obstacle_yolo_period": (decision_attrs.get("model_periods") or {}).get("obstacle_yolo_model")
        if isinstance(decision_attrs.get("model_periods"), dict)
        else None,
        "road_due": decision_attrs.get("road_due"),
        "traffic_crosswalk_due": decision_attrs.get("traffic_crosswalk_due"),
        "obstacle_due": decision_attrs.get("obstacle_due"),
        "scheduler_selected_execution_lane": decision_attrs.get("selected_execution_lane"),
        "traffic_attention_level": decision_attrs.get("traffic_attention_level"),
        "traffic_attention_reason": decision_attrs.get("traffic_attention_reason"),
        "road_attention_level": decision_attrs.get("road_attention_level"),
        "road_attention_reason": decision_attrs.get("road_attention_reason"),
    }


def _annotate_frame(frame: Any, frame_result: dict[str, Any], run_cfg: StreamRunConfig) -> Any:
    annotated = _display_base_frame(frame, run_cfg)
    source = run_cfg.annotation_source
    if source in {"stable", "both"}:
        for obj in frame_result["stable_objects"]:
            if not _should_draw_stable_object(obj, annotated.shape, run_cfg):
                continue
            _draw_box(
                annotated,
                obj.get("stable_bbox", [0, 0, 0, 0]),
                _display_class_label(str(obj.get("class_name") or "object")),
                float(obj.get("stable_confidence", 0.0)),
                _stable_object_color(obj),
                thickness=2,
            )
    if source in {"detections", "both"}:
        for det in frame_result.get("display_detections", frame_result["region_mapped_detections"]):
            _draw_box(
                annotated,
                det.get("bbox", [0, 0, 0, 0]),
                _display_class_label(str(det.get("class_name") or "det")),
                float(det.get("confidence", 0.0)),
                _detection_color(det),
                thickness=1,
            )

    row = frame_result.get("timeline_row") or _timeline_row(frame_result)
    annotated = _compose_report_annotation_frame(annotated, row, run_cfg)
    if run_cfg.display_debug_overlay:
        _draw_redraw_probe(annotated, int(row["frame_id"]))
    return annotated


def _compose_report_annotation_frame(video_frame: Any, row: dict[str, Any], run_cfg: StreamRunConfig) -> Any:
    if Image is None or ImageDraw is None or ImageFont is None:
        return _compose_report_annotation_frame_cv2(video_frame, row)
    h, w = video_frame.shape[:2]
    panel_w = max(360, min(420, int(round(w * 0.75))))
    divider_w = 4
    canvas = np.zeros((h, w + divider_w + panel_w, 3), dtype=np.uint8)
    canvas[:, :w] = video_frame
    canvas[:, w : w + divider_w] = (0, 165, 255)
    canvas[:, w + divider_w :] = (16, 22, 26)

    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    x0 = w + divider_w
    _draw_report_panel_pil(draw, row, x=x0, y=0, width=panel_w, height=h)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _compose_report_annotation_frame_cv2(video_frame: Any, row: dict[str, Any]) -> Any:
    h, w = video_frame.shape[:2]
    panel_w = max(360, min(420, int(round(w * 0.75))))
    divider_w = 4
    canvas = np.zeros((h, w + divider_w + panel_w, 3), dtype=np.uint8)
    canvas[:, :w] = video_frame
    canvas[:, w : w + divider_w] = (0, 165, 255)
    canvas[:, w + divider_w :] = (16, 22, 26)
    lines = [
        f"Frame {row['frame_id']}  t={float(row['timestamp']):.1f}s",
        f"State: {row['state']}  Hint: {_visual_hint(row)}",
        f"Model: {row.get('actual_model_run') or 'none'}",
        f"Dets: {row.get('display_detection_count', row.get('raw_detection_count', 0))}/{row.get('raw_detection_count', 0)}",
        f"Events: {_shorten(', '.join(row.get('events') or []), 48)}",
    ]
    _draw_panel(canvas, lines, origin=(w + divider_w + 12, 12), max_width=panel_w - 24)
    return canvas


def _draw_report_panel_pil(draw: Any, row: dict[str, Any], x: int, y: int, width: int, height: int) -> None:
    pad = max(12, int(width * 0.045))
    content_x = x + pad
    max_text_w = width - pad * 2
    title_font = _load_caption_font(max(24, int(height * 0.028)))
    sub_font = _load_caption_font(max(14, int(height * 0.016)))
    label_font = _load_caption_font(max(15, int(height * 0.017)))
    body_font = _load_caption_font(max(18, int(height * 0.020)))
    small_font = _load_caption_font(max(13, int(height * 0.014)))

    cursor = y + max(20, int(height * 0.025))
    draw.text((content_x, cursor), "盲人智能辅助系统", font=title_font, fill=(245, 248, 250))
    cursor += _pil_text_size(draw, "盲人智能辅助系统", title_font)[1] + 10
    draw.text((content_x, cursor), f"Frame {row['frame_id']}  t={float(row['timestamp']):.1f}s", font=sub_font, fill=(160, 170, 178))
    cursor += _pil_text_size(draw, "Frame 0  t=0.0s", sub_font)[1] + 14

    state_text = f"状态： {_state_hint_cn(str(row.get('state') or ''))}"
    cursor = _draw_report_card(draw, (content_x, cursor), max_text_w, state_text, body_font, fill=(31, 42, 50), outline=(64, 90, 105))
    cursor += 18

    cursor = _draw_report_section(draw, "本帧执行", [str(_model_name_cn(row.get("actual_model_run")))], content_x, cursor, max_text_w, label_font, body_font)
    cursor = _draw_report_section(draw, "调度目标", [_scheduler_goal_cn(row)], content_x, cursor, max_text_w, label_font, body_font)
    det_count = row.get("display_detection_count", row.get("raw_detection_count", 0))
    raw_count = row.get("raw_detection_count", 0)
    cursor = _draw_report_section(draw, "检测数量", [f"{det_count} / {raw_count}"], content_x, cursor, max_text_w, label_font, body_font)

    event_lines = _report_event_lines(row)
    cursor = _draw_report_section(draw, "融合事件", event_lines or ["暂无关键事件"], content_x, cursor, max_text_w, label_font, small_font, boxed=True)

    freq_lines = _dynamic_scheduler_report_lines(row)
    cursor = _draw_report_section(draw, "动态调度频率", freq_lines, content_x, cursor, max_text_w, label_font, small_font)

    nav_line = _navigation_report_line(row)
    cursor = _draw_report_section(draw, "离线导航", [nav_line], content_x, cursor, max_text_w, label_font, small_font, boxed=True)

    speech = str(row.get("display_spoken_caption") or row.get("spoken_announcement") or row.get("announcement_candidate") or "").strip()
    cursor = _draw_report_section(draw, "语音播报", [speech or "暂无语音提示"], content_x, cursor, max_text_w, label_font, body_font, boxed=True, accent=True)

    footer = _shorten(
        f"当前：{_model_name_cn(row.get('actual_model_run'))}  事件{len(row.get('events') or [])}  检测{det_count}",
        42,
    )
    footer_h = _pil_text_size(draw, footer, small_font)[1]
    draw.text((content_x, y + height - footer_h - 10), footer, font=small_font, fill=(118, 130, 138))


def _draw_report_section(
    draw: Any,
    title: str,
    lines: list[str],
    x: int,
    y: int,
    width: int,
    title_font: Any,
    body_font: Any,
    *,
    boxed: bool = False,
    accent: bool = False,
) -> int:
    draw.text((x, y), title, font=title_font, fill=(168, 178, 186))
    y += _pil_text_size(draw, title, title_font)[1] + 6
    if not boxed:
        for line in lines:
            for wrapped in _wrap_pil_text(draw, str(line), body_font, width, max_lines=2):
                draw.text((x, y), wrapped, font=body_font, fill=(235, 240, 244))
                y += _pil_text_size(draw, wrapped, body_font)[1] + 4
        return y + 12

    box_fill = (26, 36, 42) if not accent else (2, 45, 55)
    box_outline = (45, 60, 68) if not accent else (0, 175, 190)
    wrapped_lines: list[str] = []
    max_lines = 2 if accent else max(1, min(4, len(lines)))
    for line in lines:
        wrapped_lines.extend(_wrap_pil_text(draw, str(line), body_font, width - 18, max_lines=max_lines))
    wrapped_lines = wrapped_lines[:4]
    line_heights = [_pil_text_size(draw, line, body_font)[1] for line in wrapped_lines] or [_pil_text_size(draw, " ", body_font)[1]]
    box_h = max(28, sum(line_heights) + 8 * max(1, len(wrapped_lines)) + 10)
    _rounded_rectangle(draw, (x, y, x + width, y + box_h), radius=7, fill=box_fill, outline=box_outline)
    text_y = y + 8
    for line, line_h in zip(wrapped_lines, line_heights):
        draw.text((x + 10, text_y), line, font=body_font, fill=(236, 244, 246))
        text_y += line_h + 7
    return y + box_h + 12


def _draw_report_card(draw: Any, origin: tuple[int, int], width: int, text: str, font: Any, fill: tuple[int, int, int], outline: tuple[int, int, int]) -> int:
    x, y = origin
    lines = _wrap_pil_text(draw, text, font, width - 20, max_lines=1)
    line = lines[0] if lines else text
    h = _pil_text_size(draw, line, font)[1] + 18
    _rounded_rectangle(draw, (x, y, x + width, y + h), radius=7, fill=fill, outline=outline)
    draw.text((x + 10, y + 9), line, font=font, fill=(235, 242, 245))
    return y + h


def _rounded_rectangle(draw: Any, box: tuple[int, int, int, int], radius: int, fill: tuple[int, int, int], outline: tuple[int, int, int] | None = None) -> None:
    if hasattr(draw, "rounded_rectangle"):
        draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline)
    else:
        draw.rectangle(box, fill=fill, outline=outline)


def _display_base_frame(frame: Any, run_cfg: StreamRunConfig) -> Any:
    gain = max(0.01, float(run_cfg.display_gain))
    beta = int(run_cfg.display_beta)
    if abs(gain - 1.0) < 1e-6 and beta == 0:
        return frame.copy()
    return cv2.convertScaleAbs(frame, alpha=gain, beta=beta)


def _window_display_frame(frame: Any, run_cfg: StreamRunConfig) -> Any:
    target_width = int(run_cfg.display_window_width or frame.shape[1])
    target_height = int(run_cfg.display_window_height or frame.shape[0])
    if target_width <= 0 or target_height <= 0:
        return frame
    if frame.shape[1] == target_width and frame.shape[0] == target_height:
        return frame
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)


def _force_full_window_repaint(frame: Any, frame_id: int) -> Any:
    if frame.ndim != 3 or frame.shape[2] < 3:
        return frame
    out = np.ascontiguousarray(frame.copy())
    if frame_id % 2:
        out[:, :, 0] = np.bitwise_or(out[:, :, 0], np.uint8(1))
    else:
        out[:, :, 0] = np.bitwise_and(out[:, :, 0], np.uint8(254))
    return out


def _capture_frame_probe(frame: Any, previous: Any | None) -> tuple[dict[str, Any], Any]:
    source = np.asarray(frame)
    if source.ndim == 3 and source.shape[2] >= 3:
        gray = cv2.cvtColor(source[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif source.ndim == 2:
        gray = source
    else:
        gray = source.reshape(source.shape[0], -1)
    probe = cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA)
    probe = np.ascontiguousarray(probe)
    diff_mean = None
    changed = None
    if previous is not None and previous.shape == probe.shape:
        diff_mean = float(cv2.absdiff(probe, previous).mean())
        changed = bool(diff_mean > 0.5)
    checksum = zlib.crc32(probe.tobytes()) & 0xFFFFFFFF
    return (
        {
            "capture_frame_hash": f"{checksum:08x}",
            "capture_frame_diff_mean": diff_mean,
            "capture_frame_changed": changed,
            "capture_probe_size": [int(probe.shape[1]), int(probe.shape[0])],
        },
        probe,
    )


def _capture_probe_panel_line(row: dict[str, Any]) -> str:
    frame_hash = str(row.get("capture_frame_hash") or "--------")[:8]
    diff = row.get("capture_frame_diff_mean")
    if diff is None:
        diff_text = "first"
    else:
        diff_text = f"{float(diff):.2f}"
    changed = row.get("capture_frame_changed")
    changed_text = "?" if changed is None else ("Y" if changed else "N")
    return f"Cap: diff={diff_text} chg={changed_text} hash={frame_hash}"


def _float_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "max": None, "avg": None}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "avg": sum(values) / len(values),
    }


def _filter_road_object_detections(detections: list[UnifiedDetection]) -> list[UnifiedDetection]:
    return [det for det in detections if not _is_road_object_detection(det)]


def _road_object_detection_count(detections: list[UnifiedDetection]) -> int:
    return sum(1 for det in detections if _is_road_object_detection(det))


def _is_road_object_detection(det: UnifiedDetection) -> bool:
    return det.source_model == "road_model" and det.class_name in {"obstacle", "person"}


def _display_detections(detections: list[UnifiedDetection], frame_shape: tuple[int, ...], run_cfg: StreamRunConfig) -> tuple[list[UnifiedDetection], int]:
    max_area_ratio = float(run_cfg.display_max_road_box_area_ratio)
    if max_area_ratio <= 0.0 or max_area_ratio >= 1.0:
        return list(detections), 0
    display: list[UnifiedDetection] = []
    suppressed = 0
    for det in detections:
        if _is_large_road_display_box(det.source_model, det.class_name, det.bbox, frame_shape, max_area_ratio):
            suppressed += 1
            continue
        display.append(det)
    return display, suppressed


def _detection_obstacle_cluster_event(detections: list[UnifiedDetection], cfg: dict[str, Any], timestamp: float) -> SemanticEvent | None:
    semantic_cfg = cfg.get("semantic_events", {}) if isinstance(cfg, dict) else {}
    if isinstance(semantic_cfg, dict) and not bool(semantic_cfg.get("crowded_obstacle_event", True)):
        return None
    min_count = 5
    if isinstance(semantic_cfg, dict):
        try:
            min_count = max(1, int(semantic_cfg.get("crowded_obstacle_min_count", min_count)))
        except (TypeError, ValueError):
            min_count = 5
    obstacles = [det for det in detections if _is_cluster_obstacle_detection(det)]
    if len(obstacles) < min_count:
        return None

    representative = max(obstacles, key=_detection_cluster_score)
    left_count = sum(1 for det in obstacles if det.region.x_zone == "left")
    right_count = sum(1 for det in obstacles if det.region.x_zone == "right")
    center_count = sum(1 for det in obstacles if det.region.x_zone not in {"left", "right"})
    return SemanticEvent(
        event_type="ObstacleClusterNearby",
        severity="warning",
        confidence=max((float(det.confidence) for det in obstacles), default=float(representative.confidence)),
        sources=["obstacle_detection"],
        created_at=float(timestamp),
        ttl_sec=2.5,
        region=representative.region,
        message_hint="周边障碍物较多",
        attributes={
            "obstacle_count": len(obstacles),
            "left_count": left_count,
            "right_count": right_count,
            "center_count": center_count,
            "source": "current_frame_detections",
            "min_count": min_count,
            "representative_detection": representative.to_dict(),
        },
    )


def _is_cluster_obstacle_detection(det: UnifiedDetection) -> bool:
    if det.class_name != "obstacle":
        return False
    if det.region.in_path:
        return False
    if det.region.y_zone not in {"near", "mid", "far"}:
        return False
    attrs = det.attributes if isinstance(det.attributes, dict) else {}
    if (
        attrs.get("environment_obstacle")
        and attrs.get("hazard_priority") == "low"
        and str(attrs.get("sidewalk_hazard_class") or "") == "tree_or_vegetation"
    ):
        return False
    return True


def _detection_cluster_score(det: UnifiedDetection) -> float:
    score = float(det.confidence)
    if det.region.y_zone == "near":
        score += 3.0
    elif det.region.y_zone == "mid":
        score += 2.0
    score += min(float(det.region.box_area_ratio or 0.0), 1.0)
    return score


def _should_draw_stable_object(obj: dict[str, Any], frame_shape: tuple[int, ...], run_cfg: StreamRunConfig) -> bool:
    max_area_ratio = float(run_cfg.display_max_road_box_area_ratio)
    if max_area_ratio <= 0.0 or max_area_ratio >= 1.0:
        return True
    sources = {str(source) for source in (obj.get("sources") or [])}
    if "road_model" not in sources:
        return True
    return not _is_large_road_display_box("road_model", str(obj.get("class_name") or ""), obj.get("stable_bbox", [0, 0, 0, 0]), frame_shape, max_area_ratio)


def _is_large_road_display_box(source_model: str, class_name: str, bbox: Any, frame_shape: tuple[int, ...], max_area_ratio: float) -> bool:
    if str(source_model) != "road_model":
        return False
    if str(class_name).strip().lower() not in {"road", "walkway", "crosswalk"}:
        return False
    return _bbox_area_ratio(bbox, frame_shape) >= max_area_ratio


def _bbox_area_ratio(bbox: Any, frame_shape: tuple[int, ...]) -> float:
    if len(frame_shape) < 2:
        return 0.0
    h = max(1, int(frame_shape[0]))
    w = max(1, int(frame_shape[1]))
    x1, y1, x2, y2 = _clip_bbox(list(bbox), width=w, height=h)
    return (max(0, x2 - x1) * max(0, y2 - y1)) / float(w * h)


def _draw_box(frame: Any, bbox: list[float], label: str, confidence: float, color: tuple[int, int, int], thickness: int) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _clip_bbox(bbox, width=w, height=h)
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    text = f"{label} {confidence:.2f}"
    if any(ord(ch) > 127 for ch in text) and Image is not None and ImageDraw is not None and ImageFont is not None:
        _draw_box_text_pil(frame, text, x1, y1, color)
        return
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    ty = max(0, y1 - th - baseline - 4)
    cv2.rectangle(frame, (x1, ty), (min(w - 1, x1 + tw + 8), ty + th + baseline + 6), color, -1)
    cv2.putText(frame, text, (x1 + 4, ty + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_box_text_pil(frame: Any, text: str, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    font = _load_caption_font(max(16, int(round(frame.shape[0] * 0.018))))
    tw, th = _pil_text_size(draw, text, font)
    ty = max(0, y1 - th - 9)
    bg = (int(color[2]), int(color[1]), int(color[0]))
    draw.rectangle((x1, ty, min(frame.shape[1] - 1, x1 + tw + 8), ty + th + 7), fill=bg)
    draw.text((x1 + 4, ty + 3), text, font=font, fill=(0, 0, 0))
    frame[:, :, :] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _display_class_label(class_name: str) -> str:
    return {
        "crosswalk": "斑马线",
        "red_light": "红灯",
        "green_light": "绿灯",
        "yellow_light": "黄灯",
        "unknown_light": "信号灯",
        "person": "行人",
        "obstacle": "障碍物",
        "walkway": "人行道",
        "road": "道路",
    }.get(str(class_name), str(class_name))


def _detection_color(det: dict[str, Any]) -> tuple[int, int, int]:
    source_model = str(det.get("source_model") or "")
    if source_model == "traffic_crosswalk_model":
        return (255, 255, 255)
    if source_model == "obstacle_yolo_model":
        return (0, 255, 0)
    if source_model == "road_model":
        return (0, 165, 255)
    return _class_color(str(det.get("class_name") or ""))


def _stable_object_color(obj: dict[str, Any]) -> tuple[int, int, int]:
    sources = {str(source) for source in (obj.get("sources") or [])}
    if "traffic_crosswalk_model" in sources:
        return (255, 255, 255)
    if "obstacle_yolo_model" in sources:
        return (0, 255, 0)
    if "road_model" in sources:
        return (0, 165, 255)
    return _class_color(str(obj.get("class_name") or ""))


def _draw_redraw_probe(frame: Any, frame_id: int) -> None:
    h, w = frame.shape[:2]
    colors = [
        (0, 0, 255),
        (0, 255, 255),
        (0, 255, 0),
        (255, 0, 0),
        (255, 0, 255),
        (255, 255, 255),
    ]
    color = colors[frame_id % len(colors)]
    inset = 4 + (frame_id % 4) * 3
    cv2.rectangle(frame, (inset, inset), (max(inset, w - inset - 1), max(inset, h - inset - 1)), color, 5)
    label = f"REDRAW {frame_id}"
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    x = max(8, w - tw - 14)
    y = max(th + 8, h - baseline - 12)
    cv2.rectangle(frame, (x - 8, y - th - 8), (min(w - 1, x + tw + 8), min(h - 1, y + baseline + 8)), (0, 0, 0), -1)
    cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)


def _draw_panel(frame: Any, lines: list[str], origin: tuple[int, int], max_width: int) -> None:
    x, y = origin
    line_height = 24
    panel_height = line_height * len(lines) + 12
    panel_width = min(max_width, max(320, max(len(line) for line in lines) * 10 + 18))
    cv2.rectangle(frame, (x, y), (x + panel_width, y + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(frame, 1.0, frame, 0.0, 0.0, frame)
    for idx, line in enumerate(lines):
        cv2.putText(
            frame,
            _shorten(line, max(24, panel_width // 10)),
            (x + 9, y + 24 + idx * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def _draw_speech_caption(frame: Any, text: str) -> None:
    text = str(text or "").strip()
    if not text:
        return
    caption = f"播报：{text}"
    if Image is not None and ImageDraw is not None and ImageFont is not None:
        try:
            _draw_speech_caption_pil(frame, caption)
            return
        except Exception:
            pass
    _draw_speech_caption_cv2(frame, _ascii_caption(caption))


def _draw_speech_caption_pil(frame: Any, caption: str) -> None:
    h, w = frame.shape[:2]
    font_size = max(18, min(34, int(round(h * 0.052))))
    font = _load_caption_font(font_size)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    max_text_width = max(80, w - 48)
    lines = _wrap_pil_text(draw, caption, font, max_text_width, max_lines=2)
    metrics = [_pil_text_size(draw, line, font) for line in lines]
    line_gap = max(4, int(font_size * 0.25))
    text_height = sum(height for _, height in metrics) + line_gap * max(0, len(lines) - 1)
    pad_x = max(12, int(w * 0.018))
    pad_y = max(8, int(font_size * 0.35))
    box_x0 = 10
    box_x1 = w - 10
    box_h = text_height + pad_y * 2
    box_y0 = max(0, h - box_h - 14)
    box_y1 = min(h - 1, box_y0 + box_h)
    draw.rectangle((box_x0, box_y0, box_x1, box_y1), fill=(0, 0, 0, 185))
    y = box_y0 + pad_y
    for idx, line in enumerate(lines):
        _, line_h = metrics[idx]
        draw.text((box_x0 + pad_x, y), line, font=font, fill=(255, 255, 255, 255))
        y += line_h + line_gap
    combined = Image.alpha_composite(base, overlay).convert("RGB")
    frame[:, :, :] = cv2.cvtColor(np.asarray(combined), cv2.COLOR_RGB2BGR)


def _draw_speech_caption_cv2(frame: Any, caption: str) -> None:
    h, w = frame.shape[:2]
    caption = _shorten(caption, max(24, w // 14))
    scale = max(0.55, min(0.9, h / 720.0))
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(10, (w - tw) // 2)
    y = max(th + 10, h - baseline - 22)
    cv2.rectangle(frame, (8, max(0, y - th - 12)), (w - 8, min(h - 1, y + baseline + 12)), (0, 0, 0), -1)
    cv2.putText(frame, caption, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _ascii_caption(text: str) -> str:
    encoded = text.encode("ascii", errors="ignore").decode("ascii").strip()
    return encoded or "Speech announcement"


@lru_cache(maxsize=8)
def _load_caption_font(size: int) -> Any:
    for candidate in _caption_font_candidates():
        if candidate and Path(candidate).exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _caption_font_candidates() -> list[str]:
    return [
        os.environ.get("ASSISTIVE_VISION_FONT", ""),
        os.environ.get("ANNOTATION_FONT_PATH", ""),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]


def _wrap_pil_text(draw: Any, text: str, font: Any, max_width: int, max_lines: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        if char == "\n":
            if current:
                lines.append(current.rstrip())
            current = ""
            continue
        candidate = current + char
        if current and _pil_text_size(draw, candidate, font)[0] > max_width:
            lines.append(current.rstrip())
            current = char.lstrip()
        else:
            current = candidate
    if current:
        lines.append(current.rstrip())
    if not lines:
        lines = [text]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = _truncate_pil_text(draw, lines[-1] + "...", font, max_width)
    return lines


def _truncate_pil_text(draw: Any, text: str, font: Any, max_width: int) -> str:
    while len(text) > 3 and _pil_text_size(draw, text, font)[0] > max_width:
        text = text[:-4] + "..."
    return text


def _pil_text_size(draw: Any, text: str, font: Any) -> tuple[int, int]:
    try:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        return int(right - left), int(bottom - top)
    except Exception:
        width, height = draw.textsize(text, font=font)
        return int(width), int(height)


def _clip_bbox(bbox: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return (
        max(0, min(width - 1, int(round(x1)))),
        max(0, min(height - 1, int(round(y1)))),
        max(0, min(width - 1, int(round(x2)))),
        max(0, min(height - 1, int(round(y2)))),
    )


def _class_color(class_name: str) -> tuple[int, int, int]:
    return {
        "crosswalk": (0, 255, 255),
        "red_light": (0, 0, 255),
        "green_light": (0, 255, 0),
        "yellow_light": (0, 215, 255),
        "unknown_light": (180, 180, 180),
        "person": (255, 160, 0),
        "obstacle": (255, 0, 255),
        "walkway": (255, 180, 80),
        "road": (120, 120, 255),
    }.get(str(class_name).lower(), (255, 255, 255))


def _event_hints(events: Iterable[dict[str, Any]]) -> list[str]:
    hints: list[str] = []
    seen: set[str] = set()
    for event in events:
        hint = str(event.get("message_hint") or "").strip()
        if hint and hint not in seen:
            seen.add(hint)
            hints.append(hint)
    return hints


def _visual_hint(row: dict[str, Any]) -> str:
    event_types = set(row.get("events") or [])
    if "WaitAtCrosswalk" in event_types or "PedestrianRedLight" in event_types:
        return "wait red"
    if "CrossingPermittedCandidate" in event_types:
        return "ready"
    if "CrosswalkInPath" in event_types:
        return "crosswalk in path"
    if "CrosswalkAhead" in event_types:
        return "crosswalk ahead"
    if "IntersectionAhead" in event_types:
        return "intersection ahead"
    if "ObstacleNearInPath" in event_types:
        return "avoid obstacle"
    if "ObstacleAheadInPath" in event_types or "PersonAheadInPath" in event_types:
        return "caution ahead"
    return _state_hint(str(row.get("state") or ""))


def _state_hint(state: str) -> str:
    return {
        "CRUISE": "walk",
        "CAUTION": "caution",
        "APPROACH_CROSSWALK": "crosswalk ahead",
        "WAIT_SIGNAL": "wait",
        "WAIT_RED_LIGHT": "wait",
        "READY_TO_CROSS": "ready",
        "CROSSING": "crossing",
        "AVOID_OBSTACLE": "avoid",
        "RECOVER": "recover",
        "INIT": "init",
    }.get(state, state.lower())


def _state_hint_cn(state: str) -> str:
    return {
        "CRUISE": "巡航",
        "CAUTION": "谨慎通行",
        "APPROACH_CROSSWALK": "接近斑马线",
        "WAIT_SIGNAL": "等待信号",
        "WAIT_RED_LIGHT": "红灯等待",
        "READY_TO_CROSS": "准备过街",
        "CROSSING": "正在过街",
        "AVOID_OBSTACLE": "避让障碍物",
        "RECOVER": "恢复巡航",
        "INIT": "初始化",
    }.get(str(state), str(state))


def _model_name_cn(model: Any) -> str:
    if not model:
        return "复用结果"
    return {
        "road_model": "道路语义分割(CPU)",
        "traffic_crosswalk_model": "交通灯/斑马线YOLO(NPU)",
        "obstacle_yolo_model": "障碍物YOLO(NPU)",
        "road_model+traffic_crosswalk_model": "道路语义分割 + 交通/斑马线YOLO",
        "road_model+obstacle_yolo_model": "道路语义分割 + 障碍物YOLO",
        "traffic_crosswalk_model+obstacle_yolo_model": "交通/斑马线YOLO + 障碍物YOLO",
    }.get(str(model), str(model))


def _scheduler_goal_cn(row: dict[str, Any]) -> str:
    selected = row.get("scheduler_selected_model") or row.get("actual_model_run")
    reason = str(row.get("scheduler_reason") or "")
    if reason == "no_model_due":
        return "复用上一帧结果"
    if "crossing_signal_review" in reason:
        return "过街信号复核"
    if "crossing_safety_scan" in reason:
        return "过街安全扫描"
    if selected:
        return _model_name_cn(selected)
    return "空间/复用结果"


def _report_event_lines(row: dict[str, Any]) -> list[str]:
    hints = [str(item) for item in (row.get("event_hints") or []) if str(item).strip()]
    if hints:
        return hints[:4]
    events = [str(item) for item in (row.get("events") or []) if str(item).strip()]
    translated = [_event_type_cn(item) for item in events[:4]]
    return [item for item in translated if item]


def _event_type_cn(event_type: str) -> str:
    return {
        "WaitAtCrosswalk": "斑马线前等待",
        "PedestrianRedLight": "检测到红灯",
        "PedestrianGreenLight": "检测到绿灯",
        "CrosswalkInPath": "路径内斑马线",
        "CrosswalkAhead": "前方斑马线",
        "CrossingPermittedCandidate": "满足通行候选",
        "ObstacleNearInPath": "近距离障碍物",
        "ObstacleAheadInPath": "前方路径内障碍物",
        "ObstacleNearby": "周边障碍物",
        "ObstacleClusterNearby": "周边多处障碍物",
        "PersonNearby": "周边有人",
        "PersonAheadInPath": "前方有人",
        "IntersectionAhead": "前方路口",
        "PathLikelyClear": "路径较清晰",
        "WalkwayAvailable": "检测到人行区域",
        "RoadAreaAhead": "前方道路区域",
    }.get(str(event_type), str(event_type))


def _dynamic_scheduler_report_lines(row: dict[str, Any]) -> list[str]:
    periods = row.get("scheduler_model_periods")
    if not isinstance(periods, dict):
        periods = {}
    road_period = _optional_report_float(periods.get("road_model"), row.get("road_period"))
    traffic_period = _optional_report_float(periods.get("traffic_crosswalk_model"), row.get("traffic_crosswalk_period"))
    obstacle_period = _optional_report_float(periods.get("obstacle_yolo_model"), row.get("obstacle_yolo_period"))
    period_line = "周期："
    period_parts = []
    if road_period is not None:
        period_parts.append(f"路{_format_period_sec(road_period)}")
    if traffic_period is not None:
        period_parts.append(f"灯{_format_period_sec(traffic_period)}")
    if obstacle_period is not None:
        period_parts.append(f"障{_format_period_sec(obstacle_period)}")
    period_line += " ".join(period_parts) if period_parts else "按状态自适应"

    selected = _short_model_name_cn(str(row.get("scheduler_selected_model") or row.get("actual_model_run") or "none"))
    due_line = f"本轮：{selected}；到期：{_due_models_cn(row)}"

    attention = _attention_level_cn(str(row.get("traffic_attention_level") or "none"))
    reason = _attention_reason_cn(str(row.get("traffic_attention_reason") or ""))
    attention_line = f"关注：{attention}" + (f"（{reason}）" if reason else "")
    return [period_line, due_line, attention_line]


def _optional_report_float(*values: Any) -> float | None:
    for value in values:
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _format_period_sec(value: float) -> str:
    value = max(0.0, float(value))
    if value < 1.0:
        return f"{value:.1f}s"
    return f"{value:.1f}s"


def _due_models_cn(row: dict[str, Any]) -> str:
    due = row.get("scheduler_models_due")
    if not isinstance(due, dict):
        due = {
            "road_model": row.get("road_due"),
            "traffic_crosswalk_model": row.get("traffic_crosswalk_due"),
            "obstacle_yolo_model": row.get("obstacle_due"),
        }
    labels = [
        label
        for key, label in (
            ("road_model", "路"),
            ("traffic_crosswalk_model", "灯"),
            ("obstacle_yolo_model", "障"),
        )
        if due.get(key)
    ]
    return "/".join(labels) if labels else "缓存"


def _short_model_name_cn(model: str) -> str:
    return {
        "road_model": "道路",
        "traffic_crosswalk_model": "交通",
        "obstacle_yolo_model": "障碍",
        "road_model+traffic_crosswalk_model": "道路+交通",
        "road_model+obstacle_yolo_model": "道路+障碍",
        "traffic_crosswalk_model+obstacle_yolo_model": "交通+障碍",
        "none": "无",
    }.get(str(model), str(model))


def _attention_level_cn(level: str) -> str:
    return {
        "none": "常规巡航",
        "crosswalk_candidate": "疑似斑马线",
        "crosswalk_candidate_fresh": "疑似斑马线",
        "crosswalk_near": "接近斑马线",
        "crosswalk_near_fresh": "接近斑马线",
        "signal_only": "信号灯关注",
        "signal_only_fresh": "信号灯关注",
        "crosswalk_signal": "斑马线/信号灯高频",
        "crosswalk_signal_fresh": "斑马线/信号灯高频",
        "state_guard": "状态保护",
    }.get(str(level), str(level))


def _attention_reason_cn(reason: str) -> str:
    return {
        "no_crosswalk_or_signal": "",
        "crosswalk_or_signal_detected": "目标出现",
        "crosswalk_near": "靠近入口",
        "crosswalk_signal": "等待信号",
        "state_requires_attention": "状态需要",
    }.get(str(reason), "")


def _navigation_report_line(row: dict[str, Any]) -> str:
    if not row.get("navigation_enabled"):
        return "请继续直行"
    if row.get("navigation_arrived"):
        target = str(row.get("navigation_target_name") or "目的地")
        return f"已到达 {target}"
    instruction = str(row.get("navigation_next_instruction") or row.get("navigation_last_instruction") or "").strip()
    distance = row.get("navigation_remaining_distance_m") or row.get("navigation_target_distance_m") or row.get("target_distance_m")
    if instruction and distance is not None:
        return f"{instruction}，剩余{_target_distance_text(float(distance))}"
    if instruction:
        return instruction
    if distance is not None:
        return f"距离目的地{_target_distance_text(float(distance))}"
    return "请继续直行"


def _scheduler_overlay(row: dict[str, Any]) -> str:
    selected = str(row.get("scheduler_selected_model") or row.get("actual_model_run") or "none")
    reason = str(row.get("scheduler_reason") or "")
    due_flags = "".join(
        label
        for key, label in (
            ("road_due", "R"),
            ("traffic_crosswalk_due", "T"),
            ("obstacle_due", "O"),
        )
        if row.get(key)
    )
    due_text = due_flags or "-"
    return _shorten(f"{_short_model_name(selected)} <- {_friendly_scheduler_reason(reason)} due={due_text}", 76)


def _traffic_attention_overlay(row: dict[str, Any]) -> str:
    level = str(row.get("traffic_attention_level") or "none")
    reason = str(row.get("traffic_attention_reason") or "")
    return _shorten(f"{level} ({_friendly_attention_reason(reason)})", 76)


def _road_attention_overlay(row: dict[str, Any]) -> str:
    level = str(row.get("road_attention_level") or "none")
    reason = str(row.get("road_attention_reason") or "")
    return _shorten(f"{level} ({_friendly_attention_reason(reason)})", 76)


def _short_model_name(model: str) -> str:
    return {
        "road_model": "road",
        "traffic_crosswalk_model": "traffic",
        "obstacle_yolo_model": "obstacle",
        "road_model+traffic_crosswalk_model": "road+traffic",
        "road_model+obstacle_yolo_model": "road+obstacle",
        "traffic_crosswalk_model+obstacle_yolo_model": "traffic+obstacle",
    }.get(str(model), str(model))


def _friendly_scheduler_reason(reason: str) -> str:
    reason = str(reason or "")
    direct = {
        "no_model_due": "cache hold",
        "road_model_due": "road due",
        "traffic_crosswalk_model_due": "traffic due",
        "obstacle_yolo_model_due": "obstacle due",
        "crossing_safety_scan": "crossing safety scan",
        "crossing_signal_review": "crossing signal review",
    }
    if reason in direct:
        return direct[reason]
    if reason.startswith("multiple_due:"):
        detail = reason.split(":", 1)[1]
        if detail.endswith("_preferred"):
            model = detail[: -len("_preferred")]
            return f"multi due, prefer {_short_model_name(model)}"
        if detail.endswith("_starvation_guard"):
            model = detail[: -len("_starvation_guard")]
            return f"multi due, guard {_short_model_name(model)}"
        return f"multi due, {_short_model_name(detail)}"
    return reason or "unknown"


def _friendly_attention_reason(reason: str) -> str:
    return {
        "traffic_attention_disabled": "disabled",
        "crosswalk_and_signal_detected": "crosswalk+signal",
        "fresh_crosswalk_and_signal_detected": "fresh crosswalk+signal",
        "crosswalk_near_or_large": "crosswalk near",
        "fresh_crosswalk_near_or_large": "fresh crosswalk near",
        "signal_without_confirmed_crosswalk": "signal only",
        "fresh_signal_without_confirmed_crosswalk": "fresh signal only",
        "intersection_or_crosswalk_candidate_detected": "intersection/candidate",
        "fresh_intersection_or_crosswalk_candidate_detected": "fresh intersection/candidate",
        "crossing_state_without_current_signal_pair": "crossing hold",
        "no_crosswalk_or_signal": "no signal",
        "road_attention_disabled": "disabled",
        "off_walkway_risk_detected": "off walkway",
        "path_unclear_detected": "path unclear",
        "road_area_ahead_detected": "road area ahead",
        "no_road_attention_event": "no road event",
    }.get(str(reason or ""), str(reason or "unknown"))


def _shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _open_annotated_writer(path: Path, frame: Any, source_fps: float, frame_stride: int) -> Any:
    h, w = frame.shape[:2]
    fps = source_fps / max(1, int(frame_stride)) if source_fps > 0 else 20.0
    fps = max(0.5, float(fps))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open annotated video writer: {path}")
    return writer


def _write_timeline_srt(path: Path, rows: list[dict[str, Any]], video_fps: float, frame_stride: int) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    default_duration = max(0.25, max(1, int(frame_stride)) / video_fps) if video_fps > 0 else 0.5
    lines: list[str] = []
    for idx, row in enumerate(rows, start=1):
        start = float(row["timestamp"])
        end = float(rows[idx]["timestamp"]) if idx < len(rows) else start + default_duration
        spoken = str(row.get("spoken_announcement") or row.get("announcement") or "").strip()
        candidate = str(row.get("announcement_candidate") or row.get("raw_announcement") or "").strip()
        text = (
            f"{row['state']} | {_visual_hint(row)} | say={spoken or '-'} | candidate={candidate or '-'} | "
            f"model={row['actual_model_run'] or 'none'} | events={', '.join(row['events'])}"
        )
        lines.extend([str(idx), f"{_srt_time(start)} --> {_srt_time(end)}", text, ""])
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def _write_announcements_srt(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    lines: list[str] = []
    for idx, row in enumerate(rows, start=1):
        start = float(row["timestamp"])
        next_start = float(rows[idx]["timestamp"]) if idx < len(rows) else None
        text = str(row.get("spoken_announcement") or row.get("announcement") or "").strip()
        duration = _announcement_display_duration(text)
        end = start + duration
        if next_start is not None and next_start > start:
            end = min(end, max(start + 0.6, next_start - 0.05))
        lines.extend([str(idx), f"{_srt_time(start)} --> {_srt_time(end)}", text, ""])
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def _announcement_display_duration(text: str) -> float:
    return max(1.2, min(3.5, 0.18 * len(str(text or "")) + 0.7))


def _announcement_audio_expire_sec(row: dict[str, Any], default_sec: float) -> float:
    default_sec = max(0.2, float(default_sec))
    key = str(row.get("spoken_announcement_key") or row.get("announcement_candidate_key") or "")
    category = str(row.get("announcement_category") or "info")
    try:
        priority = int(row.get("announcement_priority") or 0)
    except (TypeError, ValueError):
        priority = 0

    stale_sensitive_tokens = (
        "obstacle",
        "person",
        "caution",
        "avoid",
        "off_walkway",
        "road_risk",
    )
    if key in {"red_light_ahead_near_risk", "red_light_ahead_path_risk", "red_light_ahead_risk"}:
        return min(default_sec, 1.2 if priority >= 90 else 1.8)
    if any(token in key for token in stale_sensitive_tokens):
        return min(default_sec, 1.2 if priority >= 92 else 0.9)
    if key.startswith("wait_red") or key.startswith("red_light"):
        return min(default_sec, 5.0)
    if key in {"crossing_permitted", "crossing_started", "green_near_risk"}:
        return min(default_sec, 5.0)
    if category == "critical":
        return min(default_sec, 3.0)
    if category == "warning":
        return min(default_sec, 2.0)
    if category in {"info", "low_value", "ambient", "confirm"}:
        return min(default_sec, 1.5)
    return default_sec


class TargetDistanceProvider:
    def __init__(self, enabled: bool = False, fixed_distance_m: float | None = None, status_json: str | None = None):
        self.enabled = bool(enabled)
        self.fixed_distance_m = _optional_float(fixed_distance_m)
        self.status_json = Path(str(status_json)).expanduser() if status_json else None
        self._last_mtime_ns: int | None = None
        self._last_value: float | None = None
        self._last_status: dict[str, Any] = {}

    def distance_m(self) -> float | None:
        if not self.enabled:
            return None
        if self.fixed_distance_m is not None:
            return max(0.0, self.fixed_distance_m)
        self._refresh()
        if self._last_value is None:
            return None
        return max(0.0, self._last_value)

    def status(self) -> dict[str, Any]:
        if not self.enabled:
            return {}
        self._refresh()
        return dict(self._last_status)

    def _refresh(self) -> None:
        if not self.enabled or self.status_json is None:
            return
        try:
            stat = self.status_json.stat()
            if not self.status_json.is_file():
                return
            if self._last_mtime_ns == stat.st_mtime_ns:
                return
            payload = json.loads(self.status_json.read_text(encoding="utf-8"))
            value = _extract_target_distance_m(payload)
            self._last_mtime_ns = stat.st_mtime_ns
            self._last_value = value
            self._last_status = _extract_navigation_status(payload)
        except Exception:
            return


def _apply_navigation_status_to_timeline(row: dict[str, Any], status: dict[str, Any]) -> None:
    row["navigation_enabled"] = _optional_bool(status.get("enabled"), True)
    row["navigation_status"] = _safe_text(status.get("status"))
    row["navigation_target_name"] = _safe_text(status.get("target_name"))
    row["navigation_target_index"] = status.get("target_index")
    row["navigation_next_instruction"] = _safe_text(status.get("next_instruction"))
    row["navigation_next_maneuver_index"] = status.get("next_maneuver_index")
    row["navigation_last_instruction"] = _safe_text(status.get("last_instruction"))
    row["navigation_arrived"] = _optional_bool(status.get("arrived"), False)
    row["navigation_rerouting"] = _optional_bool(status.get("rerouting"), False)
    row["navigation_has_gps_fix"] = _optional_bool(status.get("has_gps_fix"), None)
    for source_key, row_key in (
        ("remaining_distance_m", "navigation_remaining_distance_m"),
        ("distance_to_target_m", "navigation_distance_to_target_m"),
        ("target_distance_m", "navigation_target_distance_m"),
        ("off_route_m", "navigation_off_route_m"),
    ):
        value = _optional_float(status.get(source_key))
        if value is not None:
            row[row_key] = value


def _navigation_speech_candidate(status: dict[str, Any]) -> dict[str, Any] | None:
    if not status or not _optional_bool(status.get("enabled"), True):
        return None
    status_text = _safe_text(status.get("status")).lower()
    if status_text in {"disabled", "error", "gps_wait", "idle"}:
        return None

    arrived = bool(_optional_bool(status.get("arrived"), False)) or status_text == "arrived"
    if arrived:
        text = _first_text(status.get("last_instruction"), status.get("next_instruction"), "已到达目的地")
        key = "navigation_arrived"
        reason = "navigation_arrived"
    else:
        text = _first_text(status.get("next_instruction"))
        if not text and bool(_optional_bool(status.get("rerouting"), False)):
            text = "正在重新规划路线"
        if not text:
            return None
        key_seed = "|".join(
            (
                _safe_text(status.get("target_name")),
                _safe_text(status.get("next_maneuver_index")),
                text,
            )
        )
        key_hash = zlib.crc32(key_seed.encode("utf-8")) & 0xFFFFFFFF
        key = f"navigation_maneuver_{key_hash:08x}"
        reason = "navigation_next_instruction"

    priority_value = _optional_float(status.get("speech_priority"))
    priority = int(priority_value) if priority_value is not None else 5
    priority = max(1, min(5, priority))
    return {
        "text": text,
        "key": key,
        "priority": priority,
        "category": "navigation",
        "reason": reason,
    }


def _navigation_suppressed_reason(
    timeline_row: dict[str, Any],
    now: float,
    visual_last_spoken_at: float | None,
    navigation_speech: dict[str, Any],
    last_navigation_spoken_key: str,
    last_navigation_spoken_at: float | None,
) -> str:
    if str(timeline_row.get("spoken_announcement") or "").strip():
        return "visual_announcement"
    if visual_last_spoken_at is not None and now - float(visual_last_spoken_at) < 3.0:
        return "recent_visual_announcement"
    key = str(navigation_speech.get("key") or "")
    if key == "navigation_arrived" and key == last_navigation_spoken_key:
        return "arrived_already_spoken"
    if last_navigation_spoken_at is not None and now - float(last_navigation_spoken_at) < 8.0:
        return "navigation_min_gap"
    if key and key == last_navigation_spoken_key and last_navigation_spoken_at is not None:
        if now - float(last_navigation_spoken_at) < 45.0:
            return "navigation_repeat_cooldown"
    return ""


def _apply_navigation_speech_to_timeline(row: dict[str, Any], speech: dict[str, Any]) -> None:
    text = str(speech.get("text") or "").strip()
    key = str(speech.get("key") or "")
    row["spoken_announcement"] = text
    row["spoken_announcement_key"] = key
    row["spoken_prompt_keys"] = [key] if key else []
    row["announcement"] = text
    row["announcement_candidate"] = text
    row["announcement_candidate_key"] = key
    row["announcement_priority"] = int(speech.get("priority") or 5)
    row["announcement_category"] = str(speech.get("category") or "navigation")
    row["announcement_source"] = "navigation"
    row["announcement_reason"] = str(speech.get("reason") or "navigation_status")
    row["announcement_suppressed_reason"] = ""
    row["navigation_spoken"] = True


def _append_target_distance(text: str, distance_m: float) -> str:
    text = str(text or "").strip()
    if not text or "距离目的地" in text or "已到达目的地" in text:
        return text
    return f"{text}，{_target_distance_text(distance_m)}"


def _target_distance_text(distance_m: float) -> str:
    distance_m = max(0.0, float(distance_m))
    if distance_m < 1000.0:
        step = 5.0 if distance_m < 100.0 else 10.0
        rounded = int(round(distance_m / step) * step)
        if rounded == 0 and distance_m > 0:
            rounded = int(step)
        return f"距离目的地约{rounded}米"
    return f"距离目的地约{distance_m / 1000.0:.1f}公里"


def _extract_target_distance_m(payload: Any) -> float | None:
    if not isinstance(payload, dict):
        return None
    direct_keys = (
        "distance_to_target_m",
        "target_distance_m",
        "remaining_distance_m",
        "distance_remaining_m",
        "distance_to_destination_m",
    )
    for key in direct_keys:
        value = _optional_float(payload.get(key))
        if value is not None:
            return max(0.0, value)
    for key in ("navigation", "route", "nav"):
        value = _extract_target_distance_m(payload.get(key))
        if value is not None:
            return value
    return None


def _extract_navigation_status(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    status: dict[str, Any] = {}
    for section_key in ("navigation", "nav"):
        section = payload.get(section_key)
        if isinstance(section, dict):
            status.update(section)
    passthrough_keys = (
        "enabled",
        "status",
        "target_name",
        "target_index",
        "target_lat",
        "target_lon",
        "remaining_distance_m",
        "distance_to_target_m",
        "target_distance_m",
        "off_route_m",
        "has_gps_fix",
        "arrived",
        "rerouting",
        "next_instruction",
        "next_maneuver_index",
        "next_maneuver",
        "last_instruction",
        "route_distance_km",
        "route_time_sec",
        "speech_priority",
        "speech_level",
        "speech_category",
    )
    for key in passthrough_keys:
        if key in payload and key not in status:
            status[key] = payload[key]
    return status


def _optional_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_bool(value: Any, default: bool | None = None) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _safe_text(value: Any) -> str:
    return str(value or "").strip()


def _first_text(*values: Any) -> str:
    for value in values:
        text = _safe_text(value)
        if text:
            return text
    return ""


def _srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _sleep_to_video_time(started_wall: float, timestamp: float) -> None:
    target = float(started_wall) + max(0.0, float(timestamp))
    delay = target - time.time()
    if delay > 0:
        time.sleep(min(delay, 1.0))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_latest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
