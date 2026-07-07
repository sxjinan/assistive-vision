from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fusion import (  # noqa: E402
    FusionStateMachine,
    ModelScheduler,
    AreaConflictConfig,
    RegionMappingConfig,
    SchedulerConfig,
    SemanticEventBuilder,
    SemanticEventConfig,
    StateMachineConfig,
    TemporalMemory,
    TemporalMemoryConfig,
    UnifiedDetection,
    map_detections_to_regions,
    resolve_area_conflicts,
)
from fusion.adapters import detections_to_unified, load_detection_json, write_unified_json  # noqa: E402
from backends import (  # noqa: E402
    K1SpacemitYoloBackend,
    K1SpacemitYoloConfig,
    ObstacleYoloV5Backend,
    ObstacleYoloV5Config,
    OnnxSegFormerBackend,
    OnnxSegFormerConfig,
    TrafficYoloV5Backend,
    TrafficYoloV5Config,
    resolve_hf_model_id,
)
from runtime import StreamRunConfig, run_camera_stream, run_video_stream  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual-model assistive vision fusion entrypoint.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "dual_model_fusion.yaml"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "app_dual_model"))
    parser.add_argument("--image", default=None, help="Run a local image through an enabled model path.")
    parser.add_argument("--video", default=None, help="Run a video file through the streaming fusion loop.")
    parser.add_argument("--camera", action="store_true", help="Run a camera through the streaming fusion loop.")
    parser.add_argument("--camera-index", type=int, default=None, help="OpenCV camera index for --camera when CSI/USB config is not used.")
    parser.add_argument("--camera-json", default=None, help="Spacemit CSI camera JSON path for --camera.")
    parser.add_argument("--camera-device", default=None, help="V4L2 camera device path for USB/UVC cameras, e.g. /dev/video20.")
    parser.add_argument("--camera-width", type=int, default=None)
    parser.add_argument("--camera-height", type=int, default=None)
    parser.add_argument("--camera-fps", type=int, default=None)
    parser.add_argument("--camera-pixel-format", default=None, help="V4L2 pixel format for USB camera capture, e.g. MJPG or YUY2.")
    parser.add_argument("--camera-warmup-reads", type=int, default=None)
    parser.add_argument("--gst-pipeline", default=None, help="Explicit GStreamer pipeline for --camera.")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit processed frames for camera/video debugging.")
    parser.add_argument("--frame-stride", type=int, default=1, help="Process one frame every N captured frames.")
    parser.add_argument("--start-frame", type=int, default=0, help="For --video, seek to this 0-based source frame before processing.")
    parser.add_argument("--timestamp-mode", choices=["auto", "wall", "video"], default="auto")
    parser.add_argument("--display", action="store_true", help="Show annotated frames while streaming.")
    parser.add_argument("--display-backend", choices=["window", "gst", "gstreamer", "framebuffer", "kms"], default=None, help="Display backend for --display.")
    parser.add_argument("--display-fullscreen", action="store_true", help="Make the OpenCV display window fullscreen.")
    parser.add_argument("--display-window-width", type=int, default=None, help="OpenCV display window width.")
    parser.add_argument("--display-window-height", type=int, default=None, help="OpenCV display window height.")
    parser.add_argument("--display-gain", type=float, default=None, help="Brightness gain applied only to displayed/annotated frames.")
    parser.add_argument("--display-beta", type=int, default=None, help="Brightness offset applied only to displayed/annotated frames.")
    parser.add_argument("--display-debug-overlay", action="store_true", help="Draw a changing redraw probe over annotated frames.")
    parser.add_argument("--display-force-full-repaint", action="store_true", help="For OpenCV window display, touch every pixel each frame to force full-window repaint.")
    parser.add_argument("--no-display-force-full-repaint", action="store_true", help="Disable the OpenCV window full-repaint workaround.")
    parser.add_argument("--display-max-road-box-area-ratio", type=float, default=None, help="Suppress road-model display boxes at or above this frame-area ratio; set 1.0 to disable.")
    parser.add_argument(
        "--display-gst-sink",
        default=None,
        help="GStreamer video sink for --display-backend gst, e.g. auto, waylandsink, or ximagesink.",
    )
    parser.add_argument("--display-gst-pipeline", default=None, help="Full GStreamer display pipeline beginning with appsrc.")
    parser.add_argument("--display-gst-scale", choices=["fit", "stretch"], default=None, help="How to scale frames for --display-backend gst.")
    parser.add_argument("--framebuffer-device", default=None, help="Framebuffer device for --display-backend framebuffer, e.g. /dev/fb0.")
    parser.add_argument("--framebuffer-scale", choices=["fit", "stretch"], default=None, help="How to scale frames onto the framebuffer.")
    parser.add_argument("--kms-device", default=None, help="DRM device for --display-backend kms, e.g. /dev/dri/card1.")
    parser.add_argument("--kms-helper", default=None, help="KMS raw-frame helper binary path.")
    parser.add_argument("--kms-width", type=int, default=None, help="KMS output width.")
    parser.add_argument("--kms-height", type=int, default=None, help="KMS output height.")
    parser.add_argument("--kms-scale", choices=["fit", "stretch"], default=None, help="How to scale frames onto the KMS display.")
    parser.add_argument("--keep-temp-frames", action="store_true", help="Keep temporary frames written for YOLOv5 subprocess inference.")
    parser.add_argument("--quiet-frames", action="store_true", help="Do not print one JSON summary line per processed frame.")
    parser.add_argument("--save-annotated-video", action="store_true", help="Save a video with boxes and state/event overlays.")
    parser.add_argument("--annotated-video-name", default="annotated.mp4", help="Output filename for --save-annotated-video.")
    parser.add_argument(
        "--annotation-source",
        choices=["stable", "detections", "both"],
        default="detections",
        help="Draw stable tracked objects, current-frame detections, or both.",
    )
    parser.add_argument("--sync-playback", action="store_true", help="When displaying video, sleep to follow video timestamps if processing is faster.")
    parser.add_argument("--enable-audio", action="store_true", help="Speak emitted announcements through espeak + ALSA.")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio even if enabled in config.")
    parser.add_argument("--audio-device", default=None, help="ALSA playback device, e.g. auto or plughw:1,0.")
    parser.add_argument("--audio-card", type=int, default=None, help="ALSA mixer card. -1 follows auto playback detection.")
    parser.add_argument("--audio-volume", type=int, default=None, help="Audio volume percentage for Master/PCM.")
    parser.add_argument("--audio-timeout", type=float, default=None, help="Maximum seconds allowed for one announcement playback.")
    parser.add_argument("--audio-espeak-voice", default=None, help="espeak voice name.")
    parser.add_argument("--audio-espeak-speed", type=int, default=None, help="espeak words-per-minute speed.")
    parser.add_argument("--audio-startup-text", default=None, help="Optional short startup announcement.")
    parser.add_argument("--audio-expire-sec", type=float, default=None, help="Drop queued announcements older than this many seconds.")
    parser.add_argument("--audio-wav-gain", type=float, default=None, help="Scale generated WAV amplitude before playback.")
    parser.add_argument("--audio-caption-delay-sec", type=float, default=None, help="Delay on-screen speech captions to align with audio playback.")
    parser.add_argument("--audio-prompt-manifest", default=None, help="JSON manifest for pre-generated prompt WAV assets.")
    parser.add_argument("--no-audio-prompt-assets", action="store_true", help="Do not use pre-generated prompt WAV assets.")
    parser.add_argument("--enable-navigation", action="store_true", help="Enable optional offline-map navigation status/audio integration.")
    parser.add_argument("--disable-navigation", action="store_true", help="Disable offline-map navigation even if enabled in config.")
    parser.add_argument("--target-distance-m", type=float, default=None, help="Optional remaining distance to destination, appended to spoken announcements.")
    parser.add_argument(
        "--target-status-json",
        default=None,
        help="Optional navigation status JSON containing distance_to_target_m or remaining_distance_m.",
    )
    parser.add_argument("--force-model-every-frame", action="store_true", help="Debug mode: run an enabled model on every processed frame, ignoring scheduler periods.")
    parser.add_argument("--run-all-models-every-frame", action="store_true", help="Debug mode: run every enabled model on each processed frame.")
    parser.add_argument("--road-only", action="store_true", help="Enable only the existing SegFormer road model for image/video/camera.")
    parser.add_argument("--traffic-only", action="store_true", help="Enable only the YOLOv5 traffic/crosswalk model for image/video/camera.")
    parser.add_argument("--obstacle-only", action="store_true", help="Enable only the YOLOv5 sidewalk obstacle model for image/video/camera.")
    parser.add_argument("--replay-json", default=None, help="Replay saved UnifiedDetection JSON through fusion.")
    parser.add_argument("--raw-json", default=None, help="Convert raw detection JSON to UnifiedDetection and run fusion.")
    parser.add_argument("--dry-run", action="store_true", help="Run built-in sample detections through fusion.")
    parser.add_argument("--image-width", type=int, default=None)
    parser.add_argument("--image-height", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = _resolve_path(args.config)
    cfg = _load_yaml(config_path)
    output_dir = _resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.video:
        run_cfg = _stream_run_config(args, cfg, output_dir, source_kind="video")
        result = run_video_stream(_resolve_path(args.video), run_cfg)
        _print_stream_summary(result.summary)
        return 0

    if args.camera:
        run_cfg = _stream_run_config(args, cfg, output_dir, source_kind="camera")
        result = run_camera_stream(run_cfg)
        _print_stream_summary(result.summary)
        return 0

    if args.replay_json:
        frames = _load_unified_frames(_resolve_path(args.replay_json))
        image_shape = _image_shape_from_args(args, fallback=(1067, 800, 3))
        result = run_fusion_frames(frames, cfg, image_shape=image_shape)
        _write_app_outputs(output_dir, result)
        _print_summary(result)
        return 0

    if args.raw_json:
        raw = load_detection_json(_resolve_path(args.raw_json))
        unified = detections_to_unified(raw, frame_id=1, timestamp=time.time(), class_semantics=cfg.get("classes", {}))
        image_shape = _image_shape_from_args(args, fallback=(1067, 800, 3))
        result = run_fusion_frames([_frame_from_unified(unified, frame_id=1, timestamp=time.time())], cfg, image_shape=image_shape)
        write_unified_json(output_dir / "unified_detections.json", unified)
        _write_app_outputs(output_dir, result)
        _print_summary(result)
        return 0

    if args.dry_run:
        unified = _sample_unified_detections(cfg)
        result = run_fusion_frames([_frame_from_unified(unified, frame_id=1, timestamp=0.0)], cfg, image_shape=(1080, 800, 3))
        write_unified_json(output_dir / "unified_detections.json", unified)
        _write_app_outputs(output_dir, result)
        _print_summary(result)
        return 0

    if args.image:
        if not args.road_only and not args.traffic_only and not args.obstacle_only:
            raise RuntimeError("image mode currently requires --road-only, --traffic-only, --obstacle-only, or a combination.")
        raw: list[Any] = []
        image_path = _resolve_path(args.image)
        if args.road_only:
            raw.extend(_run_road_model(image_path, cfg))
        if args.traffic_only:
            raw.extend(_run_traffic_yolov5_model(image_path, cfg, output_dir))
        if args.obstacle_only:
            raw.extend(_run_obstacle_yolov5_model(image_path, cfg, output_dir))
        timestamp = time.time()
        unified = detections_to_unified(raw, frame_id=1, timestamp=timestamp, class_semantics=cfg.get("classes", {}))
        image_shape = _image_shape_from_file(image_path)
        result = run_fusion_frames([_frame_from_unified(unified, frame_id=1, timestamp=timestamp)], cfg, image_shape=image_shape)
        write_unified_json(output_dir / "unified_detections.json", unified)
        _write_app_outputs(output_dir, result)
        _print_summary(result)
        return 0

    raise RuntimeError("no input specified; use --dry-run, --replay-json, --raw-json, --image, --video, or --camera")


def run_fusion_frames(
    frames: list[dict[str, Any]],
    cfg: dict[str, Any],
    image_shape: tuple[int, int, int],
) -> dict[str, Any]:
    region_cfg = RegionMappingConfig.from_dict(cfg.get("region", {}))
    area_conflict_cfg = AreaConflictConfig.from_dict(cfg.get("area_conflicts", {}))
    temporal = TemporalMemory(TemporalMemoryConfig.from_dict(cfg.get("temporal", {})))
    event_builder = SemanticEventBuilder(SemanticEventConfig.from_dict(cfg.get("semantic_events", {})))
    fsm = FusionStateMachine(StateMachineConfig.from_dict(cfg.get("state_machine", {})))
    scheduler = ModelScheduler(SchedulerConfig.from_dict(cfg.get("scheduler", {})))

    frame_results: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    for frame in frames:
        detections = [UnifiedDetection.from_dict(item) if isinstance(item, dict) else item for item in frame["detections"]]
        mapped = map_detections_to_regions(detections, image_shape, region_cfg)
        resolved = resolve_area_conflicts(mapped, image_shape, area_conflict_cfg, region_cfg)
        stable = temporal.update(resolved, now=frame["timestamp"])
        events = event_builder.update(stable, now=frame["timestamp"])
        snapshot = fsm.update(events, frame_id=frame["frame_id"], now=frame["timestamp"])
        decision = scheduler.decide(snapshot.state, events, now=frame["timestamp"])
        frame_result = {
            "frame_id": frame["frame_id"],
            "timestamp": frame["timestamp"],
            "region_mapped_detections": [det.to_dict() for det in resolved],
            "stable_objects": [obj.to_dict() for obj in stable],
            "semantic_events": [event.to_dict() for event in events],
            "state_snapshot": snapshot.to_dict(),
            "scheduler_decision": decision.to_dict(),
        }
        frame_results.append(frame_result)
        timeline.append(
            {
                "frame_id": frame["frame_id"],
                "timestamp": frame["timestamp"],
                "state": snapshot.state,
                "state_reason": snapshot.reason,
                "events": [event.event_type for event in events],
                "selected_model": decision.selected_model,
                "scheduler_reason": decision.reason,
            }
        )

    summary = {
        "frame_count": len(frame_results),
        "final_state": frame_results[-1]["state_snapshot"]["state"] if frame_results else None,
        "final_selected_model": frame_results[-1]["scheduler_decision"]["selected_model"] if frame_results else None,
        "transitions": fsm.transition_log(),
        "timeline": timeline,
    }
    return {"summary": summary, "frames": frame_results}


def _run_road_model(image_path: Path, cfg: dict[str, Any]) -> list[Any]:
    model_cfg = cfg.get("models", {}).get("road", {})
    if isinstance(model_cfg, dict) and str(model_cfg.get("backend", "")) in {"onnx_segformer", "k1_onnx_segformer"}:
        import cv2  # type: ignore

        backend_cfg = OnnxSegFormerConfig.from_dict(model_cfg, project_root=PROJECT_ROOT)
        backend = OnnxSegFormerBackend(backend_cfg)
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"failed to load image: {image_path}")
        return backend.infer(frame)

    legacy_root = (PROJECT_ROOT.parent / "assistive_vision").resolve()
    if str(legacy_root) not in sys.path:
        sys.path.insert(0, str(legacy_root))

    import cv2  # type: ignore
    from detectors import create_backend  # type: ignore

    road_cfg_path = (PROJECT_ROOT / cfg["models"]["road"]["reference_config"]).resolve()
    road_cfg = _load_yaml(road_cfg_path)
    backend_cfg = dict(road_cfg.get("backend", {}))
    if backend_cfg.get("type") in {"hf_segformer", "segformer"}:
        backend_cfg["model_id"] = resolve_hf_model_id(
            str(backend_cfg.get("model_id", "nvidia/segformer-b0-finetuned-ade-512-512")),
            cfg.get("models", {}).get("road", {}),
        )
    backend = create_backend(backend_cfg)
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"failed to load image: {image_path}")
    return backend.infer(frame)


def _run_traffic_yolov5_model(image_path: Path, cfg: dict[str, Any], output_dir: Path) -> list[dict[str, Any]]:
    model_cfg = dict(cfg["models"]["traffic_crosswalk"])
    if _uses_k1_spacemit_yolo(model_cfg, cfg):
        backend_cfg = K1SpacemitYoloConfig.from_dict(model_cfg, project_root=PROJECT_ROOT, output_dir=output_dir)
        backend = K1SpacemitYoloBackend(backend_cfg)
        return backend.infer_image(image_path)
    backend_cfg = TrafficYoloV5Config.from_dict(model_cfg, project_root=PROJECT_ROOT, output_dir=output_dir)
    backend = TrafficYoloV5Backend(backend_cfg)
    return backend.infer_image(image_path)


def _run_obstacle_yolov5_model(image_path: Path, cfg: dict[str, Any], output_dir: Path) -> list[dict[str, Any]]:
    model_cfg = dict(cfg["models"]["obstacle"])
    if _uses_k1_spacemit_yolo(model_cfg, cfg):
        backend_cfg = K1SpacemitYoloConfig.from_dict(model_cfg, project_root=PROJECT_ROOT, output_dir=output_dir)
        backend = K1SpacemitYoloBackend(backend_cfg)
        return backend.infer_image(image_path)
    backend_cfg = ObstacleYoloV5Config.from_dict(model_cfg, project_root=PROJECT_ROOT, output_dir=output_dir)
    backend = ObstacleYoloV5Backend(backend_cfg)
    return backend.infer_image(image_path)


def _uses_k1_spacemit_yolo(model_cfg: dict[str, Any], cfg: dict[str, Any]) -> bool:
    backend = str(model_cfg.get("backend", ""))
    runtime = cfg.get("runtime", {}) if isinstance(cfg, dict) else {}
    runtime_backend = str(runtime.get("dpu_yolo_backend", "")) if isinstance(runtime, dict) else ""
    return backend in {"k1_spacemit_ort", "k1_spacemit_yolo", "spacemit_ort_yolo"} or runtime_backend == "k1_spacemit_ort"


def _stream_run_config(args: argparse.Namespace, cfg: dict[str, Any], output_dir: Path, source_kind: str) -> StreamRunConfig:
    timestamp_mode = args.timestamp_mode
    if timestamp_mode == "auto":
        timestamp_mode = "video" if source_kind == "video" else "wall"
    video_timeline_mode = source_kind == "video" and timestamp_mode == "video"
    runtime_cfg = cfg.get("runtime", {}) if isinstance(cfg, dict) else {}
    if not isinstance(runtime_cfg, dict):
        runtime_cfg = {}
    camera_cfg = runtime_cfg.get("camera", {})
    if not isinstance(camera_cfg, dict):
        camera_cfg = {}
    display_cfg = runtime_cfg.get("display", {})
    if not isinstance(display_cfg, dict):
        display_cfg = {}
    audio_cfg = runtime_cfg.get("audio", {})
    if not isinstance(audio_cfg, dict):
        audio_cfg = {}
    navigation_cfg = runtime_cfg.get("navigation", {})
    if not isinstance(navigation_cfg, dict):
        navigation_cfg = {}

    camera_source = str(camera_cfg.get("source", "")).lower()
    camera_index = _cfg_value(args.camera_index, camera_cfg, "index", 0)
    camera_json = _cfg_value(args.camera_json, camera_cfg, "json", None)
    camera_device = _cfg_value(args.camera_device, camera_cfg, "device", None)
    if source_kind == "camera" and camera_source in {"usb", "usb_v4l2", "v4l2"} and camera_device is None:
        camera_device = "/dev/video20"
    camera_width = _cfg_value(args.camera_width, camera_cfg, "width", 1920)
    camera_height = _cfg_value(args.camera_height, camera_cfg, "height", 1080)
    camera_fps = _cfg_value(args.camera_fps, camera_cfg, "fps", 30)
    camera_pixel_format = _cfg_value(args.camera_pixel_format, camera_cfg, "pixel_format", "MJPG")
    camera_warmup_reads = _cfg_value(args.camera_warmup_reads, camera_cfg, "warmup_reads", 5)
    gst_pipeline = _cfg_value(args.gst_pipeline, camera_cfg, "gst_pipeline", None)

    display_backend = _cfg_value(args.display_backend, display_cfg, "backend", "window")
    display_fullscreen = bool(args.display_fullscreen or display_cfg.get("fullscreen", False))
    display_window_width = _cfg_value(args.display_window_width, display_cfg, "width", None)
    display_window_height = _cfg_value(args.display_window_height, display_cfg, "height", None)
    display_gain = _cfg_value(args.display_gain, display_cfg, "gain", 1.0)
    display_beta = _cfg_value(args.display_beta, display_cfg, "beta", 0)
    display_debug_overlay = bool(args.display_debug_overlay or display_cfg.get("debug_overlay", False))
    display_force_full_repaint = bool(args.display_force_full_repaint or display_cfg.get("force_full_repaint", True))
    if args.no_display_force_full_repaint:
        display_force_full_repaint = False
    display_max_road_box_area_ratio = _cfg_value(args.display_max_road_box_area_ratio, display_cfg, "max_road_box_area_ratio", 0.85)
    display_gst_sink = _cfg_value(args.display_gst_sink, display_cfg, "gst_sink", "auto")
    display_gst_pipeline = _cfg_value(args.display_gst_pipeline, display_cfg, "gst_pipeline", None)
    display_gst_scale = _cfg_value(args.display_gst_scale, display_cfg, "gst_scale", "stretch")
    framebuffer_device = _cfg_value(args.framebuffer_device, display_cfg, "framebuffer", None)
    framebuffer_device = _cfg_value(framebuffer_device, display_cfg, "device", "/dev/fb0")
    framebuffer_scale = _cfg_value(args.framebuffer_scale, display_cfg, "scale", "fit")
    kms_device = _cfg_value(args.kms_device, display_cfg, "kms_device", "/dev/dri/card1")
    kms_helper = _cfg_value(args.kms_helper, display_cfg, "kms_helper", "board_deploy/k1_muse_pro/kms_display_raw")
    kms_width = _cfg_value(args.kms_width, display_cfg, "kms_width", display_window_width or 800)
    kms_height = _cfg_value(args.kms_height, display_cfg, "kms_height", display_window_height or 480)
    kms_scale = _cfg_value(args.kms_scale, display_cfg, "kms_scale", "stretch")
    audio_enabled = bool(audio_cfg.get("enabled", False) or args.enable_audio)
    if args.no_audio:
        audio_enabled = False
    audio_device = _cfg_value(args.audio_device, audio_cfg, "device", "auto")
    audio_card = _cfg_value(args.audio_card, audio_cfg, "card", -1)
    audio_volume = _cfg_value(args.audio_volume, audio_cfg, "volume", 12)
    audio_timeout_sec = _cfg_value(args.audio_timeout, audio_cfg, "timeout_sec", 12.0)
    audio_espeak_voice = _cfg_value(args.audio_espeak_voice, audio_cfg, "espeak_voice", "cmn-latn-pinyin")
    audio_espeak_speed = _cfg_value(args.audio_espeak_speed, audio_cfg, "espeak_speed", 130)
    audio_startup_text = _cfg_value(args.audio_startup_text, audio_cfg, "startup_text", "")
    audio_expire_sec = _cfg_value(args.audio_expire_sec, audio_cfg, "expire_sec", 8.0)
    audio_wav_gain = _cfg_value(args.audio_wav_gain, audio_cfg, "wav_gain", 0.25)
    audio_caption_delay_sec = _cfg_value(args.audio_caption_delay_sec, audio_cfg, "caption_delay_sec", 0.2)
    audio_prompt_manifest = _cfg_value(args.audio_prompt_manifest, audio_cfg, "prompt_manifest", "assets/audio_prompts/manifest.json")
    audio_prefer_prompt_assets = bool(audio_cfg.get("prefer_prompt_assets", True)) and not bool(args.no_audio_prompt_assets)
    navigation_enabled = bool(navigation_cfg.get("enabled", False) or args.enable_navigation)
    if args.disable_navigation:
        navigation_enabled = False
    target_distance_m = _cfg_value(args.target_distance_m, navigation_cfg, "target_distance_m", None)
    target_status_json = _cfg_value(args.target_status_json, navigation_cfg, "target_status_json", None)
    target_status_json = _cfg_value(target_status_json, navigation_cfg, "status_json", None)
    return StreamRunConfig(
        cfg=cfg,
        output_dir=output_dir,
        enabled_models=_enabled_models(args),
        max_frames=args.max_frames,
        frame_stride=max(1, int(args.frame_stride)),
        start_frame=max(0, int(args.start_frame)),
        timestamp_mode=timestamp_mode,
        camera_index=int(camera_index),
        camera_json=str(camera_json) if camera_json else None,
        camera_width=int(camera_width),
        camera_height=int(camera_height),
        camera_device=str(camera_device) if camera_device else None,
        camera_fps=int(camera_fps),
        camera_pixel_format=str(camera_pixel_format),
        camera_warmup_reads=int(camera_warmup_reads),
        gst_pipeline=str(gst_pipeline) if gst_pipeline else None,
        keep_temp_frames=bool(args.keep_temp_frames),
        display=bool(args.display),
        display_backend=str(display_backend),
        display_fullscreen=display_fullscreen,
        display_window_width=int(display_window_width) if display_window_width else None,
        display_window_height=int(display_window_height) if display_window_height else None,
        display_gain=float(display_gain),
        display_beta=int(display_beta),
        display_debug_overlay=display_debug_overlay,
        display_force_full_repaint=display_force_full_repaint,
        display_max_road_box_area_ratio=float(display_max_road_box_area_ratio),
        display_gst_sink=str(display_gst_sink),
        display_gst_pipeline=str(display_gst_pipeline) if display_gst_pipeline else None,
        display_gst_scale=str(display_gst_scale),
        framebuffer_device=str(framebuffer_device),
        framebuffer_scale=str(framebuffer_scale),
        kms_device=str(kms_device),
        kms_helper=str(kms_helper),
        kms_width=int(kms_width),
        kms_height=int(kms_height),
        kms_scale=str(kms_scale),
        print_each_frame=not bool(args.quiet_frames),
        save_annotated_video=bool(args.save_annotated_video),
        annotated_video_name=str(args.annotated_video_name),
        annotation_source=str(args.annotation_source),
        sync_playback=bool(args.sync_playback),
        force_model_every_frame=bool(args.force_model_every_frame),
        run_all_models_every_frame=bool(args.run_all_models_every_frame),
        fill_idle_frames_with_model=video_timeline_mode,
        scheduler_uses_wall_infer_time=not video_timeline_mode,
        async_road=bool(runtime_cfg.get("async_road", True)),
        audio_enabled=audio_enabled,
        audio_device=str(audio_device),
        audio_card=int(audio_card),
        audio_volume=int(audio_volume),
        audio_timeout_sec=float(audio_timeout_sec),
        audio_espeak_voice=str(audio_espeak_voice),
        audio_espeak_speed=int(audio_espeak_speed),
        audio_startup_text=str(audio_startup_text or ""),
        audio_expire_sec=float(audio_expire_sec),
        audio_wav_gain=float(audio_wav_gain),
        audio_caption_delay_sec=float(audio_caption_delay_sec),
        audio_prompt_manifest=str(audio_prompt_manifest or ""),
        audio_prefer_prompt_assets=bool(audio_prefer_prompt_assets),
        navigation_enabled=bool(navigation_enabled),
        target_distance_m=float(target_distance_m) if target_distance_m is not None else None,
        target_status_json=str(target_status_json) if target_status_json else None,
    )


def _cfg_value(arg_value: Any, mapping: dict[str, Any], key: str, default: Any) -> Any:
    if arg_value is not None:
        return arg_value
    if key in mapping and mapping[key] is not None:
        return mapping[key]
    return default


def _enabled_models(args: argparse.Namespace) -> set[str]:
    requested = set()
    if args.road_only:
        requested.add("road_model")
    if args.traffic_only:
        requested.add("traffic_crosswalk_model")
    if args.obstacle_only:
        requested.add("obstacle_yolo_model")
    if requested:
        return requested
    return {"road_model", "traffic_crosswalk_model", "obstacle_yolo_model"}


def _sample_unified_detections(cfg: dict[str, Any]) -> list[UnifiedDetection]:
    raw = [
        {
            "class_name": "walkway",
            "confidence": 0.40,
            "bbox": [220, 650, 580, 1060],
            "source": "hf_segformer",
        },
        {
            "class_name": "crosswalk",
            "confidence": 0.85,
            "bbox": [230, 620, 570, 860],
            "source": "yolov5_best_pt",
        },
        {
            "class_name": "green traffic light",
            "confidence": 0.80,
            "bbox": [610, 170, 650, 240],
            "source": "yolov5_best_pt",
        },
    ]
    return detections_to_unified(raw, frame_id=1, timestamp=0.0, class_semantics=cfg.get("classes", {}))


def _load_unified_frames(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and isinstance(data.get("frames"), list):
        frames = []
        for idx, raw in enumerate(data["frames"], start=1):
            frames.append(
                {
                    "frame_id": int(raw.get("frame_id", idx)),
                    "timestamp": float(raw.get("timestamp", idx - 1)),
                    "detections": raw.get("detections", []),
                }
            )
        return frames
    if isinstance(data, dict) and isinstance(data.get("detections"), list):
        return [{"frame_id": 1, "timestamp": 0.0, "detections": data["detections"]}]
    if isinstance(data, list):
        return [{"frame_id": 1, "timestamp": 0.0, "detections": data}]
    raise ValueError(f"unsupported replay json format: {path}")


def _frame_from_unified(detections: list[UnifiedDetection], frame_id: int, timestamp: float) -> dict[str, Any]:
    return {"frame_id": int(frame_id), "timestamp": float(timestamp), "detections": [det.to_dict() for det in detections]}


def _image_shape_from_file(image_path: Path) -> tuple[int, int, int]:
    import cv2  # type: ignore

    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"failed to load image: {image_path}")
    h, w = frame.shape[:2]
    return (int(h), int(w), 3)


def _image_shape_from_args(args: argparse.Namespace, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    if args.image_width and args.image_height:
        return (int(args.image_height), int(args.image_width), 3)
    return fallback


def _write_app_outputs(output_dir: Path, result: dict[str, Any]) -> None:
    _write_json(output_dir / "app_result.json", result)
    _write_json(output_dir / "summary.json", result["summary"])
    with (output_dir / "timeline.jsonl").open("w", encoding="utf-8") as f:
        for row in result["summary"]["timeline"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    latest = result["summary"]["timeline"][-1] if result["summary"]["timeline"] else {}
    (output_dir / "latest.txt").write_text(json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")


def _print_summary(result: dict[str, Any]) -> None:
    summary = result["summary"]
    print(
        json.dumps(
            {
                "frame_count": summary["frame_count"],
                "final_state": summary["final_state"],
                "final_selected_model": summary["final_selected_model"],
                "transitions": summary["transitions"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _print_stream_summary(summary: dict[str, Any]) -> None:
    print(
        json.dumps(
            {
                "frame_count": summary.get("frame_count"),
                "final_state": summary.get("final_state"),
                "final_selected_model": summary.get("final_selected_model"),
                "model_run_counts": summary.get("model_run_counts", {}),
                "transitions": summary.get("transitions", []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_path(path: str | Path) -> Path:
    raw = Path(path).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    candidate = (PROJECT_ROOT / raw).resolve()
    if candidate.exists() or raw.parts and raw.parts[0] in {"outputs", "config"}:
        return candidate
    return raw.resolve()


if __name__ == "__main__":
    raise SystemExit(main())
