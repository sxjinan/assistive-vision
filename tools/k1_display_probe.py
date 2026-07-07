from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class GstPatternWriter:
    def __init__(self, width: int, height: int, fps: int, sink: str, pipeline: str | None = None):
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1, int(fps))
        self.sink = _normalize_gst_sink(sink, self.width, self.height)
        self.pipeline = str(pipeline).strip() if pipeline else self._build_pipeline()
        self.writer = cv2.VideoWriter(
            self.pipeline,
            cv2.CAP_GSTREAMER,
            0,
            float(self.fps),
            (self.width, self.height),
            True,
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"failed to open GStreamer display pipeline: {self.pipeline}")

    def _build_pipeline(self) -> str:
        return (
            "appsrc is-live=true block=false format=time do-timestamp=true ! "
            f"video/x-raw,format=BGR,width={self.width},height={self.height},framerate={self.fps}/1 ! "
            "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
            "videoconvert ! videoscale ! "
            f"video/x-raw,width={self.width},height={self.height} ! "
            f"{self.sink}"
        )

    def write(self, frame: Any) -> None:
        image = _bgr_frame(frame, self.width, self.height)
        self.writer.write(image)

    def close(self) -> None:
        self.writer.release()

    def info(self) -> dict[str, Any]:
        return {"backend": "gst", "sink": self.sink, "pipeline": self.pipeline}


class KmsPatternWriter:
    def __init__(self, width: int, height: int, helper: str, device: str):
        self.width = int(width)
        self.height = int(height)
        helper_path = Path(helper).expanduser()
        if not helper_path.is_absolute():
            helper_path = PROJECT_ROOT / helper_path
        if not helper_path.exists():
            raise FileNotFoundError(f"KMS helper not found: {helper_path}")
        self.helper_path = helper_path
        self.device = str(device)
        self.process = subprocess.Popen(
            [
                str(self.helper_path),
                "--device",
                self.device,
                "--width",
                str(self.width),
                "--height",
                str(self.height),
            ],
            stdin=subprocess.PIPE,
            stderr=sys.stderr,
            bufsize=0,
        )

    def write(self, frame: Any) -> None:
        if self.process.poll() is not None:
            raise RuntimeError(f"KMS helper exited with code {self.process.returncode}")
        if self.process.stdin is None:
            raise RuntimeError("KMS helper stdin is closed")
        image = _bgr_frame(frame, self.width, self.height)
        bgra = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        bgra[:, :, :3] = image
        bgra[:, :, 3] = 255
        data = memoryview(np.ascontiguousarray(bgra).tobytes())
        fd = self.process.stdin.fileno()
        while data:
            if self.process.poll() is not None:
                raise RuntimeError(f"KMS helper exited with code {self.process.returncode}")
            written = os.write(fd, data)
            if written <= 0:
                raise BrokenPipeError("failed to write frame to KMS helper")
            data = data[written:]

    def close(self) -> None:
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        try:
            self.process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=1.0)

    def info(self) -> dict[str, Any]:
        return {"backend": "kms", "helper": str(self.helper_path), "device": self.device}


class FramebufferPatternWriter:
    def __init__(self, width: int, height: int, device: str):
        self.width = int(width)
        self.height = int(height)
        self.device = str(device)
        fb_name = Path(self.device).name
        sysfs_dir = Path("/sys/class/graphics") / fb_name
        self.bits_per_pixel = _read_int(sysfs_dir / "bits_per_pixel")
        if self.bits_per_pixel not in {16, 24, 32}:
            raise RuntimeError(f"unsupported framebuffer bpp: {self.bits_per_pixel}")
        virtual_size = (sysfs_dir / "virtual_size").read_text(encoding="utf-8").strip()
        fb_width_text, fb_height_text = virtual_size.split(",", 1)
        self.fb_width = int(fb_width_text)
        self.fb_height = int(fb_height_text)
        self.bytes_per_pixel = self.bits_per_pixel // 8
        self.row_bytes = self.fb_width * self.bytes_per_pixel
        self.stride = _read_int(sysfs_dir / "stride", default=self.row_bytes)
        if self.stride < self.row_bytes:
            raise RuntimeError(f"invalid framebuffer stride {self.stride}, expected at least {self.row_bytes}")
        self.row_padding = b"\x00" * (self.stride - self.row_bytes)
        self.fb = open(self.device, "r+b", buffering=0)

    def write(self, frame: Any) -> None:
        image = _bgr_frame(frame, self.fb_width, self.fb_height)
        encoded = self._encode(image)
        self.fb.seek(0)
        if self.stride == self.row_bytes:
            self.fb.write(encoded.tobytes())
            return
        for row in encoded:
            self.fb.write(row.tobytes())
            self.fb.write(self.row_padding)

    def close(self) -> None:
        self.fb.close()

    def info(self) -> dict[str, Any]:
        return {
            "backend": "framebuffer",
            "device": self.device,
            "width": self.fb_width,
            "height": self.fb_height,
            "bpp": self.bits_per_pixel,
            "stride": self.stride,
        }

    def _encode(self, bgr: Any) -> Any:
        if self.bits_per_pixel == 32:
            out = np.zeros((self.fb_height, self.fb_width, 4), dtype=np.uint8)
            out[:, :, :3] = bgr
            out[:, :, 3] = 255
            return np.ascontiguousarray(out)
        if self.bits_per_pixel == 24:
            return np.ascontiguousarray(bgr)
        blue = bgr[:, :, 0].astype(np.uint16)
        green = bgr[:, :, 1].astype(np.uint16)
        red = bgr[:, :, 2].astype(np.uint16)
        rgb565 = ((red >> 3) << 11) | ((green >> 2) << 5) | (blue >> 3)
        return np.ascontiguousarray(rgb565)


class NullPatternWriter:
    def __init__(self, width: int, height: int):
        self.width = int(width)
        self.height = int(height)

    def write(self, frame: Any) -> None:
        _bgr_frame(frame, self.width, self.height)

    def close(self) -> None:
        return None

    def info(self) -> dict[str, Any]:
        return {"backend": "none"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a moving K1 DSI display probe pattern.")
    parser.add_argument("--source", choices=["pattern", "usb"], default="pattern")
    parser.add_argument("--backend", choices=["auto", "gst", "x11", "wayland", "kms", "fb", "framebuffer", "none"], default="auto")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration-sec", type=float, default=15.0, help="0 means run until interrupted.")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--sink", default=None, help="GStreamer sink text, for example 'ximagesink handle-events=false'.")
    parser.add_argument("--pipeline", default=None, help="Full GStreamer pipeline beginning with appsrc.")
    parser.add_argument("--kms-device", default="/dev/dri/card1")
    parser.add_argument("--kms-helper", default="board_deploy/k1_muse_pro/kms_display_raw")
    parser.add_argument("--framebuffer-device", default="/dev/fb0")
    parser.add_argument("--camera-device", default="/dev/video20")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-pixel-format", default="MJPG")
    parser.add_argument("--camera-warmup-reads", type=int, default=2)
    parser.add_argument("--label", default="")
    parser.add_argument("--print-every", type=int, default=30)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    running = True

    def stop(*_signal_args: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    writer = _open_writer(args)
    print(f"[display_probe] writer={writer.info()}", flush=True)
    frame_id = 0
    started = time.monotonic()
    next_frame_at = started
    frame_interval = 1.0 / max(1, int(args.fps))
    capture: Any | None = None
    if args.source == "usb":
        pipeline = build_usb_camera_pipeline(
            device=str(args.camera_device),
            width=int(args.camera_width),
            height=int(args.camera_height),
            fps=int(args.camera_fps),
            pixel_format=str(args.camera_pixel_format),
        )
        capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not capture.isOpened():
            raise RuntimeError(f"failed to open USB camera pipeline: {pipeline}")
        print(f"[display_probe] camera_pipeline={pipeline}", flush=True)
        for _ in range(max(0, int(args.camera_warmup_reads))):
            capture.read()
    try:
        while running:
            now = time.monotonic()
            elapsed = now - started
            if args.duration_sec > 0 and elapsed >= float(args.duration_sec):
                break
            if args.max_frames > 0 and frame_id >= int(args.max_frames):
                break
            if capture is None:
                frame = make_probe_frame(
                    width=int(args.width),
                    height=int(args.height),
                    frame_id=frame_id,
                    elapsed=elapsed,
                    label=str(args.label or args.backend),
                )
            else:
                ok, camera_frame = capture.read()
                if not ok or camera_frame is None:
                    raise RuntimeError("failed to read USB camera frame")
                frame = make_camera_probe_frame(
                    camera_frame,
                    width=int(args.width),
                    height=int(args.height),
                    frame_id=frame_id,
                    elapsed=elapsed,
                    label=str(args.label or args.backend),
                )
            checksum = zlib.crc32(frame.tobytes()) & 0xFFFFFFFF
            writer.write(frame)
            if frame_id == 0 or (args.print_every > 0 and frame_id % int(args.print_every) == 0):
                fps = (frame_id + 1) / max(0.001, time.monotonic() - started)
                print(f"frame={frame_id} elapsed={elapsed:.2f}s fps={fps:.1f} crc={checksum:08x}", flush=True)
            frame_id += 1
            next_frame_at += frame_interval
            sleep_sec = next_frame_at - time.monotonic()
            if sleep_sec > 0:
                time.sleep(sleep_sec)
    finally:
        if capture is not None:
            capture.release()
        writer.close()
    print(f"[display_probe] done frames={frame_id} elapsed={time.monotonic() - started:.2f}s", flush=True)
    return 0


def _open_writer(args: argparse.Namespace) -> Any:
    backend = _resolve_backend(str(args.backend))
    width = int(args.width)
    height = int(args.height)
    if backend == "none":
        return NullPatternWriter(width=width, height=height)
    if backend in {"gst", "x11", "wayland"}:
        sink = str(args.sink or _default_sink(backend))
        return GstPatternWriter(
            width=width,
            height=height,
            fps=int(args.fps),
            sink=sink,
            pipeline=str(args.pipeline) if args.pipeline else None,
        )
    if backend == "kms":
        return KmsPatternWriter(width=width, height=height, helper=str(args.kms_helper), device=str(args.kms_device))
    if backend in {"fb", "framebuffer"}:
        return FramebufferPatternWriter(width=width, height=height, device=str(args.framebuffer_device))
    raise ValueError(f"unsupported backend: {backend}")


def build_usb_camera_pipeline(device: str, width: int, height: int, fps: int, pixel_format: str) -> str:
    fmt = str(pixel_format or "MJPG").upper()
    if fmt in {"MJPG", "MJPEG", "JPEG"}:
        return (
            f"v4l2src device={device} ! "
            f"image/jpeg,width={int(width)},height={int(height)},framerate={int(fps)}/1 ! "
            "jpegdec ! "
            "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=true max-buffers=1 sync=false wait-on-eos=false"
        )
    if fmt == "YUYV":
        fmt = "YUY2"
    return (
        f"v4l2src device={device} ! "
        f"video/x-raw,format={fmt},width={int(width)},height={int(height)},framerate={int(fps)}/1 ! "
        "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true max-buffers=1 sync=false wait-on-eos=false"
    )


def _resolve_backend(backend: str) -> str:
    backend = backend.lower().strip()
    if backend != "auto":
        return backend
    return "wayland" if _wayland_display_available() else "x11"


def _default_sink(backend: str) -> str:
    if backend == "wayland":
        return "waylandsink fullscreen=true sync=false"
    if backend == "x11":
        return "ximagesink handle-events=false force-aspect-ratio=false sync=false"
    return "ximagesink handle-events=false force-aspect-ratio=false sync=false"


def _wayland_display_available() -> bool:
    if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
        return True
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime_dir and hasattr(os, "getuid"):
        runtime_dir = f"/run/user/{os.getuid()}"
    wayland_display = os.environ.get("WAYLAND_DISPLAY", "wayland-0")
    if not wayland_display or not runtime_dir:
        return False
    return (Path(runtime_dir) / wayland_display).exists()


def _normalize_gst_sink(sink: str, width: int, height: int) -> str:
    sink_text = str(sink or "").strip() or _default_sink("x11")
    first = sink_text.split(maxsplit=1)[0]
    if first == "ximagesink":
        if "handle-events=" not in sink_text:
            sink_text += " handle-events=false"
        if "force-aspect-ratio=" not in sink_text:
            sink_text += " force-aspect-ratio=false"
    if first == "waylandsink" and "fullscreen=" not in sink_text:
        sink_text += " fullscreen=true"
    if "sync=" not in sink_text:
        sink_text += " sync=false"
    return sink_text


def make_probe_frame(width: int, height: int, frame_id: int, elapsed: float, label: str) -> Any:
    width = int(width)
    height = int(height)
    x = np.arange(width, dtype=np.uint16)[None, :]
    y = np.arange(height, dtype=np.uint16)[:, None]
    blue = np.tile(((x + frame_id * 7) & 255).astype(np.uint8), (height, 1))
    green = np.tile(((y + frame_id * 5) & 255).astype(np.uint8), (1, width))
    checker = (((x // 40 + y // 40 + frame_id // 6) & 1) * 80 + 80).astype(np.uint8)
    red = np.tile(checker, (1, 1))
    frame = np.dstack((blue, green, red))

    bar_x = int((frame_id * 17) % max(1, width))
    bar_y = int((frame_id * 11) % max(1, height))
    cv2.rectangle(frame, (bar_x, 0), (min(width - 1, bar_x + 18), height - 1), (255, 255, 255), -1)
    cv2.rectangle(frame, (0, bar_y), (width - 1, min(height - 1, bar_y + 14)), (0, 0, 0), -1)
    cv2.circle(frame, (int((frame_id * 9) % width), int(height * 0.78)), 26, (0, 255, 255), -1)

    for idx, color in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 255)]):
        x0 = idx * 52 + 10
        cv2.rectangle(frame, (x0, height - 58), (x0 + 42, height - 16), color, -1)

    base_crc = zlib.crc32(frame.tobytes()) & 0xFFFFFFFF
    panel_h = 138
    cv2.rectangle(frame, (8, 8), (min(width - 8, 610), panel_h), (0, 0, 0), -1)
    cv2.rectangle(frame, (8, 8), (min(width - 8, 610), panel_h), (255, 255, 255), 2)
    _put_text(frame, f"DSI DISPLAY PROBE  {label}", (24, 42), 0.8, (255, 255, 255), 2)
    _put_text(frame, f"frame={frame_id:06d}  time={elapsed:06.2f}s", (24, 78), 0.75, (0, 255, 255), 2)
    _put_text(frame, f"pattern_crc={base_crc:08x}  {width}x{height}", (24, 112), 0.7, (120, 255, 120), 2)
    _put_text(frame, "If the image is live, bars and numbers must move.", (24, height - 78), 0.58, (255, 255, 255), 1)
    return np.ascontiguousarray(frame)


def make_camera_probe_frame(camera_frame: Any, width: int, height: int, frame_id: int, elapsed: float, label: str) -> Any:
    frame = _bgr_frame(camera_frame, int(width), int(height)).copy()
    raw_crc = zlib.crc32(frame.tobytes()) & 0xFFFFFFFF
    panel_w = min(int(width) - 16, 620)
    cv2.rectangle(frame, (8, 8), (8 + panel_w, 118), (0, 0, 0), -1)
    cv2.rectangle(frame, (8, 8), (8 + panel_w, 118), (255, 255, 255), 2)
    _put_text(frame, f"USB CAMERA DISPLAY PROBE  {label}", (24, 40), 0.72, (255, 255, 255), 2)
    _put_text(frame, f"frame={frame_id:06d}  time={elapsed:06.2f}s", (24, 72), 0.68, (0, 255, 255), 2)
    _put_text(frame, f"camera_crc={raw_crc:08x}  output={width}x{height}", (24, 102), 0.62, (120, 255, 120), 2)
    x = int((frame_id * 13) % max(1, int(width)))
    cv2.line(frame, (x, 0), (x, int(height) - 1), (0, 255, 255), 3)
    return np.ascontiguousarray(frame)


def _put_text(frame: Any, text: str, origin: tuple[int, int], scale: float, color: tuple[int, int, int], thickness: int) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _bgr_frame(frame: Any, width: int, height: int) -> Any:
    image = np.asarray(frame)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] >= 3:
        image = image[:, :, :3]
    else:
        raise ValueError(f"expected BGR frame, got shape {image.shape}")
    if image.shape[:2] != (int(height), int(width)):
        image = cv2.resize(image, (int(width), int(height)), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(image)


def _read_int(path: Path, default: int | None = None) -> int:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except FileNotFoundError:
        if default is not None:
            return default
        raise


if __name__ == "__main__":
    raise SystemExit(main())
