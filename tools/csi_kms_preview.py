from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_csi_pipeline(
    camera_json: str,
    source_width: int,
    source_height: int,
    source_fps: int,
    output_width: int,
    output_height: int,
    output_fps: int,
    drop_frames: int,
    num_capture_buffers: int,
    source_timeout_ms: int,
) -> str:
    source_props = (
        f"spacemitsrc location={camera_json} close-dmabuf=1 "
        "do-timestamp=true "
        f"drop-frames={int(drop_frames)} "
        f"num-capture-buffers={int(num_capture_buffers)} "
        f"timeout={int(source_timeout_ms)}"
    )
    return (
        f"{source_props} ! "
        f"video/x-raw,format=NV12,width={int(source_width)},height={int(source_height)},framerate={int(source_fps)}/1 ! "
        f"videorate drop-only=true max-rate={int(output_fps)} ! "
        f"video/x-raw,framerate={int(output_fps)}/1 ! "
        "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
        "videoconvert ! videoscale ! "
        f"video/x-raw,format=BGRA,width={int(output_width)},height={int(output_height)} ! "
        "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
        "appsink drop=true max-buffers=1 sync=false wait-on-eos=false"
    )


class KmsRawWriter:
    def __init__(self, helper: str, device: str, width: int, height: int):
        helper_path = Path(helper).expanduser()
        if not helper_path.is_absolute():
            helper_path = PROJECT_ROOT / helper_path
        if not helper_path.exists():
            raise FileNotFoundError(f"KMS helper not found: {helper_path}")
        self.width = int(width)
        self.height = int(height)
        self.process = subprocess.Popen(
            [
                str(helper_path),
                "--device",
                str(device),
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
        image = np.asarray(frame)
        if image.shape[:2] != (self.height, self.width):
            image = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
        elif image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        elif image.ndim != 3 or image.shape[2] != 4:
            raise ValueError(f"expected BGRA/BGR frame, got shape {image.shape}")
        data = memoryview(np.ascontiguousarray(image).tobytes())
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CSI camera to DSI KMS preview without model inference.")
    parser.add_argument("--camera-json", default="/usr/share/camera_json/csi3_camera_auto.json")
    parser.add_argument("--source-width", type=int, default=1920)
    parser.add_argument("--source-height", type=int, default=1080)
    parser.add_argument("--source-fps", type=int, default=30)
    parser.add_argument("--output-fps", type=int, default=5)
    parser.add_argument("--drop-frames", type=int, default=3, help="spacemitsrc frames to drop before pushing one buffer.")
    parser.add_argument("--num-capture-buffers", type=int, default=3)
    parser.add_argument("--source-timeout-ms", type=int, default=1000)
    parser.add_argument("--display-width", type=int, default=800)
    parser.add_argument("--display-height", type=int, default=480)
    parser.add_argument("--kms-device", default="/dev/dri/card1")
    parser.add_argument("--kms-helper", default="board_deploy/k1_muse_pro/kms_display_raw")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means run until interrupted.")
    parser.add_argument("--print-fps", action="store_true")
    parser.add_argument("--no-display", action="store_true", help="Read frames without opening KMS; useful for camera diagnostics.")
    parser.add_argument("--watchdog", action="store_true", help="Run preview in a child process and restart it if frames stop.")
    parser.add_argument("--restart-timeout-sec", type=float, default=5.0)
    parser.add_argument("--restart-delay-sec", type=float, default=2.0)
    return parser.parse_args()


def run_preview(args: argparse.Namespace, heartbeat_conn: Any | None = None) -> int:
    running = True

    def stop(*_signal_args: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    pipeline = build_csi_pipeline(
        camera_json=str(args.camera_json),
        source_width=int(args.source_width),
        source_height=int(args.source_height),
        source_fps=int(args.source_fps),
        output_width=int(args.display_width),
        output_height=int(args.display_height),
        output_fps=int(args.output_fps),
        drop_frames=int(args.drop_frames),
        num_capture_buffers=int(args.num_capture_buffers),
        source_timeout_ms=int(args.source_timeout_ms),
    )
    capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not capture.isOpened():
        raise RuntimeError(f"failed to open CSI pipeline: {pipeline}")
    print(f"[INFO] CSI pipeline opened: {pipeline}", file=sys.stderr, flush=True)

    writer: KmsRawWriter | None = None
    if not args.no_display:
        writer = KmsRawWriter(
            helper=str(args.kms_helper),
            device=str(args.kms_device),
            width=int(args.display_width),
            height=int(args.display_height),
        )
    frame_count = 0
    started = time.monotonic()
    last_report = started
    try:
        while running:
            if args.max_frames and frame_count >= int(args.max_frames):
                break
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError("failed to read CSI frame")
            if frame_count == 0:
                print(f"first_frame shape={frame.shape} dtype={frame.dtype}", flush=True)
            if writer is not None:
                writer.write(frame)
            frame_count += 1
            now = time.monotonic()
            if heartbeat_conn is not None:
                try:
                    heartbeat_conn.send((frame_count, now))
                except (BrokenPipeError, EOFError, OSError):
                    heartbeat_conn = None
            if args.print_fps and now - last_report >= 1.0:
                fps = frame_count / max(0.001, now - started)
                print(f"frames={frame_count} fps={fps:.1f}", flush=True)
                last_report = now
    finally:
        capture.release()
        if writer is not None:
            writer.close()
    return 0


def preview_worker(args: argparse.Namespace, heartbeat_conn: Any) -> None:
    try:
        os.setsid()
    except OSError:
        pass
    exit_code = 1
    try:
        exit_code = run_preview(args, heartbeat_conn=heartbeat_conn)
    except BaseException as exc:
        print(f"[ERROR] preview worker failed: {exc}", file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        try:
            heartbeat_conn.close()
        except Exception:
            pass
    os._exit(exit_code)


def stop_process_group(process: mp.Process, timeout_sec: float = 3.0) -> None:
    if not process.is_alive():
        return
    if process.pid is None:
        process.terminate()
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        process.terminate()

    deadline = time.monotonic() + timeout_sec
    while process.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if process.is_alive():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            process.kill()


def run_with_watchdog(args: argparse.Namespace) -> int:
    running = True

    def stop(*_signal_args: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    restart_count = 0
    while running:
        parent_conn, child_conn = mp.Pipe(duplex=False)
        process = mp.Process(target=preview_worker, args=(args, child_conn), daemon=False)
        process.start()
        child_conn.close()
        last_frame_time = time.monotonic()
        last_frame_count = 0
        print(f"[WATCHDOG] preview worker pid={process.pid} start #{restart_count + 1}", file=sys.stderr, flush=True)

        while running and process.is_alive():
            if parent_conn.poll(0.2):
                try:
                    last_frame_count, last_frame_time = parent_conn.recv()
                except EOFError:
                    break
            if time.monotonic() - last_frame_time > float(args.restart_timeout_sec):
                print(
                    f"[WATCHDOG] no frame for {args.restart_timeout_sec:.1f}s "
                    f"after frame {last_frame_count}; restarting CSI pipeline",
                    file=sys.stderr,
                    flush=True,
                )
                stop_process_group(process)
                break

        parent_conn.close()
        process.join(timeout=0.5)
        print(
            f"[WATCHDOG] worker exitcode={process.exitcode} last_frame={last_frame_count}",
            file=sys.stderr,
            flush=True,
        )
        if not running:
            stop_process_group(process)
            process.join(timeout=0.5)
            break

        if args.max_frames and process.exitcode == 0:
            return 0

        restart_count += 1
        time.sleep(max(0.0, float(args.restart_delay_sec)))

    return 130


def main() -> int:
    args = parse_args()
    if args.watchdog:
        return run_with_watchdog(args)
    return run_preview(args)


if __name__ == "__main__":
    raise SystemExit(main())
