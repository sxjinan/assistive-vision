from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class AudioPlaybackConfig:
    enabled: bool = False
    device: str = "auto"
    card: int = -1
    volume: int = 20
    timeout_sec: float = 12.0
    espeak_voice: str = "cmn-latn-pinyin"
    espeak_speed: int = 130
    expire_sec: float = 8.0
    tone_fallback: bool = True
    wav_gain: float = 0.25
    prompt_manifest: str = "assets/audio_prompts/manifest.json"
    prefer_prompt_assets: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AudioPlaybackConfig":
        if not data:
            return cls()
        known = {field for field in cls.__dataclass_fields__}
        values = {key: value for key, value in data.items() if key in known}
        return cls(**values)


class AudioPlayer:
    """Small non-blocking espeak + ALSA playback queue for board announcements."""

    LEVEL_RANK = {"P3": 0, "P2": 1, "P1": 2, "P0": 3}
    GREEN_RESULT_KEYS = {"crossing_permitted", "green_near_risk"}

    def __init__(self, config: AudioPlaybackConfig):
        self.config = config
        self.device, self.card = resolve_audio_device(config.device, int(config.card))
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.pending_task: dict[str, Any] | None = None
        self.current_task: dict[str, Any] | None = None
        self.current_proc: subprocess.Popen[Any] | None = None
        self.running = True
        self.prompt_assets = _load_prompt_assets(config.prompt_manifest)
        self.thread = threading.Thread(target=self._play_loop, name="audio-player", daemon=True)
        self.setup_volume(int(config.volume))
        self.thread.start()

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "device": self.device,
            "card": self.card,
            "volume": int(self.config.volume),
            "timeout_sec": float(self.config.timeout_sec),
            "espeak_voice": self.config.espeak_voice,
            "espeak_speed": int(self.config.espeak_speed),
            "tone_fallback": bool(self.config.tone_fallback),
            "wav_gain": float(self.config.wav_gain),
            "prompt_manifest": str(self.config.prompt_manifest),
            "prompt_asset_count": int(self.prompt_assets.get("available_count") or 0),
        }

    def setup_volume(self, volume: int) -> None:
        volume = max(0, min(100, int(volume)))
        for control in ("Master", "PCM"):
            try:
                subprocess.run(
                    ["amixer", "-c", str(self.card), "sset", control, f"{volume}%"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                subprocess.run(
                    ["amixer", "-c", str(self.card), "sset", control, "unmute"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            except OSError:
                continue

    def submit(
        self,
        text: str,
        priority: int = 50,
        category: str = "info",
        expire_sec: float | None = None,
        prompt_key: str = "",
        prompt_keys: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic()
        task = self._normalize_task(text, int(priority), category, expire_sec, now, prompt_key, prompt_keys)
        info: dict[str, Any] = {
            "enabled": True,
            "submitted_text": task["text"],
            "submitted_key": task["key"],
            "submitted_keys": task["keys"],
            "submitted_priority": task["priority"],
            "submitted_category": task["category"],
            "submitted_level": task["level"],
            "action": "none",
            "interrupted_text": None,
            "pending_text": None,
            "dropped_reason": None,
        }
        if not task["text"]:
            info["action"] = "drop"
            info["dropped_reason"] = "empty_text"
            return info

        with self.lock:
            current = self.current_task
            pending = self.pending_task
            if current is not None and self._can_interrupt(task, current):
                info["action"] = "interrupt_and_play"
                info["interrupted_text"] = current.get("text")
                self._terminate_current_locked()
                self.pending_task = task
            elif current is None and pending is None:
                info["action"] = "play"
                self.pending_task = task
            elif pending is None:
                info["action"] = "queued"
                self.pending_task = task
            elif self._should_replace_pending(task, pending):
                info["action"] = "replace_pending"
                info["pending_text"] = pending.get("text")
                self.pending_task = task
            else:
                info["action"] = "drop"
                info["dropped_reason"] = "lower_priority_pending"
            if self.pending_task is not None:
                info["pending_text"] = self.pending_task.get("text")
            self.wake.set()
        return info

    def is_idle(self) -> bool:
        with self.lock:
            return self.pending_task is None and self.current_task is None

    def stop(self) -> None:
        self.running = False
        with self.lock:
            self._terminate_current_locked()
        self.wake.set()
        self.thread.join(timeout=float(self.config.timeout_sec) + 1.0)

    def drain(self, timeout_sec: float | None = None) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_sec if timeout_sec is not None else self.config.timeout_sec))
        while time.monotonic() < deadline:
            if self.is_idle():
                return True
            time.sleep(0.05)
        return self.is_idle()

    def _normalize_task(
        self,
        text: str,
        priority: int,
        category: str,
        expire_sec: float | None,
        now: float,
        prompt_key: str = "",
        prompt_keys: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        category = str(category or "info")
        keys = _normalize_prompt_keys(prompt_keys, prompt_key)
        return {
            "text": str(text or ""),
            "key": keys[0] if keys else str(prompt_key or ""),
            "keys": keys,
            "priority": int(priority),
            "category": category,
            "level": _priority_level(int(priority), category),
            "expire_sec": self._task_expire_sec(text, expire_sec),
            "created_monotonic": float(now),
        }

    def _can_interrupt(self, new_task: dict[str, Any], current: dict[str, Any]) -> bool:
        new_rank = self.LEVEL_RANK.get(str(new_task.get("level")), 0)
        current_rank = self.LEVEL_RANK.get(str(current.get("level")), 0)
        if new_rank < self.LEVEL_RANK["P1"]:
            return False
        new_key = str(new_task.get("key") or "")
        current_key = str(current.get("key") or "")
        new_category = str(new_task.get("category") or "")
        current_category = str(current.get("category") or "")
        new_priority = int(new_task.get("priority") or 0)
        current_priority = int(current.get("priority") or 0)
        if self._interrupt_protected(current):
            return False
        if new_key == "green_near_risk":
            if current_key.startswith("wait_red") or current_key.startswith("red_light"):
                return True
            if new_priority > current_priority:
                return True
        if new_key == "crossing_permitted" and (
            current_key.startswith("wait_red")
            or current_key.startswith("red_light")
            or current_category not in {"critical", "action"}
        ):
            return True
        if (
            new_category == "action"
            and new_priority >= 90
            and current_category not in {"critical", "action"}
            and new_priority > current_priority
        ):
            return True
        if current_rank >= new_rank:
            return False
        return new_rank > current_rank

    def _task_expire_sec(self, text: str, expire_sec: float | None) -> float:
        if expire_sec is not None:
            return max(0.2, float(expire_sec))
        configured = float(self.config.expire_sec)
        speech_budget = _estimated_speech_budget_sec(text, int(self.config.espeak_speed))
        return max(1.0, configured, min(20.0, speech_budget + 2.0))

    def _should_replace_pending(self, new_task: dict[str, Any], pending: dict[str, Any]) -> bool:
        new_rank = self.LEVEL_RANK.get(str(new_task.get("level")), 0)
        pending_rank = self.LEVEL_RANK.get(str(pending.get("level")), 0)
        if new_rank != pending_rank:
            return new_rank > pending_rank
        if int(new_task.get("priority") or 0) != int(pending.get("priority") or 0):
            return int(new_task.get("priority") or 0) >= int(pending.get("priority") or 0)
        return str(new_task.get("category") or "") != str(pending.get("category") or "")

    def _terminate_current_locked(self) -> None:
        proc = self.current_proc
        if proc is None or proc.poll() is not None:
            self.current_task = None
            self.current_proc = None
            return
        try:
            proc.terminate()
        except Exception:
            pass
        self.current_task = None
        self.current_proc = None

    def _play_loop(self) -> None:
        while self.running:
            self.wake.wait(timeout=0.5)
            self.wake.clear()
            task: dict[str, Any] | None = None
            with self.lock:
                if self.pending_task is not None:
                    task = self.pending_task
                    self.pending_task = None
                    self._mark_task_started(task)
                    self.current_task = task
                    self.current_proc = None
            if task is None:
                continue
            if self._task_expired(task):
                print(f"[audio] expired: {task.get('text')}", flush=True)
                with self.lock:
                    if self.current_task is task:
                        self.current_task = None
                continue
            self._play_task(task)

    def _mark_task_started(self, task: dict[str, Any]) -> None:
        now = time.monotonic()
        task["started_monotonic"] = float(now)
        min_uninterruptible_sec = self._min_uninterruptible_sec(task)
        if min_uninterruptible_sec > 0.0:
            task["interrupt_protected_until_monotonic"] = float(now + min_uninterruptible_sec)

    def _min_uninterruptible_sec(self, task: dict[str, Any]) -> float:
        key = str(task.get("key") or "")
        if key not in self.GREEN_RESULT_KEYS:
            return 0.0
        text = str(task.get("text") or "")
        speech_budget = _estimated_speech_budget_sec(text, int(self.config.espeak_speed))
        return max(2.4, min(4.2, speech_budget * 0.72))

    def _interrupt_protected(self, task: dict[str, Any]) -> bool:
        protected_until = task.get("interrupt_protected_until_monotonic")
        if protected_until is None:
            return False
        try:
            return time.monotonic() < float(protected_until)
        except (TypeError, ValueError):
            return False

    def _task_expired(self, task: dict[str, Any]) -> bool:
        return time.monotonic() - float(task.get("created_monotonic") or 0.0) > float(task.get("expire_sec") or 3.0)

    def _play_task(self, task: dict[str, Any]) -> None:
        wav_path: str | None = None
        text = str(task.get("text") or "")
        try:
            with tempfile.NamedTemporaryFile(prefix="assistive_voice_", suffix=".wav", delete=False) as tmp:
                wav_path = tmp.name
            with self.lock:
                self.current_task = task
                self.current_proc = None
            mode = self._write_wav(wav_path, text)
            with self.lock:
                if self.current_task is not task or not self.running:
                    return
            proc = subprocess.Popen(
                ["aplay", "-D", self.device, "-q", wav_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            with self.lock:
                if self.current_task is not task or not self.running:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    return
                self.current_proc = proc
            started = time.monotonic()
            timeout_sec = self._playback_timeout_sec(wav_path, text)
            while self.running and proc.poll() is None:
                if time.monotonic() - started > timeout_sec:
                    try:
                        proc.kill()
                        proc.wait(timeout=0.5)
                    except Exception:
                        pass
                    print(f"[audio] timeout: {text}", flush=True)
                    break
                time.sleep(0.05)
            stderr_text = ""
            if proc.stderr is not None:
                try:
                    stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    stderr_text = ""
            if proc.returncode not in (0, None):
                detail = f": {stderr_text}" if stderr_text else ""
                print(f"[audio] playback_failed rc={proc.returncode} device={self.device}{detail}", flush=True)
            else:
                print(f"[audio] {mode}: {text}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[audio] timeout: {text}", flush=True)
        except Exception as exc:
            print(f"[audio] failed: {exc}", flush=True)
        finally:
            with self.lock:
                if self.current_task is task:
                    self.current_task = None
                self.current_proc = None
            if wav_path:
                try:
                    Path(wav_path).unlink(missing_ok=True)
                except Exception:
                    pass
            self.wake.set()

    def _write_wav(self, wav_path: str, text: str) -> str:
        task = self.current_task or {}
        prompt_keys = task.get("keys") if isinstance(task, dict) else None
        if isinstance(prompt_keys, list) and len(prompt_keys) > 1:
            prompt_assets = self._prompt_assets_for_keys(prompt_keys)
            if len(prompt_assets) == len(prompt_keys) and _concat_wav_files(prompt_assets, wav_path):
                return "asset_sequence"
        prompt_asset = self._prompt_asset_for(str(task.get("key") or ""), text)
        if prompt_asset is not None:
            shutil.copyfile(prompt_asset, wav_path)
            return "asset"
        tts_command = shutil.which("espeak") or shutil.which("espeak-ng")
        if tts_command:
            generation_timeout_sec = max(3.0, min(10.0, _estimated_speech_budget_sec(text, int(self.config.espeak_speed)) * 0.45 + 2.0))
            subprocess.run(
                [
                    tts_command,
                    "-v",
                    str(self.config.espeak_voice),
                    "-s",
                    str(int(self.config.espeak_speed)),
                    "-w",
                    wav_path,
                    text,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=generation_timeout_sec,
                check=False,
            )
            try:
                if Path(wav_path).stat().st_size > 44:
                    _scale_wav_in_place(wav_path, float(self.config.wav_gain))
                    return "tts"
            except OSError:
                pass
        if not self.config.tone_fallback:
            raise RuntimeError("espeak is not available and tone fallback is disabled")
        _write_tone_wav(wav_path)
        return "tone"

    def _prompt_asset_for(self, prompt_key: str, text: str) -> Path | None:
        if not self.config.prefer_prompt_assets:
            return None
        normalized_text = _normalize_prompt_text(text)
        by_text = self.prompt_assets.get("by_text") if isinstance(self.prompt_assets, dict) else None
        by_key = self.prompt_assets.get("by_key") if isinstance(self.prompt_assets, dict) else None
        if isinstance(by_text, dict):
            path = by_text.get(normalized_text)
            if isinstance(path, Path) and path.exists():
                return path
        if prompt_key and isinstance(by_key, dict):
            item = by_key.get(prompt_key)
            if isinstance(item, dict):
                item_text = str(item.get("text") or "")
                path = item.get("path")
                if _normalize_prompt_text(item_text) == normalized_text and isinstance(path, Path) and path.exists():
                    return path
        return None

    def _prompt_assets_for_keys(self, prompt_keys: list[str]) -> list[Path]:
        if not self.config.prefer_prompt_assets:
            return []
        assets: list[Path] = []
        for key in prompt_keys:
            asset = self._prompt_asset_for_key(key)
            if asset is None:
                return []
            assets.append(asset)
        return assets

    def _prompt_asset_for_key(self, prompt_key: str) -> Path | None:
        by_key = self.prompt_assets.get("by_key") if isinstance(self.prompt_assets, dict) else None
        if not prompt_key or not isinstance(by_key, dict):
            return None
        item = by_key.get(str(prompt_key))
        if not isinstance(item, dict):
            return None
        path = item.get("path")
        if isinstance(path, Path) and path.exists():
            return path
        return None

    def _playback_timeout_sec(self, wav_path: str, text: str) -> float:
        duration = _wav_duration_sec(wav_path)
        if duration is None:
            duration = _estimated_speech_budget_sec(text, int(self.config.espeak_speed))
        return max(float(self.config.timeout_sec), min(30.0, duration + 1.5))


def _load_prompt_assets(manifest_path: str) -> dict[str, Any]:
    manifest = _resolve_prompt_manifest(manifest_path)
    by_text: dict[str, Path] = {}
    by_key: dict[str, dict[str, Any]] = {}
    if manifest is None or not manifest.exists():
        return {"manifest": str(manifest or ""), "by_text": by_text, "by_key": by_key, "available_count": 0}
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[audio] prompt manifest ignored: {manifest} ({exc})", flush=True)
        return {"manifest": str(manifest), "by_text": by_text, "by_key": by_key, "available_count": 0}
    prompts = data.get("prompts") if isinstance(data, dict) else None
    if not isinstance(prompts, list):
        return {"manifest": str(manifest), "by_text": by_text, "by_key": by_key, "available_count": 0}
    audio_dir = str(data.get("audio_dir") or "wav") if isinstance(data, dict) else "wav"
    base_dir = manifest.parent
    for item in prompts:
        if not isinstance(item, dict):
            continue
        filename = str(item.get("file") or "").strip()
        if not filename:
            continue
        prompt_file = Path(filename)
        if not prompt_file.is_absolute():
            prompt_file = base_dir / audio_dir / prompt_file
        text = str(item.get("text") or "")
        key = str(item.get("key") or "")
        entry = {"key": key, "text": text, "path": prompt_file}
        if key:
            by_key[key] = entry
        normalized = _normalize_prompt_text(text)
        if normalized and prompt_file.exists():
            by_text[normalized] = prompt_file
    return {
        "manifest": str(manifest),
        "by_text": by_text,
        "by_key": by_key,
        "available_count": len(by_text),
    }


def _resolve_prompt_manifest(manifest_path: str) -> Path | None:
    value = str(manifest_path or "").strip()
    project_root = Path(__file__).resolve().parents[1]
    if not value:
        candidate = project_root / "assets" / "audio_prompts" / "manifest.json"
        return candidate
    path = Path(value)
    if path.is_absolute():
        return path
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate
    return project_root / path


def _normalize_prompt_text(text: str) -> str:
    value = str(text or "").strip()
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"[，,、]+", "，", value)
    value = re.sub(r"[。.!！]+", "。", value)
    return value


def _normalize_prompt_keys(prompt_keys: list[str] | tuple[str, ...] | str | None, prompt_key: str = "") -> list[str]:
    raw_items: list[Any]
    if isinstance(prompt_keys, str):
        raw_items = re.split(r"[,+|;]\s*", prompt_keys)
    elif isinstance(prompt_keys, (list, tuple)):
        raw_items = list(prompt_keys)
    else:
        raw_items = [prompt_key] if prompt_key else []
    keys: list[str] = []
    for item in raw_items:
        key = str(item or "").strip()
        if key and key not in keys:
            keys.append(key)
    return keys


def _concat_wav_files(paths: list[Path], output_path: str, gap_sec: float = 0.10) -> bool:
    if not paths:
        return False
    chunks: list[bytes] = []
    first_format: tuple[int, int, int, str, str] | None = None
    try:
        for path in paths:
            with wave.open(str(path), "rb") as src:
                params = src.getparams()
                current_format = (params.nchannels, params.sampwidth, params.framerate, params.comptype, params.compname)
                if first_format is None:
                    first_format = current_format
                elif current_format != first_format:
                    return False
                chunks.append(src.readframes(params.nframes))
        if first_format is None:
            return False
        channels, sampwidth, framerate, _comptype, _compname = first_format
        silence = b"\x00" * int(max(0.0, gap_sec) * framerate) * channels * sampwidth
        with wave.open(output_path, "wb") as dst:
            dst.setnchannels(channels)
            dst.setsampwidth(sampwidth)
            dst.setframerate(framerate)
            for idx, chunk in enumerate(chunks):
                if idx > 0 and silence:
                    dst.writeframes(silence)
                dst.writeframes(chunk)
        return Path(output_path).stat().st_size > 44
    except Exception:
        return False


def _priority_level(priority: int, category: str) -> str:
    if category == "critical" or priority >= 92:
        return "P0"
    if category == "action" or priority >= 84:
        return "P1"
    if category == "warning" or priority >= 60:
        return "P2"
    return "P3"


def _estimated_speech_budget_sec(text: str, speed: int) -> float:
    text = str(text or "")
    cjk_count = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    other_count = max(0, len(text) - cjk_count)
    speed_factor = 150.0 / max(60.0, float(speed or 150))
    return max(1.0, (0.22 * cjk_count + 0.08 * other_count + 0.6) * speed_factor)


def _wav_duration_sec(path: str) -> float | None:
    try:
        with wave.open(path, "rb") as wav:
            rate = wav.getframerate()
            if rate <= 0:
                return None
            return float(wav.getnframes()) / float(rate)
    except Exception:
        return None


def resolve_audio_device(device: str, card: int) -> tuple[str, int]:
    if device and device != "auto":
        return device, int(card) if int(card) >= 0 else 0
    detected = detect_playback_device()
    if detected is not None:
        detected_device, detected_card, label = detected
        print(f"[audio] auto device={detected_device} card={detected_card} ({label})", flush=True)
        return detected_device, detected_card
    fallback_card = int(card) if int(card) >= 0 else 0
    fallback_device = f"plughw:{fallback_card},0"
    print(f"[audio] auto detect failed, fallback device={fallback_device} card={fallback_card}", flush=True)
    return fallback_device, fallback_card


def detect_playback_device() -> tuple[str, int, str] | None:
    detected = _detect_playback_device_from_aplay()
    if detected is not None:
        return detected
    return _detect_playback_device_from_proc()


def _detect_playback_device_from_aplay() -> tuple[str, int, str] | None:
    try:
        result = subprocess.run(
            ["aplay", "-l"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=2.0,
            check=False,
        )
    except Exception:
        return None

    devices: list[tuple[int, int, str]] = []
    pattern = re.compile(r"card\s+(\d+):\s+([^\[]+)\[[^\]]+\],\s+device\s+(\d+):\s+(.+)")
    for line in result.stdout.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        card_id = int(match.group(1))
        short_name = match.group(2).strip()
        device_id = int(match.group(3))
        description = match.group(4).strip()
        devices.append((card_id, device_id, f"{short_name} {description}"))
    if not devices:
        return None

    def score(item: tuple[int, int, str]) -> int:
        _, _, label = item
        lower = label.lower()
        value = 0
        if "usb" in lower or "audio" in lower or "speaker" in lower:
            value += 20
        if "webcam" in lower or "camera" in lower:
            value -= 50
        if "displayport" in lower or "monitor" in lower or "hdmi" in lower:
            value -= 10
        return value

    card_id, device_id, label = max(devices, key=score)
    return f"plughw:{card_id},{device_id}", card_id, label


def _detect_playback_device_from_proc() -> tuple[str, int, str] | None:
    pcm_path = Path("/proc/asound/pcm")
    if not pcm_path.exists():
        return None
    card_labels = _proc_asound_card_labels()
    devices: list[tuple[int, int, str]] = []
    try:
        lines = pcm_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    pattern = re.compile(r"^\s*(\d+)-(\d+):\s+(.+?)\s+:\s+(.+?)\s+:\s+(.+)$")
    for line in lines:
        match = pattern.match(line)
        if not match:
            continue
        if "playback" not in match.group(5).lower():
            continue
        card_id = int(match.group(1))
        device_id = int(match.group(2))
        pcm_label = f"{match.group(3).strip()} {match.group(4).strip()}"
        label = f"{card_labels.get(card_id, '')} {pcm_label}".strip()
        devices.append((card_id, device_id, label))
    if not devices:
        return None

    def score(item: tuple[int, int, str]) -> int:
        card_id, _, label = item
        lower = label.lower()
        value = 0
        if "usb" in lower or "audio" in lower or "speaker" in lower or "jieli" in lower or "cd002" in lower:
            value += 20
        if "webcam" in lower or "camera" in lower:
            value -= 50
        if "displayport" in lower or "monitor" in lower or "hdmi" in lower:
            value -= 10
        if card_id == 0:
            value -= 2
        return value

    card_id, device_id, label = max(devices, key=score)
    return f"plughw:{card_id},{device_id}", card_id, label


def _proc_asound_card_labels() -> dict[int, str]:
    labels: dict[int, str] = {}
    path = Path("/proc/asound/cards")
    if not path.exists():
        return labels
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return labels
    pattern = re.compile(r"^\s*(\d+)\s+\[([^\]]+)\]:\s+(.+)$")
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        match = pattern.match(line)
        if match:
            card_id = int(match.group(1))
            short_id = match.group(2).strip()
            title = match.group(3).strip()
            desc = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
            labels[card_id] = f"{short_id} {title} {desc}".strip()
        idx += 1
    return labels


def _write_tone_wav(path: str, duration_sec: float = 0.28, sample_rate: int = 16000) -> None:
    amplitude = 0.16
    frames = int(max(0.05, duration_sec) * sample_rate)
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        data = bytearray()
        for idx in range(frames):
            t = idx / sample_rate
            freq = 660.0 if t < duration_sec * 0.55 else 880.0
            env = min(1.0, idx / (0.03 * sample_rate), (frames - idx) / (0.04 * sample_rate))
            sample = int(32767 * amplitude * max(0.0, env) * math.sin(2.0 * math.pi * freq * t))
            data.extend(int(sample).to_bytes(2, byteorder="little", signed=True))
        wav.writeframes(bytes(data))


def _scale_wav_in_place(path: str, gain: float) -> None:
    gain = max(0.05, min(1.0, float(gain)))
    if gain >= 0.999:
        return
    try:
        with wave.open(path, "rb") as src:
            params = src.getparams()
            frames = src.readframes(src.getnframes())
    except Exception:
        return

    if params.sampwidth == 2:
        scaled = bytearray()
        for idx in range(0, len(frames), 2):
            sample = int.from_bytes(frames[idx : idx + 2], byteorder="little", signed=True)
            sample = max(-32768, min(32767, int(sample * gain)))
            scaled.extend(sample.to_bytes(2, byteorder="little", signed=True))
        frames = bytes(scaled)
    elif params.sampwidth == 1:
        scaled = bytearray()
        for raw in frames:
            sample = raw - 128
            sample = max(-128, min(127, int(sample * gain)))
            scaled.append(sample + 128)
        frames = bytes(scaled)
    else:
        return

    try:
        with wave.open(path, "wb") as dst:
            dst.setparams(params)
            dst.writeframes(frames)
    except Exception:
        return


def main() -> int:
    parser = argparse.ArgumentParser(description="Low-volume espeak + ALSA audio test.")
    parser.add_argument("--text", default="音响测试")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--card", type=int, default=-1)
    parser.add_argument("--volume", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=12.0)
    parser.add_argument("--voice", default="cmn-latn-pinyin")
    parser.add_argument("--speed", type=int, default=130)
    parser.add_argument("--wav-gain", type=float, default=0.20)
    parser.add_argument("--prompt-manifest", default="assets/audio_prompts/manifest.json")
    parser.add_argument("--no-prompt-assets", action="store_true")
    parser.add_argument("--no-tone-fallback", action="store_true")
    args = parser.parse_args()

    player = AudioPlayer(
        AudioPlaybackConfig(
            enabled=True,
            device=args.device,
            card=args.card,
            volume=args.volume,
            timeout_sec=args.timeout,
            espeak_voice=args.voice,
            espeak_speed=args.speed,
            expire_sec=max(3.0, args.timeout),
            tone_fallback=not bool(args.no_tone_fallback),
            wav_gain=args.wav_gain,
            prompt_manifest=args.prompt_manifest,
            prefer_prompt_assets=not bool(args.no_prompt_assets),
        )
    )
    try:
        print(player.submit(args.text, priority=99, category="critical", expire_sec=max(3.0, args.timeout)), flush=True)
        deadline = time.monotonic() + max(3.0, args.timeout) + 2.0
        while time.monotonic() < deadline and not player.is_idle():
            time.sleep(0.05)
    finally:
        player.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
