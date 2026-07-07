#!/usr/bin/env bash
set -euo pipefail

APP_USER="${APP_USER:-sx}"

echo "[audio_check] user=$(id -un) groups=$(id -Gn)"
echo "[audio_check] target_user=${APP_USER} groups=$(id -Gn "$APP_USER" 2>/dev/null || true)"

echo
echo "[audio_check] tools"
for cmd in aplay amixer speaker-test espeak espeak-ng pactl pw-cli; do
  if command -v "$cmd" >/dev/null 2>&1; then
    echo "  $cmd: $(command -v "$cmd")"
  else
    echo "  $cmd: missing"
  fi
done

echo
echo "[audio_check] /proc/asound/cards"
cat /proc/asound/cards 2>/dev/null || echo "  missing"

echo
echo "[audio_check] /proc/asound/pcm"
cat /proc/asound/pcm 2>/dev/null || echo "  missing"

echo
echo "[audio_check] /dev/snd"
ls -la /dev/snd 2>/dev/null || echo "  missing"

echo
echo "[audio_check] playback candidates"
python3 - <<'PY'
from pathlib import Path
import re

cards = {}
card_lines = Path("/proc/asound/cards").read_text(errors="replace").splitlines() if Path("/proc/asound/cards").exists() else []
pat_card = re.compile(r"^\s*(\d+)\s+\[([^\]]+)\]:\s+(.+)$")
for idx, line in enumerate(card_lines):
    match = pat_card.match(line)
    if match:
        desc = card_lines[idx + 1].strip() if idx + 1 < len(card_lines) else ""
        cards[int(match.group(1))] = f"{match.group(2).strip()} {match.group(3).strip()} {desc}".strip()

pcm = Path("/proc/asound/pcm")
if not pcm.exists():
    raise SystemExit(0)
pat_pcm = re.compile(r"^\s*(\d+)-(\d+):\s+(.+?)\s+:\s+(.+?)\s+:\s+(.+)$")
for line in pcm.read_text(errors="replace").splitlines():
    match = pat_pcm.match(line)
    if not match or "playback" not in match.group(5).lower():
        continue
    card = int(match.group(1))
    dev = int(match.group(2))
    label = f"{cards.get(card, '')} {match.group(3).strip()} {match.group(4).strip()}".strip()
    print(f"  plughw:{card},{dev}  {label}")
PY

echo
missing_audio_group=0
if ! id -nG "$APP_USER" 2>/dev/null | tr ' ' '\n' | grep -qx audio; then
  missing_audio_group=1
  echo "[audio_check] target user '$APP_USER' is NOT in group audio."
else
  echo "[audio_check] target user '$APP_USER' is already in group audio."
fi

missing_tts=0
if ! command -v espeak >/dev/null 2>&1 && ! command -v espeak-ng >/dev/null 2>&1; then
  missing_tts=1
  echo "[audio_check] espeak/espeak-ng is missing."
else
  echo "[audio_check] TTS command is available."
fi

echo
echo "[audio_check] recommended fixes"
if [[ "$missing_audio_group" == "1" ]]; then
  echo "  sudo usermod -aG audio $APP_USER"
  echo "  Then log out and log in again, or reboot."
fi
if [[ "$missing_tts" == "1" ]]; then
  echo "  sudo apt update"
  echo "  sudo apt install -y espeak-ng"
fi
echo "  After fixes: AUDIO_VOLUME=10 ~/test_audio.sh"
