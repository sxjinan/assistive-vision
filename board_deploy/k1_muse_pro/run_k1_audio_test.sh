#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/home/sx/assistive_vision_dual_model_app}"
TEXT="${TEXT:-音响测试}"
AUDIO_DEVICE="${AUDIO_DEVICE:-auto}"
AUDIO_CARD="${AUDIO_CARD:--1}"
AUDIO_VOLUME="${AUDIO_VOLUME:-12}"
AUDIO_TIMEOUT="${AUDIO_TIMEOUT:-12.0}"
AUDIO_ESPEAK_VOICE="${AUDIO_ESPEAK_VOICE:-cmn-latn-pinyin}"
AUDIO_ESPEAK_SPEED="${AUDIO_ESPEAK_SPEED:-130}"
AUDIO_WAV_GAIN="${AUDIO_WAV_GAIN:-0.20}"
AUDIO_PROMPT_MANIFEST="${AUDIO_PROMPT_MANIFEST:-assets/audio_prompts/manifest.json}"

cd "$APP_DIR"

if [[ "${1:-}" == "help" || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  ~/test_audio.sh

Low-volume speaker test. It uses espeak + aplay when espeak is installed.
If espeak/espeak-ng is missing, it plays a short low-volume tone so the ALSA path can
still be checked.

Useful overrides:
  AUDIO_VOLUME=12 ~/test_audio.sh
  AUDIO_WAV_GAIN=0.25 ~/test_audio.sh
  TEXT=测试一下 ~/test_audio.sh
  AUDIO_DEVICE=plughw:1,0 AUDIO_CARD=1 ~/test_audio.sh
EOF
  exit 0
fi

echo "[audio_test] text=$TEXT"
echo "[audio_test] volume=${AUDIO_VOLUME} device=${AUDIO_DEVICE} card=${AUDIO_CARD}"
if ! command -v espeak >/dev/null 2>&1 && ! command -v espeak-ng >/dev/null 2>&1; then
  echo "[audio_test] espeak/espeak-ng not found; using short tone fallback."
fi
APLAY_LIST="$(aplay -l 2>&1 || true)"
PROC_PCM="$(cat /proc/asound/pcm 2>/dev/null || true)"
if [[ "$PROC_PCM" != *"playback"* ]]; then
  echo "[audio_test] no ALSA playback device detected. Check the speaker/USB sound card connection." >&2
elif [[ "$APLAY_LIST" == *"找不到音效卡"* || "$APLAY_LIST" == *"no soundcards"* || "$APLAY_LIST" == *"No soundcards"* ]]; then
  echo "[audio_test] 'aplay -l' is unreliable on this image; using /proc/asound playback devices." >&2
fi

exec python3 runtime/audio.py \
  --text "$TEXT" \
  --device "$AUDIO_DEVICE" \
  --card "$AUDIO_CARD" \
  --volume "$AUDIO_VOLUME" \
  --timeout "$AUDIO_TIMEOUT" \
  --voice "$AUDIO_ESPEAK_VOICE" \
  --speed "$AUDIO_ESPEAK_SPEED" \
  --wav-gain "$AUDIO_WAV_GAIN" \
  --prompt-manifest "$AUDIO_PROMPT_MANIFEST" \
  "$@"
