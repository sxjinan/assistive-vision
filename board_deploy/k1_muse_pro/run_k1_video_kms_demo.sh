#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/home/sx/assistive_vision_dual_model_app}"
CONFIG_PATH="${CONFIG_PATH:-config/dual_model_fusion_k1_muse_pro.yaml}"
OUT_DIR="${OUT_DIR:-outputs/k1_video_kms_demo_$(date +%Y%m%d_%H%M%S)}"

VIDEO_PATH="${VIDEO_PATH:-}"
FRAME_STRIDE="${FRAME_STRIDE:-10}"
START_FRAME="${START_FRAME:-0}"
MAX_FRAMES="${MAX_FRAMES:-0}"
SAVE_VIDEO="${SAVE_VIDEO:-0}"
ANNOTATION_SOURCE="${ANNOTATION_SOURCE:-detections}"

ENABLE_DISPLAY="${ENABLE_DISPLAY:-1}"
DISPLAY_BACKEND="${DISPLAY_BACKEND:-kms}"
DISPLAY_WINDOW_WIDTH="${DISPLAY_WINDOW_WIDTH:-800}"
DISPLAY_WINDOW_HEIGHT="${DISPLAY_WINDOW_HEIGHT:-480}"
DISPLAY_GAIN="${DISPLAY_GAIN:-1.0}"
DISPLAY_BETA="${DISPLAY_BETA:-0}"
DISPLAY_DEBUG_OVERLAY="${DISPLAY_DEBUG_OVERLAY:-0}"
DISPLAY_FORCE_FULL_REPAINT="${DISPLAY_FORCE_FULL_REPAINT:-0}"
KMS_DEVICE="${KMS_DEVICE:-/dev/dri/card1}"
KMS_HELPER="${KMS_HELPER:-board_deploy/k1_muse_pro/kms_display_raw}"
KMS_HELPER_SOURCE="${KMS_HELPER_SOURCE:-board_deploy/k1_muse_pro/kms_display_raw.c}"
KMS_WIDTH="${KMS_WIDTH:-800}"
KMS_HEIGHT="${KMS_HEIGHT:-480}"
KMS_SCALE="${KMS_SCALE:-fit}"

ENABLE_AUDIO="${ENABLE_AUDIO:-1}"
AUDIO_DEVICE="${AUDIO_DEVICE:-auto}"
AUDIO_CARD="${AUDIO_CARD:--1}"
AUDIO_VOLUME="${AUDIO_VOLUME:-12}"
AUDIO_TIMEOUT="${AUDIO_TIMEOUT:-12.0}"
AUDIO_ESPEAK_VOICE="${AUDIO_ESPEAK_VOICE:-cmn-latn-pinyin}"
AUDIO_ESPEAK_SPEED="${AUDIO_ESPEAK_SPEED:-130}"
AUDIO_STARTUP_TEXT="${AUDIO_STARTUP_TEXT:-}"
AUDIO_EXPIRE_SEC="${AUDIO_EXPIRE_SEC:-8.0}"
AUDIO_WAV_GAIN="${AUDIO_WAV_GAIN:-0.20}"
AUDIO_CAPTION_DELAY_SEC="${AUDIO_CAPTION_DELAY_SEC:-0.2}"
AUDIO_PROMPT_MANIFEST="${AUDIO_PROMPT_MANIFEST:-assets/audio_prompts/manifest.json}"

STOP_GDM="${STOP_GDM:-1}"
RESTORE_GDM="${RESTORE_GDM:-1}"
GDM_SERVICE="${GDM_SERVICE:-gdm}"
SUDO_NONINTERACTIVE="${SUDO_NONINTERACTIVE:-0}"

cd "$APP_DIR"

if [[ "${1:-}" == "help" || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  ~/run_video_demo.sh

Recorded-video demo: video file -> frame-stride sampling -> original-timeline
playback -> annotated KMS DSI display, with low-volume audio announcements.

Useful overrides:
  VIDEO_PATH=/home/sx/test_videos/1.mp4 ~/run_video_demo.sh
  FRAME_STRIDE=15 AUDIO_VOLUME=12 ~/run_video_demo.sh
  KMS_SCALE=stretch ~/run_video_demo.sh
  ENABLE_AUDIO=0 MAX_FRAMES=120 ~/run_video_demo.sh
  SAVE_VIDEO=1 ~/run_video_demo.sh

Run from SSH or a text TTY when DISPLAY_BACKEND=kms and STOP_GDM=1.
EOF
  exit 0
fi

choose_video_path() {
  if [[ -n "$VIDEO_PATH" && -f "$VIDEO_PATH" ]]; then
    printf '%s\n' "$VIDEO_PATH"
    return 0
  fi
  local candidate
  for candidate in \
    /home/sx/test_videos/1.mp4 \
    /home/sx/Videos/1.mp4 \
    /home/sx/1.mp4 \
    /home/xilinx/test_videos/1.mp4 \
    "$APP_DIR/sample_media/1.mp4"; do
    if [[ -f "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

run_privileged() {
  if [[ "$(id -u)" == "0" ]]; then
    "$@"
  elif [[ "$SUDO_NONINTERACTIVE" != "0" ]]; then
    sudo -n "$@"
  else
    sudo "$@"
  fi
}

running_inside_graphical_session() {
  [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" || "${XDG_SESSION_TYPE:-}" == "x11" || "${XDG_SESSION_TYPE:-}" == "wayland" ]]
}

RESOLVED_VIDEO="$(choose_video_path || true)"
if [[ -z "$RESOLVED_VIDEO" ]]; then
  echo "[video_demo] no video file found. Set VIDEO_PATH=/path/to/demo.mp4" >&2
  exit 2
fi

stopped_gdm=0
cleanup() {
  local status=$?
  if [[ "$stopped_gdm" == "1" && "$RESTORE_GDM" != "0" ]]; then
    run_privileged /bin/systemctl start "$GDM_SERVICE" >/dev/null 2>&1 || true
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "$ENABLE_DISPLAY" != "0" && "$DISPLAY_BACKEND" == "kms" ]]; then
  if [[ ! -x "$KMS_HELPER" || "$KMS_HELPER_SOURCE" -nt "$KMS_HELPER" ]]; then
    gcc -Wall -O2 -I/usr/include/drm -o "$KMS_HELPER" "$KMS_HELPER_SOURCE"
  fi
fi

if [[ "$ENABLE_DISPLAY" != "0" && "$DISPLAY_BACKEND" == "kms" && "$STOP_GDM" != "0" && "${K1_VIDEO_KMS_ALLOW_GRAPHICAL:-0}" != "1" ]]; then
  if running_inside_graphical_session; then
    echo "[video_demo] refusing to stop $GDM_SERVICE from inside a graphical desktop terminal." >&2
    echo "[video_demo] Run from SSH or a text TTY (Ctrl+Alt+F3)." >&2
    echo "[video_demo] If you intentionally want the old unsafe behavior, set K1_VIDEO_KMS_ALLOW_GRAPHICAL=1." >&2
    exit 1
  fi
fi

if [[ "$ENABLE_DISPLAY" != "0" && "$DISPLAY_BACKEND" == "kms" && "$STOP_GDM" != "0" ]]; then
  run_privileged -v
  if systemctl is-active --quiet "$GDM_SERVICE"; then
    echo "[video_demo] stopping $GDM_SERVICE to take DRM/KMS control" >&2
    run_privileged /bin/systemctl stop "$GDM_SERVICE"
    stopped_gdm=1
    sleep 1
  fi
  printf 0 | run_privileged /usr/bin/tee /sys/class/graphics/fb0/blank >/dev/null 2>&1 || true
fi

DISPLAY_ARGS=()
if [[ "$ENABLE_DISPLAY" != "0" ]]; then
  DISPLAY_ARGS=(
    --display
    --display-backend "$DISPLAY_BACKEND"
    --display-window-width "$DISPLAY_WINDOW_WIDTH"
    --display-window-height "$DISPLAY_WINDOW_HEIGHT"
    --display-gain "$DISPLAY_GAIN"
    --display-beta "$DISPLAY_BETA"
  )
  if [[ "$DISPLAY_BACKEND" == "kms" ]]; then
    DISPLAY_ARGS+=(
      --kms-device "$KMS_DEVICE"
      --kms-helper "$KMS_HELPER"
      --kms-width "$KMS_WIDTH"
      --kms-height "$KMS_HEIGHT"
      --kms-scale "$KMS_SCALE"
    )
  fi
  if [[ "$DISPLAY_DEBUG_OVERLAY" != "0" ]]; then
    DISPLAY_ARGS+=(--display-debug-overlay)
  fi
  if [[ "$DISPLAY_FORCE_FULL_REPAINT" != "0" ]]; then
    DISPLAY_ARGS+=(--display-force-full-repaint)
  else
    DISPLAY_ARGS+=(--no-display-force-full-repaint)
  fi
fi

AUDIO_ARGS=()
if [[ "$ENABLE_AUDIO" != "0" ]]; then
  AUDIO_ARGS=(
    --enable-audio
    --audio-device "$AUDIO_DEVICE"
    --audio-card "$AUDIO_CARD"
    --audio-volume "$AUDIO_VOLUME"
    --audio-timeout "$AUDIO_TIMEOUT"
    --audio-espeak-voice "$AUDIO_ESPEAK_VOICE"
    --audio-espeak-speed "$AUDIO_ESPEAK_SPEED"
    --audio-expire-sec "$AUDIO_EXPIRE_SEC"
    --audio-wav-gain "$AUDIO_WAV_GAIN"
    --audio-caption-delay-sec "$AUDIO_CAPTION_DELAY_SEC"
    --audio-prompt-manifest "$AUDIO_PROMPT_MANIFEST"
  )
  if [[ -n "$AUDIO_STARTUP_TEXT" ]]; then
    AUDIO_ARGS+=(--audio-startup-text "$AUDIO_STARTUP_TEXT")
  fi
fi

MAX_FRAME_ARGS=()
if [[ "$MAX_FRAMES" != "0" ]]; then
  MAX_FRAME_ARGS=(--max-frames "$MAX_FRAMES")
fi

SAVE_ARGS=()
if [[ "$SAVE_VIDEO" != "0" ]]; then
  SAVE_ARGS=(--save-annotated-video)
fi

echo "[video_demo] video=$RESOLVED_VIDEO stride=$FRAME_STRIDE start=$START_FRAME out=$OUT_DIR"
echo "[video_demo] display=$DISPLAY_BACKEND scale=$KMS_SCALE audio=$ENABLE_AUDIO volume=$AUDIO_VOLUME"

exec python3 app_dual_model.py \
  --config "$CONFIG_PATH" \
  --output-dir "$OUT_DIR" \
  --video "$RESOLVED_VIDEO" \
  --frame-stride "$FRAME_STRIDE" \
  --start-frame "$START_FRAME" \
  --timestamp-mode video \
  --sync-playback \
  "${DISPLAY_ARGS[@]}" \
  "${AUDIO_ARGS[@]}" \
  "${SAVE_ARGS[@]}" \
  --annotation-source "$ANNOTATION_SOURCE" \
  "${MAX_FRAME_ARGS[@]}" \
  --quiet-frames \
  "$@"
