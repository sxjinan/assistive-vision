#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/home/sx/assistive_vision_dual_model_app}"
CONFIG_PATH="${CONFIG_PATH:-config/dual_model_fusion_k1_muse_pro.yaml}"
OUT_DIR="${OUT_DIR:-outputs/k1_csi_kms_three_model_$(date +%Y%m%d_%H%M%S)}"

if [[ "${1:-}" == "help" || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  ~/run_csi_kms.sh

Mainline K1 path: CSI camera -> three-model app -> direct KMS DSI display.
This stops gdm by default so the app can take DRM/KMS control, and restores it
on exit unless RESTORE_GDM=0 is set.

Do not launch this from a GNOME desktop terminal. Run it from SSH or a text TTY
such as Ctrl+Alt+F3; stopping gdm kills desktop terminals before the app starts.

Useful overrides:
  MAX_FRAMES=300 ~/run_csi_kms.sh
  CSI_OUTPUT_FPS=10 ~/run_csi_kms.sh
  ENABLE_AUDIO=1 AUDIO_VOLUME=15 ~/run_csi_kms.sh
  ENABLE_DISPLAY=0 MAX_FRAMES=20 ~/run_csi_kms.sh
  SAVE_VIDEO=1 MAX_FRAMES=120 ~/run_csi_kms.sh
EOF
  exit 0
fi

CSI_CAMERA_JSON="${CSI_CAMERA_JSON:-/usr/share/camera_json/csi3_camera_auto.json}"
CSI_SOURCE_WIDTH="${CSI_SOURCE_WIDTH:-1920}"
CSI_SOURCE_HEIGHT="${CSI_SOURCE_HEIGHT:-1080}"
CSI_SOURCE_FPS="${CSI_SOURCE_FPS:-30}"
CSI_OUTPUT_WIDTH="${CSI_OUTPUT_WIDTH:-800}"
CSI_OUTPUT_HEIGHT="${CSI_OUTPUT_HEIGHT:-480}"
CSI_OUTPUT_FPS="${CSI_OUTPUT_FPS:-15}"
CSI_DROP_FRAMES="${CSI_DROP_FRAMES:-1}"
CSI_NUM_CAPTURE_BUFFERS="${CSI_NUM_CAPTURE_BUFFERS:-3}"
CSI_TIMEOUT_MS="${CSI_TIMEOUT_MS:-1000}"

KMS_DEVICE="${KMS_DEVICE:-/dev/dri/card1}"
KMS_HELPER="${KMS_HELPER:-board_deploy/k1_muse_pro/kms_display_raw}"
KMS_HELPER_SOURCE="${KMS_HELPER_SOURCE:-board_deploy/k1_muse_pro/kms_display_raw.c}"
KMS_WIDTH="${KMS_WIDTH:-800}"
KMS_HEIGHT="${KMS_HEIGHT:-480}"
KMS_SCALE="${KMS_SCALE:-stretch}"

MAX_FRAMES="${MAX_FRAMES:-0}"
SAVE_VIDEO="${SAVE_VIDEO:-0}"
ANNOTATION_SOURCE="${ANNOTATION_SOURCE:-detections}"
ENABLE_DISPLAY="${ENABLE_DISPLAY:-1}"
DISPLAY_BACKEND="${DISPLAY_BACKEND:-kms}"
DISPLAY_GAIN="${DISPLAY_GAIN:-1.0}"
DISPLAY_BETA="${DISPLAY_BETA:-0}"
DISPLAY_DEBUG_OVERLAY="${DISPLAY_DEBUG_OVERLAY:-0}"
DISPLAY_FORCE_FULL_REPAINT="${DISPLAY_FORCE_FULL_REPAINT:-0}"
ENABLE_AUDIO="${ENABLE_AUDIO:-0}"
AUDIO_DEVICE="${AUDIO_DEVICE:-auto}"
AUDIO_CARD="${AUDIO_CARD:--1}"
AUDIO_VOLUME="${AUDIO_VOLUME:-12}"
AUDIO_TIMEOUT="${AUDIO_TIMEOUT:-12.0}"
AUDIO_ESPEAK_VOICE="${AUDIO_ESPEAK_VOICE:-cmn-latn-pinyin}"
AUDIO_ESPEAK_SPEED="${AUDIO_ESPEAK_SPEED:-130}"
AUDIO_STARTUP_TEXT="${AUDIO_STARTUP_TEXT:-}"
AUDIO_EXPIRE_SEC="${AUDIO_EXPIRE_SEC:-8.0}"
AUDIO_WAV_GAIN="${AUDIO_WAV_GAIN:-0.25}"
AUDIO_CAPTION_DELAY_SEC="${AUDIO_CAPTION_DELAY_SEC:-0.2}"
AUDIO_PROMPT_MANIFEST="${AUDIO_PROMPT_MANIFEST:-assets/audio_prompts/manifest.json}"

STOP_GDM="${STOP_GDM:-1}"
RESTORE_GDM="${RESTORE_GDM:-1}"
GDM_SERVICE="${GDM_SERVICE:-gdm}"
SUDO_NONINTERACTIVE="${SUDO_NONINTERACTIVE:-0}"

cd "$APP_DIR"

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

if [[ ! -x "$KMS_HELPER" || "$KMS_HELPER_SOURCE" -nt "$KMS_HELPER" ]]; then
  gcc -Wall -O2 -I/usr/include/drm -o "$KMS_HELPER" "$KMS_HELPER_SOURCE"
fi

if [[ "$ENABLE_DISPLAY" != "0" && "$DISPLAY_BACKEND" == "kms" && "$STOP_GDM" != "0" && "${K1_CSI_KMS_ALLOW_GRAPHICAL:-0}" != "1" ]]; then
  if running_inside_graphical_session; then
    echo "[csi_kms] refusing to stop $GDM_SERVICE from inside a graphical desktop terminal." >&2
    echo "[csi_kms] Run this command from SSH or a text TTY (Ctrl+Alt+F3), then return with Ctrl+Alt+F1/F2." >&2
    echo "[csi_kms] If you intentionally want the old unsafe behavior, set K1_CSI_KMS_ALLOW_GRAPHICAL=1." >&2
    exit 1
  fi
fi

if [[ "$ENABLE_DISPLAY" != "0" && "$DISPLAY_BACKEND" == "kms" && "$STOP_GDM" != "0" ]]; then
  run_privileged -v
  if systemctl is-active --quiet "$GDM_SERVICE"; then
    echo "[csi_kms] stopping $GDM_SERVICE to take DRM/KMS control" >&2
    run_privileged /bin/systemctl stop "$GDM_SERVICE"
    stopped_gdm=1
    sleep 1
  fi
  printf 0 | run_privileged /usr/bin/tee /sys/class/graphics/fb0/blank >/dev/null 2>&1 || true
fi

GST_PIPELINE="$(
  printf '%s' \
    "spacemitsrc location=${CSI_CAMERA_JSON} close-dmabuf=1 do-timestamp=true drop-frames=${CSI_DROP_FRAMES} num-capture-buffers=${CSI_NUM_CAPTURE_BUFFERS} timeout=${CSI_TIMEOUT_MS} ! " \
    "video/x-raw,format=NV12,width=${CSI_SOURCE_WIDTH},height=${CSI_SOURCE_HEIGHT},framerate=${CSI_SOURCE_FPS}/1 ! " \
    "videorate drop-only=true max-rate=${CSI_OUTPUT_FPS} ! " \
    "video/x-raw,framerate=${CSI_OUTPUT_FPS}/1 ! " \
    "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! " \
    "videoconvert ! videoscale ! " \
    "video/x-raw,format=BGR,width=${CSI_OUTPUT_WIDTH},height=${CSI_OUTPUT_HEIGHT} ! " \
    "appsink drop=true max-buffers=1 sync=false wait-on-eos=false"
)"

echo "[csi_kms] app=$APP_DIR"
echo "[csi_kms] camera=$CSI_CAMERA_JSON ${CSI_SOURCE_WIDTH}x${CSI_SOURCE_HEIGHT}@${CSI_SOURCE_FPS} -> ${CSI_OUTPUT_WIDTH}x${CSI_OUTPUT_HEIGHT}@${CSI_OUTPUT_FPS}"
echo "[csi_kms] display=$DISPLAY_BACKEND kms=${KMS_DEVICE} out=$OUT_DIR"
echo "[csi_kms] audio=${ENABLE_AUDIO} volume=${AUDIO_VOLUME} device=${AUDIO_DEVICE}"

ARGS=()
if [[ "$SAVE_VIDEO" != "0" ]]; then
  ARGS+=(--save-annotated-video)
fi
ARGS+=("$@")

set +e
APP_DIR="$APP_DIR" \
CONFIG_PATH="$CONFIG_PATH" \
OUT_DIR="$OUT_DIR" \
GST_PIPELINE="$GST_PIPELINE" \
CAMERA_WIDTH="$CSI_OUTPUT_WIDTH" \
CAMERA_HEIGHT="$CSI_OUTPUT_HEIGHT" \
CAMERA_FPS="$CSI_OUTPUT_FPS" \
CAMERA_WARMUP_READS=0 \
MAX_FRAMES="$MAX_FRAMES" \
ENABLE_DISPLAY="$ENABLE_DISPLAY" \
DISPLAY_BACKEND="$DISPLAY_BACKEND" \
DISPLAY_WINDOW_WIDTH="$CSI_OUTPUT_WIDTH" \
DISPLAY_WINDOW_HEIGHT="$CSI_OUTPUT_HEIGHT" \
DISPLAY_GAIN="$DISPLAY_GAIN" \
DISPLAY_BETA="$DISPLAY_BETA" \
DISPLAY_DEBUG_OVERLAY="$DISPLAY_DEBUG_OVERLAY" \
DISPLAY_FORCE_FULL_REPAINT="$DISPLAY_FORCE_FULL_REPAINT" \
ENABLE_AUDIO="$ENABLE_AUDIO" \
AUDIO_DEVICE="$AUDIO_DEVICE" \
AUDIO_CARD="$AUDIO_CARD" \
AUDIO_VOLUME="$AUDIO_VOLUME" \
AUDIO_TIMEOUT="$AUDIO_TIMEOUT" \
AUDIO_ESPEAK_VOICE="$AUDIO_ESPEAK_VOICE" \
AUDIO_ESPEAK_SPEED="$AUDIO_ESPEAK_SPEED" \
AUDIO_STARTUP_TEXT="$AUDIO_STARTUP_TEXT" \
AUDIO_EXPIRE_SEC="$AUDIO_EXPIRE_SEC" \
AUDIO_WAV_GAIN="$AUDIO_WAV_GAIN" \
AUDIO_CAPTION_DELAY_SEC="$AUDIO_CAPTION_DELAY_SEC" \
AUDIO_PROMPT_MANIFEST="$AUDIO_PROMPT_MANIFEST" \
KMS_DEVICE="$KMS_DEVICE" \
KMS_HELPER="$KMS_HELPER" \
KMS_WIDTH="$KMS_WIDTH" \
KMS_HEIGHT="$KMS_HEIGHT" \
KMS_SCALE="$KMS_SCALE" \
ANNOTATION_SOURCE="$ANNOTATION_SOURCE" \
bash board_deploy/k1_muse_pro/run_k1_three_model_camera_smoke.sh "${ARGS[@]}"
status=$?
set -e
exit "$status"
