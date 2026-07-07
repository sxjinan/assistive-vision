#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/home/sx/assistive_vision_dual_model_app}"
CSI_CAMERA_JSON="${CSI_CAMERA_JSON:-/usr/share/camera_json/csi3_camera_auto.json}"
CSI_SOURCE_WIDTH="${CSI_SOURCE_WIDTH:-1920}"
CSI_SOURCE_HEIGHT="${CSI_SOURCE_HEIGHT:-1080}"
CSI_SOURCE_FPS="${CSI_SOURCE_FPS:-30}"
CSI_OUTPUT_FPS="${CSI_OUTPUT_FPS:-5}"
CSI_DROP_FRAMES="${CSI_DROP_FRAMES:-3}"
CSI_NUM_CAPTURE_BUFFERS="${CSI_NUM_CAPTURE_BUFFERS:-3}"
CSI_TIMEOUT_MS="${CSI_TIMEOUT_MS:-1000}"
DISPLAY_WIDTH="${DISPLAY_WIDTH:-800}"
DISPLAY_HEIGHT="${DISPLAY_HEIGHT:-480}"
KMS_DEVICE="${KMS_DEVICE:-/dev/dri/card1}"
KMS_HELPER="${KMS_HELPER:-board_deploy/k1_muse_pro/kms_display_raw}"
KMS_HELPER_SOURCE="${KMS_HELPER_SOURCE:-board_deploy/k1_muse_pro/kms_display_raw.c}"
MAX_FRAMES="${MAX_FRAMES:-0}"
PRINT_FPS="${PRINT_FPS:-1}"
NO_DISPLAY="${NO_DISPLAY:-0}"
WATCHDOG="${WATCHDOG:-1}"
RESTART_TIMEOUT_SEC="${RESTART_TIMEOUT_SEC:-2.5}"
RESTART_DELAY_SEC="${RESTART_DELAY_SEC:-2}"
LOG_DIR="${LOG_DIR:-outputs/csi_kms_preview}"
LOG_FILE="${LOG_FILE:-}"
STOP_GDM="${STOP_GDM:-1}"
RESTORE_GDM="${RESTORE_GDM:-1}"
GDM_SERVICE="${GDM_SERVICE:-gdm}"

cd "$APP_DIR"

mkdir -p "$LOG_DIR"
if [[ -z "$LOG_FILE" ]]; then
  LOG_FILE="$LOG_DIR/preview_$(date +%Y%m%d_%H%M%S).log"
fi
echo "[INFO] log file: $APP_DIR/$LOG_FILE" >&2

stopped_gdm=0
cleanup() {
  local status=$?
  if [[ "$stopped_gdm" == "1" && "$RESTORE_GDM" != "0" ]]; then
    sudo /bin/systemctl start "$GDM_SERVICE" || true
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ ! -x "$KMS_HELPER" || "$KMS_HELPER_SOURCE" -nt "$KMS_HELPER" ]]; then
  gcc -Wall -O2 -I/usr/include/drm -o "$KMS_HELPER" "$KMS_HELPER_SOURCE"
fi

if [[ "$STOP_GDM" != "0" ]]; then
  if systemctl is-active --quiet "$GDM_SERVICE"; then
    echo "[INFO] stopping $GDM_SERVICE to take DRM/KMS control" >&2
    sudo /bin/systemctl stop "$GDM_SERVICE"
    stopped_gdm=1
    sleep 1
  fi
fi

ARGS=(
  --camera-json "$CSI_CAMERA_JSON"
  --source-width "$CSI_SOURCE_WIDTH"
  --source-height "$CSI_SOURCE_HEIGHT"
  --source-fps "$CSI_SOURCE_FPS"
  --output-fps "$CSI_OUTPUT_FPS"
  --drop-frames "$CSI_DROP_FRAMES"
  --num-capture-buffers "$CSI_NUM_CAPTURE_BUFFERS"
  --source-timeout-ms "$CSI_TIMEOUT_MS"
  --display-width "$DISPLAY_WIDTH"
  --display-height "$DISPLAY_HEIGHT"
  --kms-device "$KMS_DEVICE"
  --kms-helper "$KMS_HELPER"
)

if [[ "$MAX_FRAMES" != "0" ]]; then
  ARGS+=(--max-frames "$MAX_FRAMES")
fi
if [[ "$PRINT_FPS" != "0" ]]; then
  ARGS+=(--print-fps)
fi
if [[ "$NO_DISPLAY" != "0" ]]; then
  ARGS+=(--no-display)
fi
if [[ "$WATCHDOG" != "0" ]]; then
  ARGS+=(
    --watchdog
    --restart-timeout-sec "$RESTART_TIMEOUT_SEC"
    --restart-delay-sec "$RESTART_DELAY_SEC"
  )
fi

set +e
PYTHONUNBUFFERED=1 python3 tools/csi_kms_preview.py "${ARGS[@]}" "$@" 2>&1 | tee -a "$LOG_FILE"
status=${PIPESTATUS[0]}
set -e
exit "$status"
