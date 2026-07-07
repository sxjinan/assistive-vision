#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/home/sx/assistive_vision_dual_model_app}"
USB_CAMERA_DEVICE="${USB_CAMERA_DEVICE:-/dev/video20}"
CAMERA_WIDTH="${CAMERA_WIDTH:-800}"
CAMERA_HEIGHT="${CAMERA_HEIGHT:-480}"
CAMERA_FPS="${CAMERA_FPS:-25}"
CAMERA_PIXEL_FORMAT="${CAMERA_PIXEL_FORMAT:-YUY2}"
DISPLAY_WIDTH="${DISPLAY_WIDTH:-800}"
DISPLAY_HEIGHT="${DISPLAY_HEIGHT:-480}"
DISPLAY_EVERY="${DISPLAY_EVERY:-2}"
FULLSCREEN="${FULLSCREEN:-1}"
STATUS_BAR="${STATUS_BAR:-0}"
SMOOTH_SCALE="${SMOOTH_SCALE:-0}"
EXPOSURE="${EXPOSURE:-100}"
BRIGHTNESS="${BRIGHTNESS:-0}"
CONTRAST="${CONTRAST:-6}"
GAMMA="${GAMMA:-100}"
BACKLIGHT_COMPENSATION="${BACKLIGHT_COMPENSATION:-0}"

cd "$APP_DIR"

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DISPLAY="${DISPLAY:-:0}"
if [[ -z "${XAUTHORITY:-}" ]]; then
  for auth_file in "$XDG_RUNTIME_DIR"/gdm/Xauthority "$XDG_RUNTIME_DIR"/.mutter-Xwaylandauth.* "$HOME"/.Xauthority; do
    if [[ -f "$auth_file" ]]; then
      export XAUTHORITY="$auth_file"
      break
    fi
  done
fi
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export QT_X11_NO_MITSHM="${QT_X11_NO_MITSHM:-1}"

ARGS=(
  --device "$USB_CAMERA_DEVICE"
  --width "$CAMERA_WIDTH"
  --height "$CAMERA_HEIGHT"
  --fps "$CAMERA_FPS"
  --pixel-format "$CAMERA_PIXEL_FORMAT"
  --display-width "$DISPLAY_WIDTH"
  --display-height "$DISPLAY_HEIGHT"
  --display-every "$DISPLAY_EVERY"
  --exposure "$EXPOSURE"
  --brightness "$BRIGHTNESS"
  --contrast "$CONTRAST"
  --gamma "$GAMMA"
  --backlight-compensation "$BACKLIGHT_COMPENSATION"
)

if [[ "$FULLSCREEN" != "0" ]]; then
  ARGS+=(--fullscreen)
fi
if [[ "$STATUS_BAR" != "0" ]]; then
  ARGS+=(--status-bar)
fi
if [[ "$SMOOTH_SCALE" != "0" ]]; then
  ARGS+=(--smooth-scale)
fi

exec python3 tools/qt_usb_camera_preview.py "${ARGS[@]}" "$@"
