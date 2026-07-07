#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/home/sx/assistive_vision_dual_model_app}"
USB_CAMERA_DEVICE="${USB_CAMERA_DEVICE:-/dev/video20}"
CAMERA_WIDTH="${CAMERA_WIDTH:-800}"
CAMERA_HEIGHT="${CAMERA_HEIGHT:-480}"
CAMERA_FPS="${CAMERA_FPS:-25}"
FULLSCREEN="${FULLSCREEN:-1}"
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

if ! python3 -c "from PyQt5.QtMultimedia import QCamera; from PyQt5.QtMultimediaWidgets import QCameraViewfinder" >/dev/null 2>&1; then
  echo "Missing QtMultimedia packages." >&2
  echo "Install from Bianbu official source:" >&2
  echo "  sudo apt install -y python3-pyqt5.qtmultimedia libqt5multimedia5-plugins" >&2
  exit 2
fi

ARGS=(
  --device "$USB_CAMERA_DEVICE"
  --width "$CAMERA_WIDTH"
  --height "$CAMERA_HEIGHT"
  --fps "$CAMERA_FPS"
  --exposure "$EXPOSURE"
  --brightness "$BRIGHTNESS"
  --contrast "$CONTRAST"
  --gamma "$GAMMA"
  --backlight-compensation "$BACKLIGHT_COMPENSATION"
)

if [[ "$FULLSCREEN" != "0" ]]; then
  ARGS+=(--fullscreen)
fi

exec python3 tools/qt_multimedia_camera_preview.py "${ARGS[@]}" "$@"
