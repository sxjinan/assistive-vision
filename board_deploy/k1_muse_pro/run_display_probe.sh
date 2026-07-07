#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/home/sx/assistive_vision_dual_model_app}"
MODE="${1:-auto}"
if [[ $# -gt 0 ]]; then
  shift
fi

WIDTH="${WIDTH:-800}"
HEIGHT="${HEIGHT:-480}"
FPS="${FPS:-30}"
DURATION_SEC="${DURATION_SEC:-15}"
SOURCE="${SOURCE:-pattern}"
USB_CAMERA_DEVICE="${USB_CAMERA_DEVICE:-/dev/video20}"
CAMERA_WIDTH="${CAMERA_WIDTH:-640}"
CAMERA_HEIGHT="${CAMERA_HEIGHT:-480}"
CAMERA_FPS="${CAMERA_FPS:-30}"
CAMERA_PIXEL_FORMAT="${CAMERA_PIXEL_FORMAT:-MJPG}"
CAMERA_WARMUP_READS="${CAMERA_WARMUP_READS:-2}"
KMS_DEVICE="${KMS_DEVICE:-/dev/dri/card1}"
KMS_HELPER="${KMS_HELPER:-board_deploy/k1_muse_pro/kms_display_raw}"
FRAMEBUFFER_DEVICE="${FRAMEBUFFER_DEVICE:-/dev/fb0}"
DISPLAY_PLATFORM="${DISPLAY_PLATFORM:-auto}"
DISPLAY_GST_SINK="${DISPLAY_GST_SINK:-auto}"

usage() {
  cat <<'EOF'
Usage:
  ~/display_probe.sh              Auto-select X11 or Wayland GStreamer probe.
  ~/display_probe.sh x11          Test X11 ximagesink probe.
  ~/display_probe.sh wayland      Test Wayland waylandsink probe.
  ~/display_probe.sh kms          Test direct KMS/DRM probe.
  ~/display_probe.sh fb           Test /dev/fb0 framebuffer probe.
  ~/display_probe.sh none         Run generator without screen output.
  ~/display_probe.sh camera-x11   Test USB camera to X11 without models.
  ~/display_probe.sh camera-fb    Test USB camera to framebuffer without models.

Useful overrides:
  DURATION_SEC=30 ~/display_probe.sh x11
  DURATION_SEC=30 ~/display_probe.sh camera-x11
  FPS=10 ~/display_probe.sh kms
  DISPLAY_GST_SINK='ximagesink handle-events=false' ~/display_probe.sh x11
EOF
}

case "$MODE" in
  help|-h|--help)
    usage
    exit 0
    ;;
  auto|gst|x11|xcb|wayland|kms|fb|framebuffer|none|camera|usb|camera-x11|usb-x11|camera-fb|usb-fb|camera-kms|usb-kms)
    ;;
  *)
    echo "unknown display probe mode: $MODE" >&2
    usage >&2
    exit 2
    ;;
esac

cd "$APP_DIR"

if pgrep -f 'app_dual_model.py' >/dev/null 2>&1; then
  echo "[display_probe] warning: app_dual_model.py is still running; stop it first if it occupies the screen." >&2
fi

BACKEND="$MODE"
case "$MODE" in
  camera|usb)
    SOURCE="usb"
    BACKEND="auto"
    ;;
  camera-x11|usb-x11)
    SOURCE="usb"
    BACKEND="x11"
    ;;
  camera-fb|usb-fb)
    SOURCE="usb"
    BACKEND="fb"
    ;;
  camera-kms|usb-kms)
    SOURCE="usb"
    BACKEND="kms"
    ;;
esac

if [[ "$BACKEND" == "gst" ]]; then
  BACKEND="auto"
elif [[ "$BACKEND" == "xcb" ]]; then
  BACKEND="x11"
fi

if [[ "$BACKEND" == "auto" || "$BACKEND" == "x11" || "$BACKEND" == "wayland" ]]; then
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  if [[ "$BACKEND" == "auto" ]]; then
    if [[ "$DISPLAY_PLATFORM" == "wayland" || "${XDG_SESSION_TYPE:-}" == "wayland" || -n "${WAYLAND_DISPLAY:-}" || -S "$XDG_RUNTIME_DIR/wayland-0" ]]; then
      BACKEND="wayland"
    else
      BACKEND="x11"
    fi
  fi
  if [[ "$BACKEND" == "wayland" ]]; then
    export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}"
    export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-wayland}"
    if [[ "$DISPLAY_GST_SINK" == "auto" ]]; then
      DISPLAY_GST_SINK="waylandsink fullscreen=true sync=false"
    fi
  else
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
    if [[ "$DISPLAY_GST_SINK" == "auto" ]]; then
      DISPLAY_GST_SINK="ximagesink handle-events=false force-aspect-ratio=false sync=false"
    fi
  fi
fi

ARGS=(
  --source "$SOURCE"
  --backend "$BACKEND"
  --width "$WIDTH"
  --height "$HEIGHT"
  --fps "$FPS"
  --duration-sec "$DURATION_SEC"
  --camera-device "$USB_CAMERA_DEVICE"
  --camera-width "$CAMERA_WIDTH"
  --camera-height "$CAMERA_HEIGHT"
  --camera-fps "$CAMERA_FPS"
  --camera-pixel-format "$CAMERA_PIXEL_FORMAT"
  --camera-warmup-reads "$CAMERA_WARMUP_READS"
  --kms-device "$KMS_DEVICE"
  --kms-helper "$KMS_HELPER"
  --framebuffer-device "$FRAMEBUFFER_DEVICE"
  --label "${SOURCE}-${BACKEND}"
)

if [[ "$BACKEND" == "x11" || "$BACKEND" == "wayland" || "$BACKEND" == "auto" ]]; then
  ARGS+=(--sink "$DISPLAY_GST_SINK")
fi

echo "[display_probe] app=$APP_DIR"
echo "[display_probe] source=$SOURCE backend=$BACKEND size=${WIDTH}x${HEIGHT} fps=$FPS duration=${DURATION_SEC}s"
if [[ "$SOURCE" == "usb" ]]; then
  echo "[display_probe] camera=$USB_CAMERA_DEVICE ${CAMERA_WIDTH}x${CAMERA_HEIGHT}@${CAMERA_FPS} ${CAMERA_PIXEL_FORMAT}"
fi
if [[ "${DISPLAY_GST_SINK:-}" != "auto" ]]; then
  echo "[display_probe] gst_sink=$DISPLAY_GST_SINK"
fi

exec python3 tools/k1_display_probe.py "${ARGS[@]}" "$@"
