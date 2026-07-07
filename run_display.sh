#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${APP_DIR:-}" ]]; then
  APP_ROOT="$APP_DIR"
elif [[ -f "$SCRIPT_DIR/app_dual_model.py" ]]; then
  APP_ROOT="$SCRIPT_DIR"
else
  APP_ROOT="/home/sx/assistive_vision_dual_model_app"
fi

MODE="${1:-auto}"
if [[ $# -gt 0 ]]; then
  shift
fi

ENABLE_DISPLAY_DEFAULT="1"
DISPLAY_BACKEND_DEFAULT="gst"
DISPLAY_PLATFORM_DEFAULT="auto"
DISPLAY_GST_SINK_DEFAULT="auto"
DISPLAY_DEBUG_OVERLAY_DEFAULT="0"
DISPLAY_FULLSCREEN_DEFAULT="0"

case "$MODE" in
  auto|gst|gstreamer)
    DISPLAY_BACKEND_DEFAULT="gst"
    DISPLAY_PLATFORM_DEFAULT="auto"
    DISPLAY_GST_SINK_DEFAULT="auto"
    ;;
  x11|xcb)
    DISPLAY_BACKEND_DEFAULT="gst"
    DISPLAY_PLATFORM_DEFAULT="xcb"
    DISPLAY_GST_SINK_DEFAULT="ximagesink handle-events=false"
    ;;
  window|win)
    DISPLAY_BACKEND_DEFAULT="window"
    DISPLAY_PLATFORM_DEFAULT="xcb"
    ;;
  wayland)
    DISPLAY_BACKEND_DEFAULT="gst"
    DISPLAY_PLATFORM_DEFAULT="wayland"
    DISPLAY_GST_SINK_DEFAULT="waylandsink"
    ;;
  fb|framebuffer)
    DISPLAY_BACKEND_DEFAULT="framebuffer"
    ;;
  kms)
    DISPLAY_BACKEND_DEFAULT="kms"
    ;;
  debug)
    DISPLAY_BACKEND_DEFAULT="gst"
    DISPLAY_PLATFORM_DEFAULT="auto"
    DISPLAY_GST_SINK_DEFAULT="auto"
    DISPLAY_DEBUG_OVERLAY_DEFAULT="1"
    ;;
  headless)
    ENABLE_DISPLAY_DEFAULT="0"
    ;;
  help|-h|--help)
    cat <<'EOF'
Usage:
  ~/run_display.sh              Auto-select Wayland or X11 GStreamer display.
  ~/run_display.sh wayland      Run GStreamer waylandsink display.
  ~/run_display.sh x11          Run GStreamer ximagesink display.
  ~/run_display.sh debug        Run live display with redraw border.
  ~/run_display.sh window       Run explicit OpenCV window display.
  ~/run_display.sh headless     Run without screen display.

Useful overrides:
  MAX_FRAMES=100 ~/run_display.sh
  DISPLAY_GST_SINK=waylandsink ~/run_display.sh
  SAVE_VIDEO=0 ~/run_display.sh
EOF
    exit 0
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    echo "run: ~/run_display.sh help" >&2
    exit 2
    ;;
esac

if [[ "$DISPLAY_BACKEND_DEFAULT" == "gst" || "$DISPLAY_BACKEND_DEFAULT" == "gstreamer" ]]; then
  RUNTIME_DIR_PROBE="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  if [[ "$DISPLAY_PLATFORM_DEFAULT" == "auto" ]]; then
    if [[ "${XDG_SESSION_TYPE:-}" == "wayland" || -n "${WAYLAND_DISPLAY:-}" || -S "$RUNTIME_DIR_PROBE/wayland-0" ]]; then
      DISPLAY_PLATFORM_DEFAULT="wayland"
    else
      DISPLAY_PLATFORM_DEFAULT="xcb"
    fi
  fi
  if [[ "$DISPLAY_GST_SINK_DEFAULT" == "auto" ]]; then
    if [[ "$DISPLAY_PLATFORM_DEFAULT" == "wayland" ]]; then
      DISPLAY_GST_SINK_DEFAULT="waylandsink"
    else
      DISPLAY_GST_SINK_DEFAULT="ximagesink handle-events=false"
    fi
  fi
fi

cd "$APP_ROOT"

export OUT_DIR="${OUT_DIR:-outputs/k1_detection_${MODE}_$(date +%Y%m%d_%H%M%S)}"
export MAX_FRAMES="${MAX_FRAMES:-0}"
export ENABLE_DISPLAY="${ENABLE_DISPLAY:-$ENABLE_DISPLAY_DEFAULT}"
export DISPLAY_BACKEND="${DISPLAY_BACKEND:-$DISPLAY_BACKEND_DEFAULT}"
export DISPLAY_PLATFORM="${DISPLAY_PLATFORM:-$DISPLAY_PLATFORM_DEFAULT}"
export DISPLAY_GST_SINK="${DISPLAY_GST_SINK:-$DISPLAY_GST_SINK_DEFAULT}"
export DISPLAY_GST_SCALE="${DISPLAY_GST_SCALE:-stretch}"
export DISPLAY_FULLSCREEN="${DISPLAY_FULLSCREEN:-$DISPLAY_FULLSCREEN_DEFAULT}"
export DISPLAY_WINDOW_WIDTH="${DISPLAY_WINDOW_WIDTH:-800}"
export DISPLAY_WINDOW_HEIGHT="${DISPLAY_WINDOW_HEIGHT:-480}"
export DISPLAY_GAIN="${DISPLAY_GAIN:-1.0}"
export DISPLAY_BETA="${DISPLAY_BETA:-0}"
export DISPLAY_DEBUG_OVERLAY="${DISPLAY_DEBUG_OVERLAY:-$DISPLAY_DEBUG_OVERLAY_DEFAULT}"
export DISPLAY_FORCE_FULL_REPAINT="${DISPLAY_FORCE_FULL_REPAINT:-1}"
export ANNOTATION_SOURCE="${ANNOTATION_SOURCE:-detections}"

echo "[run_display] app=$APP_ROOT"
echo "[run_display] mode=$MODE backend=$DISPLAY_BACKEND platform=$DISPLAY_PLATFORM sink=$DISPLAY_GST_SINK out=$OUT_DIR"
echo "[run_display] stop with Ctrl+C"

ARGS=()
if [[ "${SAVE_VIDEO:-1}" != "0" ]]; then
  ARGS+=(--save-annotated-video)
fi
ARGS+=("$@")

exec bash board_deploy/k1_muse_pro/run_k1_three_model_camera_smoke.sh "${ARGS[@]}"
