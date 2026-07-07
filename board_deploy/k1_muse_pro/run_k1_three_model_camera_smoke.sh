#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/home/sx/assistive_vision_dual_model_app}"
CONFIG_PATH="${CONFIG_PATH:-config/dual_model_fusion_k1_muse_pro.yaml}"
OUT_DIR="${OUT_DIR:-outputs/k1_camera_three_model_scheduler_smoke}"
USB_CAMERA_DEVICE="${USB_CAMERA_DEVICE:-/dev/video20}"
CAMERA_WIDTH="${CAMERA_WIDTH:-640}"
CAMERA_HEIGHT="${CAMERA_HEIGHT:-480}"
CAMERA_FPS="${CAMERA_FPS:-30}"
CAMERA_PIXEL_FORMAT="${CAMERA_PIXEL_FORMAT:-MJPG}"
CAMERA_WARMUP_READS="${CAMERA_WARMUP_READS:-2}"
MAX_FRAMES="${MAX_FRAMES:-8}"
ANNOTATION_SOURCE="${ANNOTATION_SOURCE:-detections}"
GST_PIPELINE="${GST_PIPELINE:-}"
ENABLE_DISPLAY="${ENABLE_DISPLAY:-1}"
DISPLAY_BACKEND="${DISPLAY_BACKEND:-gst}"
DISPLAY_PLATFORM="${DISPLAY_PLATFORM:-auto}"
DISPLAY_FULLSCREEN="${DISPLAY_FULLSCREEN:-0}"
DISPLAY_WINDOW_WIDTH="${DISPLAY_WINDOW_WIDTH:-800}"
DISPLAY_WINDOW_HEIGHT="${DISPLAY_WINDOW_HEIGHT:-480}"
DISPLAY_GAIN="${DISPLAY_GAIN:-1.0}"
DISPLAY_BETA="${DISPLAY_BETA:-0}"
DISPLAY_DEBUG_OVERLAY="${DISPLAY_DEBUG_OVERLAY:-0}"
DISPLAY_FORCE_FULL_REPAINT="${DISPLAY_FORCE_FULL_REPAINT:-1}"
DISPLAY_MAX_ROAD_BOX_AREA_RATIO="${DISPLAY_MAX_ROAD_BOX_AREA_RATIO:-}"
DISPLAY_GST_SINK="${DISPLAY_GST_SINK:-auto}"
DISPLAY_GST_PIPELINE="${DISPLAY_GST_PIPELINE:-}"
DISPLAY_GST_SCALE="${DISPLAY_GST_SCALE:-stretch}"
FRAMEBUFFER_DEVICE="${FRAMEBUFFER_DEVICE:-/dev/fb0}"
FRAMEBUFFER_SCALE="${FRAMEBUFFER_SCALE:-fit}"
KMS_DEVICE="${KMS_DEVICE:-/dev/dri/card1}"
KMS_HELPER="${KMS_HELPER:-board_deploy/k1_muse_pro/kms_display_raw}"
KMS_WIDTH="${KMS_WIDTH:-800}"
KMS_HEIGHT="${KMS_HEIGHT:-480}"
KMS_SCALE="${KMS_SCALE:-stretch}"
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

cd "$APP_DIR"

CAMERA_ARGS=(
  --camera-width "$CAMERA_WIDTH"
  --camera-height "$CAMERA_HEIGHT"
  --camera-warmup-reads "$CAMERA_WARMUP_READS"
)
if [[ -n "$GST_PIPELINE" ]]; then
  CAMERA_ARGS+=(--gst-pipeline "$GST_PIPELINE")
else
  CAMERA_ARGS+=(
    --camera-device "$USB_CAMERA_DEVICE"
    --camera-fps "$CAMERA_FPS"
    --camera-pixel-format "$CAMERA_PIXEL_FORMAT"
  )
fi

DISPLAY_ARGS=()
if [[ "$ENABLE_DISPLAY" != "0" ]]; then
  if [[ "$DISPLAY_BACKEND" == "window" || "$DISPLAY_BACKEND" == "gst" || "$DISPLAY_BACKEND" == "gstreamer" ]]; then
    export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
    if [[ "$DISPLAY_PLATFORM" == "auto" ]]; then
      if [[ "${XDG_SESSION_TYPE:-}" == "wayland" || -n "${WAYLAND_DISPLAY:-}" || -S "$XDG_RUNTIME_DIR/wayland-0" ]]; then
        DISPLAY_PLATFORM="wayland"
      else
        DISPLAY_PLATFORM="xcb"
      fi
    fi
    if [[ "$DISPLAY_PLATFORM" == "wayland" ]]; then
      export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}"
      export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-wayland}"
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
    fi
    if [[ "$DISPLAY_BACKEND" == "gst" || "$DISPLAY_BACKEND" == "gstreamer" ]]; then
      if [[ "$DISPLAY_GST_SINK" == "auto" ]]; then
        if [[ "$DISPLAY_PLATFORM" == "wayland" ]]; then
          DISPLAY_GST_SINK="waylandsink"
        else
          DISPLAY_GST_SINK="ximagesink handle-events=false"
        fi
      fi
    fi
  fi
  if [[ "$DISPLAY_BACKEND" == "window" ]]; then
    DISPLAY_ARGS=(
      --display
      --display-backend "$DISPLAY_BACKEND"
      --display-window-width "$DISPLAY_WINDOW_WIDTH"
      --display-window-height "$DISPLAY_WINDOW_HEIGHT"
      --display-gain "$DISPLAY_GAIN"
      --display-beta "$DISPLAY_BETA"
    )
    if [[ "$DISPLAY_FULLSCREEN" != "0" ]]; then
      DISPLAY_ARGS+=(--display-fullscreen)
    fi
  elif [[ "$DISPLAY_BACKEND" == "gst" || "$DISPLAY_BACKEND" == "gstreamer" ]]; then
    DISPLAY_ARGS=(
      --display
      --display-backend "$DISPLAY_BACKEND"
      --display-window-width "$DISPLAY_WINDOW_WIDTH"
      --display-window-height "$DISPLAY_WINDOW_HEIGHT"
      --display-gain "$DISPLAY_GAIN"
      --display-beta "$DISPLAY_BETA"
      --display-gst-sink "$DISPLAY_GST_SINK"
      --display-gst-scale "$DISPLAY_GST_SCALE"
    )
    if [[ -n "$DISPLAY_GST_PIPELINE" ]]; then
      DISPLAY_ARGS+=(--display-gst-pipeline "$DISPLAY_GST_PIPELINE")
    fi
  elif [[ "$DISPLAY_BACKEND" == "kms" ]]; then
    DISPLAY_ARGS=(
      --display
      --display-backend "$DISPLAY_BACKEND"
      --display-gain "$DISPLAY_GAIN"
      --display-beta "$DISPLAY_BETA"
      --kms-device "$KMS_DEVICE"
      --kms-helper "$KMS_HELPER"
      --kms-width "$KMS_WIDTH"
      --kms-height "$KMS_HEIGHT"
      --kms-scale "$KMS_SCALE"
    )
  else
    DISPLAY_ARGS=(
      --display
      --display-backend "$DISPLAY_BACKEND"
      --display-gain "$DISPLAY_GAIN"
      --display-beta "$DISPLAY_BETA"
      --framebuffer-device "$FRAMEBUFFER_DEVICE"
      --framebuffer-scale "$FRAMEBUFFER_SCALE"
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
  if [[ -n "$DISPLAY_MAX_ROAD_BOX_AREA_RATIO" ]]; then
    DISPLAY_ARGS+=(--display-max-road-box-area-ratio "$DISPLAY_MAX_ROAD_BOX_AREA_RATIO")
  fi
fi

MAX_FRAME_ARGS=()
if [[ "$MAX_FRAMES" != "0" ]]; then
  MAX_FRAME_ARGS=(--max-frames "$MAX_FRAMES")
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

exec python3 app_dual_model.py \
  --config "$CONFIG_PATH" \
  --output-dir "$OUT_DIR" \
  --camera \
  "${CAMERA_ARGS[@]}" \
  "${DISPLAY_ARGS[@]}" \
  "${AUDIO_ARGS[@]}" \
  --annotation-source "$ANNOTATION_SOURCE" \
  "${MAX_FRAME_ARGS[@]}" \
  --quiet-frames \
  "$@"
