#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_ROOT="${MODEL_ROOT:-/home/sx/assistive_vision_k1_models}"
RUNTIME_ROOT="${RUNTIME_ROOT:-/home/sx/assistive_vision_k1_runtime}"

mkdir -p \
  "$MODEL_ROOT/quant/traffic_crosswalk" \
  "$MODEL_ROOT/quant/obstacle_yolo" \
  "$MODEL_ROOT/road_segformer" \
  "$RUNTIME_ROOT/labels" \
  "$RUNTIME_ROOT/src"

cp -f "$APP_DIR/board_deploy/k1_muse_pro/quant/traffic_crosswalk/traffic_crosswalk_int8.onnx" \
  "$MODEL_ROOT/quant/traffic_crosswalk/traffic_crosswalk_int8.onnx"
cp -f "$APP_DIR/board_deploy/k1_muse_pro/quant/obstacle_yolo/obstacle_yolo_int8.onnx" \
  "$MODEL_ROOT/quant/obstacle_yolo/obstacle_yolo_int8.onnx"
cp -f "$APP_DIR/board_deploy/k1_muse_pro/models/traffic_crosswalk/labels.txt" \
  "$RUNTIME_ROOT/labels/traffic_crosswalk.txt"
cp -f "$APP_DIR/board_deploy/k1_muse_pro/models/obstacle_yolo/labels.txt" \
  "$RUNTIME_ROOT/labels/obstacle_yolo.txt"
cp -a "$APP_DIR/board_deploy/k1_muse_pro/models/road_segformer/." \
  "$MODEL_ROOT/road_segformer/"
cp -f "$APP_DIR/tools/k1_runtime/CMakeLists.txt" "$RUNTIME_ROOT/src/CMakeLists.txt"
cp -f "$APP_DIR/tools/k1_runtime/k1_yolo_int8_worker.cpp" "$RUNTIME_ROOT/src/k1_yolo_int8_worker.cpp"

chmod +x "$APP_DIR"/*.sh "$APP_DIR"/board_deploy/k1_muse_pro/*.sh

if command -v cmake >/dev/null 2>&1; then
  cmake -S "$RUNTIME_ROOT/src" -B "$RUNTIME_ROOT/src/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$RUNTIME_ROOT/src/build" -j"$(nproc)"
else
  echo "[setup] cmake not found; install cmake or build $RUNTIME_ROOT/src manually." >&2
fi

echo "[setup] model root: $MODEL_ROOT"
echo "[setup] runtime root: $RUNTIME_ROOT"
echo "[setup] app dir: $APP_DIR"
