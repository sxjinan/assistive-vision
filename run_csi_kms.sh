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

exec bash "$APP_ROOT/board_deploy/k1_muse_pro/run_k1_three_model_csi_kms_kiosk.sh" "$@"
