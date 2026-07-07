#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/home/sx/assistive_vision_dual_model_app}"
RESTORE_GDM="${RESTORE_GDM:-1}"
KMS_SOURCE="${KMS_SOURCE:-$APP_DIR/board_deploy/k1_muse_pro/kms_display_raw.c}"
KMS_HELPER="${KMS_HELPER:-$APP_DIR/board_deploy/k1_muse_pro/kms_display_raw}"

restore_gdm() {
  if [[ "$RESTORE_GDM" != "0" ]]; then
    sudo -n /bin/systemctl start gdm >/dev/null 2>&1 || true
  fi
}
trap restore_gdm EXIT INT TERM

if [[ ! -x "$KMS_HELPER" || "$KMS_SOURCE" -nt "$KMS_HELPER" ]]; then
  gcc -Wall -O2 -I/usr/include/drm -o "$KMS_HELPER" "$KMS_SOURCE"
fi

sudo -n /bin/systemctl stop gdm
printf 0 | sudo -n /usr/bin/tee /sys/class/graphics/fb0/blank >/dev/null 2>&1 || true

cd "$APP_DIR"
MAX_FRAMES="${MAX_FRAMES:-0}" \
DISPLAY_BACKEND="${DISPLAY_BACKEND:-kms}" \
KMS_HELPER="$KMS_HELPER" \
OUT_DIR="${OUT_DIR:-outputs/k1_camera_kiosk}" \
bash board_deploy/k1_muse_pro/run_k1_camera_smoke.sh "$@"
