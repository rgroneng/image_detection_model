#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Deploy or benchmark the pool snow/ice model and ACAP on an AXIS P3278-LV.

Usage:
  deploy_and_test.sh install-eap <CAMERA_IP> <USER> <PASS> <PATH_TO_EAP>
  deploy_and_test.sh benchmark-tflite <CAMERA_IP> <SSH_USER> <PATH_TO_TFLITE>
EOF
}

if [ "$#" -lt 1 ]; then
  usage
  exit 1
fi

MODE="$1"
shift

case "$MODE" in
  install-eap)
    if [ "$#" -ne 4 ]; then
      usage
      exit 1
    fi
    CAMERA_IP="$1"
    USER_NAME="$2"
    PASSWORD="$3"
    EAP_PATH="$4"
    if [ ! -f "$EAP_PATH" ]; then
      echo "ERROR: EAP file not found: $EAP_PATH" >&2
      exit 1
    fi
    echo "Uploading $EAP_PATH to http://$CAMERA_IP ..."
    curl -f -sS --anyauth -u "${USER_NAME}:${PASSWORD}" \
      -F "packfil=@${EAP_PATH};type=application/octet-stream" \
      "http://${CAMERA_IP}/axis-cgi/applications/upload.cgi"
    echo ""
    echo "Starting pool_snow_ice on $CAMERA_IP ..."
    curl -f -sS --anyauth -u "${USER_NAME}:${PASSWORD}" \
      "http://${CAMERA_IP}/axis-cgi/applications/control.cgi?action=start&package=pool_snow_ice"
    echo ""
    ;;

  benchmark-tflite)
    if [ "$#" -ne 3 ]; then
      usage
      exit 1
    fi
    CAMERA_IP="$1"
    SSH_USER="$2"
    TFLITE_PATH="$3"
    if [ ! -f "$TFLITE_PATH" ]; then
      echo "ERROR: TFLite file not found: $TFLITE_PATH" >&2
      exit 1
    fi
    REMOTE_TFLITE="/tmp/$(basename "$TFLITE_PATH")"
    scp "$TFLITE_PATH" "${SSH_USER}@${CAMERA_IP}:${REMOTE_TFLITE}"
    ssh "${SSH_USER}@${CAMERA_IP}" \
      "larod-client -g '${REMOTE_TFLITE}' -c a9-dlpu-tflite -i ''"
    ;;

  *)
    usage
    exit 1
    ;;
esac
