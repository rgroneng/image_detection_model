# AXIS P3278-LV ACAP Application (`pool_snow_ice`)

Native C ACAP v12/v13 application running on the **AXIS P3278-LV** (`aarch64`, **ARTPEC-9** SoC) using **Larod** (`a9-dlpu-tflite` + `cpu-proc`), **VDO**, **AXParameter**, and **AXEvent**.

## How It Works on Camera

1. Opens a VDO video stream (`640x360` or native sensor aspect ratio in NV12) on the primary sensor channel.
2. Uses `cpu-proc` (libyuv ARM NEON) to crop the configured **Pool ROI** (`RoiX`, `RoiY`, `RoiW`, `RoiH` in `%`) into an `N x N` grid (`GridSize` 1–4) of even-aligned `224x224` RGB tiles.
3. Runs INT8/UINT8 inference for each tile directly on the ARTPEC-9 DLPU (`a9-dlpu-tflite`).
4. Decodes per-tile probabilities (`clear_water`, `ice`, `snow`), computes ice/snow pool coverage %, applies temporal hysteresis (`AlertConfirmFrames` / `ClearConfirmFrames`), and publishes stateful ONVIF/Axis events:
   - `tnsaxis:CameraApplicationPlatform/PoolSnowIceDetector/SnowOrIceDetected` (`active`: `bool`)
   - `tnsaxis:CameraApplicationPlatform/PoolSnowIceDetector/PoolSurfaceStatus` (`surface`, `coverage`, `confidence`)

## Building the `.eap` Package

First place your quantized model (`pool_snow_ice_artpec9.tflite` and `model_meta.txt`) into `acap/model/`, then run:

```bash
docker build --platform=linux/amd64 \
  --build-arg ARCH=aarch64 \
  --build-arg CHIP=artpec9 \
  --build-arg VERSION=12.11.0 \
  --build-arg UBUNTU_VERSION=24.04 \
  -t pool-snow-ice-acap:artpec9 acap

mkdir -p acap/build
cid=$(docker create --platform=linux/amd64 pool-snow-ice-acap:artpec9)
docker cp "$cid:/opt/app/." acap/build/
docker rm "$cid"
ls -lh acap/build/*.eap
```

For AXIS OS 13 SDK builds, pass `--build-arg VERSION=13.0.0 --build-arg UBUNTU_VERSION=26.04`.

## Installing & Configuring on the AXIS P3278-LV

1. **Developer Mode (for unsigned builds)**:
   In the camera web UI go to **Apps -> Developer mode** and enable unsigned ACAP installation (for production distribution, sign via the Axis Developer Portal with your own `vendorId`).
2. **Upload & Start**:
   Upload the `.eap` via **Apps -> Add app** in the camera web UI, or via `tools/deploy_and_test.sh`.
3. **Calibrate Pool ROI**:
   Set `RoiX`, `RoiY`, `RoiW`, `RoiH` (and `GridSize`) in the app's **Settings** dialog or with `tools/configure_camera_params.py` so the grid tightly covers the pool water surface and excludes the surrounding patio/deck.
4. **Create an Action Rule**:
   Go to **System -> Events -> Rules -> Add rule**:
   - **Condition**: `Application -> Pool Snow & Ice Detector -> Snow or Ice Detected` (`Snow or Ice Active = Yes`)
   - **Action**: Trigger **I/O output port** (e.g., pool heater/circulation relay), **Record video**, **Send HTTP/MQTT notification**, or **Send email**.
