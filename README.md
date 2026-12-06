# AXIS P3278-LV Pool Snow & Ice Detection (`ARTPEC-9 DLPU`)

End-to-end edge AI solution for detecting **snow** and **ice** on swimming pool water using the **AXIS P3278-LV** camera's onboard **ARTPEC-9 DLPU**.

The repository provides:
1. **Training & Quantization Pipeline (`ml/`)** — Trains a 3-class surface classifier (`clear_water`, `ice`, `snow`) using real Creative Commons photos and synthetic pool scenes (including sun-glare hard negatives and AXIS OptimizedIR night mode), then exports a per-channel `uint8`/`int8` quantized `.tflite` model validated for `a9-dlpu-tflite`.
2. **On-Camera ACAP Application (`acap/`)** — Native C application using **VDO**, **Larod** (`cpu-proc` + `a9-dlpu-tflite`), **AXParameter** (live Pool ROI & sensitivity configuration), and **AXEvent** (native AXIS OS Action Rules to drive relays, alarms, recordings, or webhooks).
3. **Camera Operations Tools (`tools/`)** — VAPIX scripts for capturing site-specific pool tiles, configuring ROI parameters, deploying `.eap` packages, and benchmarking with `larod-client`.
4. **Automated CI & Build Pipeline (`.github/workflows/`)** — Automatically runs tests, trains and quantizes the ARTPEC-9 `.tflite` model, and cross-compiles the `aarch64` `.eap` camera package on GitHub Actions.

---

## Architecture

```mermaid
flowchart LR
    VDO["AXIS P3278-LV VDO Stream (NV12)"] --> PP["Larod cpu-proc (Pool ROI N x N Tile Crop + Scale 224x224 RGB)"]
    PP --> DLPU["Larod a9-dlpu-tflite (ARTPEC-9 DLPU: MobileNetV2 INT8/UINT8)"]
    DLPU --> AGG["Tile Aggregator + Coverage % + Temporal Hysteresis"]
    AGG --> AXE["AXEvent: SnowOrIceDetected + PoolSurfaceStatus"]
    AXE --> RULES["AXIS OS Action Rules (Heater Relay I/O, Recording, MQTT, Email)"]
```

### Why Pool ROI + `N x N` Tiling?
- Snow, frost, and thin ice sheets are continuous textures ("stuff"), not discrete bounding-box objects.
- Cropping **only** the configured Pool ROI (`RoiX`, `RoiY`, `RoiW`, `RoiH` in `%`) prevents snow on surrounding decking or grass from triggering false alarms.
- Splitting the ROI into an `N x N` grid (`GridSize` 1–4) detects localized ice forming in corners, estimates affected pool coverage `%`, and runs at ~2 ms per tile on the ARTPEC-9 DLPU.

---

## Hardware & Software Compatibility

- **Camera**: AXIS P3278-LV (and ARTPEC-9 siblings such as P3278-LVE)
- **SoC / Architecture**: ARTPEC-9 (`aarch64`), Larod device `a9-dlpu-tflite`
- **Firmware**: AXIS OS 12.2+ through 13.x (`schemaVersion: "2.2.0"`, `compatibleOsVersions: [{"max": "13"}]`)
- **Night Mode**: Trained with grayscale OptimizedIR simulation so classification keeps working in B/W IR illumination.

---

## Quickstart: Download Pre-Built `.eap` & `.tflite`

Every push to `main` runs `.github/workflows/train-and-build-acap.yml`, which produces downloadable artifacts in GitHub Actions:

1. Open **Actions -> Train Model & Build ACAP (.eap)** on this repository.
2. Download **`pool-snow-ice-acap-artpec9-eap`**, which contains:
   - `Pool_Snow_Ice_Detector_ARTPEC_9_1_0_0_aarch64.eap` (ready-to-install ACAP package)
   - `pool_snow_ice_artpec9.tflite` (standalone quantized ARTPEC-9 DLPU model)
   - `model_meta.txt` & `model_metadata.json`
   - `labels.txt`, `training_metrics.json`, `validation_report.json`

---

## Local Training & Fine-Tuning on Your Own Pool

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Baseline Dataset + Real Public Photos

```bash
python -m ml.synthetic_pool_data --output-dir data/pool_dataset --per-class 300 --seed 42
python -m ml.fetch_public_images --output-dir data/pool_dataset --max-per-class 30 --best-effort
```

### 3. Capture Site-Specific Images from Your AXIS P3278-LV (Recommended)

Collecting 50–150 real tiles from your own pool across sunny, overcast, glare, night IR, light frost, and snowy conditions dramatically boosts real-world accuracy:

```bash
python -m tools.collect_pool_frames \
  --host 192.168.0.90 --user root --password 'YOUR_PASS' \
  --label clear_water --split train \
  --roi 10,15,80,70 --grid 2 \
  --count 25 --interval 5 \
  --output-dir data/pool_dataset
```

You can also slice local pool photos offline:

```bash
python -m tools.collect_pool_frames \
  --input-image path/to/frozen_pool.jpg \
  --label ice --split train \
  --roi 10,15,80,70 --grid 2 \
  --output-dir data/pool_dataset
```

### 4. Train, Quantize for ARTPEC-9, & Validate

```bash
python -m ml.train \
  --data-dir data/pool_dataset \
  --output-dir build/train \
  --backbone mobilenet_v2 \
  --epochs 8 --fine-tune-epochs 4

python -m ml.quantize_artpec9 \
  --saved-model-dir build/train/saved_model \
  --calibration-source build/train/calibration_manifest.json \
  --output-tflite acap/model/pool_snow_ice_artpec9.tflite \
  --quant-method per_channel \
  --quant-dtype uint8

python -m ml.validate_tflite \
  --tflite acap/model/pool_snow_ice_artpec9.tflite \
  --test-dir data/pool_dataset/test \
  --min-accuracy 0.85
```

Test on any single photo with an annotated tile-grid PNG overlay:

```bash
python -m ml.evaluate_image \
  --tflite acap/model/pool_snow_ice_artpec9.tflite \
  --image path/to/pool_snapshot.jpg \
  --roi 10,15,80,70 --grid 2 \
  --overlay-out build/overlay.png
```

---

## Building & Installing on the AXIS P3278-LV

### Build the `.eap` with Docker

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
```

### Install & Benchmark

```bash
# Enable Developer Mode on the camera for unsigned development builds, then:
./tools/deploy_and_test.sh install-eap 192.168.0.90 root 'YOUR_PASS' acap/build/*.eap

# Or benchmark the standalone .tflite directly on the ARTPEC-9 DLPU over SSH:
./tools/deploy_and_test.sh benchmark-tflite 192.168.0.90 root acap/model/pool_snow_ice_artpec9.tflite
```

### Configure Pool ROI & Sensitivity Live via VAPIX

```bash
python -m tools.configure_camera_params \
  --host 192.168.0.90 --user root --password 'YOUR_PASS' \
  --roi-x 12 --roi-y 18 --roi-w 76 --roi-h 65 \
  --grid-size 2 --conf-threshold 60 --min-coverage 25 \
  --alert-frames 3 --clear-frames 5 --interval-ms 2000
```

| Parameter | Default | Range | Description |
| --- | --- | --- | --- |
| `RoiX`, `RoiY`, `RoiW`, `RoiH` | `10, 15, 80, 70` | `0..95` / `5..100` | Pool bounding box as `%` of video frame |
| `GridSize` | `2` (`2x2` tiles) | `1..4` | Subdivides Pool ROI into `N x N` tiles |
| `ConfidenceThreshold` | `60` | `10..99` | Minimum `%` confidence (`ice + snow`) for a tile to count |
| `MinCoveragePercent` | `15` | `1..100` | Minimum `%` of ROI tiles affected to flag a frame |
| `AlertConfirmFrames` | `3` | `1..60` | Consecutive flagged scans before raising `SnowOrIceDetected` |
| `ClearConfirmFrames` | `5` | `1..120` | Consecutive clear scans before clearing `SnowOrIceDetected` |
| `InferenceIntervalMs` | `2000` | `200..60000` | Milliseconds between tile scans |

### Triggering Actions in AXIS OS

In the camera web UI under **System -> Events -> Rules**:
- **Condition**: `Application -> Pool Snow & Ice Detector -> Snow or Ice Detected` (`Snow or Ice Active = Yes`)
- **Actions**: Activate digital I/O output (pool heater/cover/pump), record video clip, send HTTP/MQTT alert, or send email.

---

## Repository Layout

```text
├── .github/workflows/
│   ├── ci.yml                      # Ruff lint, pytest, and ASan/UBSan C tests
│   └── train-and-build-acap.yml    # Trains, quantizes, audits, and builds aarch64 .eap
├── acap/
│   ├── Dockerfile                  # Axis ACAP Native SDK build (aarch64 ARTPEC-9)
│   ├── README.md
│   └── app/
│       ├── Makefile
│       ├── manifest.json.artpec9   # ARTPEC-9 DLPU manifest & AXParameter schema
│       ├── manifest.json.cpu       # CPU fallback manifest
│       ├── pool_snow_ice.c         # Main VDO + Larod + AXEvent + AXParameter loop
│       ├── pool_logic.c / .h       # Pure-C ROI tiling, dequantization, and hysteresis
│       ├── model.c / .h            # Larod a9-dlpu-tflite session & dynamic crop runner
│       ├── model_preprocessing.c/h # Larod cpu-proc (libyuv) NV12 -> 224x224 RGB
│       ├── channel_util.c / .h     # VDO channel resolution/rotation selection
│       ├── event_publisher.c / .h  # Stateful AXEvent publisher
│       ├── param_config.c / .h     # Live AXParameter watcher
│       ├── panic.c / .h
│       └── labels.txt
├── ml/
│   ├── config.py                   # Classes, model shape, and shared ROI tiling math
│   ├── artpec9_spec.py             # ARTPEC-9 DLPU op & quantization compatibility auditor
│   ├── synthetic_pool_data.py      # Fast pool water/ice/snow/glare/IR generator
│   ├── fetch_public_images.py      # Wikimedia Commons CC/PD image collector
│   ├── model_arch.py               # MobileNetV2 & PoolConvNet ARTPEC-9 architectures
│   ├── train.py                    # Two-stage Keras trainer + static SavedModel export
│   ├── quantize_artpec9.py         # Full-integer per-channel UINT8 TFLite quantization
│   ├── validate_tflite.py          # ARTPEC-9 op audit + quantized accuracy gate
│   └── evaluate_image.py           # Local image inference & tile overlay visualizer
├── models/README.md
├── tools/
│   ├── collect_pool_frames.py      # VAPIX snapshot collector & offline tile slicer
│   ├── configure_camera_params.py  # VAPIX AXParameter CLI
│   └── deploy_and_test.sh          # VAPIX .eap uploader & larod-client benchmarker
└── tests/                          # Python pytest & sanitized C unit tests
```
