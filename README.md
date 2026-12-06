# AXIS P3278-LV Pool Snow & Ice Detection (`ARTPEC-9 DLPU`)

End-to-end edge AI solution for detecting **snow** and **ice** inside an enclosed water container / snow-melter **"pool"** using the **AXIS P3278-LV** camera's onboard **ARTPEC-9 DLPU**.

The repository provides:
1. **Enclosed Tank Reference Photos & ML Pipeline (`dataset/reference_photos/`, `ml/`)** — Trains a 3-class surface tile classifier (`clear_water`, `ice`, `snow`) tailored to dark tank water (with submerged square metal grating, horizontal aluminum cross-bar, and blue baffle reflections), floating wet ice/slush chunks, and heavy piled snow mounds — plus AXIS OptimizedIR night mode and cross-lighting normalization — then exports a per-channel `uint8`/`int8` quantized `.tflite` model validated for `a9-dlpu-tflite`.
2. **On-Camera ACAP Application (`acap/`)** — Native C application using **VDO**, **Larod** (`cpu-proc` + `a9-dlpu-tflite`), **AXParameter** (live Pool ROI & sensitivity configuration), and **AXEvent** (native AXIS OS Action Rules to drive relays, alarms, recordings, or webhooks).
3. **Camera Operations Tools (`tools/`)** — VAPIX scripts for capturing site-specific pool tiles, configuring ROI parameters, deploying `.eap` packages, and benchmarking with `larod-client`.
4. **Automated CI & Build Pipeline (`.github/workflows/`)** — Automatically runs tests, extracts/augments reference tank tiles, trains and quantizes the ARTPEC-9 `.tflite` model, verifies predictions on the real tank photos, and cross-compiles the `aarch64` `.eap` camera package on GitHub Actions.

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
- Snow, slush, and ice accumulation inside a water tank are continuous surface textures ("stuff"), not discrete bounding-box objects.
- Cropping **only** the water surface (`RoiX`, `RoiY`, `RoiW`, `RoiH` in `%`) prevents the brushed-metal chute hatch, upper blue baffle strip, side springs/ramps, and wooden deck framing from triggering false positives.
- Splitting the ROI into an `N x N` grid (`GridSize` 1–4) detects partial ice/slush forming across part of the tank, estimates affected coverage `%`, and runs at ~2 ms per tile on the ARTPEC-9 DLPU.

---

## Hardware & Software Compatibility

- **Camera**: AXIS P3278-LV (and ARTPEC-9 siblings such as P3278-LVE)
- **SoC / Architecture**: ARTPEC-9 (`aarch64`), Larod device `a9-dlpu-tflite`
- **Firmware**: AXIS OS 12.2+ through 13.x (`schemaVersion: "2.2.0"`, `compatibleOsVersions: [{"max": "13"}]`)
- **Night & Hatch Modes**: Trained with warm closed-hatch tungsten, cool open-hatch daylight, and monochrome AXIS OptimizedIR simulation so classification stays consistent whether the tank hatch is open or closed.

---

## Quickstart: Download Pre-Built `.eap` & `.tflite`

Every push to `main` runs `.github/workflows/train-and-build-acap.yml`, which produces downloadable artifacts in GitHub Actions:

1. Open **Actions -> Train Model & Build ACAP (.eap)** on this repository.
2. Download **`pool-snow-ice-acap-artpec9-eap`**, which contains:
   - `Pool_Snow_&_Ice_Detector_(ARTPEC-9)_1_0_0_aarch64.eap` (ready-to-install ACAP package)
   - `pool_snow_ice_artpec9.tflite` (standalone quantized ARTPEC-9 DLPU model)
   - `model_meta.txt` & `model_metadata.json`
   - `labels.txt`, `training_metrics.json`, `validation_report.json`, `reference_eval_report.json`
3. Optionally download **`pool-snow-ice-reference-overlays`** to inspect the bounding-box tile predictions drawn on the 4 real tank reference photos.

---

## Local Training & Fine-Tuning on Your Own Tank

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Synthetic Tank Dataset, Extract Reference Photos, & Fetch Public Images

The repository includes 4 real reference photos of the enclosed water container with disjoint `train`/`val`/`test` region annotations in [`dataset/reference_photos/annotations.json`](dataset/reference_photos/annotations.json).

```bash
python -m ml.synthetic_pool_data --output-dir data/pool_dataset --per-class 300 --seed 42
python -m ml.prepare_reference_data --reference-dir dataset/reference_photos --output-dir data/pool_dataset --seed 42
python -m ml.fetch_public_images --output-dir data/pool_dataset --max-per-class 25 --best-effort
```

### 3. Capture Additional Site-Specific Images from Your AXIS P3278-LV (Recommended)

Once the camera is mounted in its permanent position, capturing 50–150 additional tiles across varying snow depth, ice buildup, lighting, and night IR conditions makes the classifier even more accurate:

```bash
python -m tools.collect_pool_frames \
  --host 192.168.0.90 --user root --password 'YOUR_PASS' \
  --label clear_water --split train \
  --roi 10,50,68,30 --grid 2 \
  --count 25 --interval 5 \
  --output-dir data/pool_dataset
```

You can also slice local tank photos offline:

```bash
python -m tools.collect_pool_frames \
  --input-image path/to/frozen_tank.jpg \
  --label ice --split train \
  --roi 10,50,68,30 --grid 2 \
  --output-dir data/pool_dataset
```

### 4. Train, Quantize for ARTPEC-9, & Validate

```bash
python -m ml.train \
  --data-dir data/pool_dataset \
  --output-dir build/train \
  --backbone mobilenet_v2 \
  --epochs 8 --fine-tune-epochs 6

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

python -m ml.evaluate_image \
  --tflite acap/model/pool_snow_ice_artpec9.tflite \
  --reference-manifest dataset/reference_photos/annotations.json \
  --overlay-dir build/reference_overlays \
  --assert-expected
```

Test on any single photo with an annotated tile-grid PNG overlay:

```bash
python -m ml.evaluate_image \
  --tflite acap/model/pool_snow_ice_artpec9.tflite \
  --image path/to/pool_snapshot.jpg \
  --roi 10,50,68,30 --grid 2 \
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

### Calibrate Pool ROI & Sensitivity Live via VAPIX

Set the ROI tightly around the water surface inside the tank — keeping the brushed-metal chute wall, upper blue baffle above the waterline, wooden deck edge, and side springs/ramps outside the box. For a front-facing view similar to [`PXL_20261206_135140984.jpg`](dataset/reference_photos/PXL_20261206_135140984.jpg), an ROI like `--roi-x 10 --roi-y 50 --roi-w 68 --roi-h 30` frames only the water surface:

```bash
python -m tools.configure_camera_params \
  --host 192.168.0.90 --user root --password 'YOUR_PASS' \
  --roi-x 10 --roi-y 50 --roi-w 68 --roi-h 30 \
  --grid-size 2 --conf-threshold 60 --min-coverage 25 \
  --alert-frames 3 --clear-frames 5 --interval-ms 2000
```

| Parameter | Default | Range | Description |
| --- | --- | --- | --- |
| `RoiX`, `RoiY`, `RoiW`, `RoiH` | `10, 15, 80, 70` | `0..95` / `5..100` | Water surface bounding box as `%` of video frame (set tightly inside tank walls) |
| `GridSize` | `2` (`2x2` tiles) | `1..4` | Subdivides Pool ROI into `N x N` tiles |
| `ConfidenceThreshold` | `60` | `10..99` | Minimum `%` confidence (`ice + snow`) for a tile to count |
| `MinCoveragePercent` | `15` | `1..100` | Minimum `%` of ROI tiles affected to flag a frame |
| `AlertConfirmFrames` | `3` | `1..60` | Consecutive flagged scans before raising `SnowOrIceDetected` |
| `ClearConfirmFrames` | `5` | `1..120` | Consecutive clear scans before clearing `SnowOrIceDetected` |
| `InferenceIntervalMs` | `2000` | `200..60000` | Milliseconds between tile scans |

### Triggering Actions in AXIS OS

In the camera web UI under **System -> Events -> Rules**:
- **Condition**: `Application -> Pool Snow & Ice Detector -> Snow or Ice Detected` (`Snow or Ice Active = Yes`)
- **Actions**: Activate digital I/O output (tank heater/melter/pump), record video clip, send HTTP/MQTT alert, or send email.

---

## Repository Layout

```text
├── .github/workflows/
│   ├── ci.yml                      # Ruff lint, pytest, and ASan/UBSan C tests
│   └── train-and-build-acap.yml    # Trains, quantizes, audits, verifies ref photos, builds .eap
├── dataset/
│   └── reference_photos/
│       ├── annotations.json        # Disjoint train/val/test water/ice/snow tank region boxes
│       └── PXL_*.jpg               # Real enclosed water-tank reference photos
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
│   ├── synthetic_pool_data.py      # Enclosed dark water-tank, wet slush/ice, heavy snow & IR generator
│   ├── prepare_reference_data.py   # Reference crop extractor, lighting normalizer, real-tank composites
│   ├── fetch_public_images.py      # Wikimedia Commons CC/PD image collector
│   ├── model_arch.py               # MobileNetV2 & PoolConvNet ARTPEC-9 architectures
│   ├── train.py                    # Two-stage Keras trainer + static SavedModel export
│   ├── quantize_artpec9.py         # Full-integer per-channel UINT8 TFLite quantization
│   ├── validate_tflite.py          # ARTPEC-9 op audit + quantized accuracy gate
│   └── evaluate_image.py           # Single image & batch reference manifest verifier + overlays
├── models/README.md
├── tools/
│   ├── collect_pool_frames.py      # VAPIX snapshot collector & offline tile slicer
│   ├── configure_camera_params.py  # VAPIX AXParameter CLI
│   └── deploy_and_test.sh          # VAPIX .eap uploader & larod-client benchmarker
└── tests/                          # Python pytest (incl. anti-leakage checks) & sanitized C unit tests
```
