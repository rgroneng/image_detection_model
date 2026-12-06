# Model Artifacts & Tensor Contract (`AXIS P3278-LV` / `ARTPEC-9`)

This directory documents the TFLite model artifact produced by the training & quantization pipeline (`ml/train.py` -> `ml/quantize_artpec9.py`) and consumed by the on-camera ACAP application (`acap/`).

## Tensor Contract

| Property | Value |
| --- | --- |
| Target Larod Backend | `a9-dlpu-tflite` (ARTPEC-9 DLPU) |
| Input Tensor Shape | `[1, 224, 224, 3]` (NHWC, RGB interleaved) |
| Input Tensor Type | `uint8` (`[0, 255]` raw camera RGB pixels) |
| Output Tensor Shape | `[1, 3]` |
| Output Tensor Type | `uint8` (`scale ≈ 1/256`, `zero_point = 0`) |
| Quantization | Full-integer INT8 weights (`TFLITE_BUILTINS_INT8`), **per-channel** (ARTPEC-9) |

### Class Label Order (`[0, 1, 2]`)

1. `0` — `clear_water`
2. `1` — `ice`
3. `2` — `snow`

## Obtaining a Pre-Built `.tflite` & `.eap`

GitHub Actions (`.github/workflows/train-and-build-acap.yml`) automatically trains, quantizes, audits, and packages the model on every push to `main`:

1. Open **Actions -> Train Model & Build ACAP (.eap)** in this repository.
2. Download:
   - `pool-snow-ice-tflite-model` (`pool_snow_ice_artpec9.tflite`, `model_meta.txt`, `model_metadata.json`, `labels.txt`, `training_metrics.json`, `validation_report.json`)
   - `pool-snow-ice-acap-artpec9-eap` (ready-to-install `.eap` package for `aarch64` ARTPEC-9)

## Testing Directly on the AXIS P3278-LV with `larod-client`

With Developer Mode / SSH enabled on the camera:

```bash
scp pool_snow_ice_artpec9.tflite root@<CAMERA_IP>:/tmp/
ssh root@<CAMERA_IP> 'larod-client -g /tmp/pool_snow_ice_artpec9.tflite -c a9-dlpu-tflite -i ""'
```

Inspect Larod logs if needed:

```bash
ssh root@<CAMERA_IP> 'journalctl -u larod -n 100 --no-pager'
```
