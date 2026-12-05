# Sentinel backend core - implementation status

This package deliberately excludes the Android app. The app is a later integration stage.

## Included backend components
- Camera capture, MJPEG stream, status/events/analytics HTTP API (`src/async_runner.py`).
- TensorRT wildlife and person inference (`src/trt_detector.py`).
- TensorRT nine-class pest inference (`src/pest_trt_detector.py`).
- Wildlife tracking, multi-frame confirmation, event deduplication and event metadata.
- Pest confirmation and separate pest event CSV/API.
- Behaviour history/risk analytics (`src/behavior_engine.py`). This is historical/statistical analytics, not a validated trained LSTM predictor.
- Alert logging (`src/alert_manager.py`).
- Bounded species-folder WAV playback with shuffle selection and audio history (`src/audio_manager.py`).
- App-independent local control API for audio, auto-audio and pause/resume monitoring (`src/combined_runner.py`).
- GPIO deterrent controller is present but must remain disabled until wiring and fail-safe behaviour are checked.
- Startup scripts and systemd service installer.

## Required model files (not bundled)
Place these existing TensorRT engines in `models/`:
- `sentinel_yolo_v1_real.engine` - wildlife
- `yolov8n.engine` - person filter
- `pest.engine` - nine-class pest detector

The pest engine currently expects input `(1, 3, 640, 640)` and output `(1, 13, 8400)`. If your engine has a different binding shape, it must be adapted and tested before deployment.

## Audio
Place WAV recordings under `audio/nilgai/` and `audio/wild_boar/`. Audio and automatic audio are OFF by default. Playback uses ALSA device `plughw:2,0` unless `SENTINEL_AUDIO_DEVICE` is changed.

## Install/test sequence
1. Merge this folder into `~/smart_crop_protection_rebuild` on the Jetson. Do not delete the existing `models/` or `audio/` directories.
2. Confirm the three engine files listed above exist.
3. Run `chmod +x run_jetson.sh install_service.sh && ./run_jetson.sh` once in the existing SSH session.
4. Test live stream, wildlife/pest detections, event history and audio manually.
5. Stop the foreground runner with Ctrl+C in that same terminal.
6. Only after successful hardware testing, run `sudo ./install_service.sh` to enable boot startup.

## Verification performed in this build environment
- All `src/*.py` files pass Python syntax compilation and AST parsing.
- No Jetson, TensorRT engine, camera, speaker, GPIO, or sustained-run hardware test was possible here.
- The Android app is intentionally not included in this backend-only package.

## Not yet implemented / not to be claimed as complete
- Validated LSTM trajectory or 6-8 hour risk prediction.
- Reinforcement-learning policy trained from measured deterrent outcomes.
- Automatic adaptive inference duty-cycling / battery-aware scheduling.
- Secure authenticated/encrypted remote API. Keep port 8080 on a trusted private network only.
- Remote OS shutdown/power-cycle.
- Cloud sync, FCM push notifications, farm heatmap and final Android integration.
- Field validation of deterrent effectiveness or sound safety.
