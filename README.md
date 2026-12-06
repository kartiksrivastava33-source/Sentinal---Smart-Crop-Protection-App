# Sentinel — Smart Crop Protection System

Sentinel is an edge-AI crop protection prototype designed to monitor a farm camera feed, detect wildlife and crop pests, identify nearby people, and report confirmed events to a local monitoring application.

The primary deployment target is **NVIDIA Jetson Nano 4GB** using **TensorRT** for on-device inference. The repository also contains a Windows webcam development path and an Android companion application.

> **Project status:** The Jetson camera-to-inference pipeline, backend APIs, and Android companion-app connection have been integrated and validated in field testing. Validation covers the deployed detection and monitoring workflow; performance can vary with camera conditions, model engines and hardware. Physical relay/ultrasonic deterrent control remains a separate safety-gated integration.

## What the system does

### Detection

The Jetson runtime loads three separate TensorRT engines:

| Engine file | Purpose | Classes |
|---|---|---|
| `models/sentinel_yolo_v1_real.engine` | Custom wildlife detector | `nilgai`, `wild_boar` |
| `models/yolov8n.engine` | Person detector / human-overlap filtering | `person` |
| `models/pest.engine` | Crop pest detector | Nine pest classes listed below |

The pest model recognises:

- Brown Planthopper
- Brown Planthopper Larva
- Fruit Borer
- Fruit Borer Larva
- Leaf Folder
- Leaf Folder Larva
- Stem Borer
- Stem Borer Larva
- Whitefly

The configured confidence thresholds in `src/combined_runner.py` are:

| Detector | Confidence threshold |
|---|---:|
| Wildlife | `0.35` |
| Person | `0.25` |
| Pest | `0.60` |

These are the configured runtime values used during camera-based validation. Re-tune them if the camera, environment or model engines change.

### Event processing

- Wildlife detections are tracked and require multi-frame confirmation before a wildlife event is recorded.
- Nearby duplicate wildlife events are suppressed.
- Pest inference runs every three AI frames.
- Pest events require a matching class and overlapping box across two consecutive pest inference passes.
- Pest events have a 60-second cooldown per class and camera grid zone.
- Person detection is used to filter wildlife/person overlap and temporarily suppress pest inference when a person is present.
- Event metadata is stored locally as CSV. Event images and live event lists are managed in memory by the runtime.

### Live monitoring and analytics

The Jetson backend provides an MJPEG camera stream and HTTP endpoints for live detections, confirmed events, model health and historical activity analytics.

The behaviour module analyses recorded sightings by species, hour, weekday, month and camera grid zone. Its activity index is a **relative historical frequency score**, not a calibrated probability, a live forecast or a trained LSTM prediction.

### Audio and deterrent hardware

The repository includes species-specific WAV playback code, an alert manager and GPIO relay-controller code. WAV files are expected under `audio/nilgai/` and `audio/wild_boar/`.

The GPIO controller is separate from the speaker system. Keep physical relay/ultrasonic hardware disabled until the wiring, driver circuit, power supply and fail-safe behaviour have been checked on the Jetson. Do not connect a relay load, siren or ultrasonic transducer directly to a Jetson GPIO pin.

The Android companion app is connected to the Jetson backend for device health, live detections, event history and speaker-audio controls. The app also contains relay UI controls; however, the current combined backend does not expose the relay control/status endpoints expected by those controls. Treat only the relay-control feature as **not integrated**. Keep physical relay/ultrasonic hardware disabled until wiring and fail-safe behaviour are independently verified.

## System architecture

```text
USB / IP Camera
      |
      v
Jetson Nano 4GB
      |
      +--> Wildlife TensorRT engine
      +--> Person TensorRT engine
      +--> Pest TensorRT engine
      |
      v
Tracking, filtering and event confirmation
      |
      +--> Wildlife events and alerts
      +--> Pest event history
      +--> CSV metadata and historical analytics
      +--> Audio playback module
      |
      v
Local HTTP API + MJPEG stream
      |
      v
Android companion app / browser
```

## Repository layout

```text
.
├── android_app/                 # Android companion application
├── audio/
│   ├── nilgai/                  # Nilgai WAV deterrent clips
│   └── wild_boar/               # Wild boar WAV deterrent clips
├── models/                      # Local TensorRT engines (not committed)
├── outputs/                     # Runtime CSVs and generated outputs (not committed)
├── src/
│   ├── async_runner.py          # Camera, stream, HTTP API and event infrastructure
│   ├── combined_runner.py       # Combined wildlife + person + pest runtime
│   ├── trt_detector.py           # Wildlife/person TensorRT inference and tracking
│   ├── pest_trt_detector.py      # Nine-class pest TensorRT inference
│   ├── behavior_engine.py        # Historical activity analytics
│   ├── alert_manager.py          # Wildlife alert logging and notification sound
│   ├── audio_manager.py          # Species-specific WAV playback
│   ├── deterrent_controller.py   # GPIO relay controller
│   └── detector.py               # Separate Windows/Ultralytics webcam path
├── run_jetson.sh                 # Jetson runtime launcher
├── install_service.sh            # Optional systemd service installer
├── run_windows.bat               # Windows launcher
├── setup_windows.ps1             # Windows development setup
├── verify_setup.py               # Windows environment/model check
├── requirements.txt              # Windows/Ultralytics development dependencies
├── APP_HANDOVER.md               # Android/backend API handover notes
├── BACKEND_STATUS.md             # Backend implementation status
└── TEST_CHECKLIST.md             # Jetson hardware validation checklist
```

Model engines, trained weights, generated outputs, virtual environments and local credentials are intentionally excluded from Git. Place the required model files in the local `models/` directory on the Jetson.

## Jetson Nano deployment

### Target environment

The TensorRT runtime is written for this target environment:

- NVIDIA Jetson Nano 4GB
- JetPack 4.6.x / L4T R32.7.x
- Python 3.6
- TensorRT 8.x (the project has been developed against TensorRT 8.2.x)
- CUDA-enabled PyTorch compatible with the installed JetPack image
- OpenCV available in the Jetson environment

The Jetson's CUDA, cuDNN, TensorRT, PyTorch and OpenCV versions must be compatible with the installed JetPack release. Do **not** blindly install the Windows dependencies from `requirements.txt` on the Jetson or replace JetPack's compatible packages with arbitrary pip versions.

### Required local model files

Copy these three prebuilt TensorRT engines into `models/`:

```text
models/
├── sentinel_yolo_v1_real.engine
├── yolov8n.engine
└── pest.engine
```

The engines are not stored in this Git repository. The pest detector expects a 640 × 640 input and an output binding shape of `(1, 13, 8400)`. The wildlife/person detector also expects the input/output layouts documented in `src/trt_detector.py`. Use engines built for the target Jetson/TensorRT environment.

### Start the backend

From the project root on the Jetson:

```bash
chmod +x run_jetson.sh
./run_jetson.sh
```

The launcher checks that all three engine files exist, compiles the Python source files and starts `src.combined_runner`.

To start it manually:

```bash
python3 -m py_compile src/*.py
python3 -u -m src.combined_runner
```

The default API port is **8080**. The camera defaults to device index `0`.

### Optional systemd service

First validate the application in a foreground SSH session using the hardware checklist. Only after successful testing should you install the service:

```bash
chmod +x install_service.sh
sudo ./install_service.sh
sudo systemctl status sentinel.service
```

## HTTP API

With the backend running, the default base URL is:

```text
http://JETSON_IP:8080
```

For a USB network connection, the Jetson may be reachable at `http://192.168.55.1:8080`, depending on the host/network configuration.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/stream.mjpg` | Live annotated MJPEG camera stream |
| GET | `/api/status` | Runtime, camera, inference and model status |
| GET | `/api/app/health` | Compact application health response |
| GET | `/api/detections` | Current wildlife, person-filter and pest detections |
| GET | `/api/events` | Confirmed wildlife events |
| GET | `/api/pest/events?limit=50` | Confirmed pest events |
| GET | `/api/events/{event_id}/snapshot.jpg` | In-memory wildlife event snapshot |
| GET | `/api/analytics/patterns` | Historical sighting patterns |
| GET | `/api/analytics/risk` | Relative historical activity index |
| GET | `/api/audio/status` | Speaker audio status |
| POST | `/api/audio/enable` | Enable or disable speaker audio |
| POST | `/api/audio/play` | Manually play a species audio clip |
| POST | `/api/audio/stop` | Stop speaker audio |

Audio POST requests use JSON. For example:

```json
{ "enabled": true }
```

or:

```json
{ "animal": "nilgai" }
```

The API currently has no authentication or transport encryption. Keep port 8080 on a trusted private network; do not expose it directly to the public internet.

## Android application

The `android_app/` directory contains the Android companion application. It connects to the Jetson API, polls device health/status, displays live detections and event history, and provides speaker-audio controls.

Open the `android_app/` directory in Android Studio, allow Gradle sync to complete, and build/run the application on a device connected to the same network as the Jetson. Set the Jetson base URL in the app to match the device's reachable IP and port.

The app-backend integration has been validated for device health, live detections, event history and speaker-audio controls. Relay UI controls are present in the app, but the matching relay control/status API is not exposed by the current combined backend; those controls are not part of the validated integration.

## Windows development path

The repository also contains a separate Ultralytics webcam detector in `src/detector.py`. It is not the primary Jetson TensorRT runtime.

On Windows, create and activate a virtual environment, then install the development dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the environment check:

```powershell
python verify_setup.py
```

Run the Windows webcam path:

```powershell
python main.py
```

The Windows detector requires its own local wildlife and person model files. Its model filenames and command-line options are defined in `src/detector.py`; this path does not launch the combined three-engine Jetson runtime.

## Runtime data and generated files

The Jetson runtime writes generated data under `outputs/`, including wildlife event metadata and pest event history. These files are local runtime data and are intentionally not committed to Git.

The live wildlife event images are held in memory and are cleared when the process stops. Pest events are also kept in a bounded in-memory API list while their CSV history is appended to disk.

## Validation status

Field validation has been completed for the integrated camera, Jetson inference, event-processing, backend API and Android monitoring workflow. The validation checklist remains useful for repeat testing after changes to hardware, models, configuration or deployment environment. It covers:

1. TensorRT engine loading and camera startup.
2. Continuous MJPEG streaming.
3. Wildlife, person and all nine pest class mappings.
4. Event confirmation, duplicate suppression and CSV history.
5. Analytics API responses after enough events have been collected.
6. Audio playback and clean shutdown.
7. Relay safety and hardware behaviour, which remain separate from the validated app-backend workflow.
8. Extended operation, temperature, storage use and false-positive behaviour.

Validation applies to the tested setup and conditions; it should be repeated after material changes. It does not imply calibrated detection accuracy, guaranteed field performance in every environment, or proven deterrent effectiveness.

## Safety and limitations

- Use a suitable relay/MOSFET driver and external supply for physical deterrent loads.
- Never power a siren, ultrasonic transducer or other load directly from a Jetson GPIO pin.
- Keep the physical relay disabled until wiring and fail-safe behaviour have been verified.
- Keep the local API on a trusted network; authentication and encrypted remote access are not implemented.
- Historical activity analytics are descriptive statistics, not guaranteed predictions.
- Automated adaptive power scheduling, validated long-horizon prediction, cloud synchronisation and field-validated deterrent effectiveness are not claimed as completed features.

## License

No license file is currently included. Contact the repository owner before redistributing or reusing this project.
