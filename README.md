# Smart Crop Protection — Nilgai & Wild Boar Detection

This clean rebuild detects **only the classes in your custom wildlife model** (intended: `nilgai` and `wild_boar`).

## Model required

Place this single file inside `models/`:

```text
models/
  sentinel_yolo_v1_real.pt
```

The trained model weights are not included in this ZIP. The model was previously found at:

```text
C:\Users\KARTIK SRIBVASTAVA\Downloads\sentinal\sentinel_yolo_v1_real.pt
```

There is no person-detection model, no human detection, and no human-overlap filtering in this version.

## Windows setup

Open PowerShell in this folder:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup_windows.ps1
```

Verify installation and model presence:

```powershell
.\.venv\Scripts\python.exe verify_setup.py
```

Run live webcam detection:

```powershell
.\.venv\Scripts\python.exe main.py
```

If camera 0 does not work:

```powershell
.\.venv\Scripts\python.exe main.py --camera 1
```

Adjust confidence (example):

```powershell
.\.venv\Scripts\python.exe main.py --confidence 0.45
```

Save a recording:

```powershell
.\.venv\Scripts\python.exe main.py --save-video
```

Press Q in the camera window to stop.

## Project structure

```text
smart_crop_protection_rebuild/
  main.py
  requirements.txt
  setup_windows.ps1
  run_windows.bat
  verify_setup.py
  README.md
  src/
    __init__.py
    detector.py
  models/
    sentinel_yolo_v1_real.pt  # add this yourself
  outputs/
```

## Notes

- The detector runs only the custom wildlife model. It does not run a second model for people.
- The actual class names depend on the classes stored in the trained weights. Confirm that `model.names` lists only `nilgai` and `wild_boar` before the demo.
- Do not replace the custom wildlife weights with generic COCO `yolov8n.pt`; that model does not contain the custom wildlife classes.
- Keep the previous project folder untouched until this version has been tested.
- Jetson Nano / TensorRT deployment, camera streaming, alerts, deterrents and cloud integration can be added as later stages.
