# Smart Crop Protection — App Handover Package

This is an add-on release for the working Jetson Nano project. It is designed for:
- Jetson Nano 4GB, JetPack 4.6.x / L4T R32.7.x
- Python 3.6.9
- TensorRT 8.2.x
- Existing project at `/home/nvidia/smart_crop_protection_rebuild`

## Important safety / compatibility notes
- This package adds `src/pest_trt_detector.py` and `src/combined_runner.py`.
- It does not replace or edit `async_runner.py`, `trt_detector.py`, alert, behavior, or deterrent modules.
- Pest detections are exposed through new API endpoints and a separate `outputs/pest_events.csv`.
- Pest detections do NOT call the wildlife alert manager or GPIO deterrent.
- Existing wildlife event logic continues through the original `base.add_event()` path.
- Deterrent remains disabled by the existing base runner configuration.
- Keep the existing model files; the pest engine must be at `models/pest.engine`.

## Install on Jetson
Copy the two Python files into the project's `src/` folder, preserving the exact names:
- `pest_trt_detector.py`
- `combined_runner.py`

Ensure the pest engine exists:
`models/pest.engine`

Then run from the project root:

```bash
python3 -m py_compile src/pest_trt_detector.py src/combined_runner.py
python3 -u -m src.combined_runner
```

Do not use `python` on this Jetson: it points to Python 2.7. Use `python3`.

## App API contract
Base URL example (USB network): `http://192.168.55.1:8080`

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/stream.mjpg` | Live annotated MJPEG video |
| GET | `/api/status` | Existing status plus model/classes/thresholds |
| GET | `/api/app/health` | Compact health check for app |
| GET | `/api/detections` | Current live wildlife + pest boxes |
| GET | `/api/events` | Existing confirmed wildlife event history |
| GET | `/api/pest/events?limit=50` | Confirmed pest event history |
| GET | `/api/events/{event_id}/snapshot.jpg` | Wildlife event snapshot |
| GET | `/api/analytics/patterns` | Existing behavior analytics |
| GET | `/api/analytics/risk` | Existing historical activity index |
| GET | `/api/deterrent/status` | Existing deterrent status |

### `/api/detections` response shape
```json
{
  "timestamp": "ISO-8601 timestamp",
  "frame_sequence": 123,
  "camera_fps": 25.0,
  "ai_fps": 4.0,
  "count": 1,
  "detections": [
    {
      "category": "pest",
      "class_name": "Whitefly",
      "tracking_id": null,
      "confidence": 0.83,
      "bbox_xyxy": [100.0, 80.0, 180.0, 150.0]
    }
  ]
}
```

`bbox_xyxy` coordinates are pixels in the original camera frame, ordered `[x1,y1,x2,y2]`.

### `/api/pest/events` response shape
```json
{
  "count": 1,
  "events": [
    {
      "event_id": 1,
      "session_id": "session-id",
      "timestamp": "ISO-8601 timestamp",
      "category": "pest",
      "class_name": "Whitefly",
      "confidence": 0.83,
      "bbox_xyxy": [100.0, 80.0, 180.0, 150.0],
      "zone": "grid_r1c2",
      "center_x_norm": 0.3,
      "center_y_norm": 0.2,
      "deterrent_triggered": false
    }
  ]
}
```

Pest event confirmation requires the same class and an overlapping box on two consecutive pest inference passes. A 60-second per-class/per-grid-zone cooldown prevents repeated event spam. Pest event CSV rows are appended to `outputs/pest_events.csv`. The API event list is RAM-only and resets when the process restarts; CSV history persists.

## Model classes
Wildlife: `nilgai`, `wild_boar`
Person: `person`
Pests:
1. Brown Planthopper
2. Brown Planthopper Larva
3. Fruit Borer
4. Fruit Borer Larva
5. Leaf Folder
6. Leaf Folder Larva
7. Stem Borer
8. Stem Borer Larva
9. Whitefly

## Thresholds / performance
- Wildlife confidence threshold: 0.35
- Person confidence threshold: 0.25
- Pest confidence threshold: 0.25
- Pest inference cadence: every 3 new AI frames
- Standalone TensorRT pest engine benchmark observed earlier: ~123 ms per inference (~8 FPS). Combined system throughput will be lower and depends on camera and other models.

These thresholds are initial operating values, not a guarantee of zero false positives. Validate with representative farm footage before deployment.

## Smoke test
With the combined runner active, from a laptop on the Jetson USB network:

```bash
curl http://192.168.55.1:8080/api/app/health
curl http://192.168.55.1:8080/api/status
curl http://192.168.55.1:8080/api/detections
curl "http://192.168.55.1:8080/api/pest/events?limit=20"
curl http://192.168.55.1:8080/api/events
```

Open live video in a browser:
`http://192.168.55.1:8080/stream.mjpg`

If using Wi-Fi/Ethernet rather than USB, replace the IP with the Jetson's reachable IP from `hostname -I`.

## Handover checklist
- [ ] Confirm `/api/app/health` returns `"ok": true`.
- [ ] Confirm `/api/detections` returns valid JSON while camera is running.
- [ ] Test each of the 9 pest classes with representative images/objects.
- [ ] Test nilgai and wild boar detections.
- [ ] Confirm pest events appear in `/api/pest/events` and `outputs/pest_events.csv`.
- [ ] Confirm wildlife events remain available in `/api/events`.
- [ ] Run continuously for 15–30 minutes and monitor `/api/status` for errors.
- [ ] Verify the app device can reach the Jetson network address.
- [ ] Keep GPIO deterrent disabled unless the physical circuit has been independently validated.

This package does not include the trained `.pt` model or TensorRT engine; retain the already-built `models/pest.engine` on the Jetson.
