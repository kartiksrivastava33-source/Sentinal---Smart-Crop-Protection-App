# Sentinel app ↔ Jetson connection

## What changed

| File | Change |
|---|---|
| `app/src/main/java/com/example/sentinel/data/SentinelApi.kt` | **New.** HTTP client for the Jetson Flask API (built-in `HttpURLConnection` + `org.json`, no extra libraries) |
| `app/src/main/java/com/example/sentinel/SentinelViewModel.kt` | **New.** Polls the Jetson every 2 s, merges pest and wildlife events, and posts phone notifications for new events |
| `app/src/main/java/com/example/sentinel/Format.kt` | **New.** Small helpers (class names, %, "5m ago") |
| `app/src/main/java/com/example/sentinel/MainActivity.kt` | Same design, but all hard-coded numbers replaced with live data |
| `app/src/main/AndroidManifest.xml` | `INTERNET`, `POST_NOTIFICATIONS`, `usesCleartextTraffic="true"` (the Jetson serves plain HTTP) |
| `app/build.gradle.kts` | + `activity-ktx`, `lifecycle-viewmodel-ktx` |
| `tools/mock_jetson_server.py` | **Test only.** Fake API with made-up data for checking the app without the Jetson |

## Screens → API

| Screen | Uses |
|---|---|
| Home | `/api/app/health`, `/api/detections`, `/api/pest/events`, `/api/events` |
| Live | `/stream.mjpg` (annotated video) + `/api/detections` |
| Map | 5×5 heatmap from `center_x_norm/center_y_norm` of pest events, counts by `zone` |
| Alerts | Pest + wildlife events, unread badge, tap to see details (wildlife: `/api/events/{id}/snapshot.jpg`) |
| System | Jetson address setting, `/api/app/health`, `/api/status`, `/api/deterrent/status` |

## Run it

1. Open the project in Android Studio → **Sync Now** → Run on the phone.
2. Start the Jetson: `python3 -u -m src.combined_runner` (from the project root).
3. In the app go to **System** → *Jetson address*:
   - USB cable to the Jetson: `http://192.168.55.1:8080`
   - Wi-Fi: `http://<IP from hostname -I>:8080` (phone and Jetson on the same Wi-Fi)
4. **Save & Connect.** The dot turns green when the Jetson answers.

Quick check from the phone's browser first: `http://<jetson-ip>:8080/api/app/health` should show JSON.

## Test without the Jetson

```
python3 tools/mock_jetson_server.py     # on a laptop, same Wi-Fi as the phone
```
Then set the app address to `http://<laptop-ip>:8080`. All mock data is made up. Use it only for testing.

## Not possible with the current Jetson API

The API is read-only, so these were removed from the app instead of being faked:
arm/disarm, manual deterrent trigger, camera on/off on the device, battery level, and CPU/GPU/temperature
(unless `/api/status` reports them, in which case they appear on the System screen).
Notifications work only while the app is open, because there is no push service (FCM) on the Jetson side.
