# Sentinel backend hardware test checklist

Run on the Jetson only after confirming the model files are present.

- [ ] `./run_jetson.sh` starts without TensorRT deserialization or camera errors.
- [ ] `/api/status` reports running and camera dimensions/FPS.
- [ ] `/stream.mjpg` displays a continuous feed (not a sequence of stale stills).
- [ ] Wildlife detections use the correct class names and confidence values.
- [ ] Person overlap filtering suppresses people, not animals.
- [ ] Wildlife event is created only after confirmation; repeated same-animal detections are deduplicated.
- [ ] Pest engine loads; all nine labels map to the correct class IDs.
- [ ] Pest events are confirmed and written to `outputs/pest_events.csv`.
- [ ] `/api/analytics/patterns` and `/api/analytics/risk` return valid responses after events exist.
- [ ] Audio stays OFF on startup; manual playback works for both animal folders when enabled.
- [ ] Auto audio fires only for confirmed wildlife events when both toggles are ON.
- [ ] Pause monitoring stops inference; resume restarts it; camera/API remain available.
- [ ] Ctrl+C stops cleanly and audio playback is terminated.
- [ ] After all above pass, install systemd and verify `systemctl status sentinel.service`.
- [ ] Run at least a multi-hour soak test and inspect logs, temperatures, storage and false positives.
