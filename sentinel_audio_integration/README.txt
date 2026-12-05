SENTINEL AUDIO STARTER FILES
============================

Files:
  src/audio_manager.py   Python 3.6-compatible bounded WAV playback manager
  audio/README.md        required species asset names and safety notes
  audio/test_tone.wav    3-second low-volume 440 Hz speaker test (not deterrent audio)

Copy these into:
  D:\ai proj\smart_crop_protection_rebuild

Then transfer the `src/audio_manager.py` and `audio` folder to:
  /home/nvidia/smart_crop_protection_rebuild/

The audio manager is intentionally not wired into the live HTTP server yet.
The next integration step must add authenticated/local-network POST controls
to the actual combined runner and add corresponding Android UI actions. Do not
start automatic playback until that integration is tested and explicitly enabled.

Jetson speaker test:
  aplay -D plughw:2,0 audio/test_tone.wav

Python import smoke test:
  python3 -m py_compile src/audio_manager.py
