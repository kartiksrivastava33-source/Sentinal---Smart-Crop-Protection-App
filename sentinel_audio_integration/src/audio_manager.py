# -*- coding: utf-8 -*-
"""Safe, Python 3.6-compatible WAV playback manager for Sentinel on Jetson Nano.

Requires ALSA's `aplay` command. Default USB output is plughw:2,0.
Playback is OFF until explicitly enabled. No animal-deterrence effectiveness
is claimed; supply and validate your own legally obtained audio recordings.
"""
import os
import signal
import subprocess
import threading
import time


class AudioManager(object):
    ALLOWED = ("nilgai", "wild_boar")

    def __init__(self, audio_dir, device="plughw:2,0",
                 enabled=False, max_seconds=15.0):
        self.audio_dir = os.path.abspath(audio_dir)
        self.device = str(device)
        self.enabled = bool(enabled)
        self.max_seconds = max(1.0, min(float(max_seconds), 30.0))
        self._lock = threading.RLock()
        self._process = None
        self._animal = None
        self._started = None
        self._last_error = None

    def _file_for(self, animal):
        animal = str(animal).strip().lower()
        if animal not in self.ALLOWED:
            raise ValueError("Unsupported audio category: {}".format(animal))
        path = os.path.join(self.audio_dir, animal + ".wav")
        if not os.path.isfile(path):
            raise IOError("Audio file not found: {}".format(path))
        return path

    def enable(self, value):
        value = bool(value)
        with self._lock:
            self.enabled = value
            if not value:
                self._stop_locked()
        return self.status()

    def play(self, animal):
        with self._lock:
            if not self.enabled:
                return {"ok": False, "error": "Audio is disabled"}
            try:
                path = self._file_for(animal)
                self._stop_locked()
                self._process = subprocess.Popen(
                    ["aplay", "-q", "-D", self.device, path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE
                )
                self._animal = str(animal).strip().lower()
                self._started = time.time()
                self._last_error = None
                return {"ok": True, "animal": self._animal}
            except Exception as exc:
                self._last_error = str(exc)
                return {"ok": False, "error": self._last_error}

    def stop(self):
        with self._lock:
            self._stop_locked()
            return self.status()

    def _stop_locked(self):
        proc = self._process
        self._process = None
        self._animal = None
        self._started = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def status(self):
        with self._lock:
            proc = self._process
            active = proc is not None and proc.poll() is None
            if active and self._started is not None:
                if time.time() - self._started >= self.max_seconds:
                    self._stop_locked()
                    active = False
            return {
                "enabled": self.enabled,
                "active": active,
                "animal": self._animal if active else None,
                "device": self.device,
                "max_seconds": self.max_seconds,
                "last_error": self._last_error
            }

    def cleanup(self):
        with self._lock:
            self.enabled = False
            self._stop_locked()
