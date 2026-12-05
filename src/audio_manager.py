# -*- coding: utf-8 -*-
"""Randomised, track-aware deterrent audio for Sentinel."""
import os
import random
import subprocess
import threading
import time


class AudioManager(object):
    ALLOWED = ("nilgai", "wild_boar")

    def __init__(self, audio_dir, device="plughw:2,0",
                 enabled=False, max_seconds=30.0,
                 wait_seconds=4.0, lost_grace_seconds=3.0):
        self.audio_dir = os.path.abspath(audio_dir)
        self.device = device
        self.enabled = bool(enabled)
        self.max_seconds = max(1.0, min(float(max_seconds), 60.0))
        self.wait_seconds = float(wait_seconds)
        self.lost_grace_seconds = float(lost_grace_seconds)

        self._lock = threading.RLock()
        self._proc = None
        self._animal = None
        self._error = None
        self._stop_event = None
        self._thread = None
        self._track_id = None
        self._last_seen = 0.0
        self._last_file = None

    def _files(self, animal):
        folder = os.path.join(self.audio_dir, animal)
        if not os.path.isdir(folder):
            return []
        return sorted([
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if name.lower().endswith(".wav")
        ])

    def _stop_locked(self):
        if self._stop_event is not None:
            self._stop_event.set()

        proc = self._proc
        self._proc = None

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        self._animal = None
        self._track_id = None
        self._last_seen = 0.0
        self._stop_event = None

    def set_enabled(self, enabled):
        with self._lock:
            self.enabled = bool(enabled)
            if not self.enabled:
                self._stop_locked()
            return self.status()

    def start_session(self, animal, track_id):
        animal = str(animal).strip().lower()
        if animal not in self.ALLOWED:
            return {"ok": False, "error": "Invalid animal"}

        files = self._files(animal)
        if not files:
            return {"ok": False, "error": "No WAV files for " + animal}

        with self._lock:
            if not self.enabled:
                return {"ok": False, "error": "Audio is OFF"}

            if (self._animal == animal and
                    self._track_id == int(track_id) and
                    self._thread is not None and
                    self._thread.is_alive()):
                self._last_seen = time.time()
                return {"ok": True, "already_active": True}

            self._stop_locked()
            event = threading.Event()
            self._stop_event = event
            self._animal = animal
            self._track_id = int(track_id)
            self._last_seen = time.time()
            self._last_file = None

            self._thread = threading.Thread(
                target=self._run_session,
                args=(animal, int(track_id), event),
                name="SentinelAudio",
                daemon=True
            )
            self._thread.start()

        print("[AUDIO] Started random session: {} ID:{}".format(
            animal, track_id), flush=True)
        return {"ok": True, "animal": animal, "track_id": int(track_id)}

    def _still_present(self, track_id, event):
        if event.is_set():
            return False
        with self._lock:
            if self._track_id != track_id or not self.enabled:
                return False
            return (time.time() - self._last_seen) <= self.lost_grace_seconds

    def _run_session(self, animal, track_id, event):
        previous = None
        try:
            while not event.is_set():
                with self._lock:
                    if not self.enabled or self._track_id != track_id:
                        break

                if not self._still_present(track_id, event):
                    break

                files = self._files(animal)
                if not files:
                    raise RuntimeError("No WAV files for " + animal)

                choices = [p for p in files if p != previous]
                if not choices:
                    choices = files

                path = random.choice(choices)
                previous = path
                print("[AUDIO] Playing {}: {}".format(
                    animal, os.path.basename(path)), flush=True)

                proc = subprocess.Popen(
                    ["aplay", "-q", "-D", self.device, path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE
                )
                with self._lock:
                    if event.is_set():
                        proc.terminate()
                    else:
                        self._proc = proc

                started = time.time()
                while proc.poll() is None:
                    if event.wait(0.25):
                        break
                    if time.time() - started > self.max_seconds:
                        proc.terminate()
                        break
                    if not self._still_present(track_id, event):
                        proc.terminate()
                        break

                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    proc.kill()

                with self._lock:
                    if self._proc is proc:
                        self._proc = None

                if event.is_set() or not self._still_present(track_id, event):
                    break

                # Wait four seconds after playback finishes.
                deadline = time.time() + self.wait_seconds
                while time.time() < deadline:
                    if event.wait(0.25):
                        break
                    if not self._still_present(track_id, event):
                        break

        except Exception as exc:
            self._error = str(exc)
            print("[AUDIO ERROR] {}".format(exc), flush=True)
        finally:
            with self._lock:
                if self._track_id == track_id:
                    self._proc = None
                    self._animal = None
                    self._track_id = None
                    self._last_seen = 0.0
                    self._stop_event = None
            print("[AUDIO] Session ended: {} ID:{}".format(
                animal, track_id), flush=True)

    def update_presence(self, active_ids):
        with self._lock:
            if self._track_id is not None and self._track_id in active_ids:
                self._last_seen = time.time()

    def play(self, animal):
        """Manual one-shot playback through the existing API."""
        animal = str(animal).strip().lower()
        if animal not in self.ALLOWED:
            return {"ok": False, "error": "Invalid animal"}

        with self._lock:
            if not self.enabled:
                return {"ok": False, "error": "Audio is OFF"}

            files = self._files(animal)
            if not files:
                return {"ok": False, "error": "No WAV files for " + animal}

            self._stop_locked()
            path = random.choice(files)
            try:
                self._proc = subprocess.Popen(
                    ["aplay", "-q", "-D", self.device, path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE
                )
                self._animal = animal
                self._error = None
                print("[AUDIO] Manual playback: {}".format(
                    os.path.basename(path)), flush=True)
                return {"ok": True, "animal": animal,
                        "file": os.path.basename(path)}
            except Exception as exc:
                self._error = str(exc)
                return {"ok": False, "error": self._error}

    def stop(self):
        with self._lock:
            self._stop_locked()
            return self.status()

    def status(self):
        with self._lock:
            active = (
                (self._proc is not None and self._proc.poll() is None) or
                (self._thread is not None and self._thread.is_alive())
            )
            return {
                "enabled": self.enabled,
                "active": active,
                "animal": self._animal,
                "track_id": self._track_id,
                "device": self.device,
                "wait_seconds": self.wait_seconds,
                "last_error": self._error
            }

    def cleanup(self):
        with self._lock:
            self.enabled = False
            self._stop_locked()
