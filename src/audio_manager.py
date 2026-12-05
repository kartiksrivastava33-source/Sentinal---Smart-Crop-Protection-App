# -*- coding: utf-8 -*-
"""Adaptive, multi-animal deterrent audio for Sentinel (Python 3.6 compatible)."""
import csv
import json
import os
import subprocess
import threading
import time
from datetime import datetime


class AudioManager(object):
    ALLOWED = ("nilgai", "wild_boar")

    def __init__(self, audio_dir, device="plughw:2,0", enabled=False,
                 max_seconds=30.0, wait_seconds=3.0,
                 lost_grace_seconds=1.5, output_dir=None):
        self.audio_dir = os.path.abspath(audio_dir)
        self.device = device
        self.enabled = bool(enabled)
        self.max_seconds = max(1.0, min(float(max_seconds), 60.0))
        self.wait_seconds = max(0.0, float(wait_seconds))
        self.lost_grace_seconds = max(0.5, float(lost_grace_seconds))

        self.output_dir = os.path.abspath(
            output_dir or os.path.join(self.audio_dir, "..", "outputs")
        )
        if not os.path.isdir(self.output_dir):
            os.makedirs(self.output_dir)

        self.stats_path = os.path.join(
            self.output_dir, "audio_effectiveness.json"
        )
        self.log_path = os.path.join(self.output_dir, "audio_attempts.csv")

        self._lock = threading.RLock()
        self._proc = None
        self._thread = None
        self._stop_event = threading.Event()
        self._tracks = {}
        self._stats = {}
        self._error = None
        self._current_animal = None
        self._current_file = None
        self._current_track_ids = []
        self._last_playback = None

        self._load_stats()
        self._ensure_log()

    def _now_iso(self):
        return datetime.now().astimezone().isoformat()

    def _files(self, animal):
        folder = os.path.join(self.audio_dir, animal)
        if not os.path.isdir(folder):
            return []
        # paplay uses the default PulseAudio output for WAV playback. MP3 files are intentionally skipped.
        return sorted([
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if name.lower().endswith(".wav")
        ])

    def _load_stats(self):
        try:
            if os.path.isfile(self.stats_path):
                with open(self.stats_path, "r") as source:
                    loaded = json.load(source)
                if isinstance(loaded, dict):
                    self._stats = loaded
        except Exception as exc:
            self._error = "Could not load audio statistics: {}".format(exc)
            self._stats = {}

    def _ensure_log(self):
        if not os.path.isfile(self.log_path) or os.path.getsize(self.log_path) == 0:
            with open(self.log_path, "w") as output:
                writer = csv.writer(output)
                writer.writerow([
                    "timestamp", "animal", "tracking_id", "sound_file",
                    "outcome", "success_percentage", "playback_seconds",
                    "details"
                ])

    def _save_stats_locked(self):
        temp_path = self.stats_path + ".tmp"
        with open(temp_path, "w") as output:
            json.dump(self._stats, output, indent=2, sort_keys=True)
        os.replace(temp_path, self.stats_path)

    def _stat_key(self, animal, filename):
        return animal + "|" + filename

    def _get_stat_locked(self, animal, filename):
        key = self._stat_key(animal, filename)
        item = self._stats.get(key)
        if not isinstance(item, dict):
            item = {"attempts": 0, "successes": 0}
            self._stats[key] = item
        attempts = int(item.get("attempts", 0))
        successes = int(item.get("successes", 0))
        # Beta(1,1) smoothing: unseen sounds start at 50%, avoiding
        # unjustified 0% or 100% estimates before field observations.
        percentage = 100.0 * (successes + 1.0) / (attempts + 2.0)
        return item, percentage

    def _ranked_file_locked(self, animal, tried):
        files = self._files(animal)
        if not files:
            return None
        ranked = []
        for path in files:
            filename = os.path.basename(path)
            item, percentage = self._get_stat_locked(animal, filename)
            # Prefer untried sounds when success estimates are tied.
            ranked.append((
                percentage, 1 if filename not in tried else 0,
                -int(item.get("attempts", 0)), filename, path
            ))
        ranked.sort(reverse=True)
        untried = [row for row in ranked if row[1] == 1]
        selected = untried[0] if untried else ranked[0]
        return selected[4]

    def _active_tracks_locked(self, animal=None):
        now = time.time()
        active = {}
        stale = []
        for track_id, item in self._tracks.items():
            if now - item["last_seen"] <= self.lost_grace_seconds:
                if animal is None or item["animal"] == animal:
                    active[track_id] = item["animal"]
            else:
                stale.append(track_id)
        for track_id in stale:
            del self._tracks[track_id]
        return active

    def _ensure_worker_locked(self):
        if not self.enabled or not self._tracks:
            return
        if self._thread is None or not self._thread.is_alive():
            self._stop_event = threading.Event()
            self._thread = threading.Thread(
                target=self._run_adaptive,
                args=(self._stop_event,),
                name="SentinelAdaptiveAudio",
                daemon=True
            )
            self._thread.start()

    def update_presence(self, active_tracks):
        """Refresh confirmed wildlife tracks; accepts {tracking_id: animal}."""
        now = time.time()
        if isinstance(active_tracks, set):
            # Backwards compatibility with the old set-of-IDs API.
            active_tracks = dict(
                (track_id, self._tracks.get(track_id, {}).get("animal"))
                for track_id in active_tracks
                if self._tracks.get(track_id, {}).get("animal")
            )

        with self._lock:
            for track_id, animal in active_tracks.items():
                animal = str(animal).strip().lower()
                if animal not in self.ALLOWED:
                    continue
                try:
                    track_id = int(track_id)
                except (TypeError, ValueError):
                    continue
                existing = self._tracks.get(track_id)
                if existing is None or existing["animal"] != animal:
                    self._tracks[track_id] = {
                        "animal": animal, "first_seen": now,
                        "last_seen": now
                    }
                else:
                    existing["last_seen"] = now

            self._ensure_worker_locked()

    def start_session(self, animal, track_id):
        """Compatibility method: register one track in the adaptive session."""
        animal = str(animal).strip().lower()
        if animal not in self.ALLOWED:
            return {"ok": False, "error": "Invalid animal"}
        self.update_presence({int(track_id): animal})
        with self._lock:
            if not self.enabled:
                return {"ok": False, "error": "Audio is OFF"}
            if not self._files(animal):
                return {"ok": False, "error": "No WAV files for " + animal}
        return {"ok": True, "animal": animal, "track_id": int(track_id)}

    def _log_outcome(self, animal, track_id, filename, outcome,
                     percentage, playback_seconds, details=""):
        with open(self.log_path, "a") as output:
            csv.writer(output).writerow([
                self._now_iso(), animal, track_id, filename, outcome,
                round(percentage, 2), round(playback_seconds, 2), details
            ])

    def _record_outcome(self, animal, track_id, filename, success,
                        playback_seconds, details=""):
        with self._lock:
            item, unused_percentage = self._get_stat_locked(animal, filename)
            item["attempts"] = int(item.get("attempts", 0)) + 1
            if success:
                item["successes"] = int(item.get("successes", 0)) + 1
            unused_item, percentage = self._get_stat_locked(animal, filename)
            self._save_stats_locked()

        outcome = "success" if success else "failure"
        self._log_outcome(
            animal, track_id, filename, outcome, percentage,
            playback_seconds, details
        )
        print("[AUDIO RESULT] {} ID:{} | {} | {} | {:.1f}%".format(
            animal, track_id, filename, outcome, percentage
        ), flush=True)

    def _play_file(self, path, animal, target_ids, stop_event):
        filename = os.path.basename(path)
        started = time.time()
        try:
            proc = subprocess.Popen(
                ["paplay", path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE
            )
        except Exception as exc:
            self._error = "Could not start paplay: {}".format(exc)
            print("[AUDIO ERROR] " + self._error, flush=True)
            for track_id in target_ids:
                self._log_outcome(
                    animal, track_id, filename, "playback_error",
                    self._percentage(animal, filename), 0.0, self._error
                )
            return False, 0.0

        with self._lock:
            self._proc = proc
            self._current_animal = animal
            self._current_file = filename
            self._current_track_ids = list(target_ids)

        forced_stop = False
        while proc.poll() is None:
            if stop_event.wait(0.2):
                forced_stop = True
                try:
                    proc.terminate()
                except Exception:
                    pass
                break

            with self._lock:
                present = self._active_tracks_locked()
                target_present = [
                    track_id for track_id in target_ids
                    if track_id in present
                ]
                any_present = bool(present)

            # If every animal has left, stop the sound immediately.
            if not any_present or not target_present:
                try:
                    proc.terminate()
                except Exception:
                    pass
                break

            if time.time() - started >= self.max_seconds:
                try:
                    proc.terminate()
                except Exception:
                    pass
                break

        try:
            return_code = proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            return_code = proc.wait()

        stderr_text = ""
        try:
            if proc.stderr:
                stderr_text = proc.stderr.read().decode(
                    "utf-8", "replace"
                ).strip()
        except Exception:
            pass

        elapsed = time.time() - started
        with self._lock:
            if self._proc is proc:
                self._proc = None
            self._last_playback = {
                "animal": animal, "file": filename,
                "seconds": round(elapsed, 2),
                "return_code": return_code
            }

        if return_code not in (0, None) and not forced_stop:
            self._error = stderr_text or "paplay exited with code {}".format(
                return_code
            )
            print("[AUDIO ERROR] {}".format(self._error), flush=True)
            for track_id in target_ids:
                self._log_outcome(
                    animal, track_id, filename, "playback_error",
                    self._percentage(animal, filename), elapsed, self._error
                )
            return False, elapsed

        print("[AUDIO] Playing {} for {} tracks: {}".format(
            filename, len(target_ids), animal
        ), flush=True)
        return True, elapsed

    def _percentage(self, animal, filename):
        with self._lock:
            unused_item, percentage = self._get_stat_locked(animal, filename)
            return percentage

    def _run_adaptive(self, stop_event):
        tried_by_animal = {}
        last_animal = None
        try:
            while not stop_event.is_set():
                with self._lock:
                    if not self.enabled:
                        break
                    active = self._active_tracks_locked()

                if not active:
                    break

                # A single speaker plays one sound at a time. Group all
                # currently present animals of the selected species.
                species = sorted(set(active.values()))
                if last_animal in species and len(species) > 1:
                    animal = species[(species.index(last_animal) + 1) % len(species)]
                else:
                    animal = sorted(
                        species,
                        key=lambda name: (-list(active.values()).count(name), name)
                    )[0]
                last_animal = animal
                target_ids = sorted([
                    track_id for track_id, kind in active.items()
                    if kind == animal
                ])
                tried = tried_by_animal.setdefault(animal, set())

                with self._lock:
                    path = self._ranked_file_locked(animal, tried)

                if path is None:
                    self._error = "No WAV files for " + animal
                    print("[AUDIO ERROR] " + self._error, flush=True)
                    if stop_event.wait(1.0):
                        break
                    continue

                filename = os.path.basename(path)
                tried.add(filename)
                print("[AUDIO] Selected {} for {} | tracks {}".format(
                    filename, animal, target_ids
                ), flush=True)

                played, playback_seconds = self._play_file(
                    path, animal, target_ids, stop_event
                )
                if not played:
                    # Playback failure is a hardware/configuration problem,
                    # not evidence that the deterrent sound was ineffective.
                    if stop_event.wait(1.0):
                        break
                    continue

                # Allow up to three seconds for an animal to move out of view.
                deadline = time.time() + self.wait_seconds
                while time.time() < deadline and not stop_event.is_set():
                    with self._lock:
                        present = self._active_tracks_locked()
                        if not present:
                            break
                    stop_event.wait(min(0.2, deadline - time.time()))

                with self._lock:
                    present = self._active_tracks_locked()

                for track_id in target_ids:
                    success = track_id not in present
                    self._record_outcome(
                        animal, track_id, filename, success,
                        playback_seconds,
                        "left camera view" if success else
                        "still detected after playback and response window"
                    )

                # Keep failed sounds out of the current rotation while any
                # animal of this species remains. Reset only when that
                # species has completely left and a new visit begins.
                with self._lock:
                    species_still_present = bool(
                        self._active_tracks_locked(animal)
                    )
                if not species_still_present:
                    tried_by_animal.pop(animal, None)

                # If a track remains, the next loop selects the best-ranked
                # untried sound after the latest result changes its percentage.
                if stop_event.wait(0.05):
                    break

        except Exception as exc:
            self._error = str(exc)
            print("[AUDIO ERROR] {}".format(exc), flush=True)
        finally:
            with self._lock:
                if self._proc is not None and self._proc.poll() is None:
                    try:
                        self._proc.terminate()
                    except Exception:
                        pass
                self._proc = None
                self._current_animal = None
                self._current_file = None
                self._current_track_ids = []
                if self._thread is threading.current_thread():
                    self._thread = None
            print("[AUDIO] Adaptive session ended", flush=True)

    def play(self, animal):
        """Manual one-shot playback through the existing app API."""
        animal = str(animal).strip().lower()
        if animal not in self.ALLOWED:
            return {"ok": False, "error": "Invalid animal"}

        with self._lock:
            if not self.enabled:
                return {"ok": False, "error": "Audio is OFF"}
            files = self._files(animal)
            if not files:
                return {"ok": False, "error": "No WAV files for " + animal}
            if self._thread is not None and self._thread.is_alive():
                return {
                    "ok": False,
                    "error": "Automatic deterrence is active; manual playback is unavailable"
                }
            path = self._ranked_file_locked(animal, set())
            try:
                self._proc = subprocess.Popen(
                    ["paplay", path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE
                )
                self._current_animal = animal
                self._current_file = os.path.basename(path)
                self._error = None
                return {
                    "ok": True, "animal": animal,
                    "file": os.path.basename(path)
                }
            except Exception as exc:
                self._error = str(exc)
                return {"ok": False, "error": self._error}

    def set_enabled(self, enabled):
        with self._lock:
            self.enabled = bool(enabled)
            if not self.enabled:
                self._stop_event.set()
                if self._proc is not None and self._proc.poll() is None:
                    try:
                        self._proc.terminate()
                    except Exception:
                        pass
                self._tracks = {}
            else:
                self._stop_event = threading.Event()
                self._ensure_worker_locked()
            return self.status()

    def stop(self):
        with self._lock:
            self._stop_event.set()
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            self._tracks = {}
            return self.status()

    def status(self):
        with self._lock:
            active = (
                (self._proc is not None and self._proc.poll() is None) or
                (self._thread is not None and self._thread.is_alive())
            )
            stats = []
            for key, item in sorted(self._stats.items()):
                animal, filename = key.split("|", 1)
                attempts = int(item.get("attempts", 0))
                successes = int(item.get("successes", 0))
                percentage = 100.0 * (successes + 1.0) / (attempts + 2.0)
                stats.append({
                    "animal": animal, "file": filename,
                    "attempts": attempts, "successes": successes,
                    "success_percentage": round(percentage, 2)
                })
            tracks = [
                {"tracking_id": track_id, "animal": item["animal"]}
                for track_id, item in self._tracks.items()
            ]
            return {
                "enabled": self.enabled,
                "active": active,
                "animal": self._current_animal,
                "track_id": (
                    self._current_track_ids[0]
                    if self._current_track_ids else None
                ),
                "file": self._current_file,
                "tracking_ids": list(self._current_track_ids),
                "active_tracks": tracks,
                "device": self.device,
                "wait_seconds": self.wait_seconds,
                "last_playback": self._last_playback,
                "success_rates": stats,
                "last_error": self._error
            }

    def cleanup(self):
        with self._lock:
            self.enabled = False
            self._stop_event.set()
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            self._tracks = {}
