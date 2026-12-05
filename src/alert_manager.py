# -*- coding: utf-8 -*-
"""Local wildlife alerting with per-animal cooldown and CSV history."""

import csv
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Union


class AlertManager(object):
    def __init__(self, output_dir, cooldown_seconds=30.0,
                 sound_enabled=True):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.sound_enabled = sound_enabled
        self.last_alert = {}
        self.path = self.output_dir / "alerts.csv"
        self._ensure_header()

    def _ensure_header(self):
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "timestamp", "animal", "tracking_id", "message"
                ])

    def _sound(self, animal):
        if not self.sound_enabled:
            return

        try:
            if platform.system() == "Windows":
                import winsound
                winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:
            pass

    def notify(self, animal, tracking_id, now=None):
        current_time = time.monotonic() if now is None else float(now)
        animal = animal.strip().lower()

        previous = self.last_alert.get(animal)

        if (previous is not None and
                current_time - previous < self.cooldown_seconds):
            return False

        self.last_alert[animal] = current_time

        timestamp = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )

        message = "Wildlife detected: {} (ID {})".format(
            animal.replace("_", " ").title(), tracking_id
        )

        with self.path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                timestamp, animal, tracking_id, message
            ])

        print("[ALERT] {} | {}".format(message, timestamp))
        self._sound(animal)

        return True
