
# -*- coding: utf-8 -*-
"""Fail-safe GPIO relay controller for Jetson Nano. Python 3.6."""
from src.alert_manager import AlertManager
import threading
import time


class DeterrentController(object):
    def __init__(self, enabled=False, pin=18, active_level=1,
                 inactive_level=0, duration_seconds=5.0,
                 cooldown_seconds=30.0, gpio_mode="BOARD",
                 watchdog_interval=0.05):
        self.enabled = bool(enabled)
        self.pin = int(pin)
        self.active_level = int(active_level)
        self.inactive_level = int(inactive_level)

        self.duration_seconds = max(
            0.1, min(float(duration_seconds), 10.0)
        )
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.watchdog_interval = max(0.02, float(watchdog_interval))

        self._gpio_mode = gpio_mode.upper()
        self._gpio = None
        self._initialized = False
        self._active = False
        self._off_at = None
        self._last_activation = None
        self._activation_count = 0
        self._last_result = "disabled" if not self.enabled else "idle"
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._watchdog = None

        if self.enabled:
            self._initialize_gpio()
            self._watchdog = threading.Thread(
                target=self._watchdog_loop,
                name="deterrent-watchdog"
            )
            self._watchdog.daemon = True
            self._watchdog.start()

    def _initialize_gpio(self):
        try:
            import Jetson.GPIO as GPIO
        except Exception as error:
            self.enabled = False
            self._last_result = "gpio_unavailable: {}".format(error)
            raise RuntimeError(
                "Deterrent enabled but Jetson.GPIO could not be loaded: {}"
                .format(error)
            )

        self._gpio = GPIO

        if self._gpio_mode == "BOARD":
            GPIO.setmode(GPIO.BOARD)
        elif self._gpio_mode == "BCM":
            GPIO.setmode(GPIO.BCM)
        else:
            raise ValueError("gpio_mode must be BOARD or BCM")

        GPIO.setup(self.pin, GPIO.OUT, initial=self.inactive_level)
        self._initialized = True
        self._last_result = "ready"

    def activate(self, now=None):
        """Activate one bounded relay pulse; returns True if activated."""
        if not self.enabled:
            self._last_result = "disabled"
            return False

        current_time = time.monotonic() if now is None else float(now)

        with self._lock:
            if not self._initialized or self._gpio is None:
                self._last_result = "not_initialized"
                return False

            if self._active:
                self._last_result = "already_active"
                return False

            if self._last_activation is not None:
                elapsed = current_time - self._last_activation
                if elapsed < self.cooldown_seconds:
                    self._last_result = "cooldown"
                    return False

            try:
                self._gpio.output(self.pin, self.active_level)
                self._active = True
                self._off_at = current_time + self.duration_seconds
                self._last_activation = current_time
                self._activation_count += 1
                self._last_result = "activated"
                return True
            except Exception as error:
                self._force_off_locked()
                self._last_result = "gpio_error: {}".format(error)
                return False

    def update(self, now=None):
        """Check activation timeout. Safe to call from the main loop too."""
        current_time = time.monotonic() if now is None else float(now)

        with self._lock:
            if self._active and self._off_at is not None:
                if current_time >= self._off_at:
                    self._force_off_locked()
                    self._last_result = "duration_complete"

    def _watchdog_loop(self):
        while not self._stop_event.wait(self.watchdog_interval):
            try:
                self.update()
            except Exception as error:
                with self._lock:
                    self._force_off_locked()
                    self._last_result = "watchdog_error: {}".format(error)

    def _force_off_locked(self):
        if self._gpio is not None and self._initialized:
            try:
                self._gpio.output(self.pin, self.inactive_level)
            except Exception:
                pass

        self._active = False
        self._off_at = None

    def deactivate(self):
        with self._lock:
            self._force_off_locked()
            if self.enabled:
                self._last_result = "deactivated"

    def status(self):
        with self._lock:
            remaining = 0.0
            if self._active and self._off_at is not None:
                remaining = max(0.0, self._off_at - time.monotonic())

            return {
                "enabled": self.enabled,
                "active": self._active,
                "pin": self.pin,
                "gpio_mode": self._gpio_mode,
                "duration_seconds": self.duration_seconds,
                "cooldown_seconds": self.cooldown_seconds,
                "remaining_seconds": round(remaining, 2),
                "activation_count": self._activation_count,
                "last_result": self._last_result
            }

    def cleanup(self):
        self._stop_event.set()

        if self._watchdog is not None:
            self._watchdog.join(timeout=1.0)

        with self._lock:
            self._force_off_locked()

            if self._gpio is not None and self._initialized:
                try:
                    self._gpio.cleanup(self.pin)
                except Exception:
                    try:
                        self._gpio.cleanup()
                    except Exception:
                        pass

            self._initialized = False
            self._last_result = "cleaned_up"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.cleanup()
        return False
