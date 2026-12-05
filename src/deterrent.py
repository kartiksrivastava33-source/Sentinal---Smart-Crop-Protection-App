"""
Safe relay controller for the Smart Crop Protection system.

Laptop:
    Keep enabled=False. No Jetson.GPIO import or hardware access is attempted.

Jetson Nano:
    Install the Jetson.GPIO package supplied for the installed JetPack image.
    Enable the controller and connect a suitable relay driver board.

IMPORTANT:
    Never connect an ultrasonic transducer directly to a Jetson GPIO pin.
    Use a properly rated relay/MOSFET driver and an appropriate power supply.
"""

from __future__ import annotations
from src.alert_manager import AlertManager
import importlib
import logging
import platform
import time
from types import ModuleType
from typing import Optional

logger = logging.getLogger(__name__)


class DeterrentController:
    """Controls a relay output with activation duration and cooldown."""

    def __init__(
        self,
        enabled: bool = False,
        pin: int = 18,
        active_level: int = 1,
        inactive_level: int = 0,
        duration_seconds: float = 5.0,
        cooldown_seconds: float = 30.0,
        gpio_mode: str = "BOARD",
        gpio_module: Optional[ModuleType] = None,
    ) -> None:
        if active_level not in (0, 1):
            raise ValueError("active_level must be 0 or 1")
        if inactive_level not in (0, 1):
            raise ValueError("inactive_level must be 0 or 1")
        if active_level == inactive_level:
            raise ValueError("active_level and inactive_level must be different")
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be greater than 0")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds cannot be negative")
        if gpio_mode not in ("BOARD", "BCM"):
            raise ValueError("gpio_mode must be 'BOARD' or 'BCM'")

        self.enabled = enabled
        self.pin = pin
        self.active_level = active_level
        self.inactive_level = inactive_level
        self.duration_seconds = float(duration_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.gpio_mode = gpio_mode

        self.GPIO: Optional[ModuleType] = gpio_module
        self.is_active = False
        self.last_activation: Optional[float] = None
        self.last_off: Optional[float] = None
        self._off_at: Optional[float] = None
        self._owns_gpio = False

        if not self.enabled:
            logger.info("Deterrent disabled; GPIO will not be initialized.")
            return

        if platform.system() != "Linux" and gpio_module is None:
            raise RuntimeError(
                "Jetson GPIO is only available on the Jetson/Linux device. "
                "Keep enabled=False when running on Windows."
            )

        if self.GPIO is None:
            try:
                # Dynamic import avoids Pylance's unresolved-import warning on
                # Windows development machines where Jetson.GPIO is absent.
                self.GPIO = importlib.import_module("Jetson.GPIO")
            except ImportError as exc:
                raise RuntimeError(
                    "Jetson.GPIO is not installed. Install the Jetson.GPIO "
                    "package on the Jetson Nano, or keep deterrent disabled."
                ) from exc

        self._initialize_gpio()

    def _initialize_gpio(self) -> None:
        """Configure the selected pin and ensure the relay starts OFF."""
        if self.GPIO is None:
            raise RuntimeError("GPIO module is not initialized")

        gpio = self.GPIO
        mode = gpio.BOARD if self.gpio_mode == "BOARD" else gpio.BCM
        gpio.setwarnings(False)
        gpio.setmode(mode)

        # Use GPIO constants rather than arbitrary int variables. This also
        # satisfies the Jetson.GPIO type stubs used by Pylance.
        initial_value = gpio.HIGH if self.inactive_level == 1 else gpio.LOW
        gpio.setup(self.pin, gpio.OUT, initial=initial_value)
        self._owns_gpio = True
        logger.info(
            "Deterrent GPIO initialized: pin=%s mode=%s; relay is OFF",
            self.pin,
            self.gpio_mode,
        )

    def activate(self, now: Optional[float] = None) -> bool:
        """
        Turn the relay ON if enabled and cooldown has elapsed.

        Returns True only when an activation was actually issued.
        """
        if not self.enabled or self.GPIO is None:
            return False

        current_time = time.monotonic() if now is None else float(now)

        # If already active, do not extend the activation indefinitely.
        if self.is_active:
            self.update(current_time)
            return False

        if self.last_activation is not None:
            elapsed = current_time - self.last_activation
            if elapsed < self.cooldown_seconds:
                return False

        output_value = (
            self.GPIO.HIGH if self.active_level == 1 else self.GPIO.LOW
        )
        self.GPIO.output(self.pin, output_value)

        self.is_active = True
        self.last_activation = current_time
        self._off_at = current_time + self.duration_seconds

        logger.warning(
            "[DETERRENT] Activated for %.1f seconds",
            self.duration_seconds,
        )
        return True

    def update(self, now: Optional[float] = None) -> None:
        """Call repeatedly from the main loop to turn the relay OFF on time."""
        if not self.enabled or not self.is_active or self._off_at is None:
            return

        current_time = time.monotonic() if now is None else float(now)
        if current_time >= self._off_at:
            self.deactivate(current_time)

    def deactivate(self, now: Optional[float] = None) -> None:
        """Immediately turn the relay OFF."""
        if self.GPIO is None:
            self.is_active = False
            self._off_at = None
            return

        if self.is_active:
            output_value = (
                self.GPIO.HIGH if self.inactive_level == 1 else self.GPIO.LOW
            )
            self.GPIO.output(self.pin, output_value)
            self.last_off = time.monotonic() if now is None else float(now)
            logger.info("[DETERRENT] Deactivated")

        self.is_active = False
        self._off_at = None

    def cleanup(self) -> None:
        """Safely switch OFF and release GPIO resources."""
        try:
            self.deactivate()
        finally:
            if self.GPIO is not None and self._owns_gpio:
                try:
                    self.GPIO.cleanup(self.pin)
                except Exception:
                    logger.exception("GPIO cleanup failed")
                self._owns_gpio = False

    def __enter__(self) -> "DeterrentController":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.cleanup()
