"""Shared battery model for driving, idling and LLM compute."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BatteryParams:
    """Energy parameters used by :class:`Battery`.

    Capacities and fixed costs are measured in watt-hours (Wh), while
    ``idle_w`` is a power in watts (W).
    """

    capacity_wh: float
    drive_wh_per_m: float
    idle_w: float
    llm_call_wh: float

    def __post_init__(self) -> None:
        values = {
            "capacity_wh": self.capacity_wh,
            "drive_wh_per_m": self.drive_wh_per_m,
            "idle_w": self.idle_w,
            "llm_call_wh": self.llm_call_wh,
        }
        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.capacity_wh <= 0:
            raise ValueError("capacity_wh must be greater than zero")
        for name in ("drive_wh_per_m", "idle_w", "llm_call_wh"):
            if values[name] < 0:
                raise ValueError(f"{name} must be non-negative")


# Interim evaluation presets mirror the current experiments/mock_env.py values.
# The energy rates are placeholders until the team has hardware measurements.
BATTERY_PRESETS: dict[str, BatteryParams] = {
    size: BatteryParams(
        capacity_wh=capacity_wh,
        drive_wh_per_m=0.01,
        idle_w=4.0,
        llm_call_wh=0.05,
    )
    for size, capacity_wh in {
        "small": 0.6,
        "medium": 0.8,
        "large": 1.2,
    }.items()
}


class Battery:
    """Track one shared energy store used by every robot activity."""

    def __init__(self, params: BatteryParams):
        self.p = params
        self.remaining_wh = params.capacity_wh
        self._drained_wh = 0.0
        self._drain_compensation_wh = 0.0

    @property
    def fraction(self) -> float:
        """Return remaining energy as a value in the closed interval [0, 1]."""
        return min(max(self.remaining_wh / self.p.capacity_wh, 0.0), 1.0)

    def drain_drive(self, metres: float) -> None:
        """Use the energy required to drive ``metres``."""
        self._drain(self.energy_for_distance(metres))

    def drain_idle(self, seconds: float) -> None:
        """Use idle power for ``seconds``."""
        self._validate_quantity("seconds", seconds)
        self._drain(self.p.idle_w * seconds / 3600.0)

    def drain_llm_call(self, wh: float | None = None) -> None:
        """Use the energy of one LLM call.

        ``wh`` is the energy the call actually used, as measured by the ranker
        (``LLMAnswer.energy_wh``). Without a measurement, the configured
        ``llm_call_wh`` is used.
        """
        if wh is None:
            self._drain(self.p.llm_call_wh)
            return
        self._validate_quantity("wh", wh)
        self._drain(wh)

    def energy_for_distance(self, metres: float) -> float:
        """Return the driving energy for ``metres`` without draining it."""
        self._validate_quantity("metres", metres)
        return self.p.drive_wh_per_m * metres

    @property
    def depleted(self) -> bool:
        return self.remaining_wh <= 0

    def _drain(self, energy_wh: float) -> None:
        # Repeated floating-point subtractions can leave a tiny positive value
        # when the battery should be exactly empty (for example, 1.0 - 10*0.1).
        if energy_wh == 0.0 or self.depleted:
            return
        if energy_wh >= self.remaining_wh:
            self.remaining_wh = 0.0
            return

        # Kahan summation prevents rounding error from growing with every drain.
        adjusted = energy_wh - self._drain_compensation_wh
        total = self._drained_wh + adjusted
        self._drain_compensation_wh = (total - self._drained_wh) - adjusted
        self._drained_wh = total

        remaining = self.p.capacity_wh - self._drained_wh
        rounding_tolerance = math.ulp(self.p.capacity_wh)
        self.remaining_wh = 0.0 if remaining <= rounding_tolerance else remaining

    @staticmethod
    def _validate_quantity(name: str, value: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite, non-negative value")
