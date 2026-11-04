"""Shared battery model: driving + idle + LLM compute."""
from dataclasses import dataclass


@dataclass
class BatteryParams:
    capacity_wh: float
    drive_wh_per_m: float
    idle_w: float
    llm_call_wh: float  # measured on our hardware


class Battery:
    def __init__(self, params: BatteryParams):
        self.p = params
        self.remaining_wh = params.capacity_wh

    @property
    def fraction(self) -> float:
        raise NotImplementedError

    def drain_drive(self, metres: float) -> None:
        raise NotImplementedError

    def drain_idle(self, seconds: float) -> None:
        raise NotImplementedError

    def drain_llm_call(self) -> None:
        raise NotImplementedError

    def energy_for_distance(self, metres: float) -> float:
        raise NotImplementedError

    @property
    def depleted(self) -> bool:
        return self.remaining_wh <= 0
