"""Safety shield: overrides RL action. Interventions logged; count as failure in eval."""
from core.types import Action


class SafetyShield:
    def __init__(self, battery_margin_wh: float, min_obstacle_dist_m: float):
        self.margin, self.min_dist = battery_margin_wh, min_obstacle_dist_m
        self.interventions = 0

    def filter(self, action: Action, remaining_wh: float, energy_to_dock_wh: float,
               nearest_obstacle_m: float):
        """Return (safe_action, intervened). safe_action None means stop."""
        raise NotImplementedError
