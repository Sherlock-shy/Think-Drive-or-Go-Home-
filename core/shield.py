"""Safety shield: overrides RL action. Interventions logged; count as failure in eval."""
import math
from core.types import Action

class SafetyShield:
    def __init__(self, battery_margin_wh: float, min_obstacle_dist_m: float):
        self.margin, self.min_dist = battery_margin_wh, min_obstacle_dist_m
        self.interventions = 0

    def filter(self, action: Action, remaining_wh: float, energy_to_dock_wh: float,
               nearest_obstacle_m: float):
        """Return (safe_action, intervened). safe_action None means stop."""
                # rule 1: too close to an obstacle -> stop
        if nearest_obstacle_m < self.min_dist:
            self.interventions += 1
            return None, True
        # rule 2: battery too low (an unknown energy to dock counts as low)
        unknown = math.isnan(energy_to_dock_wh)
        low = unknown or remaining_wh <= energy_to_dock_wh + self.margin
        if low and action != Action.RETURN_DOCK:
            self.interventions += 1
            return Action.RETURN_DOCK, True
        # safe: let the brain's action through
        return action, False
