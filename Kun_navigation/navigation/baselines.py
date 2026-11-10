"""Pure ask/no-ask decisions; these functions do NOT call an LLM."""
from math import isfinite


def should_ask(policy, step, scores=(), period=3, threshold=0.1):
    """Higher scores are better. Threshold uses absolute top-two score gap.

    Steps are zero-based; periodic asks at 0, period, 2*period ... .
    Threshold asks at gap <= threshold; fewer than two choices means no ask.
    Score units/threshold must be agreed with the integrated controller.
    """
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError('step must be a non-negative integer')
    if policy == 'never':
        return False
    if policy == 'always':
        return True
    if policy == 'periodic':
        if not isinstance(period, int) or isinstance(period, bool) or period < 1:
            raise ValueError('period must be a positive integer')
        return step % period == 0
    if policy == 'threshold':
        values = sorted((float(x) for x in scores), reverse=True)
        if not isfinite(threshold) or threshold < 0 or not all(isfinite(x) for x in values):
            raise ValueError('finite scores and non-negative finite threshold required')
        return len(values) >= 2 and values[0] - values[1] <= threshold
    raise ValueError('unknown policy: ' + str(policy))
