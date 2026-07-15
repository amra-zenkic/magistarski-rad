"""Small dependency-free statistical helpers used by analysis scripts."""

from __future__ import annotations

import math


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Return a two-sided 95% Wilson score interval for a binomial proportion."""
    if trials <= 0:
        raise ValueError("Broj pokušaja mora biti pozitivan.")
    if successes < 0 or successes > trials:
        raise ValueError("Broj uspjeha mora biti između 0 i broja pokušaja.")

    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    lower = 0.0 if successes == 0 else max(0.0, center - margin)
    upper = 1.0 if successes == trials else min(1.0, center + margin)
    return lower, upper
