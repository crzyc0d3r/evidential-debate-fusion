"""Restricted belief functions with singleton and whole-frame support."""

from dataclasses import dataclass
from math import fsum, isfinite, log2


def unit(value: float) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or not 0 <= value <= 1):
        raise ValueError("expected a finite value between 0 and 1")
    return float(value)


@dataclass(frozen=True)
class Mass:
    """Singleton positions must refer to the same choices across the panel."""

    singletons: tuple[float, ...]

    def __post_init__(self):
        values = tuple(map(unit, self.singletons))
        if len(values) < 2 or fsum(values) > 1.0:
            raise ValueError("need at least two choices with total mass at most one")
        object.__setattr__(self, "singletons", values)

    @property
    def ignorance(self):
        return 1.0 - fsum(self.singletons)

    def discount(self, trust: float, quality: float):
        factor = unit(trust) * unit(quality)
        return Mass(tuple(value * factor for value in self.singletons))

    def probabilities(self):
        share = self.ignorance / len(self.singletons)
        return tuple(v + share for v in self.singletons)

    def entropy(self):
        return -fsum(p * log2(p) for p in self.probabilities() if p > 0)

    def combine(self, other: "Mass"):
        """Normalize surviving intersections, avoiding cancellation in 1 - K."""
        u, v = self.ignorance, other.ignorance
        survivors = [fsum((a * b, a * v, b * u))
                     for a, b in zip(self.singletons, other.singletons, strict=True)]
        normalizer = fsum([*survivors, u * v])
        if normalizer == 0.0:
            return Mass((0.0,) * len(survivors))
        values = [x / normalizer for x in survivors]
        # Undo rounding overshoot on the largest component only.
        if (excess := fsum(values) - 1) > 0:
            values[values.index(max(values))] -= excess
        return Mass(tuple(values))


def fuse(masses, size: int) -> Mass:
    result = Mass((0.0,) * size)
    for mass in masses:
        result = result.combine(mass)
    return result
