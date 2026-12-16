"""Round-by-round leave-one-out scoring with simultaneous trust evolution."""

from dataclasses import dataclass

from .masses import Mass, fuse, unit


@dataclass(frozen=True)
class Opinion:
    mass: Mass
    quality: float


@dataclass(frozen=True)
class Update:
    previous: float
    quality: float
    gain_bits: float
    current: float


def adjust(trust: float, gain: float, quality: float) -> float:
    # Differences within numerical noise are treated as zero.
    if gain > 1e-12:
        step = 0.05
    elif gain < -1e-12 and quality >= 0.8:
        step = 0.4
    else:
        step = -0.05
    return min(1.0, max(0.0, trust + step))


def debate(panel: dict[str, Opinion], trust: dict[str, float] | None = None):
    if not panel:
        raise ValueError("empty panel")
    if trust is None:
        trust = dict.fromkeys(panel, 0.5)
    if trust.keys() != panel.keys():
        raise ValueError("supply trust for exactly the panel members")
    size = len(next(iter(panel.values())).mass.singletons)
    # Stable order also defines how a degenerate total-conflict step is folded.
    calibrated = {name: panel[name].mass.discount(trust[name], panel[name].quality)
                  for name in sorted(panel)}
    joint = fuse(calibrated.values(), size)
    baseline = joint.entropy()
    updates = {}
    for name in calibrated:
        others = (mass for agent, mass in calibrated.items() if agent != name)
        gain = fuse(others, size).entropy() - baseline
        quality = panel[name].quality
        before = unit(trust[name])
        updates[name] = Update(before, quality, gain, adjust(before, gain, quality))
    return joint, updates
