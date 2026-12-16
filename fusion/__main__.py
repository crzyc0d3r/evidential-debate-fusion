"""A two-round inventory decision with conflicting sources."""

import argparse

from .masses import Mass
from .trust import Opinion, debate


CASES = {
    "directory": ((0.90, 0), 0.65, "Yesterday's branch directory lists the item in stock."),
    "flyer": ((0.90, 0), 0.65, "A regional flyer advertises this item for the week."),
    "scan": ((0, 0.95), 1.0, "A fresh on-site count found zero units in all bins."),
}


def run(referee=None):
    panel = {name: Opinion(Mass(vector), referee(note) if referee else quality)
             for name, (vector, quality, note) in CASES.items()}
    choices = ("available", "sold out")
    votes = [max(range(2), key=op.mass.singletons.__getitem__) for op in panel.values()]
    print(f"Majority: {choices[max(range(2), key=votes.count)]}. Ground truth: sold out.")
    trust = None
    for number in (1, 2):
        joint, updates = debate(panel, trust)
        probs = joint.probabilities()
        answer = "tie" if probs[0] == probs[1] else choices[probs.index(max(probs))]
        print(f"Round {number}: available={probs[0]:.3f} sold out={probs[1]:.3f} "
              f"ignorance mass={joint.ignorance:.3f} decision={answer}")
        for name, row in updates.items():
            print(f"  {name:10} quality={row.quality:.2f} gain={row.gain_bits:+.4f} bits "
                  f"trust={row.previous:.2f} -> {row.current:.2f}")
        trust = {name: row.current for name, row in updates.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Rate three sample statements online.")
    args = parser.parse_args()
    if args.live:
        from .referee import rate
        try:
            run(rate)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"Referee unavailable or invalid response ({type(exc).__name__}). "
                         "Check model access and OPENAI_API_KEY or omit --live.")
    else:
        run()
