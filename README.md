# Evidential debate fusion

Two sources say an item is available. A fresh count finds none. The first ballot favors the majority, yet the physical count has stronger evidence. This small Python model shows how retaining uncertainty and rewarding well-supported disagreement can change a second ballot.

## Run the example

Use Python 3.11 or later from this directory. No packages or keys are required.

```sh
python -m fusion
python -m unittest discover -s tests -v
```

The offline fixture assigns two older reports quality 0.65 and the count quality 1.00. Each agent starts with trust 0.50. The scan increases disagreement on the first pass, so its trust rises to 0.90. Support for “sold out” moves from 0.484 to 0.827 across two rounds. Ground truth is displayed for comparison and never enters the calculation.

## How a round works

1. Each agent assigns nonnegative confidence to the same ordered alternatives. Any unassigned mass represents ignorance. Multiply each confidence by trust and evidence quality, moving the discounted mass back to ignorance.
2. Intersect each pair of focal sets. Normalize surviving terms by their sum, equal to one minus the conflicting mass. Total conflict gives complete ignorance. This fallback can make the fold order matter, so agents are ordered by name.
3. Divide ignorance equally among alternatives and add their singleton masses. These probabilities sum to one. The separately printed ignorance mass is already included.
4. Measure information gain in bits as Shannon entropy without each agent minus entropy with all agents. Apply the adjustments below simultaneously, limiting trust to the interval from zero to one. Gains within 1e-12 bits of zero count as zero.

| Condition | Trust change |
| --- | ---: |
| Positive gain | +0.05 |
| Negative gain with quality at least 0.80 | +0.40 |
| Any other case | -0.05 |

```mermaid
flowchart TD
    A["Opinions and quality scores"] --> B["Discount by current trust"]
    B --> C["Fuse all opinions"]
    B --> D["Repeat with each agent omitted"]
    C --> E["Compare entropies"]
    D --> E
    E --> F["Update all trust scores"]
    F --> B
    C --> G["Report decision probabilities"]
```

The synthetic panel reuses the same opinions across rounds to isolate trust changes. A reduction in uncertainty does not guarantee a correct answer. Correlated sources and a poor judge can reinforce mistakes. These numbers illustrate the aggregation method and do not reproduce a benchmark.

## Optional online referee

To request live ratings, supply `OPENAI_API_KEY` through your environment and run `python -m fusion --live`. You can set `OPENAI_MODEL` to override the default `gpt-4.1-mini`. This sends the three fictional statements to the [OpenAI Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create) and may incur charges. Results can vary. A failed or invalid rating stops the live run. Omit the flag to use fixed scores even when credentials are available.

## Code map

| File | Responsibility |
| --- | --- |
| `fusion/__init__.py` | Declares the package. |
| `fusion/masses.py` | Validates confidence vectors and implements discounting, combination, probability conversion and entropy. |
| `fusion/trust.py` | Computes counterfactuals from one fixed panel and returns a trace of trust changes. |
| `fusion/referee.py` | Adapts one short evidence statement into a validated rating on explicit request. |
| `fusion/__main__.py` | Supplies the inventory fixture, vote count and round reports. |
| `tests/__init__.py` | Enables test discovery. |
| `tests/test_fusion.py` | Checks the mathematics, panel behavior and offline and mocked online paths. |

## Source

[**Beyond Debate Collapse: Evidential Aggregation in Multi-Agent Debate under Epistemic Uncertainty**](https://arxiv.org/abs/2612.15896) describes the representation, aggregation and trust updates in sections 3.2–3.5, with the coefficients in section 4.1 and conflict handling in appendix A.1.
