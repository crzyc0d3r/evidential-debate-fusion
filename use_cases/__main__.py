"""CLI runner for practical evidential debate fusion use cases."""

from __future__ import annotations

import argparse
import json
import sys

from . import list_use_case_slugs, run_all_use_cases


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run practical offline use cases for evidential debate fusion."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for synthetic operational scenarios (default: 42).",
    )
    parser.add_argument(
        "--only",
        choices=list_use_case_slugs(),
        default=None,
        help="Run a single use case by slug instead of all use cases.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    payload = run_all_use_cases(seed=args.seed, only=args.only)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for entry in payload["use_cases"]:
            print(f"=== {entry['title']} ({entry['slug']}) ===")
            print(f"  {entry['summary']}")
            for key, value in entry["metrics"].items():
                print(f"  - {key}: {value}")
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
