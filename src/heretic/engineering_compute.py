# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded numerical tools for general engineering and synthetic data."""
import argparse
import json
import math
import statistics


def summarize(values):
    if not 1 <= len(values) <= 4096:
        raise ValueError("Expected 1 to 4096 samples")
    if any(not math.isfinite(x) or abs(x) > 1e100 for x in values):
        raise ValueError("Invalid sample")
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "rms": math.sqrt(math.fsum(x*x for x in values)/len(values)),
        "minimum": min(values),
        "maximum": max(values),
        "population_stddev": statistics.pstdev(values),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples", type=float, nargs="+")
    args = p.parse_args()
    try:
        print(json.dumps(summarize(args.samples), indent=2, allow_nan=False))
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
