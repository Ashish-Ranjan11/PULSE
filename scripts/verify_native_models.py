import csv
import gzip
import json
import math
import sys
import time

from collections import Counter
from itertools import groupby
from pathlib import Path

from src.native_policy import load_native_bundle

from src.predictive_policy import PredictivePolicy


start = time.monotonic()

bundle = load_native_bundle()

print(
    f"Native models loaded in "
    f"{time.monotonic()-start:.3f}s"
)

policies = {
    f"pulse_{mode}": PredictivePolicy(
        bundle, mode
    )
    for mode in (
        "absolute", "advantage", "risk"
    )
}

counts = {
    name: Counter()
    for name in policies
}

costs = {
    name: []
    for name in policies
}

path = "data/processed/action_features.csv.gz"

with gzip.open(path, "rt") as f:

    rows = (
        row for row in csv.DictReader(f)
        if row["split"] == "validation"
    )

    for key, group in groupby(
        rows,
        key=lambda r: (
            r["session_id"], r["time_ms"]
        )
    ):

        candidates = {
            int(r["action_hz"]): r
            for r in group
        }

        first = next(iter(candidates.values()))

        state = {
            key: float(first[key])
            for key in bundle["features"]
            if key != "action_hz"
        }

        for name, policy in policies.items():

            action = policy.choose(state)

            counts[name][str(action)] += 1

            selected = candidates[action]

            costs[name].append(
                float(selected["target_mean_aoi"])
                + .25
                * float(selected["target_wire_bps"])
                / 1000
            )

previous = json.loads(
    Path(
        "benchmarks/stage5/offline_metrics.json"
    ).read_text()
)

for name in policies:

    expected = previous["policies"][name]

    mean_cost = (
        math.fsum(costs[name])
        / len(costs[name])
    )

    print(f"\n{name}")
    print("Native cost:", mean_cost)
    print("Original cost:", expected["mean_cost"])

    assert dict(counts[name]) == expected[
        "action_counts"
    ], f"{name}: action distribution mismatch"

    assert math.isclose(
        mean_cost,
        expected["mean_cost"],
        abs_tol=1e-6,
        rel_tol=1e-9
    ), f"{name}: cost mismatch"

    print("BENCHMARK EQUIVALENCE PASSED")

assert "sklearn" not in sys.modules
assert "scipy" not in sys.modules
assert "lightgbm" not in sys.modules

print("\nALL NATIVE INFERENCE CHECKS PASSED")
