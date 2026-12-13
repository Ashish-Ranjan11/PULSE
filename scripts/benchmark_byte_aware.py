import argparse
import json
import csv
import random

from pathlib import Path
from functools import partial
from collections import Counter

import numpy as np

from src.control_network import (
    Network, HZ, DT, RATES, HORIZON
)

from src.compact_network import CompactNetwork

from src.native_policy import load_native_bundle

from src.predictive_policy import (
    PredictivePolicy,
    BANDWIDTH_WEIGHT,
)

from src.byte_aware_policy import ByteAwarePolicy

from src.policy_ablation import threshold_policy

from src.stress_network import (
    SCENARIOS, stress_trace
)

WARMUP = 450


def fresh_seeds(count):

    excluded = {62026, 63026}

    paths = [
        "data/processed/action_features.csv.gz.manifest.json",
        "benchmarks/stage5_robustness/metrics.json",
        "benchmarks/stage6b/metrics.json",
    ]

    for path in paths:

        p = Path(path)

        if p.exists():

            meta = json.loads(p.read_text())

            excluded.update(
                meta.get("session_seeds", [])
            )

            excluded.update(
                meta.get("seeds", [])
            )

    rng = random.Random(6402614)

    seeds = []

    while len(seeds) < count:

        seed = rng.randrange(2**32)

        if seed not in excluded:

            seeds.append(seed)
            excluded.add(seed)

    return seeds


def rollout(trace, cls, policy):

    net = cls(trace)

    net.advance(60, WARMUP)

    initial_sent = net.sent
    initial_drops = net.queue_drops

    ages = []
    actions = Counter()

    while net.t + HORIZON <= len(trace):

        rate = policy(net.features())

        if rate not in RATES:
            raise ValueError("Invalid action")

        previous = net.t

        net.advance(rate, HORIZON)

        ages.extend([
            r[1] for r in net.reports
            if r[0] > previous
        ])

        actions[rate] += 1

    seconds = (net.t-WARMUP)*DT

    packets = net.sent-initial_sent

    bandwidth = (
        packets * net.wire_bytes * 8
        / seconds / 1000
    )

    mean_age = float(np.mean(ages))

    return {

        "mean_aoi_ms": mean_age,

        "p95_aoi_ms": float(
            np.percentile(ages, 95)
        ),

        "bandwidth_kbps": bandwidth,

        "cost": (
            mean_age
            + BANDWIDTH_WEIGHT*bandwidth
        ),

        "queue_drops": (
            net.queue_drops-initial_drops
        ),

        "degraded_pct": float(
            100*np.mean(
                np.asarray(ages) >= 250
            )
        ),

        "average_rate": (
            sum(r*n for r,n in actions.items())
            / sum(actions.values())
        ),
    }


def paired_comparison(candidate, baseline):

    candidate = np.asarray(candidate)
    baseline = np.asarray(baseline)

    diff = baseline-candidate

    rng = np.random.default_rng(42)

    indices = rng.integers(
        0, len(diff),
        size=(2000, len(diff))
    )

    distribution = diff[indices].mean(axis=1)

    lo, hi = np.percentile(
        distribution, [2.5, 97.5]
    )

    return {

        "cost_gain_pct": float(
            100*diff.mean()/baseline.mean()
        ),

        "absolute_gain": float(diff.mean()),

        "ci95_lower": float(lo),

        "ci95_upper": float(hi),
    }


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--sessions", type=int, default=12
    )

    p.add_argument(
        "--seconds", type=int, default=60
    )

    p.add_argument(
        "--out", type=Path,
        default=Path("benchmarks/stage6f")
    )

    a = p.parse_args()

    if a.sessions < 2 or a.seconds < 12:
        p.error("Use >=2 sessions and >=12 seconds")

    a.out.mkdir(parents=True, exist_ok=True)

    bundle = load_native_bundle()

    h = json.loads(
        Path(
            "benchmarks/stage5_robustness/"
            "metrics.json"
        ).read_text()
    )["heuristic"]

    seeds = fresh_seeds(a.sessions)

    rows = []

    report = {
        "seeds": seeds,
        "seconds": a.seconds,
        "results": {},
    }

    for scenario in SCENARIOS:

        traces = [
            stress_trace(
                a.seconds, seed, scenario
            )
            for seed in seeds
        ]

        for encoding, cls in [
            ("legacy", Network),
            ("compact", CompactNetwork)
        ]:

            label = f"{scenario}/{encoding}"

            print(
                f"\n===== {label.upper()} =====",
                flush=True
            )

            policies = {
                f"fixed_{r}": lambda s, r=r: r
                for r in RATES
            }

            policies.update({

                "tuned_heuristic": partial(
                    threshold_policy,
                    threshold=h["threshold"],
                    hysteresis=h["hysteresis"]
                ),

                "pulse_frozen": PredictivePolicy(
                    bundle, "risk"
                ).choose,

                "pulse_byteaware": ByteAwarePolicy(
                    bundle,
                    wire_bytes=cls.wire_bytes
                ).choose,
            })

            results = {
                name: [] for name in policies
            }

            for seed, trace in zip(seeds, traces):

                for name, policy in policies.items():

                    r = rollout(
                        trace, cls, policy
                    )

                    results[name].append(r)

                    rows.append({
                        "scenario": scenario,
                        "encoding": encoding,
                        "seed": seed,
                        "policy": name,
                        **r
                    })

                print(
                    f"Completed seed {seed}",
                    flush=True
                )

            summary = {}

            for name, values in results.items():

                summary[name] = {

                    field: float(np.mean([
                        r[field] for r in values
                    ]))

                    for field in values[0]
                }

            comparisons = {}

            candidate = [
                r["cost"]
                for r in results[
                    "pulse_byteaware"
                ]
            ]

            for name in (
                "pulse_frozen",
                "fixed_30",
                "fixed_60",
                "fixed_90",
                "tuned_heuristic"
            ):

                baseline = [
                    r["cost"]
                    for r in results[name]
                ]

                comparisons[name] = (
                    paired_comparison(
                        candidate, baseline
                    )
                )

            report["results"][label] = {
                "summary": summary,
                "comparisons": comparisons,
            }

            for name, r in sorted(
                summary.items(),
                key=lambda item: item[1]["cost"]
            ):

                print(
                    f"{name:20s} | "
                    f"AoI={r['mean_aoi_ms']:7.2f} | "
                    f"P95={r['p95_aoi_ms']:7.2f} | "
                    f"BW={r['bandwidth_kbps']:6.2f} | "
                    f"Cost={r['cost']:7.2f} | "
                    f"Rate={r['average_rate']:5.1f}"
                )

            (a.out/"metrics.json").write_text(
                json.dumps(
                    report,
                    indent=2,
                    allow_nan=False
                )
            )

            with (
                a.out/"sessions.csv"
            ).open("w", newline="") as f:

                writer = csv.DictWriter(
                    f, fieldnames=rows[0].keys()
                )

                writer.writeheader()
                writer.writerows(rows)

    print("\n===== COMPACT NETWORK RESULTS =====")

    for scenario in SCENARIOS:

        r = report["results"][
            f"{scenario}/compact"
        ]

        print(f"\n{scenario.upper()}")

        for name, comparison in r[
            "comparisons"
        ].items():

            print(
                f"ByteAware vs {name:20s} | "
                f"Gain={comparison['cost_gain_pct']:+6.2f}% | "
                f"95%CI=["
                f"{comparison['ci95_lower']:.2f}, "
                f"{comparison['ci95_upper']:.2f}]"
            )

    print("\nBENCHMARK COMPLETE")
    print("Saved:", a.out)


if __name__ == "__main__":
    main()
