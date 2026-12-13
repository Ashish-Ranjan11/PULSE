import argparse
import json
import random

from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.udp_testbed import run

from src.stress_network import (
    stress_trace, SCENARIOS
)

from src.predictive_policy import (
    PredictivePolicy, reactive_policy
)

from src.policy_ablation import threshold_policy


def paired_ci(baseline, candidate):

    baseline = np.asarray(baseline, dtype=float)
    candidate = np.asarray(candidate, dtype=float)

    assert baseline.shape == candidate.shape

    diff = baseline - candidate

    rng = np.random.default_rng(42)

    indices = rng.integers(
        0, len(diff),
        size=(1000, len(diff))
    )

    means = diff[indices].mean(axis=1)

    lo, hi = np.percentile(means, [2.5, 97.5])

    return {
        "absolute_improvement": float(diff.mean()),
        "relative_improvement_pct": (
            float(100 * diff.mean() / baseline.mean())
            if baseline.mean() != 0 else None
        ),
        "ci95_lower": float(lo),
        "ci95_upper": float(hi),
        "win_rate": float(np.mean(diff > 0)),
    }


def get_seeds(count):

    meta = json.loads(
        Path(
            "data/processed/"
            "action_features.csv.gz.manifest.json"
        ).read_text()
    )

    robustness = json.loads(
        Path(
            "benchmarks/stage5_robustness/"
            "metrics.json"
        ).read_text()
    )

    excluded = (
        set(meta["session_seeds"])
        | set(robustness["seeds"])
        | {62026}
    )

    rng = random.Random(6202613)

    seeds = []

    while len(seeds) < count:

        seed = rng.randrange(2**32)

        if seed not in excluded:

            seeds.append(seed)
            excluded.add(seed)

    return seeds


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--sessions", type=int, default=16
    )

    p.add_argument(
        "--seconds", type=int, default=60
    )

    p.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/stage6b")
    )

    a = p.parse_args()

    if a.sessions < 2 or a.seconds < 12:
        p.error("Use >=2 sessions and >=12 seconds")

    a.out.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(
        "models/stage5/action_models.joblib"
    )

    robustness = json.loads(
        Path(
            "benchmarks/stage5_robustness/"
            "metrics.json"
        ).read_text()
    )

    h = robustness["heuristic"]

    policies = {
        "fixed_15": lambda s: 15,
        "fixed_20": lambda s: 20,
        "fixed_30": lambda s: 30,
        "fixed_60": lambda s: 60,

        "reactive": reactive_policy,

        "tuned_heuristic": partial(
            threshold_policy,
            threshold=h["threshold"],
            hysteresis=h["hysteresis"]
        ),

        "pulse_absolute": PredictivePolicy(
            bundle, "absolute"
        ).choose,

        "pulse_advantage": PredictivePolicy(
            bundle, "advantage"
        ).choose,

        "pulse_risk": PredictivePolicy(
            bundle, "risk"
        ).choose,
    }

    seeds = get_seeds(a.sessions)

    report = {
        "sessions_per_scenario": len(seeds),
        "seconds": a.seconds,
        "seeds": seeds,
        "scenarios": {},
    }

    all_rows = []

    fields = [
        "mean_aoi_ms",
        "bandwidth_kbps",
        "cost",
        "hold_mean_error_m",
        "dr_mean_error_m",
    ]

    for scenario in SCENARIOS:

        print(
            f"\n===== {scenario.upper()} =====",
            flush=True
        )

        rows = []

        pooled_ages = {
            name: [] for name in policies
        }

        for i, seed in enumerate(seeds):

            trace = stress_trace(
                a.seconds, seed, scenario
            )

            for name, policy in policies.items():

                result, ages = run(trace, policy)

                pooled_ages[name].extend(ages)

                result.pop("actions")

                rows.append({
                    "scenario": scenario,
                    "seed": seed,
                    "policy": name,
                    **result,
                })

            print(
                f"Sessions {i+1}/{len(seeds)}",
                flush=True
            )

        all_rows.extend(rows)

        df = pd.DataFrame(rows)

        summary = {}

        for name, group in df.groupby("policy"):

            summary[name] = {
                field: float(group[field].mean())
                for field in fields
            }

            summary[name].update({

                "pooled_p95_aoi_ms": float(
                    np.percentile(
                        pooled_ages[name], 95
                    )
                ),

                "mean_session_p95_dr_error_m": float(
                    group.dr_p95_error_m.mean()
                ),

                "mean_session_p95_decision_ms": float(
                    group.decision_p95_ms.mean()
                ),
            })

        comparisons = {}

        for name in [
            "pulse_absolute",
            "pulse_advantage",
            "pulse_risk"
        ]:

            comparisons[name] = {}

            for baseline in [
                "fixed_15",
                "fixed_20",
                "fixed_30",
                "fixed_60",
                "tuned_heuristic",
            ]:

                comparison = {}

                for metric in [
                    "cost",
                    "mean_aoi_ms",
                    "dr_mean_error_m",
                    "bandwidth_kbps",
                ]:

                    paired = df.pivot(
                        index="seed",
                        columns="policy",
                        values=metric
                    )

                    comparison[metric] = paired_ci(
                        paired[baseline],
                        paired[name]
                    )

                comparisons[name][baseline] = (
                    comparison
                )

        report["scenarios"][scenario] = {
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
                f"P95={r['pooled_p95_aoi_ms']:7.2f} | "
                f"BW={r['bandwidth_kbps']:7.2f} | "
                f"Cost={r['cost']:7.2f} | "
                f"DR={100*r['dr_mean_error_m']:6.2f}cm"
            )

        (a.out/"metrics.json").write_text(
            json.dumps(
                report, indent=2, allow_nan=False
            )
        )

        pd.DataFrame(all_rows).to_csv(
            a.out/"sessions.csv",
            index=False
        )

    print("\n===== PULSE VS TUNED HEURISTIC =====")

    for scenario, result in report[
        "scenarios"
    ].items():

        print(f"\n{scenario.upper()}")

        for name, baselines in result[
            "comparisons"
        ].items():

            comparison = baselines[
                "tuned_heuristic"
            ]

            cost = comparison["cost"]
            dr = comparison["dr_mean_error_m"]

            print(
                f"{name:20s} | "
                f"Cost gain="
                f"{cost['relative_improvement_pct']:+6.2f}% | "
                f"DR gain="
                f"{dr['relative_improvement_pct']:+6.2f}% | "
                f"Cost CI=["
                f"{cost['ci95_lower']:.2f}, "
                f"{cost['ci95_upper']:.2f}]"
            )

    print(f"\nSaved: {a.out}")


if __name__ == "__main__":
    main()
