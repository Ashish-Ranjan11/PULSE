import argparse
import json
import random

from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.control_network import RATES, make_trace

from src.predictive_policy import (
    PredictivePolicy,
    reactive_policy,
    aimd_policy,
    RISK_WEIGHT,
    SWITCH_WEIGHT,
)

from src.policy_ablation import (
    AblationPolicy,
    threshold_policy,
)

from src.stress_network import (
    SCENARIOS,
    stress_trace,
)

from scripts.benchmark_closed_loop import (
    simulate_policy,
    paired_bootstrap,
    oracle_policy,
)

META = Path(
    "data/processed/"
    "action_features.csv.gz.manifest.json"
)


def tune_heuristic(meta):

    ids = [
        int(sid)
        for sid, split in
        meta["session_splits"].items()
        if split == "validation"
    ]

    traces = [
        make_trace(
            meta["seconds"],
            meta["session_seeds"][sid]
        )
        for sid in ids
    ]

    results = []

    for threshold in [
        50, 75, 100, 125, 150, 200, 250
    ]:

        for hysteresis in [0, 25]:

            policy = partial(
                threshold_policy,
                threshold=threshold,
                hysteresis=hysteresis
            )

            costs = [
                simulate_policy(trace, policy)[0]["cost"]
                for trace in traces
            ]

            results.append({
                "threshold": threshold,
                "hysteresis": hysteresis,
                "cost": float(np.mean(costs)),
            })

    best = min(
        results,
        key=lambda r: r["cost"]
    )

    return best, results


def fresh_seeds(meta, count):

    excluded = set(meta["session_seeds"])

    rng = random.Random(20261213)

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
        "--sessions", type=int, default=24
    )

    p.add_argument(
        "--seconds", type=int, default=60
    )

    p.add_argument(
        "--out",
        type=Path,
        default=Path(
            "benchmarks/stage5_robustness"
        )
    )

    a = p.parse_args()

    if a.sessions < 2 or a.seconds < 12:
        p.error("Use >=2 sessions and >=12 seconds")

    a.out.mkdir(parents=True, exist_ok=True)

    meta = json.loads(META.read_text())

    bundle = joblib.load(
        "models/stage5/action_models.joblib"
    )

    print(
        "Tuning heuristic on validation sessions...",
        flush=True
    )

    best, tuning_results = tune_heuristic(meta)

    print(
        "Best heuristic:",
        json.dumps(best),
        flush=True
    )

    policies = {
        f"fixed_{r}": lambda s, r=r: r
        for r in RATES
    }

    policies.update({

        "reactive": reactive_policy,

        "aimd": aimd_policy,

        "tuned_heuristic": partial(
            threshold_policy,
            threshold=best["threshold"],
            hysteresis=best["hysteresis"]
        ),

        "pulse_absolute": PredictivePolicy(
            bundle, "absolute"
        ).choose,

        "pulse_advantage": AblationPolicy(
            bundle
        ).choose,

        "pulse_risk_only": AblationPolicy(
            bundle,
            risk_weight=RISK_WEIGHT
        ).choose,

        "pulse_switch_only": AblationPolicy(
            bundle,
            switch_weight=SWITCH_WEIGHT
        ).choose,

        "pulse_full": AblationPolicy(
            bundle,
            risk_weight=RISK_WEIGHT,
            switch_weight=SWITCH_WEIGHT
        ).choose,

        "oracle": oracle_policy,
    })

    seeds = fresh_seeds(meta, a.sessions)

    rows = []

    report = {
        "sessions_per_scenario": a.sessions,
        "seconds": a.seconds,
        "seeds": seeds,
        "heuristic": best,
        "heuristic_tuning": tuning_results,
        "scenarios": {},
    }

    for scenario in SCENARIOS:

        print(
            f"\n===== {scenario.upper()} =====",
            flush=True
        )

        scenario_rows = []

        pooled = {
            name: [] for name in policies
        }

        timings = {
            name: [] for name in policies
        }

        for j, seed in enumerate(seeds):

            trace = stress_trace(
                a.seconds, seed, scenario
            )

            for name, policy in policies.items():

                row, ages, elapsed = simulate_policy(
                    trace,
                    policy,
                    is_oracle=(name == "oracle")
                )

                row.update({
                    "scenario": scenario,
                    "seed": seed,
                    "policy": name,
                })

                scenario_rows.append(row)

                pooled[name].extend(ages)
                timings[name].extend(elapsed)

            if (
                (j+1) % 6 == 0
                or j+1 == len(seeds)
            ):

                print(
                    f"{j+1}/{len(seeds)} sessions",
                    flush=True
                )

        rows.extend(scenario_rows)

        df = pd.DataFrame(scenario_rows)

        summary = {}

        for name, group in df.groupby("policy"):

            fields = [
                "mean_aoi_ms",
                "bandwidth_kbps",
                "cost",
                "aoi_violation_pct",
                "degraded_pct",
                "switches_per_min",
            ]

            r = {
                f: float(group[f].mean())
                for f in fields
            }

            r["p95_aoi_ms"] = float(
                np.percentile(pooled[name], 95)
            )

            r["p99_aoi_ms"] = float(
                np.percentile(pooled[name], 99)
            )

            r["decision_p95_ms"] = float(
                np.percentile(timings[name], 95)
            )

            summary[name] = r

        paired = df.pivot(
            index="seed",
            columns="policy",
            values="cost"
        )

        comparisons = {}

        for name in policies:

            if not name.startswith("pulse"):
                continue

            comparisons[name] = {}

            for baseline in [
                "fixed_20",
                "fixed_30",
                "tuned_heuristic",
                "reactive",
                "aimd"
            ]:

                comparisons[name][baseline] = (
                    paired_bootstrap(
                        paired[name],
                        paired[baseline]
                    )
                )

        # Isolate individual penalty contributions.
        ablation = {}

        for name in [
            "pulse_risk_only",
            "pulse_switch_only",
            "pulse_full"
        ]:

            ablation[name] = paired_bootstrap(
                paired[name],
                paired["pulse_advantage"]
            )

        report["scenarios"][scenario] = {
            "summary": summary,
            "comparisons": comparisons,
            "ablation": ablation,
        }

        for name, r in sorted(
            summary.items(),
            key=lambda item: item[1]["cost"]
        ):

            print(
                f"{name:22s} | "
                f"AoI={r['mean_aoi_ms']:7.2f} | "
                f"P95={r['p95_aoi_ms']:7.2f} | "
                f"BW={r['bandwidth_kbps']:7.2f} | "
                f"Cost={r['cost']:7.2f} | "
                f"Switch/min={r['switches_per_min']:5.1f}"
            )

        # Save intermediate results after each scenario.
        (a.out/"metrics.json").write_text(
            json.dumps(
                report, indent=2, allow_nan=False
            )
        )

        pd.DataFrame(rows).to_csv(
            a.out/"sessions.csv",
            index=False
        )

    print("\n===== PULSE VS TUNED HEURISTIC =====")

    for scenario, result in report[
        "scenarios"
    ].items():

        print(f"\n{scenario.upper()}")

        for name, comparison in result[
            "comparisons"
        ].items():

            r = comparison["tuned_heuristic"]

            print(
                f"{name:22s} | "
                f"Improvement="
                f"{r['relative_cost_reduction_pct']:6.2f}% | "
                f"95%CI=[{r['ci95_lower']:.2f}, "
                f"{r['ci95_upper']:.2f}]"
            )

    print(f"\nSaved: {a.out}")


if __name__ == "__main__":
    main()
