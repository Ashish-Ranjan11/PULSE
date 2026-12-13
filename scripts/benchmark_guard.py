import argparse
import csv
import json
import random

from itertools import product
from pathlib import Path

import numpy as np

from src.control_network import RATES

from src.compact_network import CompactNetwork

from src.native_policy import load_native_bundle

from src.predictive_policy import PredictivePolicy

from src.byte_aware_policy import ByteAwarePolicy

from src.size_aware_policy import SizeAwarePolicy

from src.guarded_policy import GuardedPolicy

from src.stress_network import (
    SCENARIOS, stress_trace
)

from scripts.benchmark_byte_aware import (
    rollout, paired_comparison
)

from scripts.train_size_aware import rule_policy


def fresh_seeds(count, seed):

    excluded = {62026, 63026}

    paths = [

        Path(
            "data/processed/"
            "action_features.csv.gz.manifest.json"
        ),

        Path(
            "benchmarks/stage5_robustness/metrics.json"
        ),

        Path("benchmarks/stage6b/metrics.json"),

        Path("benchmarks/stage6f/metrics.json"),

        Path("benchmarks/stage6f_smoke/metrics.json"),

        Path(
            "benchmarks/stage6g/model_manifest.json"
        ),

        Path(
            "benchmarks/stage6g_smoke/model_manifest.json"
        ),
    ]

    paths.extend(
        Path("benchmarks").glob(
            "stage6h*/metrics.json"
        )
    )

    for path in paths:

        if not path.exists():
            continue

        meta = json.loads(path.read_text())

        for key in [

            "seeds",
            "session_seeds",
            "tuning_seeds",
            "development_seeds",
            "evaluation_seeds"

        ]:

            excluded.update(meta.get(key, []))

        for session in meta.get(
            "train_sessions", []
        ):

            excluded.add(session["seed"])

    rng = random.Random(seed)

    seeds = []

    while len(seeds) < count:

        value = rng.randrange(2**32)

        if value not in excluded:

            excluded.add(value)
            seeds.append(value)

    return seeds


def evaluate(trace, factory):

    policy = factory()

    result = rollout(
        trace,
        CompactNetwork,
        policy.choose
        if hasattr(policy, "choose")
        else policy
    )

    if isinstance(policy, GuardedPolicy):

        total = sum(
            policy.decisions.values()
        )

        result["guarded_pct"] = (
            100
            * policy.decisions["guarded"]
            / max(1, total)
        )

        result["transitions"] = (
            policy.transitions
        )

    else:

        result["guarded_pct"] = 0.0
        result["transitions"] = 0

    return result


def tune(factory, traces, label):

    trials = []

    for threshold, cap, recovery in product(

        (100, 150, 225),
        (30, 45, 60),
        (1, 3)

    ):

        config = {
            "threshold": threshold,
            "rate_cap": cap,
            "recovery_windows": recovery
        }

        results = [

            evaluate(
                trace,
                lambda: factory(config)
            )

            for trace in traces
        ]

        cost = float(np.mean([
            r["cost"] for r in results
        ]))

        trials.append({
            **config,
            "cost": cost
        })

        print(
            f"{label} | {config} | "
            f"Cost={cost:.3f}",
            flush=True
        )

    best = min(
        trials,
        key=lambda r: r["cost"]
    )

    config = {
        k: v for k, v in best.items()
        if k != "cost"
    }

    return config, trials


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--tune-seeds", type=int, default=4
    )

    p.add_argument(
        "--eval-seeds", type=int, default=16
    )

    p.add_argument(
        "--seconds", type=int, default=60
    )

    p.add_argument(
        "--seed", type=int, default=6402815
    )

    p.add_argument(
        "--out", type=Path,
        default=Path("benchmarks/stage6h")
    )

    a = p.parse_args()

    if (
        a.tune_seeds < 1
        or a.eval_seeds < 2
        or a.seconds < 12
    ):
        p.error("Invalid benchmark parameters")

    a.out.mkdir(
        parents=True, exist_ok=True
    )

    if (a.out/"metrics.json").exists():
        raise RuntimeError(
            "Choose a new output directory"
        )

    seeds = fresh_seeds(
        a.tune_seeds+a.eval_seeds,
        a.seed
    )

    tuning = seeds[:a.tune_seeds]
    evaluation = seeds[a.tune_seeds:]

    assert not set(tuning) & set(evaluation)

    bundle = load_native_bundle()

    trained = SizeAwarePolicy(
        "benchmarks/stage6g", 63
    )

    old = ByteAwarePolicy(
        bundle, 63, mode="advantage"
    )

    risk = ByteAwarePolicy(
        bundle, 63, mode="risk"
    )

    frozen = PredictivePolicy(
        bundle, "risk"
    )

    def hybrid(config):

        return GuardedPolicy(
            trained.choose,
            old.choose,
            **config
        )

    def rule_guard(config):

        return GuardedPolicy(
            lambda s: 90,
            lambda s: config["rate_cap"],
            **config
        )

    traces = [

        stress_trace(
            a.seconds, seed, scenario
        )

        for seed in tuning
        for scenario in SCENARIOS
    ]

    print("===== TUNING ML GUARD =====")

    hconfig, htrials = tune(
        hybrid, traces, "PULSE-Guard"
    )

    print("===== TUNING RULE GUARD =====")

    rconfig, rtrials = tune(
        rule_guard, traces, "Rule-Guard"
    )

    print("Best hybrid:", hconfig)
    print("Best rule:", rconfig)

    previous = json.loads(
        Path(
            "benchmarks/stage6g/metrics.json"
        ).read_text()
    )

    h = previous[
        "tuned_baselines"
    ]["63"]

    factories = {

        f"fixed_{r}":
            lambda r=r: (lambda s: r)

        for r in RATES
    }

    factories.update({

        "pulse_frozen":
            lambda: frozen,

        "pulse_byteaware":
            lambda: risk,

        "byteaware_advantage":
            lambda: old,

        "pulse_sizeaware":
            lambda: trained,

        "tuned_size_rule":
            lambda: rule_policy(
                h["low"],
                h["high"],
                h["threshold"]
            ),

        "rule_guard":
            lambda: rule_guard(rconfig),

        "pulse_guard":
            lambda: hybrid(hconfig),
    })

    report = {

        "tuning_seeds": tuning,
        "evaluation_seeds": evaluation,
        "seconds": a.seconds,
        "wire_bytes": 63,

        "hybrid_config": hconfig,
        "rule_config": rconfig,

        "hybrid_tuning_trials": htrials,
        "rule_tuning_trials": rtrials,

        "results": {}
    }

    rows = []

    for scenario in SCENARIOS:

        print(
            f"\n===== {scenario.upper()} =====",
            flush=True
        )

        results = {
            name: [] for name in factories
        }

        for seed in evaluation:

            trace = stress_trace(
                a.seconds, seed, scenario
            )

            for name, factory in factories.items():

                r = evaluate(trace, factory)

                results[name].append(r)

                rows.append({
                    "scenario": scenario,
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

        candidate = [

            r["cost"]

            for r in results["pulse_guard"]
        ]

        comparisons = {}

        for name, values in results.items():

            if name == "pulse_guard":
                continue

            comparisons[name] = paired_comparison(
                candidate,
                [r["cost"] for r in values]
            )

        report["results"][scenario] = {

            "summary": summary,
            "comparisons": comparisons
        }

        for name, r in sorted(

            summary.items(),

            key=lambda item: item[1]["cost"]

        ):

            print(

                f"{name:22s} | "
                f"AoI={r['mean_aoi_ms']:7.2f} | "
                f"P95={r['p95_aoi_ms']:7.2f} | "
                f"BW={r['bandwidth_kbps']:6.2f} | "
                f"Cost={r['cost']:7.2f} | "
                f"Rate={r['average_rate']:5.1f} | "
                f"Guard={r['guarded_pct']:5.1f}%"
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
                f,
                fieldnames=rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(rows)

    print("\n===== PULSE GUARD COMPARISONS =====")

    for scenario, result in report[
        "results"
    ].items():

        print(f"\n{scenario.upper()}")

        for name in [

            "fixed_30",
            "fixed_60",
            "fixed_90",
            "pulse_sizeaware",
            "pulse_byteaware",
            "byteaware_advantage",
            "tuned_size_rule",
            "rule_guard"

        ]:

            c = result["comparisons"][name]

            print(

                f"vs {name:22s} | "
                f"Gain={c['cost_gain_pct']:+6.2f}% | "
                f"Absolute CI=["
                f"{c['ci95_lower']:.2f}, "
                f"{c['ci95_upper']:.2f}]"
            )

    print("\nGUARDED SCHEDULING BENCHMARK COMPLETE")
    print("Saved:", a.out)


if __name__ == "__main__":
    main()
