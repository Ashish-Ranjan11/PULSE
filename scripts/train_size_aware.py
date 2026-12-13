import argparse
import csv
import json
import random

from pathlib import Path
from itertools import product

import numpy as np

from src.control_network import (
    RATES, HORIZON
)

from src.stress_network import (
    SCENARIOS, stress_trace
)

from src.native_training import fit_native

from src.native_policy import load_native_bundle

from src.size_aware_policy import (
    SIZES,
    sized_network,
    size_features,
    SizeAwarePolicy,
)

from src.predictive_policy import (
    PredictivePolicy,
    candidate_matrix
)

from src.byte_aware_policy import ByteAwarePolicy

from scripts.benchmark_byte_aware import (
    rollout,
    paired_comparison,
)


WARMUP = 450


def seed_stream(seed):

    excluded = {62026, 63026}

    paths = [

        "data/processed/action_features.csv.gz.manifest.json",

        "benchmarks/stage5_robustness/metrics.json",

        "benchmarks/stage6b/metrics.json",

        "benchmarks/stage6f/metrics.json",

        "benchmarks/stage6f_smoke/metrics.json",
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

    rng = random.Random(seed)

    while True:

        value = rng.randrange(2**32)

        if value not in excluded:

            excluded.add(value)

            yield value


def generate(a, seeds, features):

    matrices = []
    targets = []
    manifest = []

    cells = list(product(
        SIZES,
        SCENARIOS,
        range(a.train_per_cell)
    ))

    for index, (
        size, scenario, rep
    ) in enumerate(cells):

        seed = next(seeds)

        net = sized_network(size)(
            stress_trace(
                a.seconds, seed, scenario
            )
        )

        net.advance(60, WARMUP)

        rng = random.Random(seed ^ 0x6117)

        behavior_rate = rng.choice(RATES)

        decisions = 0

        while net.t+HORIZON <= len(net.trace):

            state = size_features(
                net.features(), size
            )

            outcomes = [

                net.outcome(rate)

                for rate in RATES
            ]

            reference = outcomes[
                RATES.index(20)
            ]["target_mean_aoi"]

            matrix = candidate_matrix(
                state, features
            )

            target = [

                outcome["target_mean_aoi"]
                - reference

                for outcome in outcomes
            ]

            matrices.append(matrix)
            targets.extend(target)

            # Include fixed, persistent
            # and randomized action histories.
            if rep % 3 == 1:

                if decisions % 4 == 0:
                    behavior_rate = rng.choice(
                        RATES
                    )

            elif rep % 3 == 2:

                behavior_rate = rng.choice(
                    RATES
                )

            net.advance(
                behavior_rate,
                HORIZON
            )

            decisions += 1

        manifest.append({

            "seed": seed,
            "scenario": scenario,
            "wire_bytes": size,
            "checkpoints": decisions,
        })

        print(
            f"Training session "
            f"{index+1}/{len(cells)} | "
            f"{scenario} | {size} bytes",
            flush=True
        )

    X = np.vstack(matrices)

    y = np.asarray(
        targets, dtype=np.float32
    )

    return X, y, manifest


def rule_policy(low, high, threshold):

    def choose(state):

        if state["reported_aoi_ms"] >= threshold:
            return low

        return high

    return choose


def tune_baseline(size, traces):

    cls = sized_network(size)

    candidates = []

    # Include all fixed-rate policies.
    for rate in RATES:

        candidates.append((
            rate, rate, 0
        ))

    for low, high in [

        (15, 30),
        (20, 45),
        (30, 60),
        (45, 90),
        (60, 90),

    ]:

        for threshold in (100, 175, 250):

            candidates.append((
                low, high, threshold
            ))

    results = []

    for low, high, threshold in candidates:

        policy = rule_policy(
            low, high, threshold
        )

        costs = [

            rollout(
                trace, cls, policy
            )["cost"]

            for trace in traces
        ]

        results.append({

            "low": low,
            "high": high,
            "threshold": threshold,
            "cost": float(np.mean(costs)),
        })

    return min(
        results, key=lambda r: r["cost"]
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--train-per-cell", type=int, default=5
    )

    p.add_argument(
        "--tune-seeds", type=int, default=4
    )

    p.add_argument(
        "--dev-seeds", type=int, default=12
    )

    p.add_argument(
        "--seconds", type=int, default=60
    )

    p.add_argument(
        "--rounds", type=int, default=240
    )

    p.add_argument(
        "--seed", type=int, default=6402715
    )

    p.add_argument(
        "--out", type=Path,
        default=Path("benchmarks/stage6g")
    )

    a = p.parse_args()

    if (
        a.train_per_cell < 1
        or a.tune_seeds < 1
        or a.dev_seeds < 2
        or a.seconds < 12
        or a.rounds < 1
    ):
        p.error("Invalid experiment configuration")

    a.out.mkdir(
        parents=True, exist_ok=True
    )

    original = json.loads(
        Path(
            "models/stage5/native/manifest.json"
        ).read_text()
    )

    features = original["features"] + [

        "wire_bytes",
        "previous_wire_kbps"
    ]

    seeds = seed_stream(a.seed)

    print(
        "===== GENERATING TRAINING DATA =====",
        flush=True
    )

    X, y, train_sessions = generate(
        a, seeds, features
    )

    tuning_seeds = [

        next(seeds)

        for _ in range(a.tune_seeds)
    ]

    development_seeds = [

        next(seeds)

        for _ in range(a.dev_seeds)
    ]

    print("\nTraining matrix:", X.shape)

    meta = {

        "features": features,
        "wire_sizes": list(SIZES),
        "train_sessions": train_sessions,
        "training_rows": len(y),
        "seconds": a.seconds,
        "seed": a.seed,
        "rounds_requested": a.rounds,
        "tuning_seeds": tuning_seeds,
        "development_seeds": development_seeds,
        "target": "AoI advantage relative to 20 Hz",
    }

    (a.out/"model_manifest.json").write_text(
        json.dumps(meta, indent=2)
    )

    rounds = fit_native(
        X,
        y,
        features,
        a.out/"size_advantage.txt",
        rounds=a.rounds
    )

    meta["rounds_completed"] = rounds

    (a.out/"model_manifest.json").write_text(
        json.dumps(meta, indent=2)
    )

    del X, y

    print(
        "\n===== TUNING STRONG BASELINES =====",
        flush=True
    )

    tuning_traces = [

        stress_trace(
            a.seconds, seed, scenario
        )

        for seed in tuning_seeds
        for scenario in SCENARIOS
    ]

    baselines = {}

    # Evaluate the primary two-player
    # compact format and legacy format.
    evaluation_sizes = (63, 284)

    for size in evaluation_sizes:

        baselines[str(size)] = tune_baseline(
            size, tuning_traces
        )

        print(
            size, "bytes:",
            baselines[str(size)],
            flush=True
        )

    old_bundle = load_native_bundle()

    report = {

        "training": meta,
        "tuned_baselines": baselines,
        "results": {},
    }

    rows = []

    for size in evaluation_sizes:

        cls = sized_network(size)

        trained = SizeAwarePolicy(
            a.out, size
        )

        h = baselines[str(size)]

        policies = {

            f"fixed_{rate}":
                lambda s, r=rate: r

            for rate in RATES
        }

        policies.update({

            "tuned_size_rule": rule_policy(
                h["low"],
                h["high"],
                h["threshold"]
            ),

            "pulse_frozen": PredictivePolicy(
                old_bundle, "risk"
            ).choose,

            "pulse_byteaware": ByteAwarePolicy(
                old_bundle,
                wire_bytes=size,
                mode="risk"
            ).choose,

            "byteaware_advantage": ByteAwarePolicy(
                old_bundle,
                wire_bytes=size,
                mode="advantage"
            ).choose,

            "pulse_sizeaware": trained.choose,
        })

        for scenario in SCENARIOS:

            label = f"{size}/{scenario}"

            print(
                f"\n===== {label.upper()} =====",
                flush=True
            )

            results = {
                name: []
                for name in policies
            }

            for seed in development_seeds:

                trace = stress_trace(
                    a.seconds, seed, scenario
                )

                for name, policy in policies.items():

                    result = rollout(
                        trace, cls, policy
                    )

                    results[name].append(
                        result
                    )

                    rows.append({

                        "wire_bytes": size,
                        "scenario": scenario,
                        "seed": seed,
                        "policy": name,
                        **result,
                    })

                print(
                    f"Completed seed {seed}",
                    flush=True
                )

            summary = {}

            for name, values in results.items():

                summary[name] = {

                    field: float(np.mean([
                        v[field] for v in values
                    ]))

                    for field in values[0]
                }

            candidate = [

                r["cost"]

                for r in results[
                    "pulse_sizeaware"
                ]
            ]

            comparisons = {}

            for name, values in results.items():

                if name == "pulse_sizeaware":
                    continue

                comparisons[name] = (
                    paired_comparison(
                        candidate,
                        [r["cost"] for r in values]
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
                    f"{name:22s} | "
                    f"AoI={r['mean_aoi_ms']:7.2f} | "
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
                    f,
                    fieldnames=rows[0].keys()
                )

                writer.writeheader()
                writer.writerows(rows)

    print(
        "\n===== SIZE-AWARE COMPACT RESULTS ====="
    )

    for scenario in SCENARIOS:

        r = report["results"][
            f"63/{scenario}"
        ]

        print(f"\n{scenario.upper()}")

        for baseline in [

            "fixed_30",
            "fixed_60",
            "fixed_90",
            "tuned_size_rule",
            "pulse_byteaware",
            "byteaware_advantage"

        ]:

            c = r["comparisons"][baseline]

            print(
                f"vs {baseline:22s} | "
                f"Gain={c['cost_gain_pct']:+6.2f}% | "
                f"CI=[{c['ci95_lower']:.2f}, "
                f"{c['ci95_upper']:.2f}]"
            )

    print("\nSIZE-AWARE TRAINING COMPLETE")
    print("Saved:", a.out)


if __name__ == "__main__":
    main()
