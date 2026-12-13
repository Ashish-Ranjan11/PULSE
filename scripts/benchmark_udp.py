import argparse
import json

from functools import partial
from pathlib import Path

import joblib

from src.udp_testbed import run

from src.stress_network import (
    stress_trace,
    SCENARIOS,
)

from src.predictive_policy import (
    PredictivePolicy,
    reactive_policy,
)

from src.policy_ablation import (
    threshold_policy,
)


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--seconds", type=int, default=60
    )

    p.add_argument(
        "--seed", type=int, default=62026
    )

    p.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default="combined"
    )

    p.add_argument(
        "--realtime",
        action="store_true"
    )

    p.add_argument(
        "--out",
        type=Path,
        default=Path(
            "benchmarks/stage6a/loopback.json"
        )
    )

    p.add_argument(
        "--policies",
        nargs="+",
        default=[
            "fixed_20",
            "fixed_30",
            "fixed_60",
            "reactive",
            "tuned_heuristic",
            "pulse_absolute",
            "pulse_advantage",
            "pulse_risk",
        ]
    )

    a = p.parse_args()

    bundle = joblib.load(
        "models/stage5/action_models.joblib"
    )

    robustness = json.loads(
        Path(
            "benchmarks/stage5_robustness/"
            "metrics.json"
        ).read_text()
    )

    heuristic = robustness["heuristic"]

    policies = {

        "fixed_20": lambda s: 20,

        "fixed_30": lambda s: 30,

        "fixed_60": lambda s: 60,

        "reactive": reactive_policy,

        "tuned_heuristic": partial(
            threshold_policy,
            threshold=heuristic["threshold"],
            hysteresis=heuristic["hysteresis"]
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

    trace = stress_trace(
        a.seconds, a.seed, a.scenario
    )

    report = {
        "seed": a.seed,
        "scenario": a.scenario,
        "realtime": a.realtime,
        "results": {},
    }

    for name in a.policies:

        if name not in policies:
            p.error(f"Unknown policy: {name}")

        print(
            f"\nRunning {name}...",
            flush=True
        )

        result, _ = run(
            trace,
            policies[name],
            realtime=a.realtime
        )

        report["results"][name] = result

        print(
            f"AoI={result['mean_aoi_ms']:.2f}ms | "
            f"P95={result['p95_aoi_ms']:.2f}ms | "
            f"BW={result['bandwidth_kbps']:.2f}kbps | "
            f"Cost={result['cost']:.2f}"
        )

        print(
            f"Hold error="
            f"{result['hold_mean_error_m']:.4f}m | "
            f"Dead reckoning error="
            f"{result['dr_mean_error_m']:.4f}m | "
            f"Inference P95="
            f"{result['decision_p95_ms']:.3f}ms"
        )

        a.out.parent.mkdir(
            parents=True, exist_ok=True
        )

        a.out.write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False
            )
        )

    print(f"\nSaved: {a.out}")


if __name__ == "__main__":
    main()
