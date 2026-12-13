import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.control_network import (
    Network,
    make_trace,
    RATES,
    HORIZON,
    REPORT,
    MS,
    DT,
    WIRE_BYTES,
)

from src.predictive_policy import (
    PredictivePolicy,
    reactive_policy,
    aimd_policy,
    BANDWIDTH_WEIGHT,
)


OUT = Path("benchmarks/stage5")

META = Path(
    "data/processed/"
    "action_features.csv.gz.manifest.json"
)


def oracle_policy(net):

    def cost(rate):

        r = net.outcome(rate)

        return (
            r["target_mean_aoi"]
            + BANDWIDTH_WEIGHT
            * r["target_wire_bps"]/1000
        )

    return min(RATES, key=cost)


def simulate_policy(trace, policy, is_oracle=False):

    net = Network(trace)

    net.advance(60, 450)

    initial_sent = net.sent
    initial_received = net.received
    initial_stale = net.stale
    initial_drops = (
        net.queue_drops + net.channel_drops
    )

    initial_t = net.t

    ages = []
    inference = []
    rates = Counter()

    switches = 0
    decisions = 0
    degraded_windows = 0

    previous = net.rate

    while net.t + HORIZON <= len(trace):

        start = time.perf_counter_ns()

        if is_oracle:
            rate = policy(net)
        else:
            rate = policy(net.features())

        elapsed = (
            time.perf_counter_ns() - start
        ) / 1e6

        inference.append(elapsed)

        if rate != previous:
            switches += 1

        rates[rate] += 1
        decisions += 1

        previous = rate
        now = net.t

        net.advance(rate, HORIZON)

        samples = [
            r[1] for r in net.reports
            if r[0] > now
        ]

        assert len(samples) == HORIZON // REPORT

        ages.extend(samples)

        degraded_windows += int(
            max(samples) >= 250
        )

    seconds = (net.t-initial_t)*DT

    sent = net.sent-initial_sent

    received = (
        net.received-initial_received
    )

    drops = (
        net.queue_drops
        + net.channel_drops
        - initial_drops
    )

    stale = net.stale-initial_stale

    bandwidth = (
        sent*WIRE_BYTES*8
        / seconds/1000
    )

    assert net.sent == (
        net.received
        + net.queue_drops
        + net.channel_drops
        + len(net.queue)
        + len(net.flight)
    )

    row = {
        "seconds": seconds,
        "decisions": decisions,
        "mean_aoi_ms": float(np.mean(ages)),
        "p95_aoi_ms": float(
            np.percentile(ages, 95)
        ),
        "p99_aoi_ms": float(
            np.percentile(ages, 99)
        ),
        "bandwidth_kbps": bandwidth,
        "cost": float(
            np.mean(ages)
            + BANDWIDTH_WEIGHT*bandwidth
        ),
        "degraded_pct": (
            100*degraded_windows/decisions
        ),
        "aoi_violation_pct": float(
            100*np.mean(np.asarray(ages) >= 250)
        ),
        "switches_per_min": (
            switches/seconds*60
        ),
        "decision_p95_ms": float(
            np.percentile(inference, 95)
        ),
        "sent": sent,
        "received": received,
        "drops": drops,
        "stale": stale,
        "rates": {
            str(k): int(v)
            for k, v in rates.items()
        },
    }

    return row, ages, inference


def paired_bootstrap(
    candidate, baseline,
    repetitions=1000
):

    a = np.asarray(candidate, dtype=float)
    b = np.asarray(baseline, dtype=float)

    assert a.shape == b.shape

    differences = b-a

    rng = np.random.default_rng(42)

    samples = rng.integers(
        0, len(a),
        size=(repetitions, len(a))
    )

    means = differences[samples].mean(axis=1)

    lo, hi = np.percentile(
        means, [2.5, 97.5]
    )

    return {
        "mean_cost_reduction": float(
            differences.mean()
        ),
        "relative_cost_reduction_pct": float(
            100*differences.mean()/b.mean()
        ),
        "ci95_lower": float(lo),
        "ci95_upper": float(hi),
    }


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    meta = json.loads(META.read_text())

    bundle = joblib.load(
        "models/stage5/action_models.joblib"
    )

    policies = {
        f"fixed_{rate}": (
            lambda state, r=rate: r
        )
        for rate in RATES
    }

    policies.update({
        "reactive": reactive_policy,
        "aimd": aimd_policy,

        "pulse_absolute":
            PredictivePolicy(
                bundle, "absolute"
            ).choose,

        "pulse_advantage":
            PredictivePolicy(
                bundle, "advantage"
            ).choose,

        "pulse_risk":
            PredictivePolicy(
                bundle, "risk"
            ).choose,

        "oracle": oracle_policy,
    })

    sessions = sorted(
        int(sid)
        for sid, split in
        meta["session_splits"].items()
        if split == "validation"
    )

    rows = []

    pooled_ages = {
        name: [] for name in policies
    }

    pooled_times = {
        name: [] for name in policies
    }

    for i, sid in enumerate(sessions):

        seed = meta["session_seeds"][sid]

        trace = make_trace(
            meta["seconds"],
            seed
        )

        for name, policy in policies.items():

            result, ages, latency = simulate_policy(
                trace,
                policy,
                is_oracle=(name == "oracle")
            )

            result["session_id"] = sid
            result["policy"] = name

            rows.append(result)

            pooled_ages[name].extend(ages)
            pooled_times[name].extend(latency)

        print(
            f"Validation sessions: "
            f"{i+1}/{len(sessions)}",
            flush=True
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT/"closed_loop_sessions.csv",
        index=False
    )

    summary = {}

    columns = [
        "mean_aoi_ms",
        "bandwidth_kbps",
        "cost",
        "degraded_pct",
        "aoi_violation_pct",
        "switches_per_min",
    ]

    for name, group in df.groupby("policy"):

        result = {
            c: float(group[c].mean())
            for c in columns
        }

        result["p95_aoi_ms"] = float(
            np.percentile(pooled_ages[name], 95)
        )

        result["p99_aoi_ms"] = float(
            np.percentile(pooled_ages[name], 99)
        )

        result["decision_p95_ms"] = float(
            np.percentile(pooled_times[name], 95)
        )

        result["stale_pct_received"] = (
            100*group.stale.sum()
            / max(1, group.received.sum())
        )

        actions = Counter()

        for counts in group.rates:
            actions.update(counts)

        result["action_counts"] = dict(actions)

        summary[name] = result

    paired = df.pivot(
        index="session_id",
        columns="policy",
        values="cost"
    )

    comparisons = {}

    for candidate in [
        "pulse_absolute",
        "pulse_advantage",
        "pulse_risk"
    ]:

        comparisons[candidate] = {}

        for baseline in [
            "fixed_20",
            "fixed_30",
            "fixed_60",
            "reactive",
            "aimd"
        ]:

            comparisons[candidate][baseline] = (
                paired_bootstrap(
                    paired[candidate],
                    paired[baseline]
                )
            )

    report = {
        "sessions": len(sessions),
        "split": "validation",
        "summary": summary,
        "comparisons": comparisons,
    }

    (OUT/"closed_loop_metrics.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nCLOSED-LOOP RESULTS")

    for name, r in sorted(
        summary.items(),
        key=lambda item: item[1]["cost"]
    ):

        print(
            f"{name:20s} | "
            f"AoI={r['mean_aoi_ms']:7.2f}ms | "
            f"P95={r['p95_aoi_ms']:7.2f}ms | "
            f"BW={r['bandwidth_kbps']:7.2f}kbps | "
            f"Cost={r['cost']:7.2f} | "
            f"Switch/min={r['switches_per_min']:6.1f}"
        )

    print("\nPAIRED POLICY COMPARISONS")
    print(json.dumps(comparisons, indent=2))

    print("\nDECISION LATENCY")

    for name in [
        "pulse_absolute",
        "pulse_advantage",
        "pulse_risk"
    ]:

        print(
            f"{name:20s} "
            f"P95={summary[name]['decision_p95_ms']:.3f}ms"
        )


if __name__ == "__main__":
    main()
