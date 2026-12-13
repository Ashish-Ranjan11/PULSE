import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
)

from scripts.train_stage4 import (
    onset_threshold,
    at_threshold,
    regression_metrics,
)

SEED = 42


def logits(p):

    p = np.clip(p, 1e-6, 1 - 1e-6)

    return np.log(p / (1 - p)).reshape(-1, 1)


def calibration_error(y, p, bins=10):

    edges = np.linspace(0, 1, bins + 1)

    indices = np.minimum(
        np.searchsorted(edges, p, side="right") - 1,
        bins - 1
    )

    error = 0.0
    reliability = []

    for i in range(bins):

        mask = indices == i

        if not mask.any():
            continue

        confidence = float(p[mask].mean())
        frequency = float(y[mask].mean())

        error += (
            mask.mean()
            * abs(confidence - frequency)
        )

        reliability.append({
            "count": int(mask.sum()),
            "mean_probability": confidence,
            "observed_frequency": frequency,
        })

    return float(error), reliability


def probability_metrics(y, p):

    ece, reliability = calibration_error(y, p)

    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(
            log_loss(y, p, labels=[0, 1])
        ),
        "ece": ece,
        "average_precision": float(
            average_precision_score(y, p)
        ),
        "reliability": reliability,
    }


def interval_bounds(lower, upper):

    return (
        np.minimum(lower, upper),
        np.maximum(lower, upper)
    )


def interval_metrics(y, lower, upper):

    covered = (
        (y >= lower) & (y <= upper)
    )

    return {
        "coverage": float(covered.mean()),
        "mean_width_ms": float(
            (upper - lower).mean()
        ),
        "median_width_ms": float(
            np.median(upper - lower)
        ),
        "below_interval": float(
            (y < lower).mean()
        ),
        "above_interval": float(
            (y > upper).mean()
        ),
    }


def bootstrap_difference(
    groups, y, candidate, baseline,
    metric, repetitions=500
):

    rng = np.random.default_rng(SEED)

    unique = np.unique(groups)

    indices = [
        np.flatnonzero(groups == g)
        for g in unique
    ]

    estimates = []

    for _ in range(repetitions):

        selected = rng.integers(
            0, len(unique), size=len(unique)
        )

        ix = np.concatenate([
            indices[j] for j in selected
        ])

        if metric == "ap":

            if len(np.unique(y[ix])) < 2:
                continue

            diff = (
                average_precision_score(
                    y[ix], candidate[ix]
                )
                - average_precision_score(
                    y[ix], baseline[ix]
                )
            )

        elif metric == "mae":

            diff = (
                np.abs(y[ix] - baseline[ix]).mean()
                - np.abs(y[ix] - candidate[ix]).mean()
            )

        else:
            raise ValueError("Unknown metric")

        estimates.append(diff)

    if not estimates:
        raise ValueError("No valid bootstrap replicates")

    lo, hi = np.percentile(estimates, [2.5, 97.5])

    return {
        "bootstrap_mean_improvement": float(
            np.mean(estimates)
        ),
        "ci95_lower": float(lo),
        "ci95_upper": float(hi),
        "replicates": len(estimates),
    }


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bootstrap", type=int, default=500)

    a = p.parse_args()

    root = Path("benchmarks/stage4_quick")

    advanced = Path(
        "benchmarks/stage4_quick_advanced"
    )

    out = Path("benchmarks/stage4c")
    models = Path("models/stage4c")

    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    old = json.loads(
        (root / "metrics.json").read_text()
    )

    features = old["features"]

    df = pd.read_csv(
        "data/processed/features.csv.gz"
    )

    df = df[df.split != "test"].copy()

    fit = df[
        df.session_id.isin(old["fit_sessions"])
    ].copy()

    cal = df[
        df.session_id.isin(
            old["calibration_sessions"]
        )
    ].copy()

    val = df[df.split == "validation"].copy()

    assert set(fit.session_id).isdisjoint(cal.session_id)
    assert set(fit.session_id).isdisjoint(val.session_id)
    assert set(cal.session_id).isdisjoint(val.session_id)

    rng = np.random.default_rng(SEED)

    ids = np.sort(cal.session_id.unique())

    rng.shuffle(ids)

    prob_ids, operating_ids = np.array_split(ids, 2)

    prob = cal[cal.session_id.isin(prob_ids)]
    operating = cal[cal.session_id.isin(operating_ids)]

    # Calibrate the early-warning task only.
    prob = prob[prob.current_aoi < 250]
    operating = operating[operating.current_aoi < 250]
    healthy = val[val.current_aoi < 250].copy()

    bundle = joblib.load(
        "models/stage4_quick/"
        "lightgbm_classifier.joblib"
    )

    classifier = bundle["model"]

    def raw_probability(frame):

        return classifier.predict_proba(
            frame[features]
        )[:, 1]

    yp = prob.target_degraded.to_numpy()
    yo = operating.target_degraded.to_numpy()
    yh = healthy.target_degraded.to_numpy()

    calibrator = LogisticRegression(
        C=10,
        random_state=SEED
    )

    calibrator.fit(
        logits(raw_probability(prob)),
        yp
    )

    def calibrated(frame):

        return calibrator.predict_proba(
            logits(raw_probability(frame))
        )[:, 1]

    raw = raw_probability(healthy)
    adjusted = calibrated(healthy)

    threshold = onset_threshold(
        yo,
        calibrated(operating),
        cap=.01
    )

    report = {
        "probability_calibration": {
            "raw": probability_metrics(yh, raw),
            "calibrated": probability_metrics(
                yh, adjusted
            ),
            "threshold": (
                float(threshold)
                if np.isfinite(threshold)
                else None
            ),
            "validation_operating_point":
                at_threshold(yh, adjusted, threshold),
        },
        "uncertainty": {},
        "bootstrap": {},
        "probability_calibration_sessions":
            list(map(int, prob_ids)),
        "operating_calibration_sessions":
            list(map(int, operating_ids)),
    }

    joblib.dump({
        "model": classifier,
        "calibrator": calibrator,
        "features": features,
        "threshold": threshold,
        "applicable_if_aoi_below_ms": 250,
    }, models / "calibrated_early_warning.joblib")

    print("Probability calibration completed", flush=True)

    # Train residual quantile regression models.
    residual = (
        fit.target_mean_aoi
        - fit.current_aoi
    )

    quantiles = {}

    for q in [.05, .50, .95]:

        print(f"Training quantile {q}", flush=True)

        model = LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=200,
            num_leaves=31,
            learning_rate=.05,
            n_jobs=a.threads,
            verbosity=-1,
            random_state=SEED
        )

        model.fit(fit[features], residual)

        quantiles[q] = model

    def predict_quantiles(frame):

        current = frame.current_aoi.to_numpy()

        return {
            q: np.maximum(
                0,
                current + m.predict(frame[features])
            )
            for q, m in quantiles.items()
        }

    cq = predict_quantiles(cal)
    vq = predict_quantiles(val)

    cl, cu = interval_bounds(cq[.05], cq[.95])
    vl, vu = interval_bounds(vq[.05], vq[.95])

    yc = cal.target_mean_aoi.to_numpy()
    yv = val.target_mean_aoi.to_numpy()

    # Empirical interval expansion.
    scores = np.maximum.reduce([
        cl - yc,
        yc - cu,
        np.zeros(len(yc)),
    ])

    radius = float(
        np.quantile(scores, .90, method="higher")
    )

    lower = np.maximum(0, vl - radius)
    upper = vu + radius

    report["uncertainty"] = {
        "nominal_coverage": .90,
        "expansion_ms": radius,
        "raw_interval": interval_metrics(
            yv, vl, vu
        ),
        "calibrated_interval": interval_metrics(
            yv, lower, upper
        ),
        "median_prediction": regression_metrics(
            yv, vq[.50]
        ),
    }

    coverage = pd.DataFrame({
        "session": val.session_id.to_numpy(),
        "covered": (yv >= lower) & (yv <= upper)
    }).groupby("session").covered.mean()

    report["uncertainty"]["session_coverage"] = {
        "minimum": float(coverage.min()),
        "median": float(coverage.median()),
        "maximum": float(coverage.max()),
    }

    joblib.dump({
        "models": quantiles,
        "features": features,
        "expansion_ms": radius,
        "nominal_coverage": .90,
    }, models / "aoi_quantile_models.joblib")

    # Reuse best residual regression model.
    residual_bundle = joblib.load(
        advanced /
        "lightgbm_residual_absolute.joblib"
    )

    residual_model = residual_bundle["model"]

    current = val.current_aoi.to_numpy()

    prediction = np.maximum(
        0,
        current + residual_model.predict(
            val[features]
        )
    )

    print("Running paired session bootstrap...", flush=True)

    report["bootstrap"]["early_warning_ap_gain"] = (
        bootstrap_difference(
            healthy.session_id.to_numpy(),
            yh,
            raw,
            healthy.current_aoi.to_numpy(),
            "ap",
            a.bootstrap,
        )
    )

    report["bootstrap"]["regression_mae_reduction_ms"] = (
        bootstrap_difference(
            val.session_id.to_numpy(),
            yv,
            prediction,
            current,
            "mae",
            a.bootstrap,
        )
    )

    path = out / "metrics.json"

    path.write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    print(json.dumps(report, indent=2))

    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
