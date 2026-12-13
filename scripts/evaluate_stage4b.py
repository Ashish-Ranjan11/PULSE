import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts.train_stage4 import (
    onset_threshold,
    at_threshold,
    ranking,
    regression_metrics,
)

SEED = 42
BUDGETS = [0.01, 0.02, 0.05]


def event_metrics(frame, scores, threshold, aoi_limit, horizon):

    warnings = (
        (scores >= threshold)
        & (frame.current_aoi.to_numpy() < aoi_limit)
    )

    total_events = 0
    detected = 0
    leads = []

    for _, group in frame.groupby("session_id", sort=False):

        idx = group.index.to_numpy()
        t = group.time_ms.to_numpy()
        bad = group.current_aoi.to_numpy() >= aoi_limit

        # Count healthy-to-degraded transitions.
        starts = np.flatnonzero(
            (~bad[:-1]) & bad[1:]
        ) + 1

        for j in starts:

            # Require a complete pre-event observation window.
            if t[j] - t[0] < horizon:
                continue

            total_events += 1

            candidates = (
                (t >= t[j] - horizon)
                & (t < t[j])
                & warnings[idx]
            )

            if candidates.any():

                detected += 1

                earliest = t[candidates].min()
                leads.append(float(t[j] - earliest))

    return {
        "events": total_events,
        "detected": detected,
        "missed": total_events - detected,
        "event_recall": detected / max(1, total_events),
        "median_lead_ms": (
            float(np.median(leads))
            if leads else None
        ),
        "warning_windows": int(warnings.sum()),
    }


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--previous",
        default="benchmarks/stage4",
        type=Path
    )

    p.add_argument(
        "--models",
        default="models/stage4",
        type=Path
    )

    p.add_argument(
        "--out",
        default="benchmarks/stage4b",
        type=Path
    )

    p.add_argument("--threads", type=int, default=4)

    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)

    previous = json.loads(
        (a.previous / "metrics.json").read_text()
    )

    data = Path("data/processed/features.csv.gz")

    meta = json.loads(
        data.with_name(data.name + ".manifest.json").read_text()
    )

    features = previous["features"]
    limit = meta["degradation_threshold_ms"]
    horizon = meta["horizon_ms"]

    df = pd.read_csv(data)

    # Never evaluate held-out test sessions here.
    df = df[df.split != "test"].copy()

    fit = df[
        df.session_id.isin(previous["fit_sessions"])
    ].copy()

    cal = df[
        df.session_id.isin(previous["calibration_sessions"])
    ].copy()

    val = df[df.split == "validation"].copy()

    val = val.sort_values(
        ["session_id", "time_ms"]
    ).reset_index(drop=True)

    assert set(fit.session_id).isdisjoint(cal.session_id)
    assert set(fit.session_id).isdisjoint(val.session_id)
    assert set(cal.session_id).isdisjoint(val.session_id)

    Xf = fit[features]
    Xc = cal[features]
    Xv = val[features]

    hc = cal.current_aoi.to_numpy() < limit
    hv = val.current_aoi.to_numpy() < limit

    yc = cal.target_degraded.to_numpy(dtype=int)
    yv = val.target_degraded.to_numpy(dtype=int)

    scores = {
        "current_aoi": (
            cal.current_aoi.to_numpy(),
            val.current_aoi.to_numpy()
        ),
        "recent_peak": (
            cal.w500_aoi_max.to_numpy(),
            val.w500_aoi_max.to_numpy()
        ),
    }

    for path in sorted(a.models.glob("*classifier.joblib")):

        name = path.stem.replace("_classifier", "")

        bundle = joblib.load(path)
        model = bundle["model"]

        scores[name] = (
            model.predict_proba(Xc[bundle["features"]])[:, 1],
            model.predict_proba(Xv[bundle["features"]])[:, 1],
        )

    for path in sorted(a.models.glob("onset_*.joblib")):

        bundle = joblib.load(path)
        model = bundle["model"]

        scores[path.stem] = (
            model.predict_proba(Xc[bundle["features"]])[:, 1],
            model.predict_proba(Xv[bundle["features"]])[:, 1],
        )

    report = {
        "early_warning": {},
        "regression": {},
    }

    for name, (sc, sv) in scores.items():

        result = {
            **ranking(yv[hv], sv[hv]),
            "operating_points": {},
        }

        for budget in BUDGETS:

            threshold = onset_threshold(
                yc[hc], sc[hc], cap=budget
            )

            key = str(budget)

            result["operating_points"][key] = {

                "threshold": (
                    float(threshold)
                    if np.isfinite(threshold)
                    else None
                ),

                "calibration": at_threshold(
                    yc[hc], sc[hc], threshold
                ),

                "validation": at_threshold(
                    yv[hv], sv[hv], threshold
                ),

                "events": event_metrics(
                    val, sv, threshold, limit, horizon
                ),
            }

        report["early_warning"][name] = result

    print("\nMATCHED FALSE-ALARM BUDGETS")

    for budget in BUDGETS:

        print(f"\nCalibration FPR budget: {budget*100:.0f}%")

        for name, r in report["early_warning"].items():

            op = r["operating_points"][str(budget)]
            v = op["validation"]
            e = op["events"]

            lead = e["median_lead_ms"]

            lead_text = (
                f"{lead:.0f}ms" if lead is not None else "N/A"
            )

            print(
                f"{name:22s} "
                f"Recall={v['recall']:.4f} "
                f"FPR={v['false_alarm_rate']:.4f} "
                f"Precision={v['precision']:.4f} "
                f"EventRecall={e['event_recall']:.4f} "
                f"Lead={lead_text}"
            )

    # Robust regression.
    yf = fit.target_mean_aoi.to_numpy()
    yv_reg = val.target_mean_aoi.to_numpy()

    current_fit = fit.current_aoi.to_numpy()
    current_val = val.current_aoi.to_numpy()

    # Model the correction to the persistence forecast.
    residual = yf - current_fit

    report["regression"]["persistence"] = (
        regression_metrics(yv_reg, current_val)
    )

    models = {

        "lightgbm_absolute": (
            LGBMRegressor(
                objective="regression_l1",
                n_estimators=300,
                learning_rate=.05,
                num_leaves=31,
                verbosity=-1,
                n_jobs=a.threads,
                random_state=SEED,
            ),
            False,
        ),

        "lightgbm_residual_absolute": (
            LGBMRegressor(
                objective="regression_l1",
                n_estimators=300,
                learning_rate=.05,
                num_leaves=31,
                verbosity=-1,
                n_jobs=a.threads,
                random_state=SEED,
            ),
            True,
        ),

        "hist_residual_absolute": (
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=200,
                early_stopping=False,
                random_state=SEED,
            ),
            True,
        ),
    }

    for name, (model, use_residual) in models.items():

        print(f"\nTraining {name}...", flush=True)

        model.fit(
            Xf,
            residual if use_residual else yf
        )

        pred = model.predict(Xv)

        if use_residual:
            pred += current_val

        pred = np.maximum(0, pred)

        result = regression_metrics(yv_reg, pred)

        result["p95_absolute_error_ms"] = float(
            np.percentile(np.abs(yv_reg - pred), 95)
        )

        report["regression"][name] = result

        joblib.dump(
            {
                "model": model,
                "features": features,
                "predicts_residual": use_residual,
                "clip_min": 0,
            },
            a.out / f"{name}.joblib",
            compress=3
        )

    print("\nROBUST REGRESSION RESULTS")

    for name, r in report["regression"].items():

        print(
            f"{name:30s} "
            f"MAE={r['mae_ms']:.2f}ms "
            f"RMSE={r['rmse_ms']:.2f}ms"
        )

    output = a.out / "metrics.json"

    output.write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
