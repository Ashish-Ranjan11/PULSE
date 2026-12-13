import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from sklearn.linear_model import (
    LogisticRegression,
    Ridge,
)

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    brier_score_loss,
)

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor


SEED = 42


def best_f1(y, scores):

    precision, recall, thresholds = (
        precision_recall_curve(y, scores)
    )

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(
            precision[:-1] + recall[:-1],
            1e-12
        )
    )

    return float(thresholds[np.argmax(f1)])


def onset_threshold(y, scores, cap=.05):

    fpr, tpr, thresholds = roc_curve(
        y,
        scores,
        drop_intermediate=False
    )

    allowed = np.flatnonzero(fpr <= cap)

    i = allowed[np.argmax(tpr[allowed])]

    return float(thresholds[i])


def at_threshold(y, scores, threshold):

    pred = scores >= threshold

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y, pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "false_alarm_rate": float(
            fp / max(1, fp + tn)
        ),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def ranking(y, scores):

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Both classes required for ranking metrics"
        )

    return {
        "ap": float(
            average_precision_score(y, scores)
        ),
        "roc_auc": float(
            roc_auc_score(y, scores)
        ),
    }


def regression_metrics(y, pred):

    return {
        "mae_ms": float(
            mean_absolute_error(y, pred)
        ),
        "rmse_ms": float(
            np.sqrt(mean_squared_error(y, pred))
        ),
    }


def finite_threshold(t):
    return float(t) if np.isfinite(t) else None


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/features.csv.gz")
    )

    p.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/stage4")
    )

    p.add_argument(
        "--models",
        type=Path,
        default=Path("models/stage4")
    )

    p.add_argument(
        "--threads",
        type=int,
        default=4
    )

    p.add_argument(
        "--quick",
        action="store_true"
    )

    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    a.models.mkdir(parents=True, exist_ok=True)

    meta = json.loads(
        a.input.with_name(
            a.input.name + ".manifest.json"
        ).read_text()
    )

    features = meta["features"]

    threshold_ms = meta[
        "degradation_threshold_ms"
    ]

    df = pd.read_csv(
        a.input,
        usecols=[
            "session_id",
            "split",
            "time_ms",
            *features,
            "target_degraded",
            "target_mean_aoi",
        ],
        dtype={
            f: "float32" for f in features
        }
    )

    # Validate dataset integrity.
    assert (
        df.groupby("session_id")["split"]
        .nunique().max() == 1
    )

    assert not df.duplicated(
        ["session_id", "time_ms"]
    ).any()

    assert set(df.split) == {
        "train", "validation", "test"
    }

    # Reserve test sessions for final evaluation.
    df = df.loc[df.split != "test"].copy()

    assert np.isfinite(
        df[
            features + [
                "target_mean_aoi",
                "target_degraded"
            ]
        ].to_numpy()
    ).all()

    train = df[df.split == "train"]
    val = df[df.split == "validation"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=.2,
        random_state=SEED
    )

    fit_i, cal_i = next(
        splitter.split(
            train,
            groups=train.session_id
        )
    )

    fit = train.iloc[fit_i]
    cal = train.iloc[cal_i]

    parts = [fit, cal, val]

    Xf, Xc, Xv = [
        d[features] for d in parts
    ]

    yf, yc, yv = [
        d.target_degraded.to_numpy(dtype=int)
        for d in parts
    ]

    rf, rc, rv = [
        d.target_mean_aoi.to_numpy()
        for d in parts
    ]

    # Early-warning subset:
    # current AoI is below the degradation threshold.
    hf, hc, hv = [
        d.current_aoi.to_numpy() < threshold_ms
        for d in parts
    ]

    for y, h in [(yf, hf), (yc, hc), (yv, hv)]:

        assert len(np.unique(y)) == 2
        assert len(np.unique(y[h])) == 2

    report = {
        "features": features,
        "fit_sessions": sorted(
            map(int, fit.session_id.unique())
        ),
        "calibration_sessions": sorted(
            map(int, cal.session_id.unique())
        ),
        "validation_sessions": sorted(
            map(int, val.session_id.unique())
        ),
        "validation_healthy_windows": int(hv.sum()),
        "validation_onset_windows": int(yv[hv].sum()),
        "classification": {},
        "onset_only_models": {},
        "regression": {},
    }

    print(
        "Fit / calibration / validation:",
        *[len(d) for d in parts],
        flush=True
    )

    n = 60 if a.quick else 300

    classifiers = {

        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1500,
                random_state=SEED
            )
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=40 if a.quick else 120,
            max_depth=12,
            min_samples_leaf=10,
            n_jobs=a.threads,
            random_state=SEED
        ),

        "hist_gradient": HistGradientBoostingClassifier(
            max_iter=n,
            max_leaf_nodes=31,
            early_stopping=False,
            random_state=SEED
        ),

        "xgboost": XGBClassifier(
            n_estimators=n,
            max_depth=5,
            learning_rate=.05,
            tree_method="hist",
            subsample=.8,
            colsample_bytree=.8,
            n_jobs=a.threads,
            random_state=SEED
        ),

        "lightgbm": LGBMClassifier(
            n_estimators=n,
            num_leaves=31,
            learning_rate=.05,
            n_jobs=a.threads,
            verbosity=-1,
            random_state=SEED
        ),
    }

    def record(
        name,
        sc,
        sv,
        fixed=None,
        probability=False
    ):

        t = (
            best_f1(yc, sc)
            if fixed is None else fixed
        )

        ot = onset_threshold(
            yc[hc],
            sc[hc]
        )

        result = {
            "threshold": finite_threshold(t),

            **ranking(yv, sv),

            "overall": at_threshold(
                yv, sv, t
            ),

            "onset_ranking": ranking(
                yv[hv], sv[hv]
            ),

            "onset_at_overall_threshold": at_threshold(
                yv[hv], sv[hv], t
            ),

            "onset_threshold_5pct_cal_fpr":
                finite_threshold(ot),

            "onset_at_calibrated_threshold": at_threshold(
                yv[hv], sv[hv], ot
            ),
        }

        if probability:

            result["brier"] = float(
                brier_score_loss(yv, sv)
            )

        report["classification"][name] = result

        return t, ot

    # Non-ML classification baselines.
    record(
        "persistence_fixed",
        cal.current_aoi.to_numpy(),
        val.current_aoi.to_numpy(),
        threshold_ms
    )

    record(
        "aoi_threshold_tuned",
        cal.current_aoi.to_numpy(),
        val.current_aoi.to_numpy()
    )

    record(
        "recent_peak",
        cal.w500_aoi_max.to_numpy(),
        val.w500_aoi_max.to_numpy()
    )

    # General degradation classifiers.
    for name, model in classifiers.items():

        start = time.perf_counter()

        model.fit(Xf, yf)

        sc = model.predict_proba(Xc)[:, 1]
        sv = model.predict_proba(Xv)[:, 1]

        t, ot = record(
            name,
            sc,
            sv,
            probability=True
        )

        report["classification"][name][
            "train_and_score_s"
        ] = time.perf_counter() - start

        joblib.dump(
            {
                "model": model,
                "features": features,
                "threshold": t,
                "onset_threshold": ot,
            },
            a.models / f"{name}_classifier.joblib",
            compress=3
        )

        print("Classifier:", name, flush=True)

    # Dedicated degradation-onset predictors.
    onset_models = {

        "onset_logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1500,
                random_state=SEED
            )
        ),

        "onset_xgboost": XGBClassifier(
            n_estimators=n,
            max_depth=4,
            learning_rate=.05,
            tree_method="hist",
            n_jobs=a.threads,
            random_state=SEED
        ),
    }

    for name, model in onset_models.items():

        model.fit(
            Xf.loc[hf],
            yf[hf]
        )

        sc = model.predict_proba(
            Xc.loc[hc]
        )[:, 1]

        sv = model.predict_proba(
            Xv.loc[hv]
        )[:, 1]

        t = onset_threshold(
            yc[hc], sc
        )

        report["onset_only_models"][name] = {

            **ranking(yv[hv], sv),

            "threshold_5pct_cal_fpr":
                finite_threshold(t),

            "at_calibrated_threshold":
                at_threshold(yv[hv], sv, t)
        }

        joblib.dump(
            {
                "model": model,
                "features": features,
                "threshold": t,
                "applicable_if_aoi_below_ms":
                    threshold_ms,
            },
            a.models / f"{name}.joblib",
            compress=3
        )

        print("Onset:", name, flush=True)

    # Non-ML regression baselines.
    for name, pred in {

        "persistence":
            val.current_aoi.to_numpy(),

        "rolling_mean":
            val.w500_aoi_mean.to_numpy(),

    }.items():

        report["regression"][name] = (
            regression_metrics(rv, pred)
        )

    regressors = {

        "ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10)
        ),

        "hist_gradient": HistGradientBoostingRegressor(
            max_iter=n,
            max_leaf_nodes=31,
            early_stopping=False,
            random_state=SEED
        ),

        "xgboost": XGBRegressor(
            n_estimators=n,
            max_depth=5,
            learning_rate=.05,
            tree_method="hist",
            n_jobs=a.threads,
            random_state=SEED
        ),

        "lightgbm": LGBMRegressor(
            n_estimators=n,
            num_leaves=31,
            learning_rate=.05,
            n_jobs=a.threads,
            verbosity=-1,
            random_state=SEED
        ),
    }

    for name, model in regressors.items():

        model.fit(Xf, rf)

        pred = np.maximum(
            0,
            model.predict(Xv)
        )

        report["regression"][name] = (
            regression_metrics(rv, pred)
        )

        joblib.dump(
            {
                "model": model,
                "features": features,
                "clip_min": 0,
            },
            a.models / f"{name}_regressor.joblib",
            compress=3
        )

        print("Regressor:", name, flush=True)

    # Save complete evaluation report.
    (a.out / "metrics.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        )
    )

    print("\nCLASSIFICATION: validation")

    for name, r in report["classification"].items():

        o = r["onset_at_calibrated_threshold"]

        print(
            f"{name:23s} "
            f"F1={r['overall']['f1']:.4f} "
            f"AP={r['ap']:.4f} "
            f"onset_AP={r['onset_ranking']['ap']:.4f} "
            f"onset_recall={o['recall']:.4f} "
            f"onset_FPR={o['false_alarm_rate']:.4f}"
        )

    print("\nDEDICATED ONSET MODELS: validation")

    for name, r in report["onset_only_models"].items():

        o = r["at_calibrated_threshold"]

        print(
            f"{name:23s} "
            f"AP={r['ap']:.4f} "
            f"recall={o['recall']:.4f} "
            f"FPR={o['false_alarm_rate']:.4f}"
        )

    print("\nREGRESSION: validation")

    for name, r in report["regression"].items():

        print(
            f"{name:23s} "
            f"MAE={r['mae_ms']:.2f} ms "
            f"RMSE={r['rmse_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()
