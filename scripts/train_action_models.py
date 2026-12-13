import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor

from src.control_network import RATES, HZ
from src.predictive_policy import (
    REFERENCE,
    BANDWIDTH_WEIGHT,
    offered_kbps,
    select_action,
)

DATA = Path(
    "data/processed/action_features.csv.gz"
)

OUT = Path("benchmarks/stage5")
MODELS = Path("models/stage5")

KEYS = ["session_id", "time_ms"]


def validate_groups(df):

    assert df.groupby(
        "session_id"
    )["split"].nunique().max() == 1

    assert not df.duplicated(
        KEYS + ["action_hz"]
    ).any()

    assert set(df.action_hz.unique()) == set(RATES)

    counts = df.groupby(KEYS).size()

    assert counts.eq(len(RATES)).all()


def prepare(df, features):

    df = df.copy()

    reference = df.loc[
        df.action_hz == REFERENCE,
        KEYS + ["target_mean_aoi"]
    ].rename(columns={
        "target_mean_aoi": "reference_aoi"
    })

    df = df.merge(
        reference,
        on=KEYS,
        how="left",
        validate="many_to_one"
    )

    df["target_advantage"] = (
        df.target_mean_aoi
        - df.reference_aoi
    )

    df["cost"] = (
        df.target_mean_aoi
        + BANDWIDTH_WEIGHT
        * df.target_wire_bps / 1000
    )

    assert np.isfinite(
        df[features].to_numpy()
    ).all()

    return df.sort_values(
        KEYS + ["action_hz"]
    ).reset_index(drop=True)


def summarize(selected, oracle):

    regret = (
        selected.cost.to_numpy()
        - oracle.cost.to_numpy()
    )

    return {
        "decisions": len(selected),
        "mean_aoi_ms": float(
            selected.target_mean_aoi.mean()
        ),
        "bandwidth_kbps": float(
            selected.target_wire_bps.mean()/1000
        ),
        "mean_cost": float(selected.cost.mean()),
        "mean_regret": float(regret.mean()),
        "p95_regret": float(
            np.percentile(regret, 95)
        ),
        "degraded_pct": float(
            100 * selected.target_degraded.mean()
        ),
        "action_counts": {
            str(k): int(v)
            for k, v in
            selected.action_hz.value_counts().items()
        },
    }


def main():

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    meta = json.loads(
        DATA.with_name(
            DATA.name+".manifest.json"
        ).read_text()
    )

    features = meta["model_features"]

    df = pd.read_csv(DATA)

    validate_groups(df)

    # Leave final held-out test outcomes unused.
    train = prepare(
        df[df.split == "train"],
        features
    )

    val = prepare(
        df[df.split == "validation"],
        features
    )

    assert set(train.session_id).isdisjoint(
        val.session_id
    )

    params = dict(
        n_estimators=300,
        learning_rate=.04,
        num_leaves=31,
        min_child_samples=40,
        verbosity=-1,
        n_jobs=4,
        random_state=42,
    )

    models = {

        "absolute": LGBMRegressor(
            objective="regression",
            **params
        ),

        "advantage": LGBMRegressor(
            objective="regression",
            **params
        ),

        "quantile": LGBMRegressor(
            objective="quantile",
            alpha=.95,
            **params
        ),
    }

    targets = {
        "absolute": "target_mean_aoi",
        "advantage": "target_advantage",
        "quantile": "target_max_aoi",
    }

    for name, model in models.items():

        print(f"Training {name}...", flush=True)

        model.fit(
            train[features],
            train[targets[name]]
        )

        val[f"pred_{name}"] = model.predict(
            val[features]
        )

    bundle = {
        "features": features,
        **models,
    }

    joblib.dump(
        bundle,
        MODELS / "action_models.joblib",
        compress=3
    )

    policies = {}

    for rate in RATES:

        policies[f"fixed_{rate}"] = (
            val[val.action_hz == rate]
            .reset_index(drop=True)
        )

    oracle = val.loc[
        val.groupby(KEYS).cost.idxmin()
    ].reset_index(drop=True)

    policies["oracle"] = oracle

    selections = {
        "pulse_absolute": [],
        "pulse_advantage": [],
        "pulse_risk": [],
    }

    for _, group in val.groupby(
        KEYS, sort=True
    ):

        group = group.sort_values("action_hz")

        prev = int(group.previous_rate.iloc[0])

        phase = round(
            group.send_phase.iloc[0] * HZ
        )

        bw = np.array([
            offered_kbps(phase, r)
            for r in RATES
        ])

        # Verify known bandwidth accounting.
        assert np.allclose(
            bw,
            group.target_wire_bps.to_numpy()/1000
        )

        choices = {

            "pulse_absolute": select_action(
                group.pred_absolute,
                bw, prev
            ),

            "pulse_advantage": select_action(
                group.pred_advantage,
                bw, prev
            ),

            "pulse_risk": select_action(
                group.pred_advantage,
                bw, prev,
                group.pred_quantile
            ),
        }

        for name, rate in choices.items():

            selected = group[
                group.action_hz == rate
            ].index[0]

            selections[name].append(selected)

    for name, indices in selections.items():

        policies[name] = (
            val.loc[indices]
            .reset_index(drop=True)
        )

    report = {
        "fit_rows": len(train),
        "validation_rows": len(val),
        "prediction_metrics": {
            "absolute_mae_ms": float(
                np.abs(
                    val.pred_absolute
                    - val.target_mean_aoi
                ).mean()
            ),
            "advantage_mae_ms": float(
                np.abs(
                    val.pred_advantage
                    - val.target_advantage
                ).mean()
            ),
            "quantile_upper_coverage": float(
                (
                    val.target_max_aoi
                    <= val.pred_quantile
                ).mean()
            ),
        },
        "policies": {
            name: summarize(selected, oracle)
            for name, selected in policies.items()
        },
    }

    print("\nONE-STEP POLICY EVALUATION")

    for name, r in report["policies"].items():

        print(
            f"{name:20s} | "
            f"AoI={r['mean_aoi_ms']:7.2f}ms | "
            f"BW={r['bandwidth_kbps']:7.2f}kbps | "
            f"Cost={r['mean_cost']:7.2f} | "
            f"Regret={r['mean_regret']:6.2f}"
        )

    print("\nPrediction metrics:")
    print(json.dumps(
        report["prediction_metrics"],
        indent=2
    ))

    (OUT/"offline_metrics.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    main()
