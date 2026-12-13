import json
from pathlib import Path
from unittest.mock import patch

import joblib

from joblib.numpy_pickle import NumpyUnpickler


class StoredModel:

    def __setstate__(self, state):
        self.__dict__.update(state)


original = NumpyUnpickler.find_class


def resolve(self, module, name):

    if (module, name) in {
        ("lightgbm.sklearn", "LGBMRegressor"),
        ("lightgbm.basic", "Booster"),
    }:
        return StoredModel

    if module.startswith(
        ("lightgbm", "sklearn", "scipy")
    ):
        raise RuntimeError(
            f"Unexpected serialized class: {module}.{name}"
        )

    return original(self, module, name)


source = Path("models/stage5/action_models.joblib")

out = Path("models/stage5/native")

out.mkdir(parents=True, exist_ok=True)

print("Extracting trained models...", flush=True)

# Only use this with our own trusted model artifact.
with patch.object(
    NumpyUnpickler, "find_class", resolve
):
    bundle = joblib.load(source)

features = list(bundle["features"])

metadata = {
    "features": features,
    "models": {},
}

for name in ("absolute", "advantage", "quantile"):

    model = bundle[name]

    state = vars(model._Booster)

    text = state.get(
        "_handle", state.get("handle")
    )

    if not isinstance(text, str):
        raise ValueError("Missing serialized model")

    if not text.startswith("tree\n"):
        raise ValueError("Invalid LightGBM model")

    names = next(
        line.split("=", 1)[1].split()
        for line in text.splitlines()
        if line.startswith("feature_names=")
    )

    if names != features:
        raise ValueError("Feature order mismatch")

    path = out / f"{name}.txt"

    path.write_text(text)

    metadata["models"][name] = {
        "file": path.name,
        "best_iteration": int(
            getattr(model, "_best_iteration", -1)
        ),
    }

    print(
        f"Exported {name}: "
        f"{path.stat().st_size:,} bytes"
    )

(out/"manifest.json").write_text(
    json.dumps(metadata, indent=2)
)

print("NATIVE MODEL EXPORT COMPLETE")
