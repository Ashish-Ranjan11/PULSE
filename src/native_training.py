import ctypes as C

from pathlib import Path

import numpy as np

from src.native_policy import library, check


P = C.c_void_p
I = C.c_int
S = C.c_char_p

PI = C.POINTER(I)
PP = C.POINTER(P)


def fit_native(X, y, features, path, rounds=240):

    X = np.ascontiguousarray(
        X, dtype=np.float64
    )

    y = np.ascontiguousarray(
        y, dtype=np.float32
    )

    if X.ndim != 2 or y.ndim != 1:
        raise ValueError("Invalid dimensions")

    if X.shape != (len(y), len(features)):
        raise ValueError("Training shape mismatch")

    if not (
        np.isfinite(X).all()
        and np.isfinite(y).all()
    ):
        raise ValueError("Nonfinite training data")

    lib = library()

    signatures = {

        "DatasetCreateFromMat": [
            P, I, C.c_int32,
            C.c_int32, I, S, P, PP
        ],

        "DatasetSetField": [
            P, S, P, I, I
        ],

        "DatasetSetFeatureNames": [
            P, C.POINTER(S), I
        ],

        "BoosterCreate": [
            P, S, PP
        ],

        "BoosterUpdateOneIter": [
            P, PI
        ],

        "BoosterSaveModel": [
            P, I, I, I, S
        ],

        "DatasetFree": [P],

        "BoosterFree": [P],
    }

    for name, args in signatures.items():

        fn = getattr(lib, "LGBM_"+name)

        fn.argtypes = args
        fn.restype = I

    def call(name, *args):

        check(
            lib,
            getattr(lib, "LGBM_"+name)(*args)
        )

    params = (
        "objective=regression "
        "metric=l2 "
        "learning_rate=0.04 "
        "num_leaves=31 "
        "min_data_in_leaf=40 "
        "lambda_l2=1.0 "
        "num_threads=1 "
        "deterministic=true "
        "force_col_wise=true "
        "seed=42 "
        "verbosity=-1"
    ).encode()

    dataset = P()
    booster = P()

    path = Path(path)
    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    completed = 0

    try:

        call(
            "DatasetCreateFromMat",
            P(X.ctypes.data),
            1,
            X.shape[0],
            X.shape[1],
            1,
            params,
            None,
            C.byref(dataset)
        )

        call(
            "DatasetSetField",
            dataset,
            b"label",
            P(y.ctypes.data),
            len(y),
            0
        )

        names = (S*len(features))(
            *[f.encode() for f in features]
        )

        call(
            "DatasetSetFeatureNames",
            dataset, names, len(features)
        )

        call(
            "BoosterCreate",
            dataset, params,
            C.byref(booster)
        )

        finished = I()

        for i in range(rounds):

            call(
                "BoosterUpdateOneIter",
                booster,
                C.byref(finished)
            )

            completed = i+1

            if completed % 40 == 0:

                print(
                    f"Training iteration "
                    f"{completed}/{rounds}",
                    flush=True
                )

            if finished.value:
                break

        call(
            "BoosterSaveModel",
            booster, 0, -1, 0,
            str(path).encode()
        )

    finally:

        if booster:
            call("BoosterFree", booster)

        if dataset:
            call("DatasetFree", dataset)

    print(
        f"Saved native model: {path}",
        flush=True
    )

    return completed
