import ctypes as C
import json

from pathlib import Path
from functools import lru_cache
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np


P = C.c_void_p
I = C.c_int
D = C.c_double
PI = C.POINTER(I)


@lru_cache(maxsize=1)
def library():

    spec = find_spec("lightgbm")

    if spec is None:
        raise RuntimeError("LightGBM is not installed")

    root = Path(spec.origin).parent

    candidates = [
        p
        for pattern in (
            "lib_lightgbm.dylib",
            "lib_lightgbm.so",
            "lib_lightgbm.dll",
        )
        for p in root.rglob(pattern)
    ]

    if not candidates:
        raise FileNotFoundError(
            "Native LightGBM library not found"
        )

    path = candidates[0]

    print(f"Native library: {path}", flush=True)

    lib = C.CDLL(str(path))

    lib.LGBM_GetLastError.restype = C.c_char_p

    lib.LGBM_BoosterLoadModelFromString.argtypes = [
        C.c_char_p,
        PI,
        C.POINTER(P),
    ]

    lib.LGBM_BoosterPredictForMat.argtypes = [
        P,
        P,
        I,
        C.c_int32,
        C.c_int32,
        I,
        I,
        I,
        I,
        C.c_char_p,
        C.POINTER(C.c_int64),
        C.POINTER(D),
    ]

    lib.LGBM_BoosterGetNumClasses.argtypes = [
        P, PI
    ]

    lib.LGBM_BoosterGetNumFeature.argtypes = [
        P, PI
    ]

    lib.LGBM_BoosterFree.argtypes = [P]

    return lib


def check(lib, status):

    if status != 0:

        message = lib.LGBM_GetLastError()

        raise RuntimeError(
            message.decode()
            if message else "Native inference error"
        )


class NativeBooster:

    def __init__(
        self, path, feature_count,
        best_iteration=-1
    ):

        self.lib = library()
        self.handle = P()

        self.best_iteration = (
            best_iteration
            if best_iteration > 0 else -1
        )

        iterations = I()

        text = Path(path).read_bytes()

        check(
            self.lib,
            self.lib.LGBM_BoosterLoadModelFromString(
                text,
                C.byref(iterations),
                C.byref(self.handle)
            )
        )

        classes = I()
        features = I()

        check(
            self.lib,
            self.lib.LGBM_BoosterGetNumClasses(
                self.handle,
                C.byref(classes)
            )
        )

        check(
            self.lib,
            self.lib.LGBM_BoosterGetNumFeature(
                self.handle,
                C.byref(features)
            )
        )

        if classes.value != 1:
            raise ValueError("Expected regression model")

        if features.value != feature_count:
            raise ValueError("Incorrect feature count")

        self.feature_count = feature_count

    def predict(self, X, num_threads=1):

        X = np.ascontiguousarray(
            X, dtype=np.float64
        )

        if (
            X.ndim != 2
            or X.shape[1] != self.feature_count
        ):
            raise ValueError("Invalid input dimensions")

        if not np.isfinite(X).all():
            raise ValueError("Nonfinite input")

        rows, columns = X.shape

        output = np.empty(rows, dtype=np.float64)

        length = C.c_int64()

        check(
            self.lib,
            self.lib.LGBM_BoosterPredictForMat(
                self.handle,
                P(X.ctypes.data),
                1,
                rows,
                columns,
                1,
                0,
                0,
                self.best_iteration,
                f"num_threads={num_threads}".encode(),
                C.byref(length),
                output.ctypes.data_as(C.POINTER(D))
            )
        )

        if length.value != rows:
            raise RuntimeError("Invalid output size")

        if not np.isfinite(output).all():
            raise RuntimeError("Nonfinite prediction")

        return output

    def __del__(self):

        try:
            if self.handle:
                self.lib.LGBM_BoosterFree(self.handle)
                self.handle = P()
        except Exception:
            pass


@lru_cache(maxsize=1)
def load_native_bundle():

    root = Path("models/stage5/native")

    meta = json.loads(
        (root/"manifest.json").read_text()
    )

    features = meta["features"]

    bundle = {"features": features}

    for name, info in meta["models"].items():

        booster = NativeBooster(
            root/info["file"],
            len(features),
            info["best_iteration"]
        )

        bundle[name] = SimpleNamespace(
            booster_=booster
        )

    return bundle
