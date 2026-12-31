"""Contract tests for native C callbacks, vectorized/workers modes, signals, and validation."""

from __future__ import annotations

import ctypes as ct
import os
import pickle
import signal
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from numba import cfunc, types
from scipy import LowLevelCallable

import sceua
from conftest import _compute_rust_source_hash
from sceua import CCallback, _core

_PYCAPSULE_NEW = ct.pythonapi.PyCapsule_New
_PYCAPSULE_NEW.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_void_p]
_PYCAPSULE_NEW.restype = ct.py_object


_CAPSULE_NAMES: list[bytes] = []


def _make_capsule(ptr: int, name: bytes | None) -> object:
    # PyCapsule_New borrows the C string pointer, so keep the bytes alive.
    if name is not None:
        _CAPSULE_NAMES.append(name)
    return _PYCAPSULE_NEW(ct.c_void_p(ptr), name, None)


def test_build_hash_freshness_check(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    assert _core.BUILD_HASH == _compute_rust_source_hash(root)
    (tmp_path / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    h1 = _compute_rust_source_hash(tmp_path)
    (tmp_path / "Cargo.toml").write_text("[workspace]\n# modified\n", encoding="utf-8")
    h2 = _compute_rust_source_hash(tmp_path)
    assert h1 != h2


# Keyed on the environment, so a regular Python in test314t fails the test.
@pytest.mark.skipif(
    os.environ.get("PIXI_ENVIRONMENT_NAME") != "test314t", reason="needs free-threaded Python"
)
def test_free_threaded_python_keeps_the_gil_off() -> None:
    """An extension that does not declare support turns the GIL back on when imported."""
    assert not sys._is_gil_enabled()


def test_native_ccallback_and_capsule_validation() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        CCallback(0)
    with pytest.raises(ValueError, match="positive integer"):
        CCallback(-1)
    with pytest.raises(ValueError, match="unsupported CCallback signature"):
        CCallback(12345, signature="void (void)")

    # A Numba CFunc passed without CCallback has an `address` like this one.
    class BareNative:
        address = 12345

    with pytest.raises(TypeError, match="CCallback"):
        sceua.minimize(BareNative(), [(-1, 1)] * 2, seed=0)

    bad_cap = _make_capsule(12345, b"double (double)")
    with pytest.raises(ValueError, match="unsupported native callback signature"):
        sceua.minimize(bad_cap, [(-1, 1)] * 2, seed=0)

    unnamed_cap = _make_capsule(12345, None)
    with pytest.raises(ValueError, match="signature name"):
        sceua.minimize(unnamed_cap, [(-1, 1)] * 2, seed=0)

    good_cb = CCallback(12345, signature=_core.SIG_SCALAR_ERR)
    with pytest.raises(ValueError, match="args"):
        sceua.minimize(good_cb, [(-1, 1)] * 2, args=(1,), seed=0)
    with pytest.raises(ValueError, match="workers"):
        sceua.minimize(good_cb, [(-1, 1)] * 2, workers=map, seed=0)


def test_native_numba_cfunc_parity_and_error_codes() -> None:
    # Error-capable scalar signature: int (const double *, size_t, double *, void *)
    @cfunc(
        types.intc(
            types.CPointer(types.float64),
            types.uintp,
            types.CPointer(types.float64),
            types.voidptr,
        )
    )
    def sphere_err(x_ptr, n_dim, out_ptr, _ud):
        total = 0.0
        for i in range(n_dim):
            d = x_ptr[i] - 0.3
            total += d * d
        out_ptr[0] = total
        return 0

    # Batch signature: int (const double *, size_t, size_t, double *, void *)
    @cfunc(
        types.intc(
            types.CPointer(types.float64),
            types.uintp,
            types.uintp,
            types.CPointer(types.float64),
            types.voidptr,
        )
    )
    def sphere_batch(x_ptr, n_pts, n_dim, out_ptr, _ud):
        for r in range(n_pts):
            total = 0.0
            base = r * n_dim
            for j in range(n_dim):
                d = x_ptr[base + j] - 0.3
                total += d * d
            out_ptr[r] = total
        return 0

    @cfunc(
        types.intc(
            types.CPointer(types.float64),
            types.uintp,
            types.CPointer(types.float64),
            types.voidptr,
        )
    )
    def failing_cb(_x_ptr, _n_dim, _out_ptr, _ud):
        return 7

    # SciPy LowLevelCallable-compatible signature: double (const double *, int, void *)
    @cfunc(types.float64(types.CPointer(types.float64), types.intc, types.voidptr))
    def sphere_compat(x_ptr, n_dim, _ud):
        total = 0.0
        for i in range(n_dim):
            d = x_ptr[i] - 0.3
            total += d * d
        return total

    bounds = [(-5.0, 5.0)] * 3
    py_res = sceua.minimize(
        lambda x: float(np.sum((x - 0.3) ** 2)), bounds, seed=11, max_evals=1000
    )

    cb_scalar_1t = CCallback(sphere_err.address, signature=_core.SIG_SCALAR_ERR, owner=sphere_err)
    r_1t = sceua.minimize(cb_scalar_1t, bounds, seed=11, max_evals=1000, max_workers=1)
    r_4t = sceua.minimize(cb_scalar_1t, bounds, seed=11, max_evals=1000, max_workers=4)

    cb_batch = CCallback(sphere_batch.address, signature=_core.SIG_BATCH_ERR, owner=sphere_batch)
    r_batch = sceua.minimize(cb_batch, bounds, seed=11, max_evals=1000)

    cap_compat = _make_capsule(sphere_compat.address, _core.SIG_SCALAR_INT.encode("ascii"))
    r_cap = sceua.minimize(cap_compat, bounds, seed=11, max_evals=1000)

    for res in (r_1t, r_4t, r_batch, r_cap):
        np.testing.assert_allclose(res.x, py_res.x, rtol=0, atol=1e-12)
        assert res.fun == pytest.approx(py_res.fun, abs=1e-12)
        assert res.nfev == py_res.nfev

    cb_fail = CCallback(failing_cb.address, signature=_core.SIG_SCALAR_ERR, owner=failing_cb)
    with pytest.raises(RuntimeError, match="error code 7"):
        sceua.minimize(cb_fail, bounds, seed=0)

    with pytest.raises(ValueError, match="batch native callback"):
        sceua.minimize(cb_scalar_1t, bounds, vectorized=True, seed=0)
    with pytest.raises(ValueError, match="max_workers"):
        sceua.minimize(cb_batch, bounds, max_workers=2, seed=0)


def test_native_error_code_survives_canceled_workers() -> None:
    @cfunc(
        types.intc(
            types.CPointer(types.float64),
            types.uintp,
            types.CPointer(types.float64),
            types.voidptr,
        )
    )
    def fails_sometimes(x_ptr, _n_dim, out_ptr, _ud):
        out_ptr[0] = x_ptr[0] * x_ptr[0]
        return 7 if x_ptr[0] > 0.5 else 0

    cb = CCallback(fails_sometimes.address, owner=fails_sometimes)
    for seed in range(50):
        with pytest.raises(RuntimeError, match="error code 7"):
            sceua.minimize(cb, [(-1.0, 1.0)] * 2, max_workers=8, seed=seed)


def test_native_max_workers_1_keeps_non_reentrant_callback_strictly_serial() -> None:
    in_call = [False]
    overlap_seen = [False]

    cb_type = ct.CFUNCTYPE(
        ct.c_int, ct.POINTER(ct.c_double), ct.c_size_t, ct.POINTER(ct.c_double), ct.c_void_p
    )

    @cb_type
    def non_reentrant(x_ptr, n_dim, out_ptr, _ud):
        if in_call[0]:
            overlap_seen[0] = True
            return 99
        in_call[0] = True
        try:
            s = 0.0
            for i in range(n_dim):
                s += x_ptr[i] * x_ptr[i]
            out_ptr[0] = s
            return 0
        finally:
            in_call[0] = False

    ptr = ct.cast(non_reentrant, ct.c_void_p).value
    assert ptr is not None
    cb = CCallback(ptr, signature=_core.SIG_SCALAR_ERR, owner=non_reentrant)
    res = sceua.minimize(cb, [(-2.0, 2.0)] * 2, max_workers=1, max_iter=5, seed=0)
    assert res.success
    assert not overlap_seen[0]


def test_vectorized_parity_and_malformed_return_rejection() -> None:
    bounds = [(-5.0, 5.0)] * 3

    def scalar_fn(x: np.ndarray) -> float:
        return float(np.sum((x - 0.3) ** 2))

    def vec_fn(x: np.ndarray) -> np.ndarray:
        assert x.ndim == 2
        assert x.shape[1] == 3
        assert x.dtype == np.float64
        assert x.flags.c_contiguous
        return np.sum((x - 0.3) ** 2, axis=1)

    r_scalar = sceua.minimize(scalar_fn, bounds, seed=3, max_evals=800)
    r_vec = sceua.minimize(vec_fn, bounds, seed=3, max_evals=800, vectorized=True)
    np.testing.assert_allclose(r_vec.x, r_scalar.x, rtol=0, atol=1e-12)
    assert r_vec.fun == pytest.approx(r_scalar.fun, abs=1e-12)
    assert r_vec.nfev == r_scalar.nfev

    r_f32 = sceua.minimize(
        lambda x: np.sum(x * x, axis=1).astype(np.float32),
        bounds,
        seed=0,
        max_iter=2,
        vectorized=True,
    )
    assert r_f32.success

    bad_returns = [
        (lambda _x: 1.0, TypeError),
        (lambda _x: None, TypeError),
        (lambda _x: "bad", TypeError),
        (lambda x: np.zeros((len(x), 1), dtype=np.float64), ValueError),
        (lambda x: np.zeros(len(x) - 1, dtype=np.float64), ValueError),
        (lambda x: np.zeros(len(x), dtype=np.complex128), TypeError),
        (lambda x: np.zeros(len(x), dtype=object), TypeError),
        (lambda x: np.zeros(len(x), dtype=bool), TypeError),
    ]
    for bad_fn, exc_type in bad_returns:
        with pytest.raises(exc_type):
            sceua.minimize(bad_fn, bounds, seed=0, max_iter=1, vectorized=True)

    with pytest.raises(ValueError, match="max_workers"):
        sceua.minimize(vec_fn, bounds, vectorized=True, max_workers=2, seed=0)


def test_vectorized_objective_accepts_other_array_types() -> None:
    def func(x: np.ndarray) -> np.ndarray:
        return np.sum(x * x, axis=1)

    options = {"seed": 0, "max_iter": 5, "vectorized": True}
    expected = sceua.minimize(func, [(-1.0, 2.0)] * 2, **options)
    result = sceua.minimize(lambda x: pd.Series(func(x)), [(-1.0, 2.0)] * 2, **options)
    np.testing.assert_array_equal(result.funv, expected.funv)

    # The converted array passes through the same checks as a NumPy one.
    bad_returns = [
        (pd.DataFrame, ValueError, "1D array"),
        (lambda x: pd.Series(func(x)[1:]), ValueError, "length"),
        (lambda x: pd.Series(func(x) > 0), TypeError, "dtype"),
        (lambda x: pd.Series(func(x) + 1j), TypeError, "dtype"),
        (lambda x: pd.Series(["bad"] * len(x), dtype=object), TypeError, "dtype"),
    ]
    for bad_fn, exc_type, match in bad_returns:
        with pytest.raises(exc_type, match=match):
            sceua.minimize(bad_fn, [(-1.0, 2.0)] * 2, **options)


class _Wrapper:
    """Hands NumPy the wrapped array through ``__array__``."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        return self._values


class _ForwardingWrapper(_Wrapper):
    """Also forwards attributes, so NumPy reads the wrapped buffer and never sees the mask."""

    def __getattr__(self, name: str) -> object:
        return getattr(self._values, name)


def _masked_below_zero(x: np.ndarray) -> object:
    return np.ma.masked if x[0] < 0 else float(np.sum((x - 1) ** 2)) + 1.0


def _masked_below_zero_batch(x: np.ndarray, dtype: str) -> np.ndarray:
    values = (np.sum((x - 1) ** 2, axis=1) + 1.0).astype(dtype)
    return np.ma.array(np.where(x[:, 0] < 0, -9999, values), mask=x[:, 0] < 0)


@pytest.mark.parametrize(
    ("func", "options"),
    [
        (_masked_below_zero, {}),
        (_masked_below_zero, {"max_workers": 2}),
        (_masked_below_zero, {"workers": map}),
        (lambda x: np.ma.array(_masked_below_zero(x)), {}),
        (lambda x: _masked_below_zero_batch(x, "float64"), {"vectorized": True}),
        (lambda x: _masked_below_zero_batch(x, "int64"), {"vectorized": True}),
        (lambda x: list(_masked_below_zero_batch(x, "float64")), {"vectorized": True}),
        (lambda x: _Wrapper(_masked_below_zero_batch(x, "float64")), {"vectorized": True}),
        (
            lambda x: _ForwardingWrapper(_masked_below_zero_batch(x, "float64")),
            {"vectorized": True},
        ),
        (
            lambda x: da.from_array(_masked_below_zero_batch(x, "float64")),
            {"vectorized": True},
        ),
    ],
)
def test_masked_objective_values_rank_as_nan(func, options) -> None:
    # The data under the mask (0.0 or -9999) is lower than every real value.
    res = sceua.minimize(func, [(-5.0, 5.0)] * 2, seed=1, max_iter=5, **options)
    assert res.fun >= 1.0
    np.testing.assert_array_equal(np.isnan(res.funv), res.xv[:, 0] < 0)


def _unaligned(values: np.ndarray) -> np.ndarray:
    buffer = np.zeros(values.nbytes + 1, dtype=np.uint8)
    out = np.frombuffer(buffer.data, np.float64, values.size, offset=1).reshape(values.shape)
    out[...] = values
    assert out.flags.c_contiguous
    assert not out.flags.aligned
    return out


@pytest.mark.parametrize("layout", [_unaligned, lambda v: v[::-1].copy()[::-1]])
def test_vectorized_objective_accepts_any_memory_layout(layout) -> None:
    def func(x: np.ndarray) -> np.ndarray:
        return np.sum(x * x, axis=1)

    options = {"seed": 0, "max_iter": 5, "vectorized": True}
    expected = sceua.minimize(func, [(-1.0, 2.0)] * 2, **options)
    result = sceua.minimize(lambda x: layout(func(x)), [(-1.0, 2.0)] * 2, **options)
    np.testing.assert_array_equal(result.funv, expected.funv)


def test_x0_reaches_rust_aligned() -> None:
    x0 = np.array([[0.25, 0.5], [0.75, 0.125]])
    parsed = sceua.sceua._parse_x0(_unaligned(x0), [(0.0, 1.0)] * 2)
    assert parsed is not None
    assert parsed.flags.aligned
    assert parsed.flags.c_contiguous
    np.testing.assert_array_equal(parsed, x0)


def test_retained_and_mutated_x_never_corrupts_history() -> None:
    retained: list[np.ndarray] = []

    def mutating_obj(x: np.ndarray) -> float:
        val = float(np.sum((x - 0.5) ** 2))
        retained.append(x)
        x[:] = -999.0
        return val

    res = sceua.minimize(mutating_obj, [(0.0, 1.0)] * 2, seed=0, max_iter=5)
    assert res.success
    assert len(retained) == res.nfev
    assert np.all((res.xv >= 0.0) & (res.xv <= 1.0))
    assert np.all((res.x >= 0.0) & (res.x <= 1.0))
    assert float(np.sum((res.x - 0.5) ** 2)) == pytest.approx(res.fun)


def test_scalar_rejects_non_numeric_returns_consistently() -> None:
    bounds = [(0.0, 1.0)] * 2
    for bad_val in (None, True, 1 + 2j, "1.0", np.array([1.0, 2.0])):
        with pytest.raises(TypeError):
            sceua.minimize(lambda _x, v=bad_val: v, bounds, seed=0, max_iter=1)  # type: ignore[arg-type]


def test_large_seed_negative_seed_and_record_history_false() -> None:
    bounds = [(-2.0, 2.0)] * 2
    big_seed = (1 << 128) + 987654321
    r1 = sceua.minimize(lambda x: float(x @ x), bounds, seed=big_seed, max_iter=5)
    r2 = sceua.minimize(lambda x: float(x @ x), bounds, seed=big_seed, max_iter=5)
    np.testing.assert_array_equal(r1.xv, r2.xv)
    np.testing.assert_array_equal(r1.funv, r2.funv)

    r_no_hist = sceua.minimize(
        lambda x: float(x @ x), bounds, seed=big_seed, max_iter=5, record_history=False
    )
    np.testing.assert_array_equal(r_no_hist.x, r1.x)
    assert r_no_hist.fun == r1.fun
    assert r_no_hist.nfev == r1.nfev
    assert r_no_hist.xv.shape == (0, 2)
    assert r_no_hist.funv.shape == (0,)

    with pytest.raises(ValueError, match="non-negative"):
        sceua.minimize(lambda x: float(x @ x), bounds, seed=-1)
    with pytest.raises(TypeError, match="seed"):
        sceua.minimize(lambda x: float(x @ x), bounds, seed=True)  # type: ignore[arg-type]


def test_sigint_cancellation_and_concurrent_exception_propagation() -> None:
    bounds = [(-2.0, 2.0)] * 2

    def exploding(_x: np.ndarray) -> float:
        time.sleep(0.005)
        msg = "worker boom"
        raise RuntimeError(msg)

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="worker boom"):
        sceua.minimize(exploding, bounds, max_workers=4, max_iter=20, seed=0)
    assert time.monotonic() - t0 < 5.0

    def slow(_x: np.ndarray) -> float:
        time.sleep(0.03)
        return 1.0

    def trigger_sigint() -> None:
        time.sleep(0.08)
        signal.raise_signal(signal.SIGINT)

    timer = threading.Thread(target=trigger_sigint)
    t_start = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            sceua.minimize(slow, bounds, max_workers=4, max_iter=100, seed=0)
    finally:
        timer.join(timeout=2.0)
    assert time.monotonic() - t_start < 5.0


def _picklable_shifted(x: np.ndarray, target: float) -> float:
    return float(np.sum((x - target) ** 2))


def test_workers_map_with_args_and_process_pool() -> None:
    bounds = [(-3.0, 3.0)] * 2
    ref = sceua.minimize(_picklable_shifted, bounds, args=(0.4,), seed=5, max_iter=10)
    with ThreadPoolExecutor(max_workers=2) as pool:
        res_t = sceua.minimize(
            _picklable_shifted, bounds, args=(0.4,), seed=5, max_iter=10, workers=pool.map
        )
    np.testing.assert_array_equal(res_t.xv, ref.xv)
    np.testing.assert_array_equal(res_t.funv, ref.funv)

    # The pool pickles the objective with its `args`, so use a function that the spawned
    # workers can import.
    with ProcessPoolExecutor(max_workers=2) as proc_pool:
        res_p = sceua.minimize(
            np.linalg.norm, bounds, args=(2,), seed=5, max_iter=5, workers=proc_pool.map
        )
    ref_5 = sceua.minimize(np.linalg.norm, bounds, args=(2,), seed=5, max_iter=5)
    np.testing.assert_array_equal(res_p.xv, ref_5.xv)
    np.testing.assert_array_equal(res_p.funv, ref_5.funv)

    with pytest.raises(ValueError, match="workers returned"):
        sceua.minimize(
            lambda x: float(x @ x),
            bounds,
            workers=lambda _fn, _items: [1.0],
            seed=0,
            max_iter=1,
        )


def test_native_callbacks_receive_their_user_data() -> None:
    @cfunc(types.float64(types.CPointer(types.float64), types.intc, types.CPointer(types.float64)))
    def shifted(x_ptr, n_dim, offset):
        total = 0.0
        for i in range(n_dim):
            d = x_ptr[i] - offset[0]
            total += d * d
        return total

    offset = ct.c_double(0.3)
    llc = LowLevelCallable(
        shifted.ctypes,
        ct.cast(ct.pointer(offset), ct.c_void_p),
        signature=_core.SIG_SCALAR_INT,
    )
    address = ct.cast(shifted.ctypes, ct.c_void_p).value
    assert address is not None
    ccb = CCallback(address, _core.SIG_SCALAR_INT, user_data=ct.addressof(offset), owner=shifted)
    for func in (llc, ccb):
        res = sceua.minimize(func, [(-2.0, 2.0)] * 2, seed=0)
        np.testing.assert_allclose(res.x, 0.3, atol=1e-3)


def test_eval_with_args_is_picklable() -> None:
    assert pickle.dumps(sceua.sceua._EvalWithArgs(_picklable_shifted, (0.4,)))


def test_excessive_population_size_rejects_without_hanging() -> None:
    with pytest.raises(ValueError, match="addressable memory"):
        sceua.minimize(
            lambda _x: 0.0,
            [(0.0, 1.0)],
            n_complexes=2,
            n_points_complex=1 << 61,
            max_evals=(1 << 62),
            max_workers=2,
            seed=0,
        )


def test_numpy_integer_arguments_match_python_ints() -> None:
    options = {
        "n_complexes": 3,
        "n_points_complex": 7,
        "max_evals": 200,
        "max_iter": 5,
        "max_tolerant_iter": 4,
        "pca_freq": 2,
        "max_workers": 1,
        "seed": 42,
    }
    expected = sceua.minimize(lambda x: float(x @ x), [(-1.0, 2.0)] * 2, **options)
    np_options = {name: np.int64(value) for name, value in options.items()}
    result = sceua.minimize(lambda x: float(x @ x), [(-1.0, 2.0)] * 2, **np_options)
    np.testing.assert_array_equal(result.funv, expected.funv)


def test_input_validation_runs_before_first_evaluation() -> None:
    calls = 0

    def counting(x: np.ndarray) -> float:
        nonlocal calls
        calls += 1
        return float(x @ x)

    with pytest.raises(ValueError, match="empty"):
        sceua.minimize(counting, [])
    with pytest.raises(ValueError, match="finite"):
        sceua.minimize(counting, [(0.0, float("inf"))])
    with pytest.raises(ValueError, match="overflows"):
        sceua.minimize(counting, [(-1e308, 1e308)])
    with pytest.raises(ValueError, match="finite"):
        sceua.minimize(counting, [(0.0, 1.0)] * 2, x0=[[0.5, float("nan")]])
    with pytest.raises(ValueError, match="n_complexes"):
        sceua.minimize(counting, [(0.0, 1.0)] * 2, n_complexes=1)
    with pytest.raises(ValueError, match="pca_freq"):
        sceua.minimize(counting, [(0.0, 1.0)] * 2, pca_freq=0)
    with pytest.raises(ValueError, match="max_workers"):
        sceua.minimize(counting, [(0.0, 1.0)] * 2, max_workers=0)
    with pytest.raises(ValueError, match="max_iter"):
        sceua.minimize(counting, [(0.0, 1.0)] * 2, max_iter=-1)
    with pytest.raises(ValueError, match="max_tolerant_iter"):
        sceua.minimize(counting, [(0.0, 1.0)] * 2, max_tolerant_iter=0)
    with pytest.raises(ValueError, match="x_tolerance"):
        sceua.minimize(counting, [(0.0, 1.0)] * 2, x_tolerance=-1e-4)
    for name in (
        "n_complexes",
        "n_points_complex",
        "max_evals",
        "max_iter",
        "max_tolerant_iter",
        "pca_freq",
        "max_workers",
    ):
        with pytest.raises(ValueError, match=f"{name} must be at most"):
            sceua.minimize(counting, [(0.0, 1.0)] * 2, **{name: 10**30})
        for not_int in (5e3, np.float64(5e3), np.True_):
            with pytest.raises(TypeError, match=name):
                sceua.minimize(counting, [(0.0, 1.0)] * 2, **{name: not_int})
    assert calls == 0
