"""Shuffled Complex Evolution (SCE-UA) global optimization backed by Rust ``sceua._core``.

References
----------
- Duan, Q., Sorooshian, S., & Gupta, V. K. (1992). Effective and efficient global
    optimization for conceptual rainfall-runoff models. Water Resources Research, 28(4),
    1015-1031. [doi:10.1029/91WR02985](https://doi.org/10.1029/91WR02985)
- Duan, Q. Y., Gupta, V. K., & Sorooshian, S. (1993). Shuffled complex evolution approach
    for effective and efficient global minimization. Journal of Optimization Theory and
    Applications, 76(3), 501-521.
    [doi:10.1007/BF00939380](https://doi.org/10.1007/BF00939380)
- Duan, Q., Sorooshian, S., & Gupta, V. K. (1994). Optimal use of the SCE-UA global
    optimization method for calibrating watershed models. Journal of Hydrology,
    158(3-4), 265-284.
    [doi:10.1016/0022-1694(94)90057-4](https://doi.org/10.1016/0022-1694(94)90057-4)
- Muttil, N., & Jayawardena, A. W. (2008). Shuffled Complex Evolution model calibrating
    algorithm: enhancing its robustness and efficiency. Hydrological Processes, 22(23),
    4628-4638. [doi:10.1002/hyp.7082](https://doi.org/10.1002/hyp.7082)
- Chu, W., Gao, X., & Sorooshian, S. (2010). Improving the shuffled complex evolution
    scheme for optimization of complex nonlinear hydrological systems: Application to
    the calibration of the Sacramento soil-moisture accounting model. Water Resources
    Research, 46(9).
    [doi:10.1029/2010wr009224](https://doi.org/10.1029/2010wr009224)
- McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). Comparison of three methods for
    selecting values of input variables in the analysis of output from a computer code.
    Technometrics, 21(2), 239-245.
    [doi:10.1080/00401706.1979.10489755](https://doi.org/10.1080/00401706.1979.10489755)
- Blackman, D., & Vigna, S. (2021). Scrambled linear pseudorandom number generators. ACM
    Transactions on Mathematical Software, 47(4), 1-32.
    [doi:10.1145/3460772](https://doi.org/10.1145/3460772)
"""

from __future__ import annotations

__lazy_modules__ = ["hashlib", "math", "numpy", "os", "sceua"]

import hashlib
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from sceua import _core

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import NDArray

    FloatArray = NDArray[np.floating[Any]]
    FuncType = Callable[[FloatArray, Any], float] | Callable[[FloatArray], float]
    MapCallable = Callable[[Callable[[Any], Any], Iterable[Any]], Iterable[Any]]


@dataclass(frozen=True, slots=True)
class CCallback:
    """A compiled objective function, given by its address and C signature.

    Attributes
    ----------
    ptr : int
        Non-zero address of a C-ABI function matching ``signature``.
    signature : str
        C signature of the function, one of ``"int (const double *, size_t, double *, void *)"``,
        ``"int (const double *, size_t, size_t, double *, void *)"``,
        ``"double (const double *, int, void *)"``, or
        ``"double (const double *, size_t, void *)"``.
    user_data : int
        Address passed to the function as ``void *user_data``, defaults to ``0``.
    owner : object, optional
        Python object that owns the function, such as a Numba ``CFunc`` or a ``ctypes``
        library, kept alive until the run ends.
    """

    ptr: int
    signature: str = "int (const double *, size_t, double *, void *)"
    user_data: int = 0
    owner: object | None = None

    def __post_init__(self) -> None:
        valid = {
            _core.SIG_SCALAR_ERR,
            _core.SIG_BATCH_ERR,
            _core.SIG_SCALAR_INT,
            _core.SIG_SCALAR_USIZE,
        }
        if isinstance(self.ptr, bool) or not isinstance(self.ptr, int) or self.ptr <= 0:
            msg = "CCallback.ptr must be a positive integer function pointer address"
            raise ValueError(msg)
        if (
            isinstance(self.user_data, bool)
            or not isinstance(self.user_data, int)
            or self.user_data < 0
        ):
            msg = "CCallback.user_data must be a non-negative integer address"
            raise ValueError(msg)
        if self.signature not in valid:
            msg = f"unsupported CCallback signature {self.signature!r}; expected one of {sorted(valid)}"
            raise ValueError(msg)


@dataclass
class Result:
    """Result object for the optimization.

    Attributes
    ----------
    x : numpy.ndarray
        Best parameters found.
    fun : float
        Best function value corresponding to the best parameters.
    nit : int
        Number of iterations.
    nfev : int
        Number of parameter sets evaluated.
    message : str
        Message describing the termination reason.
    success : bool
        ``True`` when ``fun`` is finite.
    xv : numpy.ndarray
        All evaluated parameter sets (empty shape ``(0, n_dim)`` when
        ``record_history=False``).
    funv : numpy.ndarray
        Function values for all evaluated parameter sets (empty when
        ``record_history=False``).
    """

    x: FloatArray
    fun: float
    nit: int
    nfev: int
    message: str
    success: bool
    xv: FloatArray
    funv: FloatArray


class _EvalWithArgs:
    """Picklable adapter binding positional ``args`` after ``x`` for process pools."""

    __slots__ = ("args", "func")

    def __init__(self, func: Callable[..., Any], args: tuple[Any, ...]) -> None:
        self.func = func
        self.args = args

    def __call__(self, x: FloatArray) -> Any:
        return self.func(x, *self.args)


def _is_pycapsule(obj: object) -> bool:
    return type(obj).__name__ == "PyCapsule" and type(obj).__module__ == "builtins"


def _extract_capsule(obj: object) -> object | None:
    if _is_pycapsule(obj):
        return obj
    # scipy.LowLevelCallable overrides indexing to raise, so read item 0 through tuple. That
    # capsule holds the function, its signature, and the user data as the capsule context.
    if isinstance(obj, tuple) and type(obj).__name__ == "LowLevelCallable":
        return tuple.__getitem__(obj, 0)
    return None


def _parse_bounds(bounds: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(bounds) == 0:
        msg = "bounds must not be empty."
        raise ValueError(msg)
    parsed: list[tuple[float, float]] = []
    for dim, pair in enumerate(bounds):
        try:
            lo_raw, up_raw = pair
        except (TypeError, ValueError) as e:
            msg = "Bounds must be a sequence of (min, max) pairs."
            raise ValueError(msg) from e
        lo, up = float(lo_raw), float(up_raw)
        if not (math.isfinite(lo) and math.isfinite(up)):
            msg = f"Bound at dimension {dim} must be finite, got ({lo}, {up})."
            raise ValueError(msg)
        if lo >= up:
            msg = "Lower bounds must be less than upper bounds."
            raise ValueError(msg)
        if not math.isfinite(up - lo):
            msg = f"Bound span at dimension {dim} overflows finite float64."
            raise ValueError(msg)
        parsed.append((lo, up))
    return parsed


def _parse_x0(
    x0: FloatArray | Sequence[Sequence[float]] | None,
    bounds: list[tuple[float, float]],
) -> NDArray[np.float64] | None:
    if x0 is None:
        return None
    # A copy is always aligned, which the Rust array view requires.
    arr = np.array(x0, dtype=np.float64, ndmin=2, order="C")
    n_dim = len(bounds)
    if arr.ndim != 2 or arr.shape[1] != n_dim:
        msg = f"x0 must have shape (n, {n_dim})"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "x0 must contain only finite values"
        raise ValueError(msg)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    up = np.array([b[1] for b in bounds], dtype=np.float64)
    if np.any((arr < lo) | (arr > up)):
        msg = "x0 must lie within bounds"
        raise ValueError(msg)
    return arr


def _seed_to_bytes(seed: int | None) -> bytes:
    if seed is None:
        return os.urandom(32)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        msg = f"seed must be a non-negative int or None, got {type(seed).__name__}"
        raise TypeError(msg)
    seed = int(seed)
    if seed < 0:
        msg = f"seed must be non-negative, got {seed}"
        raise ValueError(msg)
    n_bytes = max(1, (seed.bit_length() + 7) // 8)
    return hashlib.sha256(seed.to_bytes(n_bytes, "little")).digest()


def _check_int(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an int, got {type(value).__name__}"
        raise TypeError(msg)
    value = int(value)
    if value < minimum:
        msg = f"{name} must be at least {minimum}, got {value}"
        raise ValueError(msg)
    limit = np.iinfo(np.intp).max
    if value > limit:
        msg = f"{name} must be at most {limit}, got {value}"
        raise ValueError(msg)
    return value


def _validate_options(
    *,
    n_dim: int,
    n_complexes: int | None,
    n_points_complex: int | None,
    alpha: float,
    beta: float,
    max_evals: int,
    max_iter: int,
    max_tolerant_iter: int,
    x_tolerance: float,
    pca_freq: int,
    pca_tol: float,
    max_workers: int,
) -> tuple[int | None, int | None]:
    if n_complexes is not None:
        n_complexes = _check_int(n_complexes, "n_complexes", 2)
    if n_points_complex is not None:
        n_points_complex = _check_int(n_points_complex, "n_points_complex", 1)
    _check_int(max_iter, "max_iter", 0)
    _check_int(max_tolerant_iter, "max_tolerant_iter", 1)
    _check_int(pca_freq, "pca_freq", 1)
    _check_int(max_workers, "max_workers", 1)
    _check_int(max_evals, "max_evals", 1)

    if not math.isfinite(alpha) or not math.isfinite(beta):
        msg = "alpha and beta must be finite"
        raise ValueError(msg)
    if not math.isfinite(x_tolerance) or x_tolerance < 0.0:
        msg = f"x_tolerance must be finite and non-negative, got {x_tolerance}"
        raise ValueError(msg)
    if not math.isfinite(pca_tol) or pca_tol < 0.0:
        msg = f"pca_tol must be finite and non-negative, got {pca_tol}"
        raise ValueError(msg)

    resolved_c = min(max(2, int(math.log2(n_dim)) + 5), 15) if n_complexes is None else n_complexes
    resolved_m = 2 * resolved_c + 1 if n_points_complex is None else n_points_complex
    n_pop = resolved_c * resolved_m
    if max_evals < n_pop:
        msg = (
            f"max_evals ({max_evals}) must be at least the population size, "
            f"n_complexes * n_points_complex = {n_pop}"
        )
        raise ValueError(msg)
    return n_complexes, n_points_complex


def _validate_native_mode(
    kind: str,
    *,
    args: tuple[Any, ...],
    workers: MapCallable | None,
) -> str:
    if args:
        msg = f"`args` cannot be passed with a native {kind} callback."
        raise ValueError(msg)
    if workers is not None:
        msg = f"`workers` cannot be combined with a native {kind} callback."
        raise ValueError(msg)
    return "native_raw" if kind == "CCallback" else "native_capsule"


def _validate_mode(
    func: object,
    *,
    args: tuple[Any, ...],
    max_workers: int,
    vectorized: bool,
    workers: MapCallable | None,
) -> str:
    if isinstance(func, CCallback):
        return _validate_native_mode("CCallback", args=args, workers=workers)
    if _extract_capsule(func) is not None:
        return _validate_native_mode("PyCapsule", args=args, workers=workers)
    if not callable(func):
        if hasattr(func, "address"):
            msg = (
                "Bare native objects with `.address` are not accepted directly; "
                "wrap them in `sceua.CCallback(obj.address, signature=..., owner=obj)`."
            )
            raise TypeError(msg)
        msg = "`func` must be a callable function, CCallback, or PyCapsule."
        raise TypeError(msg)
    if workers is not None:
        if not callable(workers):
            msg = "`workers` must be a map-like callable."
            raise TypeError(msg)
        if max_workers > 1 or vectorized:
            msg = "Cannot combine `workers` with `max_workers > 1` or `vectorized=True`."
            raise ValueError(msg)
        return "workers"
    if vectorized and max_workers > 1:
        msg = "Cannot combine `vectorized=True` with `max_workers > 1`."
        raise ValueError(msg)
    return "vectorized" if vectorized else "scalar"


def minimize(
    func: FuncType | CCallback | object,
    bounds: Sequence[tuple[float, float]],
    *,
    args: tuple[Any, ...] = (),
    n_complexes: int | None = None,
    n_points_complex: int | None = None,
    alpha: float = 1.0,
    beta: float = 0.5,
    max_evals: int = 50000,
    max_iter: int = 1000,
    max_tolerant_iter: int = 30,
    x_tolerance: float = 1e-4,
    seed: int | None = None,
    pca_freq: int = 1,
    pca_tol: float = 1e-3,
    x0: FloatArray | Sequence[Sequence[float]] | None = None,
    max_workers: int = 1,
    vectorized: bool = False,
    workers: MapCallable | None = None,
    record_history: bool = True,
) -> Result:
    """Minimize a function with the SCE-UA algorithm.

    Parameters
    ----------
    func : callable, CCallback, or PyCapsule
        Objective function to minimize:

        - Python scalar callable ``func(x, *args) -> float`` (1D float64 array ``x``).
        - Vectorized callable ``func(X, *args) -> 1D array`` when ``vectorized=True``
          (2D contiguous float64 NumPy array ``X`` of shape ``(k, n_dim)``). The result
          may be a sequence or any array with ``__array__``, such as one from JAX, PyTorch,
          pandas, or xarray. A PyTorch or CuPy array on a GPU must first be copied to the CPU.
        - Native C callback via :class:`CCallback`, ``PyCapsule``, or
          ``scipy.LowLevelCallable``, with a signature that :class:`CCallback` lists.
    bounds : sequence of tuples
        Finite ``(min, max)`` pairs for each parameter with ``min < max``.
    args : tuple, optional
        Extra positional arguments passed to Python callables. Rejected for native
        callbacks.
    n_complexes : int, optional
        Number of complexes (at least 2). Defaults to ``clamp(floor(log2(d)) + 5, 2, 15)``.
    n_points_complex : int, optional
        Number of points per complex (at least 1). Defaults to ``2 * n_complexes + 1``.
    alpha : float, optional
        Reflection coefficient, defaults to 1.0.
    beta : float, optional
        Contraction coefficient, defaults to 0.5.
    max_evals : int, optional
        Evaluation budget, checked once per iteration (at least the population size),
        defaults to 50000.
    max_iter : int, optional
        Maximum number of iterations, defaults to 1000.
    max_tolerant_iter : int, optional
        Number of iterations without a better best value or population median after which
        a run stops, defaults to 30.
    x_tolerance : float, optional
        A run stops once every parameter's range is below this fraction of its bounds
        (``0.0`` disables this stop), defaults to 1e-4.
    seed : int, optional
        Non-negative integer seed, defaults to ``None``. A seed gives a deterministic
        objective the same result for any ``max_workers``.
    pca_freq : int, optional
        Number of iterations between checks for a population that has collapsed along a
        direction (at least 1), defaults to 1.
    pca_tol : float, optional
        The population counts as collapsed when the smallest eigenvalue of its covariance
        is below this fraction of the largest (``0.0`` disables the check), defaults to
        1e-3.
    x0 : array-like, optional
        Initial parameter vectors within ``bounds``, defaults to ``None``.
    max_workers : int, optional
        Number of threads that evaluate points, defaults to 1. The objective must be
        thread-safe, and a Python one gains speed only if it releases the GIL or Python
        is free-threaded. For any other Python objective, use ``workers`` with a process
        pool.
    vectorized : bool, optional
        When ``True``, evaluate batches as 2D ``(k, n_dim)`` float64 arrays, defaults to
        ``False``.
    workers : callable, optional
        Map-like callable that evaluates each batch, such as ``ProcessPoolExecutor.map``.
        It must return one value per point, in the order of the points.
    record_history : bool, optional
        When ``False``, omit per-evaluation ``xv``/``funv`` history to save memory on
        large budgets, defaults to ``True``.

    Returns
    -------
    Result
        Optimization result containing ``x``, ``fun``, ``nit``, ``nfev``, ``message``,
        ``success``, ``xv``, and ``funv``.
    """
    mode = _validate_mode(
        func, args=args, max_workers=max_workers, vectorized=vectorized, workers=workers
    )
    parsed_bounds = _parse_bounds(bounds)
    n_complexes, n_points_complex = _validate_options(
        n_dim=len(parsed_bounds),
        n_complexes=n_complexes,
        n_points_complex=n_points_complex,
        alpha=alpha,
        beta=beta,
        max_evals=max_evals,
        max_iter=max_iter,
        max_tolerant_iter=max_tolerant_iter,
        x_tolerance=x_tolerance,
        pca_freq=pca_freq,
        pca_tol=pca_tol,
        max_workers=max_workers,
    )
    x0_arr = _parse_x0(x0, parsed_bounds)
    seed_bytes = _seed_to_bytes(seed)

    if mode == "native_raw":
        assert isinstance(func, CCallback)  # noqa: S101
        raw = _core.minimize_native_raw(
            func.ptr,
            func.user_data,
            func.signature,
            parsed_bounds,
            n_complexes,
            n_points_complex,
            float(alpha),
            float(beta),
            max_evals,
            max_iter,
            max_tolerant_iter,
            float(x_tolerance),
            seed_bytes,
            pca_freq,
            float(pca_tol),
            x0_arr,
            max_workers,
            record_history,
            vectorized,
        )
    elif mode == "native_capsule":
        raw = _core.minimize_native_capsule(
            _extract_capsule(func),
            None,
            parsed_bounds,
            n_complexes,
            n_points_complex,
            float(alpha),
            float(beta),
            max_evals,
            max_iter,
            max_tolerant_iter,
            float(x_tolerance),
            seed_bytes,
            pca_freq,
            float(pca_tol),
            x0_arr,
            max_workers,
            record_history,
            vectorized,
        )
    elif mode == "vectorized":
        assert callable(func)  # noqa: S101
        raw = _core.minimize_vectorized(
            func,
            parsed_bounds,
            tuple(args),
            n_complexes,
            n_points_complex,
            float(alpha),
            float(beta),
            max_evals,
            max_iter,
            max_tolerant_iter,
            float(x_tolerance),
            seed_bytes,
            pca_freq,
            float(pca_tol),
            x0_arr,
            record_history,
        )
    elif mode == "workers":
        assert callable(func)  # noqa: S101
        assert workers is not None  # noqa: S101
        eval_target: Callable[[FloatArray], Any] = (
            _EvalWithArgs(func, tuple(args)) if args else func
        )
        raw = _core.minimize_workers(
            eval_target,
            workers,
            parsed_bounds,
            n_complexes,
            n_points_complex,
            float(alpha),
            float(beta),
            max_evals,
            max_iter,
            max_tolerant_iter,
            float(x_tolerance),
            seed_bytes,
            pca_freq,
            float(pca_tol),
            x0_arr,
            record_history,
        )
    else:
        assert callable(func)  # noqa: S101
        raw = _core.minimize_scalar(
            func,
            parsed_bounds,
            tuple(args),
            n_complexes,
            n_points_complex,
            float(alpha),
            float(beta),
            max_evals,
            max_iter,
            max_tolerant_iter,
            float(x_tolerance),
            seed_bytes,
            pca_freq,
            float(pca_tol),
            x0_arr,
            max_workers,
            record_history,
        )

    x_best, fun_best, nit, nfev, message, success, xv, funv = raw
    return Result(
        x=x_best,
        fun=float(fun_best),
        nit=int(nit),
        nfev=int(nfev),
        message=message,
        success=bool(success),
        xv=xv,
        funv=funv,
    )
