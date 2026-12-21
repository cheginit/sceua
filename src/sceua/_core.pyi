"""Type stubs for the compiled Rust extension ``sceua._core``."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

BUILD_HASH: str
SIG_SCALAR_ERR: str
SIG_BATCH_ERR: str
SIG_SCALAR_INT: str
SIG_SCALAR_USIZE: str

_Float1D = NDArray[np.float64]
_Float2D = NDArray[np.float64]
_OptimizeTuple = tuple[_Float1D, float, int, int, str, bool, _Float2D, _Float1D]

def minimize_scalar(
    func: Callable[..., Any],
    bounds: list[tuple[float, float]],
    args: tuple[Any, ...],
    n_complexes: int | None,
    n_points_complex: int | None,
    alpha: float,
    beta: float,
    max_evals: int,
    max_iter: int,
    max_tolerant_iter: int,
    x_tolerance: float,
    seed_bytes: bytes,
    pca_freq: int,
    pca_tol: float,
    x0: _Float2D | None,
    max_workers: int,
    record_history: bool,
) -> _OptimizeTuple: ...
def minimize_vectorized(
    func: Callable[..., Any],
    bounds: list[tuple[float, float]],
    args: tuple[Any, ...],
    n_complexes: int | None,
    n_points_complex: int | None,
    alpha: float,
    beta: float,
    max_evals: int,
    max_iter: int,
    max_tolerant_iter: int,
    x_tolerance: float,
    seed_bytes: bytes,
    pca_freq: int,
    pca_tol: float,
    x0: _Float2D | None,
    record_history: bool,
) -> _OptimizeTuple: ...
def minimize_workers(
    eval_fn: Callable[..., Any],
    workers: Callable[[Callable[[Any], Any], Iterable[Any]], Iterable[Any]],
    bounds: list[tuple[float, float]],
    n_complexes: int | None,
    n_points_complex: int | None,
    alpha: float,
    beta: float,
    max_evals: int,
    max_iter: int,
    max_tolerant_iter: int,
    x_tolerance: float,
    seed_bytes: bytes,
    pca_freq: int,
    pca_tol: float,
    x0: _Float2D | None,
    record_history: bool,
) -> _OptimizeTuple: ...
def minimize_native_capsule(
    capsule: object,
    user_data: object | None,
    bounds: list[tuple[float, float]],
    n_complexes: int | None,
    n_points_complex: int | None,
    alpha: float,
    beta: float,
    max_evals: int,
    max_iter: int,
    max_tolerant_iter: int,
    x_tolerance: float,
    seed_bytes: bytes,
    pca_freq: int,
    pca_tol: float,
    x0: _Float2D | None,
    max_workers: int,
    record_history: bool,
    vectorized: bool,
) -> _OptimizeTuple: ...
def minimize_native_raw(
    func_ptr: int,
    user_data: int,
    signature: str,
    bounds: list[tuple[float, float]],
    n_complexes: int | None,
    n_points_complex: int | None,
    alpha: float,
    beta: float,
    max_evals: int,
    max_iter: int,
    max_tolerant_iter: int,
    x_tolerance: float,
    seed_bytes: bytes,
    pca_freq: int,
    pca_tol: float,
    x0: _Float2D | None,
    max_workers: int,
    record_history: bool,
    vectorized: bool,
) -> _OptimizeTuple: ...
