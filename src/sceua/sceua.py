"""An implementation of SCE-UA Algorithm for single-objective optimization.

References
----------
- Duan, Q., Sorooshian, S., & Gupta, V. K. (1992). Effective and efficient global
    optimization for conceptual rainfall-runoff models. Water Resources Research, 28(4),
    1015-1031. [doi:10.1029/91WR02985](https://doi.org/10.1029/91WR02985)
- Duan, Q., Gupta, V. K., & Sorooshian, S. (1994). Optimal use of the SCE-UA global
    optimization method for calibrating watershed models. Journal of Hydrology,
    158(3-4), 265-284.
    [doi:10.1016/0022-1694(94)90057-4](https://doi.org/10.1016/0022-1694(94)90057-4)
- Duan, Q., Sorooshian, S., & Gupta, V. K. (1994). A shuffled complex evolution approach
    for effective and efficient global minimization. Journal of optimization theory and
    applications, 76(3), 501-521.
    [doi:10.1007/BF00939380](https://doi.org/10.1007/BF00939380)
- Muttil, N., & Jayawardena, A. W. (2008). Shuffled Complex Evolution model calibrating
    algorithm: enhancing its robustness and efficiency. Hydrological Processes, 22(23),
    4628-4638. Portico. [doi:10.1002/hyp.7082](https://doi.org/10.1002/hyp.7082)
- Chu, W., Gao, X., & Sorooshian, S. (2010). Improving the shuffled complex evolution
    scheme for optimization of complex nonlinear hydrological systems: Application to
    the calibration of the Sacramento soil-moisture accounting model. Water Resources
    Research, 46(9). Portico.
    [doi:10.1029/2010wr009224](https://doi.org/10.1029/2010wr009224)
"""

from __future__ import annotations

__lazy_modules__ = ["concurrent.futures", "numbers", "numpy", "scipy.stats"]

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from numbers import Number
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy.stats import qmc

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    FloatArray = NDArray[np.floating[Any]]
    IntArray = NDArray[np.integer[Any]]
    FuncType = Callable[[FloatArray, Any], float] | Callable[[FloatArray], float]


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
        Number of function evaluations.
    message : str
        Message describing the termination reason.
    success : bool
        Whether the optimization was successful; ``False`` when the objective
        returned NaN at every evaluated point.
    xv : numpy.ndarray
        All evaluated parameter sets.
    funv : numpy.ndarray
        Function values for all evaluated parameter sets.
    """

    x: FloatArray
    fun: float
    nit: int
    nfev: int
    message: str
    success: bool
    xv: FloatArray
    funv: FloatArray


def _generate_population(
    lo_bounds: FloatArray,
    up_bounds: FloatArray,
    n: int,
    x0: FloatArray | list[tuple[float, ...]] | None,
    rng: np.random.Generator,
) -> FloatArray:
    """Initialize population using Latin Hypercube Sampling."""
    n_dim = len(lo_bounds)

    if x0 is None:
        x0 = np.empty((0, n_dim))
    else:
        # Float dtype, else offspring written into an integer population get truncated.
        x0 = np.atleast_2d(np.asarray(x0, dtype=np.float64))
        if x0.shape[1] != n_dim:
            msg = f"x0 must have shape (n, {n_dim})"
            raise ValueError(msg)
        if np.any((x0 < lo_bounds) | (x0 > up_bounds)):
            msg = "x0 must lie within bounds"
            raise ValueError(msg)

    remaining = max(0, n - len(x0))
    if remaining == 0:
        return x0[:n]

    x_samples = qmc.LatinHypercube(n_dim, rng=rng).random(remaining)
    x_samples = qmc.scale(x_samples, lo_bounds, up_bounds)
    return np.vstack([x0, x_samples]) if len(x0) > 0 else x_samples


def _parse_bounds(bounds: Sequence[tuple[float, float]]) -> tuple[FloatArray, FloatArray]:
    """Split ``bounds`` into lower and upper arrays, checking that each lower is below its upper."""
    try:
        lo_bounds, up_bounds = np.atleast_2d(bounds).T
    except ValueError as e:
        msg = "Bounds must be a sequence of (min, max) pairs."
        raise ValueError(msg) from e
    if np.any(lo_bounds >= up_bounds):
        msg = "Lower bounds must be less than upper bounds."
        raise ValueError(msg)
    return lo_bounds, up_bounds


def _complex_sizes(
    n_complexes: int | None, n_points_complex: int | None, n_dim: int
) -> tuple[int, int]:
    """Fill in the number of complexes and points per complex, following the literature."""
    if (isinstance(n_complexes, Number) and n_complexes < 2) or n_complexes is None:
        n_complexes = min(max(2, int(np.log2(n_dim)) + 5), 15)
    n_points_complex = 2 * n_complexes + 1 if n_points_complex is None else n_points_complex
    return n_complexes, n_points_complex


def _evaluate(
    func: Callable[[FloatArray], float], population: FloatArray, max_workers: int
) -> FloatArray:
    """Evaluate every point of ``population``, in a thread pool when ``max_workers > 1``."""
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            values = list(executor.map(func, population))
    else:
        values = [func(x) for x in population]
    # Float dtype, else integer initial values would truncate later scores.
    return np.asarray(values, dtype=np.float64)


def _improves(value: float, current: float) -> bool:
    """Whether ``value`` beats ``current``, with NaN worse than any number."""
    if np.isnan(current):
        return not np.isnan(value)
    return bool(value < current)


def _parameters_converged(
    pop_x: FloatArray, *, lo_bounds: FloatArray, up_bounds: FloatArray, x_tolerance: float
) -> bool:
    """Whether every parameter's range across ``pop_x`` is below ``x_tolerance`` of its bounds."""
    return bool(np.max(np.ptp(pop_x, axis=0) / (up_bounds - lo_bounds)) < x_tolerance)


@dataclass
class _Progress:
    """Iterations since the best value or the population median last beat its record."""

    best: float
    median: float
    stalled: int = 0

    @staticmethod
    def _stats(pop_f: FloatArray) -> tuple[float, float]:
        # NaN ranks worst, so both statistics stay defined while some points are NaN.
        # Halving keeps a two-value average near the float limit finite, and is exact
        # except for subnormals.
        half = np.where(np.isnan(pop_f), np.inf, pop_f) / 2
        return float(2 * half.min()), float(2 * np.median(half))

    @classmethod
    def start(cls, pop_f: FloatArray) -> _Progress:
        return cls(*cls._stats(pop_f))

    def update(self, pop_f: FloatArray) -> None:
        """Compare the best value and the median of ``pop_f`` with their records."""
        best, median = self._stats(pop_f)
        best_gain = _improves(best, self.best)
        median_gain = _improves(median, self.median)
        self.best = best if best_gain else self.best
        self.median = median if median_gain else self.median
        self.stalled = 0 if best_gain or median_gain else self.stalled + 1


def _evolve_complexes(
    func: FuncType,
    args: tuple[Any, ...],
    population: FloatArray,
    func_values: FloatArray,
    complex_indices: IntArray,
    *,
    lo_bounds: FloatArray,
    up_bounds: FloatArray,
    rng: np.random.Generator,
    alpha: float,
    beta: float,
) -> None:
    """Competitive Complex Evolution (CCE) for a given complex.

    Includes improvements:
    1. Adaptive smoothing parameter (theta) based on problem scale
    2. Best solution is included in every complex
    """
    # A lone point has no centroid to reflect through.
    if len(complex_indices) < 2:
        return

    # Determine theta following the suggesion
    # from https://github.com/sambo-optimization/sambo
    # which is based on https://onlinelibrary.wiley.com/doi/10.1002/hyp.7082
    theta = np.interp(
        np.log10(np.ptp(np.c_[lo_bounds, up_bounds], axis=1).max()), (2, 5), (0.2, 0.5)
    )

    # Extract complex from population
    complex_population = population[complex_indices].copy()
    complex_values = func_values[complex_indices].copy()

    # Best and worst indices
    best_idx, worst_idx = 0, -1

    # Calculate centroid excluding worst point
    centroid = np.mean(complex_population[:worst_idx], axis=0)
    reflection = centroid + alpha * (centroid - complex_population[worst_idx])
    # Apply smoothing with best solution (Beven, 2006 - doi:10.1002/hyp.7082)
    reflection = (1 - theta) * reflection + theta * complex_population[best_idx]
    reflection = np.clip(reflection, lo_bounds, up_bounds)
    reflection_value = func(reflection, *args)

    # If reflection is better than worst, replace worst point
    if _improves(reflection_value, complex_values[worst_idx]):
        complex_population[worst_idx] = reflection
        complex_values[worst_idx] = reflection_value
    else:
        contraction = complex_population[worst_idx] + beta * (
            centroid - complex_population[worst_idx]
        )
        # Apply smoothing with best solution
        contraction = (1 - theta) * contraction + theta * complex_population[best_idx]
        contraction = np.clip(contraction, lo_bounds, up_bounds)
        contraction_value = func(contraction, *args)

        # If contraction is better than worst, replace worst point
        if _improves(contraction_value, complex_values[worst_idx]):
            complex_population[worst_idx] = contraction
            complex_values[worst_idx] = contraction_value
        else:
            # Random point if both reflection and contraction fail
            n_dim = len(lo_bounds)
            random_point = lo_bounds + rng.random(n_dim) * (up_bounds - lo_bounds)
            random_value = func(random_point, *args)
            complex_population[worst_idx] = random_point
            complex_values[worst_idx] = random_value

    sorted_indices = np.argsort(complex_values)
    complex_population = complex_population[sorted_indices]
    complex_values = complex_values[sorted_indices]

    population[complex_indices] = complex_population
    func_values[complex_indices] = complex_values


def _pca_recovery(
    func: FuncType,
    args: tuple[Any, ...],
    population: FloatArray,
    func_values: FloatArray,
    *,
    lo_bounds: FloatArray,
    up_bounds: FloatArray,
    tol: float,
    rng: np.random.Generator,
) -> bool:
    """Recover lost dimensions in the population from https://doi.org/10.1029/2010WR009224.

    Parameters
    ----------
    func : callable
        Objective function, used to evaluate the moved points.
    args : tuple
        Extra arguments passed to ``func``.
    population : numpy.ndarray
        Current population of parameter vectors, sorted best first. Modified in place;
        the best point is never moved.
    func_values : numpy.ndarray
        Objective values of ``population``, updated in place for the moved points.
    lo_bounds, up_bounds : numpy.ndarray
        Lower and upper bounds.
    tol : float
        Tolerance factor to decide if a dimension is lost, by comparing
        each eigenvalue to ``tol * max(eigenvalue)``, with parameters scaled
        to [0, 1] by the bounds.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    bool
        Whether any point was moved.
    """
    n_indiv, n_dim = population.shape
    # A single parameter has no direction to lose.
    if n_indiv < 2 or n_dim < 2:
        return False

    # Bound-scaled units, so parameter units do not decide which direction looks lost.
    span = up_bounds - lo_bounds
    scaled = (population - lo_bounds) / span
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(scaled, rowvar=False))
    # eigh sorts eigenvalues in ascending order, so the first is the most collapsed direction.
    if eigenvalues[0] >= tol * eigenvalues[-1]:
        return False

    direction = eigenvectors[:, 0]
    n_to_perturb = max(1, int(0.1 * n_indiv))  # perturb 10% of individuals
    indices = 1 + rng.choice(n_indiv - 1, n_to_perturb, replace=False)
    for idx in indices:
        step = 0.05 * rng.random()  # up to 5% of the bound range
        shifted = np.clip(scaled[idx] + step * direction, 0.0, 1.0)
        population[idx] = np.clip(lo_bounds + shifted * span, lo_bounds, up_bounds)
        func_values[idx] = func(population[idx], *args)
    return True


def _update_population(
    func: FuncType,
    args: tuple[Any, ...],
    pop_x: FloatArray,
    pop_f: FloatArray,
    *,
    iters: int,
    pca_freq: int,
    pca_tol: float,
    rng: np.random.Generator,
    lo_bounds: FloatArray,
    up_bounds: FloatArray,
    best_f: float,
    best_x: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """Update population based on the best solution found so far and PCA recovery."""
    idx = np.argsort(pop_f)
    pop_x, pop_f = pop_x[idx], pop_f[idx]

    # Check effective dimensionality from https://doi.org/10.1029/2010WR009224
    if iters % pca_freq == 0 and _pca_recovery(
        func, args, pop_x, pop_f, lo_bounds=lo_bounds, up_bounds=up_bounds, tol=pca_tol, rng=rng
    ):
        idx = np.argsort(pop_f)
        pop_x, pop_f = pop_x[idx], pop_f[idx]

    if _improves(pop_f[0], best_f):
        best_x = pop_x[0].copy()
        best_f = pop_f[0]

    return pop_x, pop_f, best_x, best_f


def minimize(
    func: FuncType,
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
    x0: FloatArray | list[tuple[float, ...]] | None = None,
    max_workers: int = 1,
) -> Result:
    """Minimize a function using an improved SCE-UA algorithm.

    Parameters
    ----------
    func : callable
        The objective function to be minimized.
        ``func(x, *args) -> float``
        where ``x`` is an 1-D array with shape (n,) and args are positional arguments.
    bounds : sequence of tuples
        Bounds for variables, (min, max) pairs for each element in ``x``.
    args : tuple, optional
        Extra arguments passed to the objective function, defaults to ``()``.
    n_complexes : int, optional
        Number of complexes, defaults to ``None`` (adaptive based on dimensionality).
    n_points_complex : int, optional
        Number of points in each complex. If ``None``, calculated automatically.
    alpha : float, optional
        Reflection coefficient, defaults to 1.0.
    beta : float, optional
        Contraction coefficient, defaults to 0.5.
    max_evals : int, optional
        Maximum number of function evaluations, defaults to 50000. It must be at
        least the population size, ``n_complexes * n_points_complex``. The budget is
        checked once per iteration, so the last iteration can exceed it slightly.
    max_iter : int, optional
        Maximum number of iterations, defaults to 1000.
    max_tolerant_iter : int, optional
        Maximum number of iterations in which neither the best objective value nor the
        population's median value beats its record, defaults to 30. Scaling the objective
        by a positive factor or shifting it leaves the stopping point unchanged, up to
        floating-point resolution.
    x_tolerance : float, optional
        Parameter convergence: the run stops once every parameter's range across the
        population is below this fraction of its bound range, defaults to 1e-4. On a
        smooth objective this test usually ends the run, and a parameter the objective
        ignores can keep it from firing.
    seed : int, optional
        Random seed for reproducibility, defaults to ``None``.
    pca_freq : int, optional
        Frequency of PCA recovery, defaults to 1, i.e., every iterations.
    pca_tol : float, optional
        Tolerance for PCA recovery, defaults to 1e-3.
        This is the threshold for eigenvalues to be considered significant.
        This threshold is used to apply PCA recovery based on the ratio of
        eigenvalues to the maximum eigenvalue, i.e., ``eig / max(eig) < pca_tol``,
        computed with each parameter scaled to [0, 1] by its bounds.
    x0 : numpy.ndarray, optional
        Initial parameter sets to evaluate, each within ``bounds``, defaults to ``None``.
    max_workers : int, optional
        Number of workers for parallel execution, defaults to 1 (no parallelism).
        This is passed to the ``ThreadPoolExecutor``.

    Returns
    -------
    result : Result
        The optimization result with the following fields:

        - ``x`` : numpy.ndarray
            The optimal parameters found.
        - ``fun`` : float
            Best function value corresponding to the best parameters.
        - ``nit`` : int
            Number of iterations.
        - ``nfev`` : int
            Number of function evaluations.
        - ``message`` : str
            Description of the termination reason.
        - ``success`` : bool
            Whether the optimizer exited successfully; ``False`` when the
            objective returned NaN at every evaluated point.
        - ``xv`` : numpy.ndarray
            All parameter vectors that were evaluated.
        - ``funv`` : numpy.ndarray
            Function values for all evaluated parameter vectors.
    """
    if not callable(func):
        msg = "`func` must be a callable function."
        raise TypeError(msg)
    lo_bounds, up_bounds = _parse_bounds(bounds)

    xv, funv = cast("list[FloatArray]", []), cast("list[float]", [])

    def objective(x: FloatArray, *args: Any) -> float:
        """Objective function wrapper to store evaluated points."""
        nonlocal xv, funv
        y = func(x, *args)
        xv.append(x.copy())
        funv.append(y)
        return y

    n_complexes, n_points_complex = _complex_sizes(n_complexes, n_points_complex, len(bounds))
    rng = np.random.default_rng(seed)
    n_pop = n_points_complex * n_complexes
    if max_evals < n_pop:
        msg = (
            f"max_evals ({max_evals}) must be at least the population size, "
            f"n_complexes * n_points_complex = {n_pop}"
        )
        raise ValueError(msg)
    pop_x = _generate_population(lo_bounds, up_bounds, n_pop, x0, rng)
    pop_f = _evaluate(lambda x: objective(x, *args), pop_x, max_workers)

    idx = np.argsort(pop_f)
    pop_x, pop_f = pop_x[idx], pop_f[idx]
    best_x, best_f = pop_x[0].copy(), pop_f[0]
    progress = _Progress.start(pop_f)

    iters = 0
    message = "Maximum iterations reached"
    n_evals = len(xv)
    while n_evals < max_evals and iters < max_iter and progress.stalled < max_tolerant_iter:
        # Create complex indices with best solution (index 0) in every complex
        # based on a suggestion from https://github.com/sambo-optimization/sambo
        # Index 0 is listed once: a duplicate would let the old best overwrite a new one.
        complex_idx = (
            np.unique(np.r_[0, np.arange(k, n_pop, n_complexes)]) for k in range(n_complexes)
        )
        for idx in complex_idx:
            _evolve_complexes(
                objective,
                args,
                pop_x,
                pop_f,
                idx,
                lo_bounds=lo_bounds,
                up_bounds=up_bounds,
                rng=rng,
                alpha=alpha,
                beta=beta,
            )
        pop_x, pop_f, best_x, best_f = _update_population(
            objective,
            args,
            pop_x,
            pop_f,
            iters=iters,
            pca_freq=pca_freq,
            pca_tol=pca_tol,
            rng=rng,
            lo_bounds=lo_bounds,
            up_bounds=up_bounds,
            best_f=best_f,
            best_x=best_x,
        )
        progress.update(pop_f)
        iters += 1
        n_evals = len(xv)

        if _parameters_converged(
            pop_x, lo_bounds=lo_bounds, up_bounds=up_bounds, x_tolerance=x_tolerance
        ):
            message = f"Parameter convergence (every range < {x_tolerance} of its bounds)"
            break

    if n_evals >= max_evals:
        message = f"Maximum function evaluations reached ({max_evals})"
    elif progress.stalled >= max_tolerant_iter:
        message = f"No progress of the best value or the median for {max_tolerant_iter} iterations"
    success = not np.isnan(best_f)
    if not success:
        message = f"Objective returned NaN at all {n_evals} evaluated points"

    return Result(
        x=best_x,
        fun=best_f,
        nit=iters,
        nfev=n_evals,
        message=message,
        success=success,
        xv=np.asarray(xv),
        funv=np.asarray(funv),
    )
