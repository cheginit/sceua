# SCE-UA: Shuffled Complex Evolution Algorithm for Optimization

[![PyPi](https://img.shields.io/pypi/v/sceua.svg)](https://pypi.python.org/pypi/sceua)
[![Conda Version](https://img.shields.io/conda/vn/conda-forge/sceua.svg)](https://anaconda.org/conda-forge/sceua)
[![CodeCov](https://codecov.io/gh/cheginit/sceua/branch/main/graph/badge.svg)](https://codecov.io/gh/cheginit/sceua)
[![Python Versions](https://img.shields.io/pypi/pyversions/sceua.svg)](https://pypi.python.org/pypi/sceua)
[![Downloads](https://static.pepy.tech/badge/sceua)](https://pepy.tech/project/sceua)

[![CodeFactor](https://www.codefactor.io/repository/github/cheginit/sceua/badge)](https://www.codefactor.io/repository/github/cheginit/sceua)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/cheginit/sceua/HEAD?labpath=docs%2Fexamples)
[![CodSpeed Badge](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://codspeed.io/cheginit/sceua)

`sceua` calibrates models with the Shuffled Complex Evolution (SCE-UA) algorithm. The
optimizer is written in Rust and has a Python API: one function, `sceua.minimize`,
searches for the global minimum of an objective within parameter bounds, without
gradients. The objective can be a Python function or a compiled C, C++, Fortran, or Rust
function that the optimizer calls directly. NumPy is the only runtime dependency.

Full documentation is available at
[cheginit.github.io/sceua](https://cheginit.github.io/sceua/).

## Features

What sets `sceua` apart, new in version 0.3:

- **Rust core, Python API**: the whole search runs in Rust. On an Apple M2 Max,
    minimizing two cheap Python functions is 8 and 11 times faster than in version 0.2.
- **Compiled objectives**: pass a C, C++, Fortran, or Rust function through `ctypes`, a
    Numba `@cfunc`, or a SciPy `LowLevelCallable`. Rust calls it without going through
    Python, and the [C example below](#compiled-objectives) runs nearly 4 times faster
    than its NumPy version.

Also new in version 0.3:

- **Parallel search**: with `max_workers`, complexes evolve on several threads if the
    objective releases Python's global interpreter lock (GIL) or Python is
    free-threaded. Otherwise, a process pool that you pass in evaluates the points. A
    HYMOD model compiled with Numba calibrates 4 times faster on 8 threads than on one.
- **Batch objectives**: evaluate many parameter sets in one call, with NumPy, JAX,
    PyTorch, pandas, or xarray.

For model calibration:

- **Failed model runs**: return NaN for a failed simulation, and the search ranks it
    last and goes on.
- **Reproducible results**: if the objective is deterministic, a seed gives the same
    result with any number of threads or processes.
- **Full history**: the result holds every evaluated parameter set and its value. For
    long runs, `record_history=False` saves that memory.

## Installation

`sceua` needs Python 3.12 or later. PyPI has wheels for Linux (x86-64 and ARM64), macOS
(Apple silicon), and Windows (x86-64), for regular Python and for free-threaded 3.14 and
3.15. Other platforms build it from source with Rust. Version 0.3.0 needs Python 3.13
and has no wheels for free-threaded Python.

### Using `pip`

```console
pip install sceua
```

### Using `micromamba` (recommended)

```console
micromamba install -c conda-forge sceua
```

Alternatively, you can use `conda` or `mamba`.

## Quick Start Guide

`sceua.minimize` takes an objective function and a `(min, max)` pair for each parameter,
much like `scipy.optimize.minimize`. This example recovers the four parameters of a
streamflow recession:

```python
import numpy as np
import sceua


def recession(params, t):
    """Streamflow that drains from two linear reservoirs."""
    q0, k_fast, k_slow, split = params
    return q0 * (split * np.exp(-t / k_fast) + (1 - split) * np.exp(-t / k_slow))


def rmse(params, t, obs):
    return np.sqrt(np.mean((recession(params, t) - obs) ** 2))


t = np.arange(60)
true_params = [12.0, 3.0, 40.0, 0.7]
obs = recession(true_params, t)

bounds = [(1, 50), (1, 10), (10, 100), (0, 1)]
result = sceua.minimize(rmse, bounds, args=(t, obs), seed=42)

print(result.x.round(2))  # [12.   3.  40.   0.7]
```

### Compiled Objectives

If your model is already compiled, pass it to the optimizer with `ctypes`. This is the
same objective in C, saved as `recession.c`:

```c
#include <math.h>
#include <stddef.h>

int rmse(const double *x, size_t n_dim, double *out, void *data) {
    const double *obs = data;
    double sum = 0.0;
    for (int t = 0; t < 60; t++) {
        double q = x[0] * (x[3] * exp(-t / x[1]) + (1 - x[3]) * exp(-t / x[2]));
        sum += (q - obs[t]) * (q - obs[t]);
    }
    *out = sqrt(sum / 60);
    return 0;
}
```

On Linux or macOS, build a shared library from it:

```console
cc -O3 -shared -fPIC recession.c -o recession.so -lm
```

Then pass the address of the function, and the address of the observations as
`user_data`:

```python
import ctypes

lib = ctypes.CDLL("./recession.so")
address = ctypes.cast(lib.rmse, ctypes.c_void_p).value
func = sceua.CCallback(address, user_data=obs.ctypes.data, owner=lib)
result = sceua.minimize(func, bounds, seed=42)

print(result.x.round(2))  # [12.   3.  40.   0.7]
```

A function in another language needs the same C interface: `extern "C"` in C++,
`bind(c)` in Fortran, or `#[unsafe(no_mangle)]` and `extern "C"` in Rust. The optimizer
cannot check that interface, and a mismatch can crash Python. The
[API reference](https://cheginit.github.io/sceua/api/#compiled-objectives) has a Numba
example and the other signatures.

### Ways to Evaluate the Objective

Pick the row that matches your objective. Every call runs the same search:

| Objective                                                                                                                   | Call                                             |
| --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Python function of one parameter set                                                                                        | `sceua.minimize(func, bounds)`                   |
| Python function of a batch, in [NumPy, JAX, PyTorch, or xarray](https://cheginit.github.io/sceua/examples/array_libraries/) | `sceua.minimize(func, bounds, vectorized=True)`  |
| Thread-safe Python function that releases the GIL, such as a Numba `nogil` model                                            | `sceua.minimize(func, bounds, max_workers=8)`    |
| Any other Python function that worker processes can import, with a `ProcessPoolExecutor` as `pool`                          | `sceua.minimize(func, bounds, workers=pool.map)` |
| Compiled function, wrapped in a `CCallback` as in the [C example](#compiled-objectives)                                     | `sceua.minimize(func, bounds)`                   |

A batch function receives a NumPy array with one row per parameter set and returns one
value per row. A run uses only one of `vectorized`, `max_workers`, and `workers`.

A thread-safe compiled function of one parameter set also takes `max_workers`. On an
Apple M2 Max, threads pay off once one call takes about 20 µs, and below 10 µs one
thread is faster. On free-threaded Python, a thread-safe Python function can also gain
from `max_workers`.

### Key Parameters

`n_complexes` and `n_points_complex` set the population size. A larger population covers
more of the parameter space and takes more evaluations. The defaults grow with the
number of parameters.

`pca_freq` and `pca_tol` matter most with many or strongly correlated parameters. They
set how often the search checks whether its population has collapsed along a direction,
and how flat it must be to count as collapsed.

A run stops after the iteration that reaches the budget, `max_evals`, so it can exceed
the budget by a few evaluations.

The [API reference](https://cheginit.github.io/sceua/api/) describes every parameter.

### Result Object

`result` has these attributes:

- `x` (`numpy.ndarray`): Best parameters found.
- `fun` (`float`): Best function value corresponding to the best parameters.
- `nit` (`int`): Number of iterations.
- `nfev` (`int`): Number of parameter sets evaluated.
- `message` (`str`): Message describing the termination reason.
- `success` (`bool`): Whether `fun` is finite.
- `xv` (`numpy.ndarray`): All evaluated parameter sets, empty with
    `record_history=False`.
- `funv` (`numpy.ndarray`): Function values for all evaluated parameter sets, empty with
    `record_history=False`.

### Visualization

This plots the best value found so far, in blue, and the cumulative regret, in red:

```python
import matplotlib.pyplot as plt


evaluations = np.arange(1, result.nfev + 1)
_, ax1 = plt.subplots()
ax1.plot(evaluations, np.fmin.accumulate(result.funv))
ax2 = ax1.twinx()
ax2.set_yscale("log")
ax2.plot(evaluations, np.nancumsum(result.funv - result.fun), color="r")
```

![Convergence](https://raw.githubusercontent.com/cheginit/sceua/main/docs/examples/images/convergence.png)

Check the [docs](https://cheginit.github.io/sceua/) for more examples and API details.

## Algorithm

This implementation adds to the original SCE-UA algorithm:

- **Latin Hypercube Sampling (LHS)** spreads the initial population evenly over each
    parameter's range (McKay et al., 1979).
- **Adaptive smoothing parameter (θ)**, set from the width of the bounds, shifts new
    points toward the best one to speed up convergence (Muttil and Jayawardena, 2008).
- **PCA-based recovery** detects when the population has collapsed along a direction and
    spreads points along it again (Chu et al., 2010).
- **Best point in every complex**: each complex evolves with the best point of the
    population, as in SAMBO.
- **Automatic population size**, set from the number of parameters.
- **Scale-free stopping rules**: a run ends when neither the best value nor the
    population median improves for a number of iterations, or when every parameter's
    range shrinks below a fraction of its bounds.

## References

This package is based on the following references:

- Duan, Q., Sorooshian, S., & Gupta, V. K. (1992). Effective and efficient global
    optimization for conceptual rainfall-runoff models. Water Resources Research, 28(4),
    1015-1031. [doi:10.1029/91WR02985](https://doi.org/10.1029/91WR02985)
- Duan, Q. Y., Gupta, V. K., & Sorooshian, S. (1993). Shuffled complex evolution
    approach for effective and efficient global minimization. Journal of Optimization
    Theory and Applications, 76(3), 501-521.
    [doi:10.1007/BF00939380](https://doi.org/10.1007/BF00939380)
- Duan, Q., Sorooshian, S., & Gupta, V. K. (1994). Optimal use of the SCE-UA global
    optimization method for calibrating watershed models. Journal of Hydrology,
    158(3-4), 265-284.
    [doi:10.1016/0022-1694(94)90057-4](<https://doi.org/10.1016/0022-1694(94)90057-4>)
- Muttil, N., & Jayawardena, A. W. (2008). Shuffled Complex Evolution model calibrating
    algorithm: enhancing its robustness and efficiency. Hydrological Processes, 22(23),
    4628-4638. [doi:10.1002/hyp.7082](https://doi.org/10.1002/hyp.7082)
- Chu, W., Gao, X., & Sorooshian, S. (2010). Improving the shuffled complex evolution
    scheme for optimization of complex nonlinear hydrological systems: Application to
    the calibration of the Sacramento soil-moisture accounting model. Water Resources
    Research, 46(9). [doi:10.1029/2010wr009224](https://doi.org/10.1029/2010wr009224)
- McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). Comparison of three methods for
    selecting values of input variables in the analysis of output from a computer code.
    Technometrics, 21(2), 239-245.
    [doi:10.1080/00401706.1979.10489755](https://doi.org/10.1080/00401706.1979.10489755)
- Blackman, D., & Vigna, S. (2021). Scrambled linear pseudorandom number generators. ACM
    Transactions on Mathematical Software, 47(4), 1-32.
    [doi:10.1145/3460772](https://doi.org/10.1145/3460772)

Some ideas come from the Python packages [UQPyL](https://github.com/smasky/UQPyL) and
[SAMBO](https://github.com/sambo-optimization/sambo).

## Contributing

We welcome contributions! Please see the
[contributing](https://cheginit.github.io/sceua/contributing/) section for guidelines
and instructions.

## License

`sceua` is available under the
[MIT License](https://github.com/cheginit/sceua/blob/main/LICENSE).
