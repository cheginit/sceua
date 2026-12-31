# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     notebook_metadata_filter: kernelspec,jupytext
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Objectives in JAX, PyTorch, and xarray
#
# An objective function can compute in any array library whose arrays convert to NumPy through
# `__array__`, such as JAX, PyTorch, and xarray. This notebook shows how to pass one to
# `sceua.minimize`:
#
# 1. The objective receives NumPy arrays and returns the array of its own library.
# 2. A HYMOD model written in JAX runs a whole batch of parameter sets in one call.
# 3. An objective written in xarray averages the flow over 30 days and lines up the dates.
# 4. Tensors that PyTorch refuses to convert raise PyTorch's own error.
#
# The optimizer itself runs on the CPU in float64, and `Result` holds NumPy arrays whatever the
# objective returns.

# %%
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import torch
import xarray as xr

import sceua

# %% [markdown]
# JAX computes in float32 by default, which rounds the float64 parameters it receives. This setting
# keeps them as they are:

# %%
jax.config.update("jax_enable_x64", True)

# %% [markdown]
# ## 1. What an objective receives and returns
#
# With `vectorized=True`, the objective gets a NumPy array with one parameter set per row and returns
# one value per row. The Rosenbrock function below uses only indexing and arithmetic, so the same code
# works on NumPy, JAX, and PyTorch arrays:


# %%
def rosenbrock(x):
    return (100 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1 - x[:, :-1]) ** 2).sum(1)


objectives = {
    "NumPy": rosenbrock,
    "JAX": jax.jit(rosenbrock),
    "PyTorch": lambda x: rosenbrock(torch.from_numpy(x)),
}
runs = {
    name: sceua.minimize(func, [(-5, 5)] * 2, vectorized=True, seed=0)
    for name, func in objectives.items()
}
pd.DataFrame(
    {
        name: {
            "returned": type(objectives[name](np.ones((1, 2)))).__name__,
            "type of Result.x": type(r.x).__name__,
            "minimum": round(r.fun, 6),
            "evaluations": r.nfev,
        }
        for name, r in runs.items()
    }
).T

# %% [markdown]
# JAX functions accept a NumPy array as it is. PyTorch needs `torch.from_numpy`, which shares the
# memory of the array and copies nothing. All three runs find the minimum at (1, 1):

# %%
for r in runs.values():
    assert isinstance(r.x, np.ndarray)
    assert np.allclose(r.x, 1, atol=0.05)

# %% [markdown]
# Without `vectorized=True`, the objective gets one parameter set at a time and returns a single
# value: a number or a zero-dimensional array, such as the result of `jnp.sum`.

# %% [markdown]
# ## 2. A model written in JAX
#
# This is the HYMOD model of the [reliability example](reliability.md), with the loop over days written
# as `jax.lax.scan`. `jax.vmap` runs it for many parameter sets at once. The data are the 20 years of
# daily forcing and streamflow, in mm/day, that the reliability example uses, and the fit skips the
# first 365 days as warm-up.

# %%
data = pd.read_csv(
    Path("..", "..", "tests", "01666500_hymod.csv"), index_col="time", parse_dates=True
)
forcing = jnp.asarray(data[["pr", "pet"]].to_numpy())
bounds = {
    "c_max": (1, 1500),
    "b_exp": (0.0, 1.99),
    "alpha": (0.01, 0.99),
    "k_s": (0.01, 0.14),
    "k_q": (0.14, 0.99),
}
warmup = 365


def reservoir(storage, inflow, k):
    """Advance a linear reservoir by one day."""
    storage = (1 - k) * (storage + inflow)
    return storage, k / (1 - k) * storage


def hymod(params):
    """Simulate daily streamflow for one parameter set."""
    c_max, b_exp, alpha, k_s, k_q = params
    s_max = c_max / (b_exp + 1)

    def step(state, day):
        soil, slow, quick = state
        prcp, pet = day
        capacity = c_max * (1 - jnp.abs(1 - soil / s_max) ** (1 / (b_exp + 1)))
        overflow = jnp.maximum(prcp - c_max + capacity, 0)
        infiltration = prcp - overflow
        wetness = jnp.minimum((capacity + infiltration) / c_max, 1)
        filled = s_max * (1 - jnp.abs(1 - wetness) ** (b_exp + 1))
        excess = overflow + jnp.maximum(infiltration - (filled - soil), 0)
        soil = jnp.maximum(filled - filled / s_max * pet, 0)

        slow, slow_flow = reservoir(slow, (1 - alpha) * excess, k_s)
        flow = alpha * excess
        tanks = []
        for storage in quick:
            tank, flow = reservoir(storage, flow, k_q)
            tanks.append(tank)
        return (soil, slow, tuple(tanks)), slow_flow + flow

    _, streamflow = jax.lax.scan(step, (0.0, 0.0, (0.0, 0.0, 0.0)), forcing)
    return streamflow


# %% [markdown]
# The objective is the negative Nash-Sutcliffe efficiency (NSE), since `sceua` minimizes. JAX runs the
# Python code of a jitted function only to trace it before compiling, so `traced` records the size of
# each batch it compiles for, and `batches` records the size of every call:

# %%
observed = jnp.asarray(data["qobs"].to_numpy()[warmup:])
simulate = jax.vmap(hymod)
traced, batches = [], []


@jax.jit
def negative_nse(params):
    traced.append(len(params))
    errors = simulate(params)[:, warmup:] - observed
    return (errors**2).sum(1) / ((observed - observed.mean()) ** 2).sum() - 1


def daily_objective(params):
    batches.append(len(params))
    return negative_nse(params)


daily = sceua.minimize(daily_objective, list(bounds.values()), vectorized=True, seed=0)
print(f"NSE = {-daily.fun:.4f} after {daily.nfev} evaluations in {len(batches)} calls")
pd.Series(daily.x, index=list(bounds)).round(3)

# %% [markdown]
# This is the NSE the compiled HYMOD of the reliability example reaches, and `Result.fun` is the value
# of the objective at `Result.x`:

# %%
assert abs(-daily.fun - 0.5315) < 1e-3
assert np.isclose(negative_nse(daily.x[None])[0], daily.fun)

# %% [markdown]
# The size of the batches decides how much an accelerator can help. The first call holds the whole
# initial population, and every later call holds only the points that move in one step:

# %%
print(f"first call: {batches[0]} points, later calls: {min(batches[1:])} to {max(batches[1:])}")
print(f"compiled for batches of {sorted(traced)}")
assert batches[0] == 105
assert max(batches[1:]) <= 10
assert sorted(traced) == sorted(set(batches))

# %% [markdown]
# JAX compiles the function again the first time each batch size comes up, so a model that is slow to
# compile starts slowly. After the first call, batches this small leave a GPU little to do in parallel,
# so a GPU helps most when a single model run is already large.

# %% [markdown]
# ## 3. An objective written in xarray
#
# A water-supply study may care about flow volumes over a month more than about daily peaks. xarray
# averages each block of 30 days in one line and lines up the simulated and observed means by date when
# it subtracts them. The objective returns the `DataArray` it computes.
#
# xarray skips NaN in a mean or a sum, which would give a failed simulation the NSE of a perfect one.
# With `skipna=False` its value stays NaN, and the optimizer never picks it:

# %%
run_model = jax.jit(simulate)


def average_30_days(flow):
    return flow.isel(time=slice(warmup, None)).coarsen(time=30, boundary="trim").mean(skipna=False)


observed_30 = average_30_days(data["qobs"].to_xarray())
variance_30 = ((observed_30 - observed_30.mean()) ** 2).sum()


def simulate_30_days(params):
    flow = xr.DataArray(run_model(params), dims=("set", "time"), coords={"time": data.index})
    return average_30_days(flow)


def objective_30_days(params):
    errors = simulate_30_days(params) - observed_30
    return (errors**2).sum("time", skipna=False) / variance_30 - 1


assert np.isnan(objective_30_days(np.full((1, 5), np.nan))[0])

# %% [markdown]
# Left alone, this run goes on to the limit of 1,000 iterations for gains in NSE below 0.001, so
# `max_evals` stops it at the first iteration that reaches 2,000 evaluations:

# %%
volumes = sceua.minimize(
    objective_30_days, list(bounds.values()), vectorized=True, max_evals=2000, seed=0
)
fits = {"daily flow": daily.x, "30-day means": volumes.x}
pd.DataFrame(
    {
        f"fitted to {name}": {
            "NSE, daily flow": -float(negative_nse(x[None])[0]),
            "NSE, 30-day means": -float(objective_30_days(x[None])[0]),
            **dict(zip(bounds, x)),
        }
        for name, x in fits.items()
    }
).round(3)

# %% [markdown]
# Each fit scores best on the flows it was fitted to:

# %%
assert isinstance(objective_30_days(daily.x[None]), xr.DataArray)
assert objective_30_days(volumes.x[None])[0] < objective_30_days(daily.x[None])[0]
assert negative_nse(daily.x[None])[0] < negative_nse(volumes.x[None])[0]

# %% [markdown]
# The 30-day means of both fits against the observations, for five of the 19 calibration years:

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 4))
period = {"time": slice("2009-10-01", "2014-09-30")}
observed_30.sel(period).plot(ax=ax, color="0.1", lw=1.5, label="Observed")
for (name, x), color in zip(fits.items(), ["#f47230", "#257de0"]):
    simulated = simulate_30_days(x[None])[0].sel(period)
    simulated.plot(ax=ax, color=color, lw=1.5, label=f"Fitted to {name}")
ax.set_title("")
ax.set_xlabel("")
ax.set_ylabel("30-day mean streamflow (mm/day)")
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
fig.savefig(Path("images", "array_libraries.png"), dpi=100, bbox_inches="tight")

# %% [markdown]
# ## 4. Tensors that do not convert
#
# PyTorch refuses to convert a tensor that tracks gradients, and `minimize` passes its error on. The
# message names the fix:


# %%
def tracks_gradients(x):
    return rosenbrock(torch.from_numpy(x).requires_grad_())


try:
    sceua.minimize(tracks_gradients, [(-5, 5)] * 2, vectorized=True, seed=0)
    raise AssertionError("a tensor that tracks gradients was accepted")
except RuntimeError as err:
    print(f"RuntimeError: {err}")

# %% [markdown]
# SCE-UA uses no gradients, so the objective can detach its result:

# %%
detached = sceua.minimize(
    lambda x: tracks_gradients(x).detach(), [(-5, 5)] * 2, vectorized=True, seed=0
)
assert detached.fun == runs["PyTorch"].fun

# %% [markdown]
# A tensor on a GPU raises a `TypeError` in the same way, and `.cpu()` on the returned tensor fixes
# it. One that also tracks gradients needs `.detach().cpu()`.
