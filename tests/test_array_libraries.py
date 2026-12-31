"""Objectives that return JAX, PyTorch, and xarray arrays, run in the `arrays` environment."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import sceua

jax = pytest.importorskip("jax", reason="only the `arrays` environment installs JAX")

BOUNDS = [(-5.0, 5.0)] * 3
OPTIONS = {"seed": 1, "max_evals": 600}


def _func(x):
    return ((x - 0.3) ** 2).sum(-1)


@pytest.fixture
def torch():
    if sys.platform == "linux":
        pytest.skip("`arrays` omits PyTorch on Linux, where its PyPI wheels need CUDA libraries")
    import torch

    return torch


def _assert_matches_numpy(func, *, vectorized):
    expected = sceua.minimize(
        lambda x: np.asarray(func(x)), BOUNDS, vectorized=vectorized, **OPTIONS
    )
    result = sceua.minimize(func, BOUNDS, vectorized=vectorized, **OPTIONS)
    np.testing.assert_array_equal(result.xv, expected.xv)
    np.testing.assert_array_equal(result.funv, expected.funv)
    assert result.success


@pytest.mark.parametrize("vectorized", [False, True])
def test_jax_results_match_numpy(vectorized):
    func = jax.jit(_func)
    assert isinstance(func(np.ones(3)), jax.Array)
    _assert_matches_numpy(func, vectorized=vectorized)


@pytest.mark.parametrize("vectorized", [False, True])
def test_torch_results_match_numpy(torch, vectorized):
    _assert_matches_numpy(lambda x: _func(torch.from_numpy(x)), vectorized=vectorized)


def test_xarray_results_match_numpy():
    import xarray as xr

    _assert_matches_numpy(lambda x: xr.DataArray(_func(x)), vectorized=True)


def test_torch_conversion_errors_reach_the_caller(torch):
    # A tensor on the `meta` device takes the path of one on a GPU: it is off the CPU.
    with pytest.raises(TypeError, match=r"Tensor\.cpu\(\)"):
        sceua.minimize(
            lambda x: torch.ones(len(x), device="meta"), BOUNDS, vectorized=True, **OPTIONS
        )
    with pytest.raises(RuntimeError, match="requires grad"):
        sceua.minimize(
            lambda x: _func(torch.from_numpy(x).requires_grad_()),
            BOUNDS,
            vectorized=True,
            **OPTIONS,
        )
