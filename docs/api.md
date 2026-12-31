# API reference

`minimize()` runs the optimizer and returns a `Result`. The
[home page](index.md#ways-to-evaluate-the-objective) lists the ways it can evaluate an
objective.

## Compiled objectives

`CCallback` wraps the address of a compiled function: a Numba `@cfunc`, or a C, C++,
Fortran, or Rust function loaded with `ctypes`, as in the
[example on the home page](index.md#compiled-objectives). The optimizer calls it without
entering Python. With the default signature, the function writes its value to `out` and
returns 0 on success. Any other return value stops the run with an error:

```python
from numba import cfunc

import sceua


@cfunc("intc(CPointer(double), uintp, CPointer(double), voidptr)")
def sphere(x, n_dim, out, user_data):
    out[0] = 0.0
    for i in range(n_dim):
        out[0] += x[i] ** 2
    return 0


func = sceua.CCallback(sphere.address, owner=sphere)
result = sceua.minimize(func, [(-5, 5)] * 3, seed=42)
```

`max_workers` runs a thread-safe function of one parameter set on several threads. On an
Apple M2 Max, that pays off once one call takes about 20 µs, and below 10 µs one thread
is faster.

`user_data` is an address that the function receives as its last argument, such as that
of the observations. The optimizer keeps `owner` alive during the run. The memory behind
`user_data` is yours to keep alive.

`CCallback` lists the other signatures. Pass the one that the function was compiled
with, because the optimizer cannot check it and a mismatch can crash Python. A function
with the batch signature evaluates many parameter sets per call and runs on one thread.

A `scipy.LowLevelCallable` works without `CCallback` when its `signature` is one of
those that `CCallback` lists, such as `"double (const double *, int, void *)"`.

## Reference

::: sceua.minimize

::: sceua.Result

::: sceua.CCallback
