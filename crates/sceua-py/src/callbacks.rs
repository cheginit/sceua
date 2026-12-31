//! Objective adapters for native C callbacks, vectorized Python callables, scalar Python
//! callables, and external `workers` map callables.

use std::ffi::{c_double, c_int, c_void, CStr};
use std::sync::Mutex;

use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::types::{
    PyAnyMethods, PyBool, PyCapsule, PyComplex, PyList, PySequenceMethods, PyTuple, PyTupleMethods,
};
use pyo3::{Bound, Py, PyAny, PyErr, PyResult, Python};
use sceua_core::eval::{AbortSignal, BatchEvaluator, EvalFailure, PointEvaluator};

/// Scalar C signature that returns an error code (preferred).
pub const SIG_SCALAR_ERR: &str = "int (const double *, size_t, double *, void *)";
/// Batch C signature that returns an error code (preferred).
pub const SIG_BATCH_ERR: &str = "int (const double *, size_t, size_t, double *, void *)";
/// Scalar C signature that returns the value, as `scipy.LowLevelCallable` uses (`int` size).
pub const SIG_SCALAR_INT: &str = "double (const double *, int, void *)";
/// Scalar C signature that returns the value (`size_t` size).
pub const SIG_SCALAR_USIZE: &str = "double (const double *, size_t, void *)";

type ScalarErrFn =
    unsafe extern "C" fn(*const c_double, usize, *mut c_double, *mut c_void) -> c_int;
type BatchErrFn =
    unsafe extern "C" fn(*const c_double, usize, usize, *mut c_double, *mut c_void) -> c_int;
type ScalarIntFn = unsafe extern "C" fn(*const c_double, c_int, *mut c_void) -> c_double;
type ScalarUsizeFn = unsafe extern "C" fn(*const c_double, usize, *mut c_void) -> c_double;

/// Function pointer and user data of a native callback, one variant per C signature.
#[derive(Debug, Clone, Copy)]
pub enum NativeSpec {
    /// `int (*)(const double *x, size_t n_dim, double *out_val, void *user_data)`
    ScalarErr { func: usize, user_data: usize },
    /// `int (*)(const double *x, size_t n_points, size_t n_dim, double *out_vals, void *user_data)`
    BatchErr { func: usize, user_data: usize },
    /// `double (*)(const double *x, int n_dim, void *user_data)`
    ScalarInt { func: usize, user_data: usize },
    /// `double (*)(const double *x, size_t n_dim, void *user_data)`
    ScalarUsize { func: usize, user_data: usize },
}

impl NativeSpec {
    /// Returns `true` when this spec represents a batch C callback.
    #[must_use]
    pub fn is_batch(self) -> bool {
        matches!(self, Self::BatchErr { .. })
    }

    /// Validates a caller-provided raw address and signature string.
    ///
    /// # Errors
    ///
    /// Returns `PyValueError` when `ptr == 0` or `signature` is not one of the four allowed
    /// C signatures.
    pub fn from_raw(ptr: usize, user_data: usize, signature: &str) -> PyResult<Self> {
        if ptr == 0 {
            return Err(PyValueError::new_err(
                "native callback function pointer must not be null",
            ));
        }
        match signature {
            SIG_SCALAR_ERR => Ok(Self::ScalarErr {
                func: ptr,
                user_data,
            }),
            SIG_BATCH_ERR => Ok(Self::BatchErr {
                func: ptr,
                user_data,
            }),
            SIG_SCALAR_INT => Ok(Self::ScalarInt {
                func: ptr,
                user_data,
            }),
            SIG_SCALAR_USIZE => Ok(Self::ScalarUsize {
                func: ptr,
                user_data,
            }),
            other => Err(PyValueError::new_err(format!(
                "unsupported native callback signature {other:?}; expected one of: \
                 {SIG_SCALAR_ERR:?}, {SIG_BATCH_ERR:?}, {SIG_SCALAR_INT:?}, {SIG_SCALAR_USIZE:?}"
            ))),
        }
    }

    /// Extracts and validates a `PyCapsule` (matching one of the four allowed C signature
    /// names) and optional `user_data` capsule.
    ///
    /// # Errors
    ///
    /// Returns `PyTypeError` if `capsule` is not a `PyCapsule`, or `PyValueError` if its
    /// name does not match an allowed signature or its pointer is null.
    pub fn from_capsule(
        capsule: &Bound<'_, PyAny>,
        user_data_obj: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if !capsule.is_instance_of::<PyCapsule>() {
            return Err(PyTypeError::new_err("native callback must be a PyCapsule"));
        }

        // SAFETY: `capsule` is a `PyCapsule`, checked above. `PyCapsule_GetName` returns null
        // or a NUL-terminated C string that the capsule owns.
        let (ptr, ctx_ptr, sig_str) = unsafe {
            let raw_cap = capsule.as_ptr();
            let raw_name = ffi::PyCapsule_GetName(raw_cap);
            if raw_name.is_null() {
                return Err(PyValueError::new_err(
                    "PyCapsule must carry an explicit C signature name",
                ));
            }
            let sig = CStr::from_ptr(raw_name)
                .to_str()
                .map_err(|_| PyValueError::new_err("PyCapsule name is not valid UTF-8"))?
                .to_owned();
            let raw_fn = ffi::PyCapsule_GetPointer(raw_cap, raw_name);
            if raw_fn.is_null() {
                // PyCapsule_GetPointer sets an exception when returning NULL.
                if let Some(err) = PyErr::take(capsule.py()) {
                    return Err(err);
                }
                return Err(PyValueError::new_err(
                    "PyCapsule holds a null function pointer",
                ));
            }
            let ctx = ffi::PyCapsule_GetContext(raw_cap);
            (raw_fn as usize, ctx as usize, sig)
        };

        let user_data = match user_data_obj {
            None => ctx_ptr,
            Some(ud) if ud.is_none() => ctx_ptr,
            Some(ud) if ud.is_instance_of::<PyCapsule>() => {
                // SAFETY: `ud` is a `PyCapsule`, checked above, and `PyCapsule_GetPointer`
                // receives the capsule's own name.
                unsafe {
                    let raw_ud = ud.as_ptr();
                    let raw_name = ffi::PyCapsule_GetName(raw_ud);
                    let raw_ptr = ffi::PyCapsule_GetPointer(raw_ud, raw_name);
                    if raw_ptr.is_null() {
                        if let Some(err) = PyErr::take(ud.py()) {
                            return Err(err);
                        }
                    }
                    raw_ptr as usize
                }
            }
            Some(ud) => {
                let addr: usize = ud.extract().map_err(|_| {
                    PyTypeError::new_err(
                        "user_data must be None, a PyCapsule, or an integer address",
                    )
                })?;
                addr
            }
        };

        Self::from_raw(ptr, user_data, &sig_str)
    }
}

/// Evaluates a native scalar C callback without holding the GIL.
pub struct NativePointEvaluator<'a> {
    spec: NativeSpec,
    abort: &'a AbortSignal,
}

impl<'a> NativePointEvaluator<'a> {
    /// Creates a native scalar evaluator.
    #[must_use]
    pub fn new(spec: NativeSpec, abort: &'a AbortSignal) -> Self {
        Self { spec, abort }
    }
}

impl PointEvaluator<PyErr> for NativePointEvaluator<'_> {
    fn eval_point(&self, x: &[f64]) -> Result<f64, EvalFailure<PyErr>> {
        if self.abort.is_aborted() {
            return Err(EvalFailure::Aborted);
        }
        match self.spec {
            NativeSpec::ScalarErr { func, user_data } => {
                let mut out_val = f64::NAN;
                // SAFETY: `func` is non-null and declared as `SIG_SCALAR_ERR`. `x` holds
                // `x.len()` doubles, and the owner of `func` lives until the workers join.
                let rc = unsafe {
                    let f: ScalarErrFn = std::mem::transmute(func);
                    f(
                        x.as_ptr(),
                        x.len(),
                        &raw mut out_val,
                        user_data as *mut c_void,
                    )
                };
                if rc != 0 {
                    self.abort.abort();
                    return Err(EvalFailure::Callback(Python::attach(|_| {
                        PyRuntimeError::new_err(format!(
                            "native scalar callback returned error code {rc}"
                        ))
                    })));
                }
                Ok(out_val)
            }
            NativeSpec::ScalarInt { func, user_data } => {
                let Ok(n_dim) = c_int::try_from(x.len()) else {
                    self.abort.abort();
                    return Err(EvalFailure::Callback(Python::attach(|_| {
                        PyValueError::new_err("parameter dimension exceeds C int::MAX")
                    })));
                };
                // SAFETY: `func` is non-null and declared as `SIG_SCALAR_INT`. `x` holds
                // `n_dim` doubles, and the owner of `func` lives until the workers join.
                let val = unsafe {
                    let f: ScalarIntFn = std::mem::transmute(func);
                    f(x.as_ptr(), n_dim, user_data as *mut c_void)
                };
                Ok(val)
            }
            NativeSpec::ScalarUsize { func, user_data } => {
                // SAFETY: `func` is non-null and declared as `SIG_SCALAR_USIZE`. `x` holds
                // `x.len()` doubles, and the owner of `func` lives until the workers join.
                let val = unsafe {
                    let f: ScalarUsizeFn = std::mem::transmute(func);
                    f(x.as_ptr(), x.len(), user_data as *mut c_void)
                };
                Ok(val)
            }
            NativeSpec::BatchErr { .. } => {
                self.abort.abort();
                Err(EvalFailure::Callback(Python::attach(|_| {
                    PyValueError::new_err("batch native callback cannot be called pointwise")
                })))
            }
        }
    }
}

/// Evaluates a native batch C callback without holding the GIL.
pub struct NativeBatchEvaluator<'a> {
    func: usize,
    user_data: usize,
    abort: &'a AbortSignal,
}

impl<'a> NativeBatchEvaluator<'a> {
    /// Creates a native batch evaluator.
    #[must_use]
    pub fn new(func: usize, user_data: usize, abort: &'a AbortSignal) -> Self {
        Self {
            func,
            user_data,
            abort,
        }
    }
}

impl BatchEvaluator<PyErr> for NativeBatchEvaluator<'_> {
    fn eval_batch(
        &self,
        points: &[f64],
        n_points: usize,
        n_dim: usize,
    ) -> Result<Vec<f64>, EvalFailure<PyErr>> {
        if self.abort.is_aborted() {
            return Err(EvalFailure::Aborted);
        }
        let mut out_vals = vec![f64::NAN; n_points];
        // SAFETY: `self.func` is non-null and declared as `SIG_BATCH_ERR`. `points` holds
        // `n_points * n_dim` doubles, `out_vals` holds `n_points`, and the owner outlives the run.
        let rc = unsafe {
            let f: BatchErrFn = std::mem::transmute(self.func);
            f(
                points.as_ptr(),
                n_points,
                n_dim,
                out_vals.as_mut_ptr(),
                self.user_data as *mut c_void,
            )
        };
        if rc != 0 {
            self.abort.abort();
            return Err(EvalFailure::Callback(Python::attach(|_| {
                PyRuntimeError::new_err(format!("native batch callback returned error code {rc}"))
            })));
        }
        Ok(out_vals)
    }
}

/// Calls a Python objective with a new 1D `float64` NumPy array per point, and stores the
/// first exception that any thread raises.
pub struct PyScalarEvaluator<'a> {
    func: Py<PyAny>,
    args: Py<PyTuple>,
    abort: &'a AbortSignal,
    first_err: Mutex<Option<PyErr>>,
    check_signals_inline: bool,
}

impl<'a> PyScalarEvaluator<'a> {
    /// Creates a Python scalar evaluator.
    #[must_use]
    pub fn new(
        func: Py<PyAny>,
        args: Py<PyTuple>,
        abort: &'a AbortSignal,
        check_signals_inline: bool,
    ) -> Self {
        Self {
            func,
            args,
            abort,
            first_err: Mutex::new(None),
            check_signals_inline,
        }
    }

    /// Takes the first stored Python exception, if any.
    ///
    /// # Panics
    ///
    /// Panics if the error mutex was poisoned.
    #[must_use]
    pub fn take_error(&self) -> Option<PyErr> {
        self.first_err
            .lock()
            .expect("callback error mutex not poisoned")
            .take()
    }

    fn record_error(&self, err: PyErr) -> EvalFailure<PyErr> {
        self.abort.abort();
        // Never call Python while holding the mutex.
        let mut guard = self
            .first_err
            .lock()
            .expect("callback error mutex not poisoned");
        if guard.is_none() {
            *guard = Some(err);
            return EvalFailure::Aborted;
        }
        drop(guard);
        EvalFailure::Aborted
    }
}

impl PointEvaluator<PyErr> for PyScalarEvaluator<'_> {
    fn eval_point(&self, x: &[f64]) -> Result<f64, EvalFailure<PyErr>> {
        if self.abort.is_aborted() {
            return Err(EvalFailure::Aborted);
        }
        let call_res: PyResult<f64> = Python::attach(|py| {
            if self.check_signals_inline {
                py.check_signals()?;
            }
            // A new array per call, so an objective that modifies or keeps it cannot corrupt xv.
            let arr = PyArray1::from_slice(py, x);
            let func = self.func.bind(py);
            let extra = self.args.bind(py);
            let ret = if extra.is_empty() {
                func.call1((arr,))?
            } else {
                let mut call_args = Vec::with_capacity(1 + extra.len());
                call_args.push(arr.into_any());
                for item in extra.iter() {
                    call_args.push(item);
                }
                let tuple = PyTuple::new(py, call_args)?;
                func.call1(tuple)?
            };
            extract_real_scalar(&ret)
        });
        match call_res {
            Ok(v) => Ok(v),
            Err(err) => Err(self.record_error(err)),
        }
    }
}

/// Calls a vectorized Python objective with a new 2D `(k, n_dim)` `float64` array per batch.
pub struct PyVectorizedEvaluator<'a> {
    func: Py<PyAny>,
    args: Py<PyTuple>,
    abort: &'a AbortSignal,
}

impl<'a> PyVectorizedEvaluator<'a> {
    /// Creates a vectorized Python batch evaluator.
    #[must_use]
    pub fn new(func: Py<PyAny>, args: Py<PyTuple>, abort: &'a AbortSignal) -> Self {
        Self { func, args, abort }
    }
}

impl BatchEvaluator<PyErr> for PyVectorizedEvaluator<'_> {
    fn eval_batch(
        &self,
        points: &[f64],
        n_points: usize,
        n_dim: usize,
    ) -> Result<Vec<f64>, EvalFailure<PyErr>> {
        if self.abort.is_aborted() {
            return Err(EvalFailure::Aborted);
        }
        let res: PyResult<Vec<f64>> = Python::attach(|py| {
            py.check_signals()?;
            let arr2 = Array2::from_shape_vec((n_points, n_dim), points.to_vec())
                .expect("points slice has exact length n_points * n_dim")
                .into_pyarray(py);
            let func = self.func.bind(py);
            let extra = self.args.bind(py);
            let ret = if extra.is_empty() {
                func.call1((arr2,))?
            } else {
                let mut call_args = Vec::with_capacity(1 + extra.len());
                call_args.push(arr2.into_any());
                for item in extra.iter() {
                    call_args.push(item);
                }
                let tuple = PyTuple::new(py, call_args)?;
                func.call1(tuple)?
            };
            extract_batch_1d(&ret, n_points)
        });
        res.map_err(EvalFailure::Callback)
    }
}

/// Evaluates batches via a caller-supplied map-like `workers(eval_fn, items)` callable.
pub struct PyWorkersEvaluator<'a> {
    eval_fn: Py<PyAny>,
    workers: Py<PyAny>,
    abort: &'a AbortSignal,
}

impl<'a> PyWorkersEvaluator<'a> {
    /// Creates an external `workers` map-callable batch evaluator.
    #[must_use]
    pub fn new(eval_fn: Py<PyAny>, workers: Py<PyAny>, abort: &'a AbortSignal) -> Self {
        Self {
            eval_fn,
            workers,
            abort,
        }
    }
}

impl BatchEvaluator<PyErr> for PyWorkersEvaluator<'_> {
    fn eval_batch(
        &self,
        points: &[f64],
        n_points: usize,
        n_dim: usize,
    ) -> Result<Vec<f64>, EvalFailure<PyErr>> {
        if self.abort.is_aborted() {
            return Err(EvalFailure::Aborted);
        }
        let res: PyResult<Vec<f64>> = Python::attach(|py| {
            py.check_signals()?;
            let mut items = Vec::with_capacity(n_points);
            for row in 0..n_points {
                let slice = &points[row * n_dim..(row + 1) * n_dim];
                items.push(PyArray1::from_slice(py, slice).into_any());
            }
            let batch_list = PyList::new(py, items)?;
            let mapped = self
                .workers
                .bind(py)
                .call1((self.eval_fn.bind(py), batch_list))?;
            let iter = mapped.try_iter()?;
            let mut out = Vec::with_capacity(n_points);
            for item in iter {
                let obj = item?;
                out.push(extract_real_scalar(&obj)?);
            }
            if out.len() != n_points {
                return Err(PyValueError::new_err(format!(
                    "workers returned {} values for batch of {n_points} points",
                    out.len()
                )));
            }
            Ok(out)
        });
        res.map_err(EvalFailure::Callback)
    }
}

/// Replaces the masked entries of an array that has `filled` with NaN, which ranks worst,
/// since the data under a mask is often a missing-value sentinel.
fn fill_masked<'py>(array: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if !array.hasattr("filled")? {
        return Ok(array.clone());
    }
    array
        .call_method1("astype", ("float64",))?
        .call_method1("filled", (f64::NAN,))
}

/// Extracts a real number from the return value of a Python objective.
///
/// Rejects `None`, `bool`, `complex`, strings, multi-element arrays, and non-numeric types
/// with `TypeError`.
pub fn extract_real_scalar(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    if obj.is_none() || obj.is_instance_of::<PyBool>() || obj.is_instance_of::<PyComplex>() {
        return Err(PyTypeError::new_err(format!(
            "objective must return a real number, got {}",
            obj.get_type()
        )));
    }
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        if arr.ndim() != 0 {
            return Err(PyTypeError::new_err(format!(
                "objective must return a real scalar, got {}-D numpy array",
                arr.ndim()
            )));
        }
        let kind = arr.dtype().kind();
        if !matches!(kind, b'f' | b'i' | b'u') {
            return Err(PyTypeError::new_err(format!(
                "objective must return a real numeric scalar, got numpy dtype {}",
                arr.dtype()
            )));
        }
        let item = fill_masked(obj)?.call_method0("item")?;
        return item.extract::<f64>();
    }
    if obj.is_instance_of::<pyo3::types::PyString>() || obj.is_instance_of::<pyo3::types::PyBytes>()
    {
        return Err(PyTypeError::new_err(format!(
            "objective must return a real number, got {}",
            obj.get_type()
        )));
    }
    // `np.bool_` converts to a float, so check the dtype of a NumPy scalar first.
    if let Ok(dtype) = obj.getattr("dtype") {
        if let Ok(kind_str) = dtype.getattr("kind").and_then(|k| k.extract::<String>()) {
            if !matches!(kind_str.as_str(), "f" | "i" | "u") {
                return Err(PyTypeError::new_err(format!(
                    "objective must return a real number, got dtype {dtype}"
                )));
            }
        }
    }
    obj.extract::<f64>().map_err(|_| {
        PyTypeError::new_err(format!(
            "objective must return a real number, got {}",
            obj.get_type()
        ))
    })
}

/// Extracts the values that a vectorized objective returns as a NumPy array, a sequence,
/// or any other object with `__array__`.
///
/// Rejects any result except a 1D one of `expected_len` real numbers.
pub fn extract_batch_1d(obj: &Bound<'_, PyAny>, expected_len: usize) -> PyResult<Vec<f64>> {
    if obj.is_none() || obj.is_instance_of::<PyBool>() || obj.is_instance_of::<PyComplex>() {
        return Err(PyTypeError::new_err(format!(
            "vectorized objective must return a 1D real array of length {expected_len}, got {}",
            obj.get_type()
        )));
    }
    if obj.is_instance_of::<pyo3::types::PyString>() || obj.is_instance_of::<pyo3::types::PyBytes>()
    {
        return Err(PyTypeError::new_err(format!(
            "vectorized objective must return a 1D real array of length {expected_len}, got {}",
            obj.get_type()
        )));
    }

    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "vectorized objective must return a 1D array of shape ({expected_len},), got shape {:?}",
                arr.shape()
            )));
        }
        let kind = arr.dtype().kind();
        if !matches!(kind, b'f' | b'i' | b'u') {
            return Err(PyTypeError::new_err(format!(
                "vectorized objective must return a real numeric dtype, got {}",
                arr.dtype()
            )));
        }
        let len = arr.shape()[0];
        if len != expected_len {
            return Err(PyValueError::new_err(format!(
                "vectorized objective returned length {len}, expected {expected_len}"
            )));
        }
        let py = obj.py();
        let np_mod = py.import("numpy")?;
        // A copy is always aligned and contiguous, which `as_slice` requires.
        let f64_arr = np_mod.call_method1("array", (fill_masked(obj)?, "float64"))?;
        let typed = f64_arr.cast::<PyArray1<f64>>()?;
        let readonly = typed.readonly();
        return Ok(readonly
            .as_slice()
            .expect("a fresh 1-D numpy copy is aligned and contiguous")
            .to_vec());
    }

    // A list or tuple has no dtype, so check each element.
    if let Ok(seq) = obj.cast::<pyo3::types::PySequence>() {
        let len = seq.len()?;
        if len != expected_len {
            return Err(PyValueError::new_err(format!(
                "vectorized objective returned length {len}, expected {expected_len}"
            )));
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let item = seq.get_item(i)?;
            out.push(extract_real_scalar(&item)?);
        }
        return Ok(out);
    }

    if obj.hasattr("__dask_graph__")? && !obj.call_method0("__dask_graph__")?.is_none() {
        // Dask drops the mask of a masked array when it converts itself to NumPy.
        return extract_batch_1d(&obj.call_method0("compute")?, expected_len);
    }
    if obj.hasattr("__array__")? {
        // `asanyarray` keeps a masked array masked, where `asarray` exposes the data under it.
        let array = obj
            .py()
            .import("numpy")?
            .call_method1("asanyarray", (fill_masked(obj)?,))?;
        return extract_batch_1d(&array, expected_len);
    }

    Err(PyTypeError::new_err(format!(
        "vectorized objective must return a 1D real array or sequence of length {expected_len}, got {}",
        obj.get_type()
    )))
}
