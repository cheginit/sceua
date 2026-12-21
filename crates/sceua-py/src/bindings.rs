//! PyO3 function implementations exposed through `sceua._core`.

// Binding signatures mirror the Python API's keyword arguments.
#![allow(clippy::too_many_arguments)]
#![allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts arguments by value, and ndarray views are cheap handles"
)]

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::types::{PyModule, PyModuleMethods, PyTuple};
use pyo3::{pyfunction, wrap_pyfunction, Bound, Py, PyAny, PyErr, PyResult, Python};
use sceua_core::config::{Bounds, HistoryMode, MinimizeOptions, OptimizeResult};
use sceua_core::error::{MinimizeError, SceuaError};
use sceua_core::eval::AbortSignal;
use sceua_core::optimizer;
use sceua_core::rng::Seed;

use crate::callbacks::{
    NativeBatchEvaluator, NativePointEvaluator, NativeSpec, PyScalarEvaluator,
    PyVectorizedEvaluator, PyWorkersEvaluator, SIG_BATCH_ERR, SIG_SCALAR_ERR, SIG_SCALAR_INT,
    SIG_SCALAR_USIZE,
};
use crate::driver;

/// Hash of the Rust sources at build time, so tests can detect a stale extension.
const BUILD_HASH: &str = env!("SCEUA_BUILD_HASH");

/// Registers all functions and constants on the `sceua._core` Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("BUILD_HASH", BUILD_HASH)?;
    m.add("SIG_SCALAR_ERR", SIG_SCALAR_ERR)?;
    m.add("SIG_BATCH_ERR", SIG_BATCH_ERR)?;
    m.add("SIG_SCALAR_INT", SIG_SCALAR_INT)?;
    m.add("SIG_SCALAR_USIZE", SIG_SCALAR_USIZE)?;
    m.add_function(wrap_pyfunction!(minimize_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(minimize_vectorized, m)?)?;
    m.add_function(wrap_pyfunction!(minimize_workers, m)?)?;
    m.add_function(wrap_pyfunction!(minimize_native_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(minimize_native_raw, m)?)?;
    Ok(())
}

pub type PyOptimizeTuple = (
    Py<PyArray1<f64>>,
    f64,
    usize,
    usize,
    String,
    bool,
    Py<PyArray2<f64>>,
    Py<PyArray1<f64>>,
);

fn map_core_error(err: SceuaError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn map_minimize_error(err: MinimizeError<PyErr>, stored: Option<PyErr>) -> PyErr {
    if let Some(py_err) = stored {
        return py_err;
    }
    match err {
        MinimizeError::Config(cfg) => map_core_error(cfg),
        MinimizeError::Callback(py_err) => py_err,
        MinimizeError::Aborted => {
            pyo3::exceptions::PyKeyboardInterrupt::new_err("optimization interrupted")
        }
    }
}

fn parse_seed(seed_bytes: &[u8]) -> PyResult<Seed> {
    let arr: [u8; 32] = seed_bytes
        .try_into()
        .map_err(|_| PyValueError::new_err("seed_bytes must have length 32"))?;
    Ok(Seed::Bytes(arr))
}

fn parse_bounds(bounds: &[(f64, f64)]) -> PyResult<Bounds> {
    Bounds::try_new(bounds).map_err(map_core_error)
}

fn parse_x0(x0: Option<PyReadonlyArray2<'_, f64>>) -> Option<Vec<f64>> {
    x0.map(|arr| {
        let view = arr.as_array();
        let mut flat = Vec::with_capacity(view.len());
        for row in view.outer_iter() {
            for &val in row {
                flat.push(val);
            }
        }
        flat
    })
}

fn build_options(
    n_complexes: Option<usize>,
    n_points_complex: Option<usize>,
    alpha: f64,
    beta: f64,
    max_evals: usize,
    max_iter: usize,
    max_tolerant_iter: usize,
    x_tolerance: f64,
    seed: Seed,
    pca_freq: usize,
    pca_tol: f64,
    max_workers: usize,
    record_history: bool,
) -> MinimizeOptions {
    MinimizeOptions {
        n_complexes,
        n_points_complex,
        alpha,
        beta,
        max_evals,
        max_iter,
        max_tolerant_iter,
        x_tolerance,
        seed,
        pca_freq,
        pca_tol,
        max_workers,
        history_mode: if record_history {
            HistoryMode::Record
        } else {
            HistoryMode::Omit
        },
    }
}

fn result_to_py(py: Python<'_>, res: OptimizeResult) -> PyOptimizeTuple {
    let n_rows = res.funv.len();
    let x_arr = PyArray1::from_vec(py, res.x).unbind();
    let xv_arr = Array2::from_shape_vec((n_rows, res.n_dim), res.xv)
        .expect("xv buffer length equals funv.len() * n_dim")
        .into_pyarray(py)
        .unbind();
    let funv_arr = PyArray1::from_vec(py, res.funv).unbind();
    (
        x_arr,
        res.fun,
        res.nit,
        res.nfev,
        res.message,
        res.success,
        xv_arr,
        funv_arr,
    )
}

#[pyfunction]
pub fn minimize_scalar(
    py: Python<'_>,
    func: Py<PyAny>,
    bounds: Vec<(f64, f64)>,
    args: Py<PyTuple>,
    n_complexes: Option<usize>,
    n_points_complex: Option<usize>,
    alpha: f64,
    beta: f64,
    max_evals: usize,
    max_iter: usize,
    max_tolerant_iter: usize,
    x_tolerance: f64,
    seed_bytes: Vec<u8>,
    pca_freq: usize,
    pca_tol: f64,
    x0: Option<PyReadonlyArray2<'_, f64>>,
    max_workers: usize,
    record_history: bool,
) -> PyResult<PyOptimizeTuple> {
    let parsed_bounds = parse_bounds(&bounds)?;
    let seed = parse_seed(&seed_bytes)?;
    let x0_vec = parse_x0(x0);
    let options = build_options(
        n_complexes,
        n_points_complex,
        alpha,
        beta,
        max_evals,
        max_iter,
        max_tolerant_iter,
        x_tolerance,
        seed,
        pca_freq,
        pca_tol,
        max_workers,
        record_history,
    );

    let abort = AbortSignal::new();
    if max_workers <= 1 {
        let eval = PyScalarEvaluator::new(func, args, &abort, true);
        let outcome = optimizer::minimize_pointwise(
            &eval,
            &parsed_bounds,
            x0_vec.as_deref(),
            &options,
            Some(&abort),
        );
        let res = outcome.map_err(|e| map_minimize_error(e, eval.take_error()))?;
        return Ok(result_to_py(py, res));
    }

    let eval = PyScalarEvaluator::new(func, args, &abort, false);
    let outcome = driver::run_with_signal_polling(py, &abort, |sig| {
        optimizer::minimize_pointwise(
            &eval,
            &parsed_bounds,
            x0_vec.as_deref(),
            &options,
            Some(sig),
        )
    });
    let res = outcome.map_err(|e| map_minimize_error(e, eval.take_error()))?;
    Ok(result_to_py(py, res))
}

#[pyfunction]
pub fn minimize_vectorized(
    py: Python<'_>,
    func: Py<PyAny>,
    bounds: Vec<(f64, f64)>,
    args: Py<PyTuple>,
    n_complexes: Option<usize>,
    n_points_complex: Option<usize>,
    alpha: f64,
    beta: f64,
    max_evals: usize,
    max_iter: usize,
    max_tolerant_iter: usize,
    x_tolerance: f64,
    seed_bytes: Vec<u8>,
    pca_freq: usize,
    pca_tol: f64,
    x0: Option<PyReadonlyArray2<'_, f64>>,
    record_history: bool,
) -> PyResult<PyOptimizeTuple> {
    let parsed_bounds = parse_bounds(&bounds)?;
    let seed = parse_seed(&seed_bytes)?;
    let x0_vec = parse_x0(x0);
    let options = build_options(
        n_complexes,
        n_points_complex,
        alpha,
        beta,
        max_evals,
        max_iter,
        max_tolerant_iter,
        x_tolerance,
        seed,
        pca_freq,
        pca_tol,
        1,
        record_history,
    );

    let abort = AbortSignal::new();
    let eval = PyVectorizedEvaluator::new(func, args, &abort);
    let res = optimizer::minimize_batch(
        &eval,
        &parsed_bounds,
        x0_vec.as_deref(),
        &options,
        Some(&abort),
    )
    .map_err(|e| map_minimize_error(e, None))?;
    Ok(result_to_py(py, res))
}

#[pyfunction]
pub fn minimize_workers(
    py: Python<'_>,
    eval_fn: Py<PyAny>,
    workers: Py<PyAny>,
    bounds: Vec<(f64, f64)>,
    n_complexes: Option<usize>,
    n_points_complex: Option<usize>,
    alpha: f64,
    beta: f64,
    max_evals: usize,
    max_iter: usize,
    max_tolerant_iter: usize,
    x_tolerance: f64,
    seed_bytes: Vec<u8>,
    pca_freq: usize,
    pca_tol: f64,
    x0: Option<PyReadonlyArray2<'_, f64>>,
    record_history: bool,
) -> PyResult<PyOptimizeTuple> {
    let parsed_bounds = parse_bounds(&bounds)?;
    let seed = parse_seed(&seed_bytes)?;
    let x0_vec = parse_x0(x0);
    let options = build_options(
        n_complexes,
        n_points_complex,
        alpha,
        beta,
        max_evals,
        max_iter,
        max_tolerant_iter,
        x_tolerance,
        seed,
        pca_freq,
        pca_tol,
        1,
        record_history,
    );

    let abort = AbortSignal::new();
    let eval = PyWorkersEvaluator::new(eval_fn, workers, &abort);
    let res = optimizer::minimize_batch(
        &eval,
        &parsed_bounds,
        x0_vec.as_deref(),
        &options,
        Some(&abort),
    )
    .map_err(|e| map_minimize_error(e, None))?;
    Ok(result_to_py(py, res))
}

#[pyfunction]
pub fn minimize_native_capsule(
    py: Python<'_>,
    capsule: Bound<'_, PyAny>,
    user_data: Option<Bound<'_, PyAny>>,
    bounds: Vec<(f64, f64)>,
    n_complexes: Option<usize>,
    n_points_complex: Option<usize>,
    alpha: f64,
    beta: f64,
    max_evals: usize,
    max_iter: usize,
    max_tolerant_iter: usize,
    x_tolerance: f64,
    seed_bytes: Vec<u8>,
    pca_freq: usize,
    pca_tol: f64,
    x0: Option<PyReadonlyArray2<'_, f64>>,
    max_workers: usize,
    record_history: bool,
    vectorized: bool,
) -> PyResult<PyOptimizeTuple> {
    let spec = NativeSpec::from_capsule(&capsule, user_data.as_ref())?;
    run_native(
        py,
        spec,
        &bounds,
        n_complexes,
        n_points_complex,
        alpha,
        beta,
        max_evals,
        max_iter,
        max_tolerant_iter,
        x_tolerance,
        &seed_bytes,
        pca_freq,
        pca_tol,
        x0,
        max_workers,
        record_history,
        vectorized,
    )
}

#[pyfunction]
pub fn minimize_native_raw(
    py: Python<'_>,
    func_ptr: usize,
    user_data: usize,
    signature: &str,
    bounds: Vec<(f64, f64)>,
    n_complexes: Option<usize>,
    n_points_complex: Option<usize>,
    alpha: f64,
    beta: f64,
    max_evals: usize,
    max_iter: usize,
    max_tolerant_iter: usize,
    x_tolerance: f64,
    seed_bytes: Vec<u8>,
    pca_freq: usize,
    pca_tol: f64,
    x0: Option<PyReadonlyArray2<'_, f64>>,
    max_workers: usize,
    record_history: bool,
    vectorized: bool,
) -> PyResult<PyOptimizeTuple> {
    let spec = NativeSpec::from_raw(func_ptr, user_data, signature)?;
    run_native(
        py,
        spec,
        &bounds,
        n_complexes,
        n_points_complex,
        alpha,
        beta,
        max_evals,
        max_iter,
        max_tolerant_iter,
        x_tolerance,
        &seed_bytes,
        pca_freq,
        pca_tol,
        x0,
        max_workers,
        record_history,
        vectorized,
    )
}

fn run_native(
    py: Python<'_>,
    spec: NativeSpec,
    bounds: &[(f64, f64)],
    n_complexes: Option<usize>,
    n_points_complex: Option<usize>,
    alpha: f64,
    beta: f64,
    max_evals: usize,
    max_iter: usize,
    max_tolerant_iter: usize,
    x_tolerance: f64,
    seed_bytes: &[u8],
    pca_freq: usize,
    pca_tol: f64,
    x0: Option<PyReadonlyArray2<'_, f64>>,
    max_workers: usize,
    record_history: bool,
    vectorized: bool,
) -> PyResult<PyOptimizeTuple> {
    if vectorized && !spec.is_batch() {
        return Err(PyValueError::new_err(
            "vectorized=True requires a batch native callback signature",
        ));
    }
    if spec.is_batch() && max_workers > 1 {
        return Err(PyValueError::new_err(
            "cannot combine a batch native callback with max_workers > 1",
        ));
    }
    let parsed_bounds = parse_bounds(bounds)?;
    let seed = parse_seed(seed_bytes)?;
    let x0_vec = parse_x0(x0);
    let options = build_options(
        n_complexes,
        n_points_complex,
        alpha,
        beta,
        max_evals,
        max_iter,
        max_tolerant_iter,
        x_tolerance,
        seed,
        pca_freq,
        pca_tol,
        if spec.is_batch() { 1 } else { max_workers },
        record_history,
    );

    let abort = AbortSignal::new();
    let outcome = driver::run_with_signal_polling(py, &abort, |sig| match spec {
        NativeSpec::BatchErr { func, user_data } => {
            let eval = NativeBatchEvaluator::new(func, user_data, sig);
            optimizer::minimize_batch(
                &eval,
                &parsed_bounds,
                x0_vec.as_deref(),
                &options,
                Some(sig),
            )
        }
        scalar_spec => {
            let eval = NativePointEvaluator::new(scalar_spec, sig);
            optimizer::minimize_pointwise(
                &eval,
                &parsed_bounds,
                x0_vec.as_deref(),
                &options,
                Some(sig),
            )
        }
    });

    let res = outcome.map_err(|e| map_minimize_error(e, None))?;
    Ok(result_to_py(py, res))
}
