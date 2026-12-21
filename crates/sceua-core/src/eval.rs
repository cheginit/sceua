//! Objective evaluation traits and cooperative cancellation support.

use std::sync::atomic::{AtomicBool, Ordering};

/// Outcome of a failed objective evaluation.
#[derive(Debug)]
pub enum EvalFailure<E> {
    /// Caller objective raised or returned an error.
    Callback(E),
    /// Cooperative cancellation flag fired before evaluating.
    Aborted,
}

/// Evaluates one parameter vector at a time.
///
/// Implementations must be `Sync` when `max_workers > 1`.
pub trait PointEvaluator<E>: Sync {
    /// Evaluates the objective at `x` (length `n_dim`).
    ///
    /// # Errors
    ///
    /// Returns `EvalFailure::Callback(e)` when the objective fails or
    /// `EvalFailure::Aborted` when interrupted.
    fn eval_point(&self, x: &[f64]) -> Result<f64, EvalFailure<E>>;
}

/// Evaluates a contiguous row-major batch of parameter vectors in one call.
pub trait BatchEvaluator<E> {
    /// Evaluates `n_points` parameter vectors packed row-major in `points`
    /// (`points.len() == n_points * n_dim`).
    ///
    /// # Errors
    ///
    /// Returns `EvalFailure::Callback(e)` when the objective fails or
    /// `EvalFailure::Aborted` when interrupted.
    fn eval_batch(
        &self,
        points: &[f64],
        n_points: usize,
        n_dim: usize,
    ) -> Result<Vec<f64>, EvalFailure<E>>;
}

/// Unwraps parallel results in index order.
///
/// A failing job cancels its siblings, so a `Callback` error at any index outranks the
/// `Aborted` results it causes.
pub(crate) fn collect_parallel<T, E>(
    results: Vec<Result<T, EvalFailure<E>>>,
) -> Result<Vec<T>, EvalFailure<E>> {
    let mut values = Vec::with_capacity(results.len());
    let mut aborted = false;
    for result in results {
        match result {
            Ok(value) => values.push(value),
            Err(EvalFailure::Aborted) => aborted = true,
            Err(err @ EvalFailure::Callback(_)) => return Err(err),
        }
    }
    if aborted {
        return Err(EvalFailure::Aborted);
    }
    Ok(values)
}

/// Cooperative cancellation handle shared between a driver thread and optimizer workers.
#[derive(Debug, Default)]
pub struct AbortSignal {
    flag: AtomicBool,
}

impl AbortSignal {
    /// Creates an unset abort signal.
    #[must_use]
    pub fn new() -> Self {
        Self {
            flag: AtomicBool::new(false),
        }
    }

    /// Marks the run as aborted.
    pub fn abort(&self) {
        self.flag.store(true, Ordering::Release);
    }

    /// Returns `true` if `abort()` has been called.
    #[must_use]
    pub fn is_aborted(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }
}

/// Adapter that wraps a `Sync` closure as a `PointEvaluator` with abort checking.
pub struct ClosureEvaluator<'a, F> {
    func: F,
    abort: Option<&'a AbortSignal>,
}

impl<'a, F> ClosureEvaluator<'a, F> {
    /// Creates a closure evaluator with an optional cooperative abort signal.
    #[must_use]
    pub fn new(func: F, abort: Option<&'a AbortSignal>) -> Self {
        Self { func, abort }
    }
}

impl<F, E> PointEvaluator<E> for ClosureEvaluator<'_, F>
where
    F: Fn(&[f64]) -> Result<f64, E> + Sync,
{
    fn eval_point(&self, x: &[f64]) -> Result<f64, EvalFailure<E>> {
        if let Some(signal) = self.abort {
            if signal.is_aborted() {
                return Err(EvalFailure::Aborted);
            }
        }
        (self.func)(x).map_err(EvalFailure::Callback)
    }
}
