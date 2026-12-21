//! Error types returned by `sceua-core`.

use thiserror::Error;

/// Validation or configuration errors produced before optimization starts.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum SceuaError {
    /// Bounds list is empty.
    #[error("bounds must not be empty")]
    EmptyBounds,

    /// A bound pair contains non-finite values, `lower >= upper`, or overflows `upper - lower`.
    #[error("bound at dimension {dim} is invalid ({lower}, {upper}): {reason}")]
    InvalidBound {
        /// Zero-based parameter dimension.
        dim: usize,
        /// Lower bound value.
        lower: f64,
        /// Upper bound value.
        upper: f64,
        /// Reason the bound was rejected.
        reason: &'static str,
    },

    /// Initial point array `x0` has wrong width, non-finite values, or lies outside bounds.
    #[error("invalid x0: {0}")]
    InvalidX0(String),

    /// Numeric option is outside its valid domain.
    #[error("invalid option `{name}`: {reason}")]
    InvalidOption {
        /// Option name.
        name: &'static str,
        /// Validation failure reason.
        reason: String,
    },

    /// Failed to build a Rayon worker thread pool.
    #[error("failed to create thread pool with {workers} workers: {message}")]
    ThreadPool {
        /// Requested worker thread count.
        workers: usize,
        /// Underlying Rayon error message.
        message: String,
    },
}

/// Failure modes returned from running an optimization.
#[derive(Debug)]
pub enum MinimizeError<E> {
    /// Input validation or configuration error.
    Config(SceuaError),
    /// Caller objective callback returned an error.
    Callback(E),
    /// Optimization was interrupted cooperatively via the abort flag.
    Aborted,
}

impl<E> From<SceuaError> for MinimizeError<E> {
    fn from(err: SceuaError) -> Self {
        Self::Config(err)
    }
}
