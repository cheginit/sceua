//! Configuration, bounds, and result types for `sceua-core`.

use crate::error::SceuaError;
use crate::rng::Seed;

/// Whether the optimizer stores every evaluated point and value in `OptimizeResult`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HistoryMode {
    /// Store every evaluated `(x, f)` pair in `OptimizeResult`.
    #[default]
    Record,
    /// Omit per-evaluation history to cap peak memory on large budgets.
    Omit,
}

/// Validated lower and upper parameter bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct Bounds {
    lower: Vec<f64>,
    upper: Vec<f64>,
    span: Vec<f64>,
}

impl Bounds {
    /// Validates and constructs parameter bounds from `(lower, upper)` pairs.
    ///
    /// # Errors
    ///
    /// Returns `SceuaError::EmptyBounds` when `pairs` is empty, or
    /// `SceuaError::InvalidBound` when any bound is non-finite, has `lower >= upper`,
    /// or has `upper - lower` overflowing to infinity.
    pub fn try_new(pairs: &[(f64, f64)]) -> Result<Self, SceuaError> {
        if pairs.is_empty() {
            return Err(SceuaError::EmptyBounds);
        }
        let mut lower = Vec::with_capacity(pairs.len());
        let mut upper = Vec::with_capacity(pairs.len());
        let mut span = Vec::with_capacity(pairs.len());

        for (dim, &(lo, up)) in pairs.iter().enumerate() {
            if !lo.is_finite() || !up.is_finite() {
                return Err(SceuaError::InvalidBound {
                    dim,
                    lower: lo,
                    upper: up,
                    reason: "bounds must be finite",
                });
            }
            if lo >= up {
                return Err(SceuaError::InvalidBound {
                    dim,
                    lower: lo,
                    upper: up,
                    reason: "lower bound must be strictly less than upper bound",
                });
            }
            let width = up - lo;
            if !width.is_finite() {
                return Err(SceuaError::InvalidBound {
                    dim,
                    lower: lo,
                    upper: up,
                    reason: "bound span overflows finite float64",
                });
            }
            lower.push(lo);
            upper.push(up);
            span.push(width);
        }

        Ok(Self { lower, upper, span })
    }

    /// Returns the number of parameters.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.lower.len()
    }

    /// Returns the lower bounds slice.
    #[must_use]
    pub fn lower(&self) -> &[f64] {
        &self.lower
    }

    /// Returns the upper bounds slice.
    #[must_use]
    pub fn upper(&self) -> &[f64] {
        &self.upper
    }

    /// Returns the precomputed `upper - lower` spans.
    #[must_use]
    pub fn span(&self) -> &[f64] {
        &self.span
    }

    /// Computes the adaptive smoothing coefficient `theta` in `[0.2, 0.5]` from the base-10
    /// logarithm of the widest bound span (D-04; Muttil & Jayawardena, 2008).
    #[must_use]
    pub fn smoothing_theta(&self) -> f64 {
        let mut max_span = 0.0f64;
        for &w in &self.span {
            if w > max_span {
                max_span = w;
            }
        }
        let log_span = max_span.log10();
        if log_span <= 2.0 {
            0.2
        } else if log_span >= 5.0 {
            0.5
        } else {
            0.2 + (log_span - 2.0) * (0.3 / 3.0)
        }
    }
}

/// User-facing options controlling the SCE-UA optimizer.
#[derive(Debug, Clone, PartialEq)]
pub struct MinimizeOptions {
    /// Number of complexes; `None` selects `clamp(floor(log2(dim)) + 5, 2, 15)`.
    pub n_complexes: Option<usize>,
    /// Number of points per complex; `None` selects `2 * n_complexes + 1`.
    pub n_points_complex: Option<usize>,
    /// Reflection coefficient.
    pub alpha: f64,
    /// Contraction coefficient.
    pub beta: f64,
    /// Evaluation budget (checked once per iteration).
    pub max_evals: usize,
    /// Maximum number of iterations.
    pub max_iter: usize,
    /// Maximum iterations without improvement in best or median objective value.
    pub max_tolerant_iter: usize,
    /// A run stops once every parameter's range is below this fraction of its bounds (`0.0`
    /// disables this stop).
    pub x_tolerance: f64,
    /// Optional RNG seed; callers supply `Seed::Bytes` from OS entropy when unseeded.
    pub seed: Seed,
    /// Number of iterations between checks for a collapsed dimension (PCA recovery).
    pub pca_freq: usize,
    /// PCA recovery runs when the smallest eigenvalue is below this fraction of the largest
    /// (`0.0` disables it).
    pub pca_tol: f64,
    /// Number of worker threads for pointwise evaluation (`1` runs serially).
    pub max_workers: usize,
    /// Whether to record `(x, f)` history in `OptimizeResult`.
    pub history_mode: HistoryMode,
}

impl Default for MinimizeOptions {
    fn default() -> Self {
        Self {
            n_complexes: None,
            n_points_complex: None,
            alpha: 1.0,
            beta: 0.5,
            max_evals: 50_000,
            max_iter: 1_000,
            max_tolerant_iter: 30,
            x_tolerance: 1e-4,
            seed: Seed::U64(0),
            pca_freq: 1,
            pca_tol: 1e-3,
            max_workers: 1,
            history_mode: HistoryMode::Record,
        }
    }
}

/// Validated options with the population size resolved.
#[derive(Debug, Clone)]
pub(crate) struct ValidatedConfig {
    pub(crate) n_complexes: usize,
    pub(crate) n_pop: usize,
    pub(crate) alpha: f64,
    pub(crate) beta: f64,
    pub(crate) max_evals: usize,
    pub(crate) max_iter: usize,
    pub(crate) max_tolerant_iter: usize,
    pub(crate) x_tolerance: f64,
    pub(crate) seed: Seed,
    pub(crate) pca_freq: usize,
    pub(crate) pca_tol: f64,
    pub(crate) max_workers: usize,
    pub(crate) history_mode: HistoryMode,
}

impl ValidatedConfig {
    /// Validates `options` against `bounds` and resolves default complex sizes.
    pub(crate) fn try_from_options(
        bounds: &Bounds,
        options: &MinimizeOptions,
    ) -> Result<Self, SceuaError> {
        let n_dim = bounds.dim();
        let n_complexes = match options.n_complexes {
            Some(c) if c < 2 => {
                return Err(SceuaError::InvalidOption {
                    name: "n_complexes",
                    reason: format!("must be at least 2, got {c}"),
                });
            }
            Some(c) => c,
            None => {
                let log_dim = (n_dim as f64).log2().floor() as isize;
                (log_dim + 5).clamp(2, 15) as usize
            }
        };

        let n_points_complex = match options.n_points_complex {
            Some(0) => {
                return Err(SceuaError::InvalidOption {
                    name: "n_points_complex",
                    reason: "must be at least 1".to_owned(),
                });
            }
            Some(m) => m,
            None => 2 * n_complexes + 1,
        };

        let n_pop =
            n_complexes
                .checked_mul(n_points_complex)
                .ok_or_else(|| SceuaError::InvalidOption {
                    name: "n_complexes",
                    reason: "population size overflows usize".to_owned(),
                })?;

        let pop_bytes = n_pop
            .checked_mul(n_dim)
            .and_then(|elems| elems.checked_mul(std::mem::size_of::<f64>()));
        if pop_bytes.is_none_or(|bytes| bytes > isize::MAX as usize) {
            return Err(SceuaError::InvalidOption {
                name: "n_points_complex",
                reason: "population buffer size exceeds addressable memory".to_owned(),
            });
        }

        if options.max_evals < n_pop {
            return Err(SceuaError::InvalidOption {
                name: "max_evals",
                reason: format!(
                    "must be at least the population size (n_complexes * n_points_complex = {n_pop}), got {}",
                    options.max_evals
                ),
            });
        }
        if !options.alpha.is_finite() {
            return Err(SceuaError::InvalidOption {
                name: "alpha",
                reason: "must be finite".to_owned(),
            });
        }
        if !options.beta.is_finite() {
            return Err(SceuaError::InvalidOption {
                name: "beta",
                reason: "must be finite".to_owned(),
            });
        }
        if options.max_tolerant_iter < 1 {
            return Err(SceuaError::InvalidOption {
                name: "max_tolerant_iter",
                reason: "must be at least 1".to_owned(),
            });
        }
        if !options.x_tolerance.is_finite() || options.x_tolerance < 0.0 {
            return Err(SceuaError::InvalidOption {
                name: "x_tolerance",
                reason: "must be finite and non-negative".to_owned(),
            });
        }
        if options.pca_freq < 1 {
            return Err(SceuaError::InvalidOption {
                name: "pca_freq",
                reason: "must be at least 1".to_owned(),
            });
        }
        if !options.pca_tol.is_finite() || options.pca_tol < 0.0 {
            return Err(SceuaError::InvalidOption {
                name: "pca_tol",
                reason: "must be finite and non-negative".to_owned(),
            });
        }
        if options.max_workers < 1 {
            return Err(SceuaError::InvalidOption {
                name: "max_workers",
                reason: "must be at least 1".to_owned(),
            });
        }

        Ok(Self {
            n_complexes,
            n_pop,
            alpha: options.alpha,
            beta: options.beta,
            max_evals: options.max_evals,
            max_iter: options.max_iter,
            max_tolerant_iter: options.max_tolerant_iter,
            x_tolerance: options.x_tolerance,
            seed: options.seed,
            pca_freq: options.pca_freq,
            pca_tol: options.pca_tol,
            max_workers: options.max_workers,
            history_mode: options.history_mode,
        })
    }
}

/// Optimization result returned by `sceua-core`.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizeResult {
    /// Best parameter vector found.
    pub x: Vec<f64>,
    /// Objective value at `x`.
    pub fun: f64,
    /// Number of completed iterations.
    pub nit: usize,
    /// Total number of objective evaluations performed.
    pub nfev: usize,
    /// Human-readable termination message.
    pub message: String,
    /// `true` when `fun.is_finite()`.
    pub success: bool,
    /// Row-major `(n_recorded, n_dim)` history of evaluated parameter vectors.
    pub xv: Vec<f64>,
    /// History of objective values corresponding to `xv`.
    pub funv: Vec<f64>,
    /// Number of parameter dimensions.
    pub n_dim: usize,
}
