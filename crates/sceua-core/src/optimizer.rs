//! Top-level SCE-UA optimization loops for pointwise and batch evaluators.

use crate::cce;
use crate::cce::CceParams;
use crate::config::{Bounds, HistoryMode, MinimizeOptions, OptimizeResult, ValidatedConfig};
use crate::error::{MinimizeError, SceuaError};
use crate::eval;
use crate::eval::{AbortSignal, BatchEvaluator, EvalFailure, PointEvaluator};
use crate::lhs;
use crate::order;
use crate::pca;
use crate::progress;
use crate::progress::Progress;
use crate::rng::StreamRng;

/// Runs SCE-UA optimization with a pointwise objective evaluator.
///
/// Runs serially on the calling thread when `options.max_workers == 1`, or
/// across a dedicated Rayon pool of `options.max_workers` threads when `max_workers > 1`.
///
/// # Errors
///
/// Returns `MinimizeError::Config` on invalid bounds, `x0`, or options;
/// `MinimizeError::Callback` when the objective fails; or `MinimizeError::Aborted` when
/// `abort` is triggered.
pub fn minimize_pointwise<Ev, E>(
    evaluator: &Ev,
    bounds: &Bounds,
    x0: Option<&[f64]>,
    options: &MinimizeOptions,
    abort: Option<&AbortSignal>,
) -> Result<OptimizeResult, MinimizeError<E>>
where
    Ev: PointEvaluator<E>,
    E: Send,
{
    let cfg = ValidatedConfig::try_from_options(bounds, options)?;
    let n_dim = bounds.dim();
    let mut rng = StreamRng::from_seed(cfg.seed);
    let mut pop_x = build_initial_population(bounds, cfg.n_pop, x0, &mut rng)?;

    let pool = if cfg.max_workers > 1 {
        let built = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.max_workers)
            .build()
            .map_err(|err| SceuaError::ThreadPool {
                workers: cfg.max_workers,
                message: err.to_string(),
            })?;
        Some(built)
    } else {
        None
    };

    let mut pop_f =
        eval_initial_pointwise(evaluator, &pop_x, cfg.n_pop, n_dim, pool.as_ref(), abort)
            .map_err(map_eval_failure)?;

    let mut history = History::new(cfg.history_mode, cfg.n_pop, n_dim);
    history.extend(&pop_x, &pop_f);

    cce::sort_rows_in_place(&mut pop_x, &mut pop_f, n_dim);
    let mut best_x = pop_x[0..n_dim].to_vec();
    let mut best_f = pop_f[0];
    let mut prog = Progress::start(&pop_f);

    let cce_params = CceParams {
        bounds,
        theta: bounds.smoothing_theta(),
        alpha: cfg.alpha,
        beta: cfg.beta,
    };

    let mut iters = 0usize;
    let mut message = "Maximum iterations reached".to_owned();

    while history.nfev < cfg.max_evals
        && iters < cfg.max_iter
        && prog.stalled() < cfg.max_tolerant_iter
    {
        if let Some(sig) = abort {
            if sig.is_aborted() {
                return Err(MinimizeError::Aborted);
            }
        }

        let mut streams = rng.spawn_streams(cfg.n_complexes);
        let (iter_x, iter_f) = cce::evolve_iteration_pointwise(
            evaluator,
            &mut pop_x,
            &mut pop_f,
            cfg.n_complexes,
            cce_params,
            &mut streams,
            pool.as_ref(),
            abort,
        )
        .map_err(map_eval_failure)?;
        history.extend(&iter_x, &iter_f);

        cce::sort_rows_in_place(&mut pop_x, &mut pop_f, n_dim);

        if iters.is_multiple_of(cfg.pca_freq) {
            if let Some(plan) = pca::plan_recovery(&pop_x, cfg.n_pop, bounds, cfg.pca_tol, &mut rng)
            {
                let (pca_x, pca_f) = pca::apply_pointwise(
                    evaluator,
                    &mut pop_x,
                    &mut pop_f,
                    plan,
                    n_dim,
                    pool.as_ref(),
                    abort,
                )
                .map_err(map_eval_failure)?;
                history.extend(&pca_x, &pca_f);
                cce::sort_rows_in_place(&mut pop_x, &mut pop_f, n_dim);
            }
        }

        if order::improves(pop_f[0], best_f) {
            best_x.copy_from_slice(&pop_x[0..n_dim]);
            best_f = pop_f[0];
        }

        prog.update(&pop_f);
        iters += 1;

        if progress::parameters_converged(&pop_x, cfg.n_pop, bounds, cfg.x_tolerance) {
            message = format!(
                "Parameter convergence (every range < {} of its bounds)",
                cfg.x_tolerance
            );
            break;
        }
    }

    Ok(finalize_result(
        best_x, best_f, iters, &cfg, &prog, history, message, n_dim,
    ))
}

/// Runs SCE-UA optimization with a batch objective evaluator (vectorized Python callables,
/// native C batch callbacks, or external `workers` map callables).
///
/// # Errors
///
/// Returns `MinimizeError::Config` on invalid bounds, `x0`, or options;
/// `MinimizeError::Callback` when the objective fails; or `MinimizeError::Aborted` when
/// `abort` is triggered.
pub fn minimize_batch<Ev, E>(
    evaluator: &Ev,
    bounds: &Bounds,
    x0: Option<&[f64]>,
    options: &MinimizeOptions,
    abort: Option<&AbortSignal>,
) -> Result<OptimizeResult, MinimizeError<E>>
where
    Ev: BatchEvaluator<E>,
{
    let cfg = ValidatedConfig::try_from_options(bounds, options)?;
    let n_dim = bounds.dim();
    let mut rng = StreamRng::from_seed(cfg.seed);
    let mut pop_x = build_initial_population(bounds, cfg.n_pop, x0, &mut rng)?;

    if let Some(sig) = abort {
        if sig.is_aborted() {
            return Err(MinimizeError::Aborted);
        }
    }
    let mut pop_f = evaluator
        .eval_batch(&pop_x, cfg.n_pop, n_dim)
        .map_err(map_eval_failure)?;

    let mut history = History::new(cfg.history_mode, cfg.n_pop, n_dim);
    history.extend(&pop_x, &pop_f);

    cce::sort_rows_in_place(&mut pop_x, &mut pop_f, n_dim);
    let mut best_x = pop_x[0..n_dim].to_vec();
    let mut best_f = pop_f[0];
    let mut prog = Progress::start(&pop_f);

    let cce_params = CceParams {
        bounds,
        theta: bounds.smoothing_theta(),
        alpha: cfg.alpha,
        beta: cfg.beta,
    };

    let mut iters = 0usize;
    let mut message = "Maximum iterations reached".to_owned();

    while history.nfev < cfg.max_evals
        && iters < cfg.max_iter
        && prog.stalled() < cfg.max_tolerant_iter
    {
        if let Some(sig) = abort {
            if sig.is_aborted() {
                return Err(MinimizeError::Aborted);
            }
        }

        let mut streams = rng.spawn_streams(cfg.n_complexes);
        let (iter_x, iter_f) = cce::evolve_iteration_batch(
            evaluator,
            &mut pop_x,
            &mut pop_f,
            cfg.n_complexes,
            cce_params,
            &mut streams,
            abort,
        )
        .map_err(map_eval_failure)?;
        history.extend(&iter_x, &iter_f);

        cce::sort_rows_in_place(&mut pop_x, &mut pop_f, n_dim);

        if iters.is_multiple_of(cfg.pca_freq) {
            if let Some(plan) = pca::plan_recovery(&pop_x, cfg.n_pop, bounds, cfg.pca_tol, &mut rng)
            {
                let (pca_x, pca_f) =
                    pca::apply_batch(evaluator, &mut pop_x, &mut pop_f, plan, n_dim, abort)
                        .map_err(map_eval_failure)?;
                history.extend(&pca_x, &pca_f);
                cce::sort_rows_in_place(&mut pop_x, &mut pop_f, n_dim);
            }
        }

        if order::improves(pop_f[0], best_f) {
            best_x.copy_from_slice(&pop_x[0..n_dim]);
            best_f = pop_f[0];
        }

        prog.update(&pop_f);
        iters += 1;

        if progress::parameters_converged(&pop_x, cfg.n_pop, bounds, cfg.x_tolerance) {
            message = format!(
                "Parameter convergence (every range < {} of its bounds)",
                cfg.x_tolerance
            );
            break;
        }
    }

    Ok(finalize_result(
        best_x, best_f, iters, &cfg, &prog, history, message, n_dim,
    ))
}

struct History {
    mode: HistoryMode,
    xv: Vec<f64>,
    funv: Vec<f64>,
    nfev: usize,
}

impl History {
    fn new(mode: HistoryMode, init_pop: usize, n_dim: usize) -> Self {
        let (xv, funv) = match mode {
            HistoryMode::Record => (
                Vec::with_capacity(init_pop * n_dim),
                Vec::with_capacity(init_pop),
            ),
            HistoryMode::Omit => (Vec::new(), Vec::new()),
        };
        Self {
            mode,
            xv,
            funv,
            nfev: 0,
        }
    }

    fn extend(&mut self, points: &[f64], values: &[f64]) {
        self.nfev += values.len();
        if self.mode == HistoryMode::Record {
            self.xv.extend_from_slice(points);
            self.funv.extend_from_slice(values);
        }
    }
}

fn build_initial_population(
    bounds: &Bounds,
    n_pop: usize,
    x0: Option<&[f64]>,
    rng: &mut StreamRng,
) -> Result<Vec<f64>, SceuaError> {
    let n_dim = bounds.dim();
    let lo = bounds.lower();
    let up = bounds.upper();

    let mut pop = Vec::with_capacity(n_pop * n_dim);
    let mut n_provided = 0usize;

    if let Some(init) = x0 {
        if init.len() % n_dim != 0 {
            return Err(SceuaError::InvalidX0(format!(
                "x0 length {} is not a multiple of n_dim {n_dim}",
                init.len()
            )));
        }
        let rows = init.len() / n_dim;
        for row in 0..rows {
            let base = row * n_dim;
            for dim in 0..n_dim {
                let v = init[base + dim];
                if !v.is_finite() {
                    return Err(SceuaError::InvalidX0(format!(
                        "x0 contains non-finite value at row {row}, dim {dim}"
                    )));
                }
                if v < lo[dim] || v > up[dim] {
                    return Err(SceuaError::InvalidX0(format!(
                        "x0 value {v} at row {row}, dim {dim} lies outside [{}, {}]",
                        lo[dim], up[dim]
                    )));
                }
            }
        }
        n_provided = rows.min(n_pop);
        pop.extend_from_slice(&init[..n_provided * n_dim]);
    }

    let remaining = n_pop - n_provided;
    if remaining > 0 {
        let sampled = lhs::sample(lo, up, remaining, rng);
        pop.extend_from_slice(&sampled);
    }

    Ok(pop)
}

fn eval_initial_pointwise<Ev, E>(
    evaluator: &Ev,
    pop_x: &[f64],
    n_pop: usize,
    n_dim: usize,
    pool: Option<&rayon::ThreadPool>,
    abort: Option<&AbortSignal>,
) -> Result<Vec<f64>, EvalFailure<E>>
where
    Ev: PointEvaluator<E>,
    E: Send,
{
    match pool {
        Some(thread_pool) => {
            use rayon::prelude::{IntoParallelIterator, ParallelIterator};

            let results: Vec<Result<f64, EvalFailure<E>>> = thread_pool.install(|| {
                (0..n_pop)
                    .into_par_iter()
                    .map(|i| evaluator.eval_point(&pop_x[i * n_dim..(i + 1) * n_dim]))
                    .collect()
            });
            eval::collect_parallel(results)
        }
        None => {
            let mut vals = Vec::with_capacity(n_pop);
            for i in 0..n_pop {
                if let Some(sig) = abort {
                    if sig.is_aborted() {
                        return Err(EvalFailure::Aborted);
                    }
                }
                vals.push(evaluator.eval_point(&pop_x[i * n_dim..(i + 1) * n_dim])?);
            }
            Ok(vals)
        }
    }
}

fn map_eval_failure<E>(failure: EvalFailure<E>) -> MinimizeError<E> {
    match failure {
        EvalFailure::Callback(err) => MinimizeError::Callback(err),
        EvalFailure::Aborted => MinimizeError::Aborted,
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_result(
    best_x: Vec<f64>,
    best_f: f64,
    iters: usize,
    cfg: &ValidatedConfig,
    prog: &Progress,
    history: History,
    mut message: String,
    n_dim: usize,
) -> OptimizeResult {
    let n_evals = history.nfev;
    if n_evals >= cfg.max_evals {
        message = format!("Maximum function evaluations reached ({})", cfg.max_evals);
    } else if prog.stalled() >= cfg.max_tolerant_iter {
        message = format!(
            "No progress of the best value or the median for {} iterations",
            cfg.max_tolerant_iter
        );
    }

    let success = best_f.is_finite();
    if !success {
        if best_f.is_nan() {
            message = format!("Objective returned NaN at all {n_evals} evaluated points");
        } else {
            message = format!(
                "Objective returned non-finite value ({best_f}) at best point after {n_evals} evaluations"
            );
        }
    }

    OptimizeResult {
        x: best_x,
        fun: best_f,
        nit: iters,
        nfev: n_evals,
        message,
        success,
        xv: history.xv,
        funv: history.funv,
        n_dim,
    }
}
