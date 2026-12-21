//! Integration and numerical contract tests for `sceua-core`.

use std::cmp::Ordering;
use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::time::{Duration, Instant};

use sceua_core::cce;
use sceua_core::cce::{CceParams, ComplexRole};
use sceua_core::config::{Bounds, HistoryMode, MinimizeOptions};
use sceua_core::eigen;
use sceua_core::error::{MinimizeError, SceuaError};
use sceua_core::eval::{
    AbortSignal, BatchEvaluator, ClosureEvaluator, EvalFailure, PointEvaluator,
};
use sceua_core::lhs;
use sceua_core::optimizer;
use sceua_core::order;
use sceua_core::pca;
use sceua_core::pca::PcaPlan;
use sceua_core::progress;
use sceua_core::progress::Progress;
use sceua_core::rng::{Seed, StreamRng};

struct FnBatch<F>(F);

impl<F> BatchEvaluator<Infallible> for FnBatch<F>
where
    F: Fn(&[f64]) -> f64,
{
    fn eval_batch(
        &self,
        points: &[f64],
        n_points: usize,
        n_dim: usize,
    ) -> Result<Vec<f64>, EvalFailure<Infallible>> {
        let mut out = Vec::with_capacity(n_points);
        for row in 0..n_points {
            out.push((self.0)(&points[row * n_dim..(row + 1) * n_dim]));
        }
        Ok(out)
    }
}

#[test]
fn lhs_occupies_every_stratum_and_scrambles_within_strata() {
    let n = 64usize;
    let lo = [-10.0, 0.0, 100.0];
    let up = [10.0, 1.0, 1000.0];
    let mut rng = StreamRng::from_seed(Seed::U64(42));
    let samples = lhs::sample(&lo, &up, n, &mut rng);
    assert!(
        samples.len() == n * lo.len(),
        "LHS output must have n_samples * n_dim entries"
    );

    for dim in 0..lo.len() {
        let mut occupied = vec![false; n];
        let mut offsets = Vec::with_capacity(n);
        let span = up[dim] - lo[dim];
        for row in 0..n {
            let v = samples[row * lo.len() + dim];
            assert!(
                v >= lo[dim] && v <= up[dim],
                "LHS sample must remain inside parameter bounds"
            );
            let unit = (v - lo[dim]) / span;
            let scaled = unit * (n as f64);
            let stratum = (scaled.floor() as usize).min(n - 1);
            occupied[stratum] = true;
            offsets.push(scaled - (stratum as f64));
        }
        assert!(
            occupied.iter().all(|&seen| seen),
            "every LHS stratum must be occupied exactly once"
        );
        // Centered LHS places every point at offset 0.5; scrambled LHS must vary across (0, 1).
        let max_dev_from_center = offsets
            .iter()
            .map(|&off| (off - 0.5).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_dev_from_center > 0.3,
            "scrambled LHS offsets must jitter across each stratum"
        );
    }
}

#[test]
fn eigen_handles_residual_repeated_degenerate_and_sign_convention() {
    let cov = [3.0, 2.0, 2.0, 3.0];
    let eig = eigen::smallest_eigenvector(&cov, 2).expect("2x2 positive definite matrix succeeds");
    assert!(
        (eig.min_eigenvalue - 1.0).abs() < 1e-12,
        "smallest eigenvalue of [[3,2],[2,3]] must equal 1"
    );
    assert!(
        (eig.max_eigenvalue - 5.0).abs() < 1e-12,
        "largest eigenvalue of [[3,2],[2,3]] must equal 5"
    );
    let v0 = eig.direction[0];
    let v1 = eig.direction[1];
    let norm = (v0 * v0 + v1 * v1).sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-12,
        "eigenvector must have unit norm"
    );
    assert!(
        (3.0 * v0 + 2.0 * v1 - eig.min_eigenvalue * v0).abs() < 1e-12,
        "first residual component must vanish"
    );
    assert!(
        (2.0 * v0 + 3.0 * v1 - eig.min_eigenvalue * v1).abs() < 1e-12,
        "second residual component must vanish"
    );
    let pivot = if v0.abs() >= v1.abs() { v0 } else { v1 };
    assert!(
        pivot >= 0.0,
        "largest-magnitude eigenvector component must be non-negative"
    );

    let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let eig_eye = eigen::smallest_eigenvector(&eye, 3).expect("identity matrix succeeds");
    assert!(
        (eig_eye.min_eigenvalue - 1.0).abs() < 1e-12
            && (eig_eye.max_eigenvalue - 1.0).abs() < 1e-12,
        "identity matrix has repeated eigenvalues equal to 1"
    );

    assert!(
        eigen::smallest_eigenvector(&[0.0; 4], 2).is_none(),
        "zero covariance must skip PCA recovery"
    );
    assert!(
        eigen::smallest_eigenvector(&[1.0, f64::NAN, f64::NAN, 1.0], 2).is_none(),
        "non-finite covariance must skip PCA recovery"
    );
}

#[test]
fn nan_and_infinity_total_ordering_ranks_all_nans_worst() {
    let pos_nan = f64::NAN;
    let neg_nan = -f64::NAN;
    let inf_minus_inf = f64::INFINITY - f64::INFINITY;
    let zero_times_inf = 0.0 * f64::INFINITY;

    let mut vals = vec![
        pos_nan,
        f64::INFINITY,
        1.0,
        neg_nan,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        inf_minus_inf,
        zero_times_inf,
        -2.5,
    ];
    vals.sort_by(|&a, &b| order::compare_values(a, b));

    assert!(vals[0] == f64::NEG_INFINITY, "-inf must rank first");
    assert!(vals[1] == -2.5, "negative finite must follow -inf");
    assert!(
        vals[2] == 0.0 && vals[3] == 0.0,
        "zeros must follow negatives"
    );
    assert!(vals[4] == 1.0, "positive finite must follow zeros");
    assert!(vals[5] == f64::INFINITY, "+inf must precede all NaNs");
    for &tail in &vals[6..] {
        assert!(tail.is_nan(), "all NaN bit patterns must sort to the end");
    }
    assert!(
        order::compare_values(-0.0, 0.0) == Ordering::Equal,
        "-0.0 and +0.0 must compare equal"
    );
    assert!(
        order::compare_values(neg_nan, pos_nan) == Ordering::Equal,
        "all NaN payloads must compare equal"
    );
    assert!(
        order::improves(1e300, neg_nan),
        "any finite value must improve over -NaN"
    );
    assert!(
        !order::improves(neg_nan, f64::INFINITY),
        "-NaN must not improve over +inf"
    );
}

#[test]
fn progress_tracks_median_nan_and_float_limits() {
    let mut pop: Vec<f64> = (0..20).map(|i| 1.0 + (i as f64) / 19.0).collect();
    let mut prog = Progress::start(&pop);
    for _ in 0..5 {
        for v in &mut pop[1..] {
            *v -= 0.01;
        }
        prog.update(&pop);
    }
    assert!(
        prog.stalled() == 0,
        "steady median progress must reset stalled counter"
    );

    let low: Vec<f64> = (0..20).map(|i| 1.0 + (i as f64) / 19.0).collect();
    let mut high: Vec<f64> = low.iter().map(|&v| v + 0.1).collect();
    high[0] = low[0];
    let mut prog_rebound = Progress::start(&low);
    for step in [&high, &low, &high, &low] {
        prog_rebound.update(step);
    }
    assert!(
        prog_rebound.stalled() == 4,
        "rebounding median without beating record must stall"
    );

    let central = [-1.5e308, -1.2e308, -1.0e308, -1.0e308, 1.0e308, 1.2e308];
    let mut prog_extreme = Progress::start(&central);
    let improved = [-1.5e308, -1.2e308, -1.05e308, -1.05e308, 1.0e308, 1.2e308];
    prog_extreme.update(&improved);
    assert!(
        prog_extreme.stalled() == 0,
        "extreme finite median gain must register without overflow"
    );
}

#[test]
fn parameter_convergence_checks_every_bound_scaled_range() {
    let bounds = Bounds::try_new(&[
        (0.0, 1.0),
        (0.0, 10.0),
        (0.0, 100.0),
        (0.0, 1e3),
        (0.0, 1e4),
    ])
    .unwrap();
    let mut pop = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.6e-4, 0.6e-3, 0.6e-2, 0.6e-1, 0.6];
    assert!(
        progress::parameters_converged(&pop, 2, &bounds, 1e-4),
        "all parameters below 1e-4 of span must converge"
    );
    pop[7] = 2e-4 * 100.0;
    assert!(
        !progress::parameters_converged(&pop, 2, &bounds, 1e-4),
        "one wide parameter must prevent parameter convergence"
    );
    assert!(
        !progress::parameters_converged(&pop, 2, &bounds, 0.0),
        "x_tolerance == 0.0 must disable parameter convergence"
    );
}

#[test]
fn cce_replaces_nan_worst_with_finite_reflection_or_contraction() {
    let bounds = Bounds::try_new(&[(0.0, 1.0)]).unwrap();
    let params = CceParams {
        bounds: &bounds,
        theta: bounds.smoothing_theta(),
        alpha: 1.0,
        beta: 0.5,
    };

    // The reflection lands at 0.18, a finite value.
    let eval_refl = ClosureEvaluator::new(
        |x: &[f64]| Ok::<f64, Infallible>(if x[0] < 0.3 { x[0] } else { f64::NAN }),
        None,
    );
    let mut rng = StreamRng::from_seed(Seed::U64(0));
    let out = cce::evolve_complex_pointwise(
        &eval_refl,
        vec![0.5, 0.9],
        vec![f64::NAN, f64::NAN],
        &[0.5],
        ComplexRole::Leader,
        params,
        &mut rng,
    )
    .unwrap();
    assert!(
        (out.owned_f[0] - 0.18).abs() < 1e-12,
        "finite reflection must replace NaN worst"
    );

    // The reflection is NaN, and the contraction lands at 0.66, a finite value.
    let eval_cont = ClosureEvaluator::new(
        |x: &[f64]| {
            Ok::<f64, Infallible>(if x[0] > 0.6 && x[0] < 0.7 {
                x[0]
            } else {
                f64::NAN
            })
        },
        None,
    );
    let out_c = cce::evolve_complex_pointwise(
        &eval_cont,
        vec![0.5, 0.9],
        vec![f64::NAN, f64::NAN],
        &[0.5],
        ComplexRole::Leader,
        params,
        &mut rng,
    )
    .unwrap();
    assert!(
        (out_c.owned_f[0] - 0.66).abs() < 1e-12,
        "finite contraction must replace NaN worst"
    );
}

#[test]
fn pca_recovery_moves_collinear_points_and_ignores_units() {
    let bounds = Bounds::try_new(&[(0.0, 1.0), (0.0, 1.0)]).unwrap();
    let mut rng = StreamRng::from_seed(Seed::U64(0));
    let n_pop = 20usize;
    let mut pop_x = Vec::with_capacity(n_pop * 2);
    for i in 0..n_pop {
        let t = (i as f64) / ((n_pop - 1) as f64);
        pop_x.push(t);
        pop_x.push(0.5 * t);
    }
    let plan = pca::plan_recovery(&pop_x, n_pop, &bounds, 1e-3, &mut rng)
        .expect("collinear population must trigger PCA recovery");
    assert!(
        plan.indices.iter().all(|&idx| idx >= 1),
        "PCA recovery must never move index 0"
    );

    // Wide mixed-scale bounds with uniform spread must not trigger PCA recovery (L-03).
    let mixed_bounds = Bounds::try_new(&[
        (1.0, 1500.0),
        (0.0, 1.99),
        (0.01, 0.99),
        (0.01, 0.14),
        (0.14, 0.99),
    ])
    .unwrap();
    let uniform = lhs::sample(mixed_bounds.lower(), mixed_bounds.upper(), 100, &mut rng);
    assert!(
        pca::plan_recovery(&uniform, 100, &mixed_bounds, 1e-3, &mut rng).is_none(),
        "well-spread mixed-scale population must not trigger PCA recovery"
    );
}

#[test]
fn pca_recovery_evaluates_moved_points() {
    let bounds = Bounds::try_new(&[(0.0, 1.0), (0.0, 1.0)]).unwrap();
    let sum = |x: &[f64]| x.iter().sum::<f64>();
    let n_pop = 20usize;
    let start_x: Vec<f64> = (0..n_pop)
        .flat_map(|i| {
            let t = (i as f64) / ((n_pop - 1) as f64);
            [t, 0.5 * t]
        })
        .collect();
    let start_f: Vec<f64> = start_x.chunks(2).map(sum).collect();

    for batch in [false, true] {
        let mut rng = StreamRng::from_seed(Seed::U64(0));
        let plan = pca::plan_recovery(&start_x, n_pop, &bounds, 1e-3, &mut rng)
            .expect("collinear population must trigger PCA recovery");
        let (mut pop_x, mut pop_f) = (start_x.clone(), start_f.clone());
        if batch {
            pca::apply_batch(&FnBatch(sum), &mut pop_x, &mut pop_f, plan, 2, None).unwrap();
        } else {
            let evaluator = ClosureEvaluator::new(|x: &[f64]| Ok::<f64, Infallible>(sum(x)), None);
            pca::apply_pointwise(&evaluator, &mut pop_x, &mut pop_f, plan, 2, None, None).unwrap();
        }
        assert_ne!(pop_x, start_x, "recovery must move points");
        let expected: Vec<f64> = pop_x.chunks(2).map(sum).collect();
        assert_eq!(
            pop_f, expected,
            "a moved point must compete with the value of its new position"
        );
    }
}

#[test]
fn all_nan_and_all_pos_inf_report_failure() {
    let bounds = Bounds::try_new(&[(0.0, 1.0), (0.0, 1.0)]).unwrap();
    let opts = MinimizeOptions {
        n_complexes: Some(2),
        n_points_complex: Some(3),
        max_iter: 3,
        seed: Seed::U64(0),
        ..MinimizeOptions::default()
    };

    let eval_nan = ClosureEvaluator::new(|_: &[f64]| Ok::<f64, Infallible>(f64::NAN), None);
    let res_nan = optimizer::minimize_pointwise(&eval_nan, &bounds, None, &opts, None).unwrap();
    assert!(!res_nan.success, "all-NaN run must set success = false");
    assert!(
        res_nan.message.contains("NaN"),
        "all-NaN message must mention NaN"
    );

    let eval_inf = ClosureEvaluator::new(|_: &[f64]| Ok::<f64, Infallible>(f64::INFINITY), None);
    let res_inf = optimizer::minimize_pointwise(&eval_inf, &bounds, None, &opts, None).unwrap();
    assert!(!res_inf.success, "all-+inf run must set success = false");
    assert!(
        res_inf.message.contains("non-finite"),
        "all-+inf message must explain non-finite best value"
    );
}

#[test]
fn deterministic_parity_across_serial_parallel_and_batch_modes() {
    let bounds = Bounds::try_new(&[(-5.0, 5.0); 5]).unwrap();
    let sphere = |x: &[f64]| -> f64 { x.iter().map(|&v| (v - 0.3).powi(2)).sum() };

    let opts_1t = MinimizeOptions {
        seed: Seed::U64(7),
        max_workers: 1,
        max_evals: 2_500,
        ..MinimizeOptions::default()
    };
    let opts_4t = MinimizeOptions {
        max_workers: 4,
        ..opts_1t.clone()
    };

    let eval = ClosureEvaluator::new(|x: &[f64]| Ok::<f64, Infallible>(sphere(x)), None);
    let r1 = optimizer::minimize_pointwise(&eval, &bounds, None, &opts_1t, None).unwrap();
    let r4 = optimizer::minimize_pointwise(&eval, &bounds, None, &opts_4t, None).unwrap();
    let rb = optimizer::minimize_batch(&FnBatch(sphere), &bounds, None, &opts_1t, None).unwrap();

    assert!(
        r1 == r4,
        "serial and 4-thread runs with fixed seed must match bit-for-bit"
    );
    assert!(
        r1 == rb,
        "pointwise and batch runs with fixed seed must match bit-for-bit"
    );
    assert!(
        r1.success && r1.fun < 1e-2,
        "5D sphere must converge below 1e-2"
    );
    assert!(
        r1.funv.len() == r1.nfev && r1.xv.len() == r1.nfev * 5,
        "history lengths must equal nfev"
    );

    let opts_omit = MinimizeOptions {
        history_mode: HistoryMode::Omit,
        ..opts_1t
    };
    let ro = optimizer::minimize_pointwise(&eval, &bounds, None, &opts_omit, None).unwrap();
    assert!(
        ro.x == r1.x && ro.fun == r1.fun && ro.nfev == r1.nfev,
        "omitting history must not alter the optimization trajectory"
    );
    assert!(
        ro.xv.is_empty() && ro.funv.is_empty(),
        "HistoryMode::Omit must leave xv and funv empty"
    );
}

#[test]
fn analytic_optima_require_evolution_and_converge() {
    // 5D Rosenbrock: fails with max_iter = 0 (L-05) and converges when evolved.
    let rosenbrock = |x: &[f64]| -> f64 {
        let mut sum = 0.0;
        for i in 0..(x.len() - 1) {
            let a = x[i + 1] - x[i] * x[i];
            let b = 1.0 - x[i];
            sum += 100.0 * a * a + b * b;
        }
        sum
    };
    let bounds = Bounds::try_new(&[(-5.0, 5.0); 5]).unwrap();
    let eval = ClosureEvaluator::new(|x: &[f64]| Ok::<f64, Infallible>(rosenbrock(x)), None);

    // About half of all seeds reach 1e-2, so compare the best of ten (L-08).
    let best_of_ten_seeds = |max_iter: usize| {
        (0..10)
            .map(|seed| {
                let options = MinimizeOptions {
                    max_iter,
                    seed: Seed::U64(seed),
                    ..MinimizeOptions::default()
                };
                optimizer::minimize_pointwise(&eval, &bounds, None, &options, None)
                    .unwrap()
                    .fun
            })
            .fold(f64::INFINITY, f64::min)
    };
    let sampled = best_of_ten_seeds(0);
    assert!(
        sampled > 1.0,
        "initial samples alone must not solve 5D Rosenbrock (L-05), got {sampled}"
    );
    let evolved = best_of_ten_seeds(MinimizeOptions::default().max_iter);
    assert!(
        evolved < 1e-2,
        "evolved 5D Rosenbrock must reach < 1e-2, got {evolved}"
    );

    let bounds_1d = Bounds::try_new(&[(-2.0, 2.0)]).unwrap();
    let eval_1d = ClosureEvaluator::new(
        |x: &[f64]| Ok::<f64, Infallible>((x[0] - 0.3).powi(2)),
        None,
    );
    let r_1d = optimizer::minimize_pointwise(
        &eval_1d,
        &bounds_1d,
        None,
        &MinimizeOptions {
            seed: Seed::U64(42),
            ..MinimizeOptions::default()
        },
        None,
    )
    .unwrap();
    assert!(
        r_1d.success && r_1d.fun < 1e-8,
        "1D quadratic must converge below 1e-8"
    );
}

#[test]
fn abort_signal_stops_cooperatively() {
    let bounds = Bounds::try_new(&[(-5.0, 5.0); 3]).unwrap();
    let signal = AbortSignal::new();
    let counter = AtomicUsize::new(0);
    let eval = ClosureEvaluator::new(
        |x: &[f64]| {
            if counter.fetch_add(1, AtomicOrdering::Relaxed) >= 5 {
                signal.abort();
            }
            Ok::<f64, Infallible>(x.iter().map(|v| v * v).sum())
        },
        Some(&signal),
    );
    let res = optimizer::minimize_pointwise(
        &eval,
        &bounds,
        None,
        &MinimizeOptions {
            max_workers: 2,
            ..MinimizeOptions::default()
        },
        Some(&signal),
    );
    assert!(
        matches!(res, Err(MinimizeError::Aborted)),
        "abort signal must terminate optimization with MinimizeError::Aborted"
    );
}

/// Fails every point below 0.3 and holds the others until that failure cancels the run.
struct FailsAfterLowerIndexWaits<'a>(&'a AbortSignal);

impl PointEvaluator<&'static str> for FailsAfterLowerIndexWaits<'_> {
    fn eval_point(&self, x: &[f64]) -> Result<f64, EvalFailure<&'static str>> {
        if x[0] < 0.3 {
            self.0.abort();
            return Err(EvalFailure::Callback("model failed"));
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while !self.0.is_aborted() && Instant::now() < deadline {
            std::thread::yield_now();
        }
        Err(EvalFailure::Aborted)
    }
}

#[test]
fn parallel_callback_error_outranks_the_cancellations_it_causes() {
    let bounds = Bounds::try_new(&[(0.0, 1.0)]).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();

    let signal = AbortSignal::new();
    let initial = optimizer::minimize_pointwise(
        &FailsAfterLowerIndexWaits(&signal),
        &bounds,
        Some(&[0.5, 0.2]),
        &MinimizeOptions {
            n_complexes: Some(2),
            n_points_complex: Some(1),
            max_workers: 2,
            ..MinimizeOptions::default()
        },
        Some(&signal),
    );
    assert!(
        matches!(initial, Err(MinimizeError::Callback("model failed"))),
        "initial sample must report the callback error"
    );

    // Complexes 1 and 2 reflect through the best point to 0.4 and 0.2.
    let signal = AbortSignal::new();
    let params = CceParams {
        bounds: &bounds,
        theta: 0.0,
        alpha: 1.0,
        beta: 0.5,
    };
    let evolved = cce::evolve_iteration_pointwise(
        &FailsAfterLowerIndexWaits(&signal),
        &mut [0.5, 0.6, 0.8],
        &mut [0.0, 0.1, 0.3],
        3,
        params,
        &mut StreamRng::from_seed(Seed::U64(0)).spawn_streams(3),
        Some(&pool),
        Some(&signal),
    );
    assert!(
        matches!(evolved, Err(EvalFailure::Callback("model failed"))),
        "complex evolution must report the callback error"
    );

    let signal = AbortSignal::new();
    let recovered = pca::apply_pointwise(
        &FailsAfterLowerIndexWaits(&signal),
        &mut [0.5, 0.6, 0.8],
        &mut [0.0, 0.1, 0.3],
        PcaPlan {
            indices: vec![1, 2],
            candidates: vec![0.4, 0.2],
        },
        1,
        Some(&pool),
        Some(&signal),
    );
    assert!(
        matches!(recovered, Err(EvalFailure::Callback("model failed"))),
        "PCA recovery must report the callback error"
    );
}

#[test]
fn validation_rejects_bad_bounds_x0_and_options_before_evaluating() {
    assert!(
        matches!(Bounds::try_new(&[]), Err(SceuaError::EmptyBounds)),
        "empty bounds must fail"
    );
    assert!(
        matches!(
            Bounds::try_new(&[(1.0, 1.0)]),
            Err(SceuaError::InvalidBound { .. })
        ),
        "equal lower and upper bounds must fail"
    );
    assert!(
        matches!(
            Bounds::try_new(&[(0.0, f64::INFINITY)]),
            Err(SceuaError::InvalidBound { .. })
        ),
        "infinite bound must fail"
    );
    assert!(
        matches!(
            Bounds::try_new(&[(-1e308, 1e308)]),
            Err(SceuaError::InvalidBound { .. })
        ),
        "overflowing bound span must fail"
    );

    let bounds = Bounds::try_new(&[(0.0, 1.0), (0.0, 1.0)]).unwrap();
    let calls = AtomicUsize::new(0);
    let eval = ClosureEvaluator::new(
        |x: &[f64]| {
            calls.fetch_add(1, AtomicOrdering::Relaxed);
            Ok::<f64, Infallible>(x[0] + x[1])
        },
        None,
    );

    let res_nan_x0 = optimizer::minimize_pointwise(
        &eval,
        &bounds,
        Some(&[0.5, f64::NAN]),
        &MinimizeOptions::default(),
        None,
    );
    assert!(
        matches!(
            res_nan_x0,
            Err(MinimizeError::Config(SceuaError::InvalidX0(_)))
        ),
        "NaN in x0 must return InvalidX0"
    );

    let res_oob_x0 = optimizer::minimize_pointwise(
        &eval,
        &bounds,
        Some(&[0.5, 1.5]),
        &MinimizeOptions::default(),
        None,
    );
    assert!(
        matches!(
            res_oob_x0,
            Err(MinimizeError::Config(SceuaError::InvalidX0(_)))
        ),
        "out-of-bounds x0 must return InvalidX0"
    );

    for bad_opts in [
        MinimizeOptions {
            max_workers: 0,
            ..MinimizeOptions::default()
        },
        MinimizeOptions {
            pca_freq: 0,
            ..MinimizeOptions::default()
        },
        MinimizeOptions {
            max_tolerant_iter: 0,
            ..MinimizeOptions::default()
        },
        MinimizeOptions {
            x_tolerance: -1e-4,
            ..MinimizeOptions::default()
        },
        MinimizeOptions {
            max_evals: 5,
            ..MinimizeOptions::default()
        },
    ] {
        let res = optimizer::minimize_pointwise(&eval, &bounds, None, &bad_opts, None);
        assert!(
            matches!(
                res,
                Err(MinimizeError::Config(SceuaError::InvalidOption { .. }))
            ),
            "invalid option must return InvalidOption"
        );
    }

    assert!(
        calls.load(AtomicOrdering::Relaxed) == 0,
        "validation failures must occur before any objective evaluation"
    );
}

#[test]
fn spawn_streams_keeps_parent_disjoint_from_all_children() {
    let mut parent = StreamRng::from_seed(Seed::U64(123));
    let mut children = parent.spawn_streams(5);
    let parent_first = parent.next_u64();
    for child in &mut children {
        assert!(
            child.next_u64() != parent_first,
            "parent RNG stream must not reuse any child stream state"
        );
    }
}

#[test]
fn extreme_finite_bounds_with_zero_coefficients_stay_finite() {
    let bounds = Bounds::try_new(&[(1e308, 1.1e308)]).unwrap();
    let x0 = [1e308; 6];
    let eval = ClosureEvaluator::new(
        |x: &[f64]| {
            assert!(x[0].is_finite(), "evaluated coordinate must remain finite");
            Ok::<f64, Infallible>(x[0] - 1e308)
        },
        None,
    );
    let opts = MinimizeOptions {
        n_complexes: Some(2),
        n_points_complex: Some(3),
        alpha: 0.0,
        beta: 0.0,
        max_iter: 2,
        seed: Seed::U64(0),
        ..MinimizeOptions::default()
    };
    let res = optimizer::minimize_pointwise(&eval, &bounds, Some(&x0), &opts, None).unwrap();
    assert!(res.success, "extreme finite bounds run must succeed");
    assert!(
        res.xv.iter().all(|v| v.is_finite()),
        "all recorded coordinates must remain finite"
    );
}

#[test]
fn impossible_population_allocation_returns_invalid_option() {
    let bounds = Bounds::try_new(&[(0.0, 1.0)]).unwrap();
    let eval = ClosureEvaluator::new(|_: &[f64]| Ok::<f64, Infallible>(0.0), None);
    let opts = MinimizeOptions {
        n_complexes: Some(2),
        n_points_complex: Some(1usize << 61),
        max_evals: usize::MAX,
        ..MinimizeOptions::default()
    };
    let res = optimizer::minimize_pointwise(&eval, &bounds, None, &opts, None);
    assert!(
        matches!(
            res,
            Err(MinimizeError::Config(SceuaError::InvalidOption { .. }))
        ),
        "excessive population allocation must return InvalidOption"
    );
}
