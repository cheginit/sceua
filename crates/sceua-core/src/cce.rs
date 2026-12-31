//! Gather/scatter Competitive Complex Evolution (CCE; Duan et al., 1992) for pointwise and
//! batch paths.

use crate::config::Bounds;
use crate::eval;
use crate::eval::{AbortSignal, BatchEvaluator, EvalFailure, PointEvaluator};
use crate::order;
use crate::rng::StreamRng;

/// Whether a complex owns global slot 0 or borrows a snapshot of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplexRole {
    /// Complex 0 owns slot 0 (`[0, p, 2p, ...]`).
    Leader,
    /// Complex `k >= 1` owns `[k, k + p, ...]` and includes `best_snapshot` in its centroid
    /// and smoothing without mutating slot 0.
    Member,
}

/// Static parameters shared across all complexes in one iteration.
#[derive(Debug, Clone, Copy)]
pub struct CceParams<'a> {
    /// Validated parameter bounds.
    pub bounds: &'a Bounds,
    /// Smoothing factor toward the global best point.
    pub theta: f64,
    /// Reflection coefficient.
    pub alpha: f64,
    /// Contraction coefficient.
    pub beta: f64,
}

/// Result of evolving one complex: sorted owned points/values plus evaluation trace.
pub struct ComplexOutcome {
    /// Owned slots (`n_owned * n_dim`) sorted best-first.
    pub owned_x: Vec<f64>,
    /// Owned objective values (`n_owned`) sorted best-first.
    pub owned_f: Vec<f64>,
    /// Evaluated points (`trace_f.len() * n_dim`) in evaluation order.
    pub trace_x: Vec<f64>,
    /// Objective values corresponding to `trace_x`.
    pub trace_f: Vec<f64>,
}

/// Evolves one complex using pointwise evaluations.
///
/// # Errors
///
/// Propagates `EvalFailure::Callback` or `EvalFailure::Aborted` from `evaluator`.
pub fn evolve_complex_pointwise<Ev, E>(
    evaluator: &Ev,
    mut owned_x: Vec<f64>,
    mut owned_f: Vec<f64>,
    best_snapshot: &[f64],
    role: ComplexRole,
    params: CceParams<'_>,
    rng: &mut StreamRng,
) -> Result<ComplexOutcome, EvalFailure<E>>
where
    Ev: PointEvaluator<E>,
{
    let n_dim = params.bounds.dim();
    let n_owned = owned_f.len();
    if n_owned == 0 || (n_owned == 1 && role == ComplexRole::Leader) {
        return Ok(ComplexOutcome {
            owned_x,
            owned_f,
            trace_x: Vec::new(),
            trace_f: Vec::new(),
        });
    }

    let worst_offset = (n_owned - 1) * n_dim;
    let worst_x = &owned_x[worst_offset..worst_offset + n_dim];
    let worst_f = owned_f[n_owned - 1];
    let centroid = compute_centroid(&owned_x, n_owned, n_dim, best_snapshot, role, params.bounds);

    let mut trace_x = Vec::with_capacity(3 * n_dim);
    let mut trace_f = Vec::with_capacity(3);

    let reflection = compute_reflection(
        &centroid,
        worst_x,
        best_snapshot,
        params.alpha,
        params.theta,
        params.bounds,
    );
    let reflection_val = evaluator.eval_point(&reflection)?;
    trace_x.extend_from_slice(&reflection);
    trace_f.push(reflection_val);

    let (chosen_x, chosen_f) = if order::improves(reflection_val, worst_f) {
        (reflection, reflection_val)
    } else {
        let contraction = compute_contraction(
            &centroid,
            worst_x,
            best_snapshot,
            params.beta,
            params.theta,
            params.bounds,
        );
        let contraction_val = evaluator.eval_point(&contraction)?;
        trace_x.extend_from_slice(&contraction);
        trace_f.push(contraction_val);

        if order::improves(contraction_val, worst_f) {
            (contraction, contraction_val)
        } else {
            let random_pt = sample_random_point(params.bounds, rng);
            let random_val = evaluator.eval_point(&random_pt)?;
            trace_x.extend_from_slice(&random_pt);
            trace_f.push(random_val);
            (random_pt, random_val)
        }
    };

    owned_x[worst_offset..worst_offset + n_dim].copy_from_slice(&chosen_x);
    owned_f[n_owned - 1] = chosen_f;
    sort_rows_in_place(&mut owned_x, &mut owned_f, n_dim);

    Ok(ComplexOutcome {
        owned_x,
        owned_f,
        trace_x,
        trace_f,
    })
}

struct GatheredComplex {
    indices: Vec<usize>,
    owned_x: Vec<f64>,
    owned_f: Vec<f64>,
    role: ComplexRole,
}

/// Runs one CCE iteration over all complexes, in parallel when `pool` is `Some`.
///
/// Writes the owned slots back into `pop_x` and `pop_f`, and returns the merged
/// `(trace_x, trace_f)` in complex order.
///
/// # Errors
///
/// Propagates the first `EvalFailure::Callback` across complexes, or `EvalFailure::Aborted`
/// when none failed.
#[allow(clippy::too_many_arguments)]
pub fn evolve_iteration_pointwise<Ev, E>(
    evaluator: &Ev,
    pop_x: &mut [f64],
    pop_f: &mut [f64],
    n_complexes: usize,
    params: CceParams<'_>,
    streams: &mut [StreamRng],
    pool: Option<&rayon::ThreadPool>,
    abort: Option<&AbortSignal>,
) -> Result<(Vec<f64>, Vec<f64>), EvalFailure<E>>
where
    Ev: PointEvaluator<E>,
    E: Send,
{
    let n_dim = params.bounds.dim();
    let n_pop = pop_f.len();
    let best_snapshot: Vec<f64> = pop_x[0..n_dim].to_vec();

    let mut gathered: Vec<GatheredComplex> = Vec::with_capacity(n_complexes);
    for k in 0..n_complexes {
        let mut indices = Vec::new();
        let mut idx = k;
        while idx < n_pop {
            indices.push(idx);
            idx += n_complexes;
        }
        let mut owned_x = Vec::with_capacity(indices.len() * n_dim);
        let mut owned_f = Vec::with_capacity(indices.len());
        for &row in &indices {
            owned_x.extend_from_slice(&pop_x[row * n_dim..(row + 1) * n_dim]);
            owned_f.push(pop_f[row]);
        }
        let role = if k == 0 {
            ComplexRole::Leader
        } else {
            ComplexRole::Member
        };
        gathered.push(GatheredComplex {
            indices,
            owned_x,
            owned_f,
            role,
        });
    }

    let mut indices_only: Vec<Vec<usize>> = Vec::with_capacity(n_complexes);
    let ok_outcomes: Vec<ComplexOutcome> = match pool {
        Some(thread_pool) => {
            use rayon::prelude::{
                IndexedParallelIterator, IntoParallelIterator, IntoParallelRefMutIterator,
                ParallelIterator,
            };

            let mut jobs = Vec::with_capacity(n_complexes);
            for item in gathered {
                indices_only.push(item.indices);
                jobs.push((item.owned_x, item.owned_f, item.role));
            }

            let results = thread_pool.install(|| {
                jobs.into_par_iter()
                    .zip(streams.par_iter_mut())
                    .map(|((ox, of, role), rng)| {
                        evolve_complex_pointwise(
                            evaluator,
                            ox,
                            of,
                            &best_snapshot,
                            role,
                            params,
                            rng,
                        )
                    })
                    .collect::<Vec<_>>()
            });

            eval::collect_parallel(results)?
        }
        None => {
            let mut outcomes = Vec::with_capacity(n_complexes);
            for (item, rng) in gathered.into_iter().zip(streams.iter_mut()) {
                check_abort(abort)?;
                indices_only.push(item.indices);
                let outcome = evolve_complex_pointwise(
                    evaluator,
                    item.owned_x,
                    item.owned_f,
                    &best_snapshot,
                    item.role,
                    params,
                    rng,
                )?;
                outcomes.push(outcome);
            }
            outcomes
        }
    };

    Ok(scatter_outcomes(
        pop_x,
        pop_f,
        &indices_only,
        ok_outcomes,
        n_dim,
    ))
}

/// Runs one CCE iteration in up to 3 synchronous batch rounds (reflections, failed
/// contractions, failed random points) via `BatchEvaluator`.
///
/// # Errors
///
/// Propagates `EvalFailure::Callback` or `EvalFailure::Aborted` from `evaluator`.
///
/// # Panics
///
/// Panics only if an internal invariant on active complex slots is violated.
#[allow(clippy::too_many_arguments)]
pub fn evolve_iteration_batch<Ev, E>(
    evaluator: &Ev,
    pop_x: &mut [f64],
    pop_f: &mut [f64],
    n_complexes: usize,
    params: CceParams<'_>,
    streams: &mut [StreamRng],
    abort: Option<&AbortSignal>,
) -> Result<(Vec<f64>, Vec<f64>), EvalFailure<E>>
where
    Ev: BatchEvaluator<E>,
{
    let n_dim = params.bounds.dim();
    let n_pop = pop_f.len();
    let best_snapshot: Vec<f64> = pop_x[0..n_dim].to_vec();

    let mut owned_lists: Vec<Vec<usize>> = Vec::with_capacity(n_complexes);
    let mut active: Vec<usize> = Vec::with_capacity(n_complexes);
    for k in 0..n_complexes {
        let mut indices = Vec::new();
        let mut idx = k;
        while idx < n_pop {
            indices.push(idx);
            idx += n_complexes;
        }
        let min_needed = if k == 0 { 2 } else { 1 };
        if indices.len() >= min_needed {
            active.push(k);
        }
        owned_lists.push(indices);
    }
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut centroids: Vec<Vec<f64>> = vec![Vec::new(); n_complexes];
    let mut refl_batch = Vec::with_capacity(active.len() * n_dim);
    for &k in &active {
        let indices = &owned_lists[k];
        let mut owned_x = Vec::with_capacity(indices.len() * n_dim);
        for &row in indices {
            owned_x.extend_from_slice(&pop_x[row * n_dim..(row + 1) * n_dim]);
        }
        let role = if k == 0 {
            ComplexRole::Leader
        } else {
            ComplexRole::Member
        };
        let centroid = compute_centroid(
            &owned_x,
            indices.len(),
            n_dim,
            &best_snapshot,
            role,
            params.bounds,
        );
        let worst_row = *indices
            .last()
            .expect("active complex has at least one owned slot");
        let worst_x = &pop_x[worst_row * n_dim..(worst_row + 1) * n_dim];
        let refl = compute_reflection(
            &centroid,
            worst_x,
            &best_snapshot,
            params.alpha,
            params.theta,
            params.bounds,
        );
        refl_batch.extend_from_slice(&refl);
        centroids[k] = centroid;
    }

    check_abort(abort)?;
    let refl_vals = evaluator.eval_batch(&refl_batch, active.len(), n_dim)?;

    let mut traces_x: Vec<Vec<f64>> = vec![Vec::new(); n_complexes];
    let mut traces_f: Vec<Vec<f64>> = vec![Vec::new(); n_complexes];
    let mut chosen: Vec<Option<(Vec<f64>, f64)>> = vec![None; n_complexes];
    let mut need_contract: Vec<usize> = Vec::new();

    for (pos, &k) in active.iter().enumerate() {
        let pt = &refl_batch[pos * n_dim..(pos + 1) * n_dim];
        let val = refl_vals[pos];
        traces_x[k].extend_from_slice(pt);
        traces_f[k].push(val);
        let worst_row = *owned_lists[k]
            .last()
            .expect("active complex has at least one owned slot");
        if order::improves(val, pop_f[worst_row]) {
            chosen[k] = Some((pt.to_vec(), val));
        } else {
            need_contract.push(k);
        }
    }

    if !need_contract.is_empty() {
        let mut cont_batch = Vec::with_capacity(need_contract.len() * n_dim);
        for &k in &need_contract {
            let worst_row = *owned_lists[k]
                .last()
                .expect("active complex has at least one owned slot");
            let worst_x = &pop_x[worst_row * n_dim..(worst_row + 1) * n_dim];
            let cont = compute_contraction(
                &centroids[k],
                worst_x,
                &best_snapshot,
                params.beta,
                params.theta,
                params.bounds,
            );
            cont_batch.extend_from_slice(&cont);
        }

        check_abort(abort)?;
        let cont_vals = evaluator.eval_batch(&cont_batch, need_contract.len(), n_dim)?;
        let mut need_random: Vec<usize> = Vec::new();

        for (pos, &k) in need_contract.iter().enumerate() {
            let pt = &cont_batch[pos * n_dim..(pos + 1) * n_dim];
            let val = cont_vals[pos];
            traces_x[k].extend_from_slice(pt);
            traces_f[k].push(val);
            let worst_row = *owned_lists[k]
                .last()
                .expect("active complex has at least one owned slot");
            if order::improves(val, pop_f[worst_row]) {
                chosen[k] = Some((pt.to_vec(), val));
            } else {
                need_random.push(k);
            }
        }

        if !need_random.is_empty() {
            let mut rnd_batch = Vec::with_capacity(need_random.len() * n_dim);
            for &k in &need_random {
                let pt = sample_random_point(params.bounds, &mut streams[k]);
                rnd_batch.extend_from_slice(&pt);
            }

            check_abort(abort)?;
            let rnd_vals = evaluator.eval_batch(&rnd_batch, need_random.len(), n_dim)?;
            for (pos, &k) in need_random.iter().enumerate() {
                let pt = &rnd_batch[pos * n_dim..(pos + 1) * n_dim];
                let val = rnd_vals[pos];
                traces_x[k].extend_from_slice(pt);
                traces_f[k].push(val);
                chosen[k] = Some((pt.to_vec(), val));
            }
        }
    }

    let mut merged_x = Vec::new();
    let mut merged_f = Vec::new();
    for &k in &active {
        let indices = &owned_lists[k];
        let mut owned_x = Vec::with_capacity(indices.len() * n_dim);
        let mut owned_f = Vec::with_capacity(indices.len());
        for &row in indices {
            owned_x.extend_from_slice(&pop_x[row * n_dim..(row + 1) * n_dim]);
            owned_f.push(pop_f[row]);
        }
        let (pt, val) = chosen[k]
            .take()
            .expect("every active complex receives a chosen replacement point");
        let worst_offset = (indices.len() - 1) * n_dim;
        owned_x[worst_offset..worst_offset + n_dim].copy_from_slice(&pt);
        owned_f[indices.len() - 1] = val;
        sort_rows_in_place(&mut owned_x, &mut owned_f, n_dim);

        for (local_i, &row) in indices.iter().enumerate() {
            pop_x[row * n_dim..(row + 1) * n_dim]
                .copy_from_slice(&owned_x[local_i * n_dim..(local_i + 1) * n_dim]);
            pop_f[row] = owned_f[local_i];
        }
        merged_x.extend_from_slice(&traces_x[k]);
        merged_f.extend_from_slice(&traces_f[k]);
    }

    Ok((merged_x, merged_f))
}

fn check_abort<E>(abort: Option<&AbortSignal>) -> Result<(), EvalFailure<E>> {
    if let Some(sig) = abort {
        if sig.is_aborted() {
            return Err(EvalFailure::Aborted);
        }
    }
    Ok(())
}

fn scatter_outcomes(
    pop_x: &mut [f64],
    pop_f: &mut [f64],
    indices_per_complex: &[Vec<usize>],
    outcomes: Vec<ComplexOutcome>,
    n_dim: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut merged_x = Vec::new();
    let mut merged_f = Vec::new();
    for (indices, outcome) in indices_per_complex.iter().zip(outcomes) {
        for (local_i, &row) in indices.iter().enumerate() {
            pop_x[row * n_dim..(row + 1) * n_dim]
                .copy_from_slice(&outcome.owned_x[local_i * n_dim..(local_i + 1) * n_dim]);
            pop_f[row] = outcome.owned_f[local_i];
        }
        merged_x.extend_from_slice(&outcome.trace_x);
        merged_f.extend_from_slice(&outcome.trace_f);
    }
    (merged_x, merged_f)
}

fn compute_centroid(
    owned_x: &[f64],
    n_owned: usize,
    n_dim: usize,
    best_snapshot: &[f64],
    role: ComplexRole,
    bounds: &Bounds,
) -> Vec<f64> {
    let lo = bounds.lower();
    let up = bounds.upper();
    let mut offset_sum = vec![0.0; n_dim];
    let count = match role {
        ComplexRole::Leader => n_owned - 1,
        ComplexRole::Member => n_owned,
    };
    let inv_count = 1.0 / (count as f64);

    // Accumulate shifted offsets (x - lo) / count so extreme finite bounds near f64::MAX
    // cannot overflow the sum before division.
    if role == ComplexRole::Member {
        for dim in 0..n_dim {
            offset_sum[dim] += (best_snapshot[dim] - lo[dim]) * inv_count;
        }
    }
    for row in 0..(n_owned - 1) {
        let row_slice = &owned_x[row * n_dim..(row + 1) * n_dim];
        for dim in 0..n_dim {
            offset_sum[dim] += (row_slice[dim] - lo[dim]) * inv_count;
        }
    }

    let mut centroid = Vec::with_capacity(n_dim);
    for dim in 0..n_dim {
        centroid.push((lo[dim] + offset_sum[dim]).clamp(lo[dim], up[dim]));
    }
    centroid
}

fn compute_reflection(
    centroid: &[f64],
    worst_x: &[f64],
    best_snapshot: &[f64],
    alpha: f64,
    theta: f64,
    bounds: &Bounds,
) -> Vec<f64> {
    let n_dim = bounds.dim();
    let lo = bounds.lower();
    let up = bounds.upper();
    let mut out = Vec::with_capacity(n_dim);
    for dim in 0..n_dim {
        // Compute in bound-shifted coordinates so (1 - theta) * raw + theta * best never
        // overflows at extreme offsets near f64::MAX.
        let diff = centroid[dim] - worst_x[dim];
        let step = if alpha == 0.0 { 0.0 } else { alpha * diff };
        let raw_off = (centroid[dim] - lo[dim]) + step;
        let best_off = best_snapshot[dim] - lo[dim];
        let smoothed_off = (1.0 - theta) * raw_off + theta * best_off;
        let clamped = if smoothed_off.is_nan() {
            best_snapshot[dim]
        } else {
            (lo[dim] + smoothed_off).clamp(lo[dim], up[dim])
        };
        out.push(clamped);
    }
    out
}

fn compute_contraction(
    centroid: &[f64],
    worst_x: &[f64],
    best_snapshot: &[f64],
    beta: f64,
    theta: f64,
    bounds: &Bounds,
) -> Vec<f64> {
    let n_dim = bounds.dim();
    let lo = bounds.lower();
    let up = bounds.upper();
    let mut out = Vec::with_capacity(n_dim);
    for dim in 0..n_dim {
        let diff = centroid[dim] - worst_x[dim];
        let step = if beta == 0.0 { 0.0 } else { beta * diff };
        let raw_off = (worst_x[dim] - lo[dim]) + step;
        let best_off = best_snapshot[dim] - lo[dim];
        let smoothed_off = (1.0 - theta) * raw_off + theta * best_off;
        let clamped = if smoothed_off.is_nan() {
            best_snapshot[dim]
        } else {
            (lo[dim] + smoothed_off).clamp(lo[dim], up[dim])
        };
        out.push(clamped);
    }
    out
}

fn sample_random_point(bounds: &Bounds, rng: &mut StreamRng) -> Vec<f64> {
    let n_dim = bounds.dim();
    let lo = bounds.lower();
    let up = bounds.upper();
    let span = bounds.span();
    let mut out = Vec::with_capacity(n_dim);
    for dim in 0..n_dim {
        let val = (lo[dim] + rng.next_f64() * span[dim]).clamp(lo[dim], up[dim]);
        out.push(val);
    }
    out
}

/// Sorts row-major `(rows_x, rows_f)` in ascending order using NaN-safe `order::compare_values`.
pub(crate) fn sort_rows_in_place(rows_x: &mut [f64], rows_f: &mut [f64], n_dim: usize) {
    let n = rows_f.len();
    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_by(|&i, &j| order::compare_values(rows_f[i], rows_f[j]));

    let mut sorted_x = Vec::with_capacity(rows_x.len());
    let mut sorted_f = Vec::with_capacity(n);
    for idx in perm {
        sorted_x.extend_from_slice(&rows_x[idx * n_dim..(idx + 1) * n_dim]);
        sorted_f.push(rows_f[idx]);
    }
    rows_x.copy_from_slice(&sorted_x);
    rows_f.copy_from_slice(&sorted_f);
}
