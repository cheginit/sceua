//! Scrambled Latin Hypercube Sampling (LHS; McKay et al., 1979).

use crate::rng::StreamRng;

/// Generates `n_samples` scrambled Latin hypercube points in `[lower, upper]` stored in
/// row-major layout (`n_samples * n_dim`).
///
/// Each coordinate lies uniformly within its randomly permuted stratum
/// `(perm[i] + u) / n_samples`, matching `scipy.stats.qmc.LatinHypercube(scramble=True)`.
///
/// # Panics
///
/// Panics if `lower.len() != upper.len()`.
#[must_use]
pub fn sample(lower: &[f64], upper: &[f64], n_samples: usize, rng: &mut StreamRng) -> Vec<f64> {
    assert!(
        lower.len() == upper.len(),
        "lower and upper bound slices must share the same dimension"
    );
    let n_dim = lower.len();
    let mut out = vec![0.0; n_samples * n_dim];
    if n_samples == 0 || n_dim == 0 {
        return out;
    }

    let inv_n = 1.0 / (n_samples as f64);
    let mut perm: Vec<usize> = (0..n_samples).collect();

    for dim in 0..n_dim {
        rng.shuffle(&mut perm);
        let lo = lower[dim];
        let up = upper[dim];
        let span = up - lo;
        for (row, &stratum) in perm.iter().enumerate() {
            let u = rng.next_f64();
            let unit = (stratum as f64 + u) * inv_n;
            let value = (lo + unit * span).clamp(lo, up);
            out[row * n_dim + dim] = value;
        }
    }

    out
}
