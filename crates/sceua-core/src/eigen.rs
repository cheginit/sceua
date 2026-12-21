//! Wraps the symmetric eigensolver of `nalgebra` and fixes the sign of the eigenvector.

use nalgebra::DMatrix;

/// Smallest and largest eigenvalues plus the unit eigenvector for the smallest eigenvalue.
#[derive(Debug, Clone)]
pub struct SmallestEigen {
    /// Smallest eigenvalue of the covariance matrix.
    pub min_eigenvalue: f64,
    /// Largest eigenvalue of the covariance matrix.
    pub max_eigenvalue: f64,
    /// Unit eigenvector corresponding to `min_eigenvalue`, oriented so its largest-magnitude
    /// component is positive.
    pub direction: Vec<f64>,
}

/// Computes the smallest-eigenvalue direction of an `n_dim x n_dim` symmetric covariance
/// matrix stored in row-major order.
///
/// Returns `None` when `n_dim < 2`, any covariance entry or eigenvalue is non-finite, or
/// the largest eigenvalue is non-positive (degenerate or zero-variance population).
///
/// # Panics
///
/// Panics if `cov.len() != n_dim * n_dim`.
#[must_use]
pub fn smallest_eigenvector(cov: &[f64], n_dim: usize) -> Option<SmallestEigen> {
    assert!(
        cov.len() == n_dim * n_dim,
        "covariance buffer must have length n_dim * n_dim"
    );
    if n_dim < 2 || !cov.iter().all(|v| v.is_finite()) {
        return None;
    }

    let matrix = DMatrix::from_row_slice(n_dim, n_dim, cov);
    let eigen = matrix.symmetric_eigen();
    let vals = eigen.eigenvalues.as_slice();
    if vals.len() != n_dim || !vals.iter().all(|v| v.is_finite()) {
        return None;
    }

    // nalgebra does not sort the eigenvalues.
    let mut min_idx = 0usize;
    let mut max_idx = 0usize;
    for i in 1..n_dim {
        if vals[i] < vals[min_idx] {
            min_idx = i;
        }
        if vals[i] > vals[max_idx] {
            max_idx = i;
        }
    }

    let min_eigenvalue = vals[min_idx];
    let max_eigenvalue = vals[max_idx];
    if max_eigenvalue <= 0.0 {
        return None;
    }

    let col = eigen.eigenvectors.column(min_idx);
    let mut direction: Vec<f64> = col.iter().copied().collect();
    if !direction.iter().all(|v| v.is_finite()) {
        return None;
    }

    // The solver may return either sign, so make the largest-magnitude component positive.
    let mut pivot_idx = 0usize;
    let mut pivot_abs = direction[0].abs();
    for (i, &val) in direction.iter().enumerate().skip(1) {
        let abs_val = val.abs();
        if abs_val > pivot_abs {
            pivot_abs = abs_val;
            pivot_idx = i;
        }
    }
    if direction[pivot_idx] < 0.0 {
        for v in &mut direction {
            *v = -*v;
        }
    }

    Some(SmallestEigen {
        min_eigenvalue,
        max_eigenvalue,
        direction,
    })
}
