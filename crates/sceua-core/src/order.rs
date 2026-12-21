//! Comparisons of objective values that rank NaN worst.

use std::cmp::Ordering;

/// Orders objective values, with every `NaN` (including `-NaN`) worse than every finite
/// value and `+inf`.
#[must_use]
pub fn compare_values(a: f64, b: f64) -> Ordering {
    let key = |x: f64| -> (u8, f64) {
        if x.is_nan() {
            (1, 0.0)
        } else if x == 0.0 {
            (0, 0.0)
        } else {
            (0, x)
        }
    };
    let (ka, va) = key(a);
    let (kb, vb) = key(b);
    ka.cmp(&kb).then_with(|| va.total_cmp(&vb))
}

/// Returns `true` when `candidate` improves upon `current`, treating `NaN` as worse than
/// any non-`NaN` value (including `+inf`).
#[must_use]
pub fn improves(candidate: f64, current: f64) -> bool {
    if current.is_nan() {
        !candidate.is_nan()
    } else {
        candidate < current
    }
}

/// Returns the best value and the median of `values`, with `NaN` counted as `+inf`.
///
/// # Panics
///
/// Panics if `values` is empty.
#[must_use]
pub fn best_and_median(values: &[f64]) -> (f64, f64) {
    assert!(!values.is_empty(), "population values must not be empty");
    let mut sorted: Vec<f64> = values
        .iter()
        .map(|&v| if v.is_nan() { f64::INFINITY } else { v })
        .collect();
    sorted.sort_by(|&a, &b| compare_values(a, b));

    let best = sorted[0];
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        midpoint_safe(sorted[n / 2 - 1], sorted[n / 2])
    };
    (best, median)
}

fn midpoint_safe(a: f64, b: f64) -> f64 {
    if a.is_infinite() || b.is_infinite() {
        if a == b {
            a
        } else if a.is_infinite() && b.is_infinite() {
            // (-inf + +inf) / 2 is indeterminate.
            f64::NAN
        } else if a.is_infinite() {
            a
        } else {
            b
        }
    } else {
        // Halve each term before summing to avoid overflow near f64::MAX / f64::MIN.
        0.5 * a + 0.5 * b
    }
}
