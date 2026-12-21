//! Convergence tracking for best value, population median, and parameter spread.

use crate::config::Bounds;
use crate::order;

/// Tracks stalled iterations since either the best objective value or the population
/// median improved (D-14, D-15).
#[derive(Debug, Clone, Copy)]
pub struct Progress {
    best: f64,
    median: f64,
    stalled: usize,
}

impl Progress {
    /// Initializes records from the starting population objective values.
    ///
    /// # Panics
    ///
    /// Panics if `pop_f` is empty.
    #[must_use]
    pub fn start(pop_f: &[f64]) -> Self {
        let (best, median) = order::best_and_median(pop_f);
        Self {
            best,
            median,
            stalled: 0,
        }
    }

    /// Compares the current population's best value and median against their records.
    ///
    /// # Panics
    ///
    /// Panics if `pop_f` is empty.
    pub fn update(&mut self, pop_f: &[f64]) {
        let (best, median) = order::best_and_median(pop_f);
        let best_gain = order::improves(best, self.best);
        let median_gain = order::improves(median, self.median);
        if best_gain {
            self.best = best;
        }
        if median_gain {
            self.median = median;
        }
        self.stalled = if best_gain || median_gain {
            0
        } else {
            self.stalled + 1
        };
    }

    /// Returns the consecutive count of stalled iterations.
    #[must_use]
    pub fn stalled(&self) -> usize {
        self.stalled
    }
}

/// Returns `true` when every parameter's range across `pop_x` is strictly below
/// `x_tolerance` of its bound span (D-14).
#[must_use]
pub fn parameters_converged(
    pop_x: &[f64],
    n_pop: usize,
    bounds: &Bounds,
    x_tolerance: f64,
) -> bool {
    if x_tolerance <= 0.0 || n_pop == 0 {
        return false;
    }
    let n_dim = bounds.dim();
    let span = bounds.span();
    let mut max_rel_range = 0.0f64;

    for dim in 0..n_dim {
        let mut lo = pop_x[dim];
        let mut hi = lo;
        for row in 1..n_pop {
            let v = pop_x[row * n_dim + dim];
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        let rel = (hi - lo) / span[dim];
        if rel > max_rel_range {
            max_rel_range = rel;
        }
    }
    max_rel_range < x_tolerance
}
