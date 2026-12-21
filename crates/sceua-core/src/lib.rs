//! Pure-Rust Shuffled Complex Evolution (SCE-UA) optimizer core.

pub mod cce;
pub mod config;
pub mod eigen;
pub mod error;
pub mod eval;
pub mod lhs;
pub mod optimizer;
pub mod order;
pub mod pca;
pub mod progress;
pub mod rng;

pub use crate::config::{Bounds, HistoryMode, MinimizeOptions, OptimizeResult};
pub use crate::error::{MinimizeError, SceuaError};
pub use crate::eval::{AbortSignal, BatchEvaluator, ClosureEvaluator, EvalFailure, PointEvaluator};
pub use crate::optimizer::{minimize_batch, minimize_pointwise};
pub use crate::rng::{Seed, StreamRng};
