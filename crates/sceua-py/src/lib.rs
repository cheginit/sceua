//! PyO3 module definition exposing `sceua._core`.

mod bindings;
mod callbacks;
mod driver;

use pyo3::types::PyModule;
use pyo3::{pymodule, Bound, PyResult};

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    bindings::register(m)
}
