//! Runs an optimization on a worker thread while the main thread checks for signals.

use std::sync::{Condvar, Mutex};
use std::time::Duration;

use pyo3::exceptions::PyRuntimeError;
use pyo3::{PyErr, Python};
use sceua_core::error::MinimizeError;
use sceua_core::eval::AbortSignal;
use sceua_core::OptimizeResult;

/// Ensures the completion flag is always set and signaled even if the worker thread unwinds.
struct CompletionGuard<'a> {
    done_pair: &'a (Mutex<bool>, Condvar),
}

impl Drop for CompletionGuard<'_> {
    fn drop(&mut self) {
        let (lock, cvar) = self.done_pair;
        if let Ok(mut finished) = lock.lock() {
            *finished = true;
            cvar.notify_all();
        }
    }
}

/// Runs `work` on a scoped worker thread while the main thread checks Python signals, such
/// as Ctrl-C, every 50 ms and triggers `abort` when one arrives.
///
/// Joins the worker before returning, so its references and capsule owners stay valid.
pub fn run_with_signal_polling<F>(
    py: Python<'_>,
    abort: &AbortSignal,
    work: F,
) -> Result<OptimizeResult, MinimizeError<PyErr>>
where
    F: FnOnce(&AbortSignal) -> Result<OptimizeResult, MinimizeError<PyErr>> + Send,
{
    let done_pair = (Mutex::new(false), Condvar::new());
    let mut signal_err: Option<PyErr> = None;

    let work_result = std::thread::scope(|scope| {
        let handle = scope.spawn(|| {
            let _guard = CompletionGuard {
                done_pair: &done_pair,
            };
            work(abort)
        });

        loop {
            let finished = py.detach(|| {
                let (lock, cvar) = &done_pair;
                let guard = lock.lock().expect("driver completion mutex not poisoned");
                if *guard {
                    return true;
                }
                let (guard, _) = cvar
                    .wait_timeout(guard, Duration::from_millis(50))
                    .expect("driver completion condvar wait not poisoned");
                *guard
            });

            if finished {
                break;
            }

            if let Err(err) = py.check_signals() {
                abort.abort();
                signal_err = Some(err);
                // Keep waiting until the worker thread finishes or unwinds via CompletionGuard.
                py.detach(|| {
                    let (lock, cvar) = &done_pair;
                    let mut guard = lock.lock().expect("driver completion mutex not poisoned");
                    while !*guard {
                        guard = cvar
                            .wait(guard)
                            .expect("driver completion condvar wait not poisoned");
                    }
                });
                break;
            }
        }

        match handle.join() {
            Ok(res) => res,
            Err(_) => Err(MinimizeError::Callback(PyRuntimeError::new_err(
                "internal worker thread panicked during optimization",
            ))),
        }
    });

    if let Some(err) = signal_err {
        return Err(MinimizeError::Callback(err));
    }
    work_result
}
