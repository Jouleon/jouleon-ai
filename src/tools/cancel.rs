//! Cancelling a running tool call.
//!
//! The solvers ask an observer after every step whether to go on. [`observer`] is that observer
//! for all tools: it answers [`Control::Stop`] once the flag of the current call is set. The flag
//! belongs to the thread for the duration of [`cancellable`], so that no tool has to pass it on.

use jouleon_core::circuit::Control;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

thread_local! {
    static FLAG: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Puts the previous flag back, also when the tool panics.
struct Restore(Option<Arc<AtomicBool>>);

impl Drop for Restore {
    fn drop(&mut self) {
        FLAG.with(|f| *f.borrow_mut() = self.0.take());
    }
}

/// Runs `f` so that another thread can stop the tool calls in it: once `flag` is set, a running
/// simulation, sweep, optimisation or field solve ends after its current step, and the call
/// ([`super::call`], [`super::call_with`]) returns the error "cancelled by the caller". Work
/// between two checks, such as one factorisation of a field solve, runs to its end first.
///
/// The flag holds for calls that `f` makes on this thread, and ends with `f`.
pub fn cancellable<T>(flag: &Arc<AtomicBool>, f: impl FnOnce() -> T) -> T {
    let _restore = Restore(FLAG.with(|c| c.borrow_mut().replace(flag.clone())));
    f()
}

/// An observer for a solver: stops it once the current call is cancelled. It holds the flag
/// itself, so a solver may call it from another thread.
pub(super) fn observer<P>() -> impl FnMut(P) -> Control {
    let flag = FLAG.with(|f| f.borrow().clone());
    move |_| match &flag {
        Some(f) if f.load(Ordering::Relaxed) => Control::Stop,
        _ => Control::Continue,
    }
}

/// The error of a cancelled call, for a loop over runs that take no observer.
pub(super) fn check() -> Result<(), String> {
    match observer()(()) {
        Control::Stop => Err(jouleon_core::Error::Cancelled.to_string()),
        Control::Continue => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::super::call;
    use super::*;
    use serde_json::{json, Value};
    use std::time::{Duration, Instant};

    /// An RC circuit over `steps` steps of 1 µs.
    fn transient(steps: f64) -> Value {
        json!({
            "circuit": { "elements": [
                { "kind": "voltage_source", "name": "V1", "nodes": ["in", "0"], "v": 10.0 },
                { "kind": "resistor", "name": "R1", "nodes": ["in", "out"], "r": 100.0 },
                { "kind": "capacitor", "name": "C1", "nodes": ["out", "0"], "c": 1e-6 },
            ] },
            "t_stop": steps * 1e-6, "dt_max": 1e-6,
            "probes": [{ "name": "v_c", "kind": "voltage", "nodes": ["out", "0"] }], "max_points": 10,
        })
    }

    #[test]
    fn a_flag_that_is_not_set_changes_nothing() {
        let flag = Arc::new(AtomicBool::new(false));
        let a = transient(1000.0);
        assert_eq!(
            cancellable(&flag, || call("transient_simulate", &a)).unwrap(),
            call("transient_simulate", &a).unwrap()
        );
    }

    #[test]
    fn a_cancelled_call_does_not_start() {
        let flag = Arc::new(AtomicBool::new(true));
        let r = cancellable(&flag, || call("list_components", &json!({})));
        assert_eq!(r.unwrap_err(), "cancelled by the caller");
        // The flag ends with the call.
        call("list_components", &json!({})).unwrap();
    }

    #[test]
    fn a_running_simulation_stops() {
        let flag = Arc::new(AtomicBool::new(false));
        let setter = flag.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            setter.store(true, Ordering::Relaxed);
            Instant::now()
        });
        let r = cancellable(&flag, || call("transient_simulate", &transient(1.9e6)));
        let end = Instant::now();
        let set = t.join().unwrap();
        let e = r.unwrap_err();
        assert!(e.contains("cancelled"), "{e}");
        assert!(end - set < Duration::from_secs(2), "{:?}", end - set);
    }

    #[test]
    fn the_flag_is_removed_after_a_panic() {
        let flag = Arc::new(AtomicBool::new(true));
        let r = std::panic::catch_unwind(|| cancellable(&flag, || panic!("tool")));
        assert!(r.is_err());
        check().unwrap();
    }
}
