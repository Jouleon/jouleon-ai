//! Regression tests for extreme but well-formed tool inputs (audit 2026-12-01): each case is a
//! reference case with one number replaced. Before the fix these aborted the process with an
//! allocation of 8 GiB to 32 TB, panicked with `capacity overflow` or ran for minutes. Every
//! one must now come back as a tool error, quickly, without a panic.

use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::Value;

/// Reference case `case` (path below tests/reference) with the value at `path` replaced.
fn mutated(case: &str, path: &[&str], value: Value) -> (String, Value) {
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/shared/reference")
        .join(case)
        .join("case.json");
    let case: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let tool = case["tool"].as_str().unwrap().to_string();
    let mut input = case["input"].clone();
    let mut cur = &mut input;
    for p in path {
        cur = match cur {
            Value::Array(a) => &mut a[p.parse::<usize>().unwrap()],
            Value::Object(o) => o.get_mut(*p).unwrap(),
            _ => panic!("{case} has no {path:?}"),
        };
    }
    *cur = value;
    (tool, input)
}

/// Runs the tool and expects an error within `limit`.
fn rejected(case: &str, path: &[&str], value: Value) {
    let (tool, args) = mutated(case, path, value.clone());
    let start = Instant::now();
    let result = std::panic::catch_unwind(|| jouleon_ai::tools::call(&tool, &args));
    let took = start.elapsed();
    let result = result.unwrap_or_else(|_| panic!("{case} {path:?} = {value}: panicked"));
    let err = result
        .err()
        .unwrap_or_else(|| panic!("{case} {path:?} = {value}: expected a tool error"));
    // Every size guard names the limit it hit; another failure would not.
    assert!(
        err.contains("limit"),
        "{case} {path:?} = {value}: unexpected error: {err}"
    );
    // Generous for slow CI runners; before the fix these took minutes or never returned.
    assert!(
        took < Duration::from_secs(20),
        "{case} {path:?} = {value}: took {took:?}"
    );
}

#[test]
fn busbar_extreme_frequency_and_sizes_are_errors() {
    rejected("field2d/busbar-ac", &["frequencies", "1"], 1e300.into());
    rejected(
        "field2d/busbar-ac",
        &["geometry", "thickness"],
        1e-300.into(),
    );
    rejected("field2d/busbar-ac", &["geometry", "width"], 1e-300.into());
}

#[test]
fn slot_and_two_wire_extreme_frequency_are_errors() {
    rejected(
        "field2d/slot-conductor",
        &["frequencies", "1"],
        1e300.into(),
    );
    rejected(
        "field2d/proximity-two-wires",
        &["frequencies", "0"],
        1e300.into(),
    );
}

#[test]
fn round_wire_extreme_permeability_is_an_error() {
    rejected(
        "field2d/round-wire-skin",
        &["materials", "mu_r"],
        1e9.into(),
    );
}

#[test]
fn transient_extreme_conductivity_is_an_error() {
    rejected(
        "field2d/f5-round-wire-sine-vs-bessel-x5",
        &["materials", "sigma"],
        1e300.into(),
    );
}

#[test]
fn coaxial_coil_extreme_length_is_an_error() {
    rejected(
        "field2d/coaxial-coils-m",
        &["coils", "0", "z_max"],
        1e9.into(),
    );
}

#[test]
fn microstrip_extreme_aspect_ratio_is_an_error() {
    rejected(
        "field2d/microstrip-c",
        &["geometry", "height"],
        1e300.into(),
    );
    rejected(
        "field2d/microstrip-field-gauss",
        &["geometry", "width"],
        1e300.into(),
    );
}
