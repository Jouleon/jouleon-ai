//! Regression tests for extreme but well-formed tool inputs (audit 2026-12-01): each case is a
//! reference case with one number replaced. Before the fix these aborted the process with an
//! allocation of 8 GiB to 32 TB, panicked with `capacity overflow` or ran for minutes. Every
//! one must now come back as a tool error, quickly, without a panic.

use std::path::Path;
use std::time::{Duration, Instant};

use jouleon_ai::tools;
use serde_json::{json, Value};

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

/// Runs the tool and expects the error of a size guard, which names the limit it hit; another
/// failure would not.
fn rejected(case: &str, path: &[&str], value: Value) {
    rejected_with(case, path, value, "limit");
}

/// Runs the tool and expects, quickly, an error that contains `expected`.
fn rejected_with(case: &str, path: &[&str], value: Value, expected: &str) {
    let (tool, args) = mutated(case, path, value.clone());
    let start = Instant::now();
    let result = std::panic::catch_unwind(|| tools::call(&tool, &args));
    let took = start.elapsed();
    let result = result.unwrap_or_else(|_| panic!("{case} {path:?} = {value}: panicked"));
    let err = result
        .err()
        .unwrap_or_else(|| panic!("{case} {path:?} = {value}: expected a tool error"));
    assert!(
        err.contains(expected),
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
    // jouleon-fem2d 3.1.3 refuses the ratio itself, before it counts mesh points.
    rejected_with(
        "field2d/microstrip-c",
        &["geometry", "height"],
        1e300.into(),
        "more than 200 times the width",
    );
    rejected_with(
        "field2d/microstrip-field-gauss",
        &["geometry", "width"],
        1e300.into(),
        "times the height",
    );
}

/// Small requests for more waveform values than fit in memory: a ladder of 80 RC sections and
/// 10⁷ steps with 20 probes, as a netlist and as a schematic. Refused before the first step. (Only the
/// probes are kept since jouleon-core 3.14, so the same run without probes needs little memory.)
#[test]
fn transient_that_needs_too_much_memory_is_an_error() {
    let mut elements = vec![json!({
        "kind": "voltage_source", "name": "V1", "nodes": ["n0", "0"], "v": 1.0
    })];
    for k in 1..=80 {
        elements.push(json!({
            "kind": "resistor", "name": format!("R{k}"), "r": 1.0,
            "nodes": [format!("n{}", k - 1), format!("n{k}")]
        }));
        elements.push(json!({
            "kind": "capacitor", "name": format!("C{k}"), "c": 1e-6,
            "nodes": [format!("n{k}"), "0"]
        }));
    }
    let circuit = json!({ "elements": elements });
    let schematic = tools::call("schematic_create", &json!({ "circuit": circuit })).unwrap();
    let probes: Vec<Value> = (1..=20)
        .map(|k| {
            json!({ "name": format!("p{k}"), "kind": "voltage", "nodes": [format!("n{k}"), "0"] })
        })
        .collect();
    let run = json!({ "t_stop": 1.0, "dt_max": 1e-7, "probes": probes });
    for (tool, key, value) in [
        ("transient_simulate", "circuit", &circuit),
        ("schematic_simulate", "schematic", &schematic["schematic"]),
    ] {
        let mut args = run.clone();
        args[key] = value.clone();
        let start = Instant::now();
        let err = tools::call(tool, &args).unwrap_err();
        assert!(err.contains("stored values"), "{tool}: {err}");
        assert!(start.elapsed() < Duration::from_secs(20), "{tool}");
    }
}

/// The output of a run has a limit too: probes x points.
#[test]
fn too_many_probes_and_waveform_points_are_errors() {
    let args = |probes: usize, max_points: usize| {
        let probes: Vec<Value> = (0..probes)
            .map(|k| json!({ "name": format!("p{k}"), "kind": "voltage", "nodes": ["b", "0"] }))
            .collect();
        json!({
            "circuit": { "elements": [
                { "kind": "voltage_source", "name": "V1", "nodes": ["a", "0"], "v": 1.0 },
                { "kind": "resistor", "name": "R1", "nodes": ["a", "b"], "r": 1.0 },
                { "kind": "capacitor", "name": "C1", "nodes": ["b", "0"], "c": 1e-6 }
            ] },
            "t_stop": 1e-6, "dt_max": 1e-7, "probes": probes, "max_points": max_points
        })
    };
    let run = |probes, max_points| tools::call("transient_simulate", &args(probes, max_points));
    assert!(run(1001, 0).unwrap_err().contains("at most 1000"));
    assert!(run(1000, 100_000)
        .unwrap_err()
        .contains("max_points x probes"));
    let r = run(1000, 4000).unwrap();
    assert_eq!(r["samples"].as_object().unwrap().len(), 1000);
    assert_eq!(r["waveforms"].as_object().unwrap().len(), 1000);
}
