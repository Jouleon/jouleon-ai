//! `conducted_emission` through `tools::call`: it gives what `jouleon_io::emc` gives (compared with
//! ngspice there and in `jouleon-core`).

use jouleon_ai::tools::{self, ToolContext};
use serde_json::{json, Value};

const HALF_BRIDGE: &str = include_str!("shared/jouleon-io/data/v16_emc_half_bridge.jouleon");

fn project() -> Value {
    serde_json::from_str(HALF_BRIDGE).unwrap()
}

fn schematic() -> Value {
    let mut s = project()["study"]["schematic"].clone();
    s["format_version"] = json!(1);
    s
}

fn call(args: Value) -> Result<Value, String> {
    tools::call("conducted_emission", &args)
}

fn text(v: &Value) -> String {
    v.to_string()
}

/// The project with its settings: ngspice has 107.76 dBµV in line 2 at 1.1 MHz, 34.76 dB above the
/// 73 dBµV of class A.
#[test]
fn the_project_gives_the_levels_of_ngspice() {
    let r = call(json!({ "project": project(), "max_lines": 100 })).unwrap();
    assert!((r["f_0"].as_f64().unwrap() - 1e5).abs() < 1e-3);
    let worst = r["margins"][0]["worst"].as_array().unwrap();
    let at = |w: &&Value| (w["f"].as_f64().unwrap() - 1.1e6).abs() < 1.0 && w["trace"] == "line_2";
    let w = worst.iter().find(at).unwrap_or_else(|| panic!("{worst:?}"));
    assert!((w["margin"].as_f64().unwrap() + 34.76).abs() < 0.2, "{w}");
    // The 251st harmonic of the ngspice table, if it is the highest of its part.
    let lines = r["lines"].as_array().unwrap();
    assert!(lines.len() > 30 && lines.len() <= 100);
    assert!(lines
        .windows(2)
        .all(|x| x[0]["f"].as_f64() < x[1]["f"].as_f64()));
    let top = |l: &Value| {
        l["line_1"]
            .as_f64()
            .unwrap()
            .max(l["line_2"].as_f64().unwrap())
    };
    let highest = lines.iter().map(top).fold(f64::MIN, f64::max);
    assert!((highest - worst[0]["level"].as_f64().unwrap()).abs() < 1e-9);
    let notes = text(&r["notes"]);
    assert!(
        notes.contains("not measured") && notes.contains("invented values"),
        "{notes}"
    );
    // The open project of the app is used without an argument.
    let ctx = ToolContext {
        project: Some(project()),
        ..ToolContext::default()
    };
    let same = tools::call_with("conducted_emission", &json!({ "max_lines": 100 }), &ctx).unwrap();
    assert_eq!(same, r);
}

/// From a netlist to margins without any drawing by the model.
#[test]
fn a_network_and_parasitics_are_added_to_a_schematic() {
    let spice =
        "bridge\nV1 in 0 48\nC1 in 0 10u\nS1 in sw g1 0 SW\nS2 sw 0 g2 0 SW\nL1 sw out 10u\n\
                 C2 out 0 100u\nR1 out 0 2\nVg1 g1 0 PULSE(0 1 0 0 0 5u 10u)\n\
                 Vg2 g2 0 PULSE(1 0 0 0 0 5u 10u)\n\
                 .model SW SW(RON=0.01 ROFF=1meg VT=0.5)\n.end\n";
    let s =
        tools::call("schematic_create", &json!({ "spice": spice })).unwrap()["schematic"].clone();
    let e = call(json!({ "schematic": s })).unwrap_err();
    assert!(e.contains("artificial network"), "{e}");
    let args = json!({
        "schematic": s,
        "network": { "source": "V1", "l": 5e-6 },
        "parasitics": { "S2": { "c_case": 1e-10 }, "C1": { "esr": 0.005 }, "L1": { "c_par": 2e-11 } },
        "limits": ["cispr11-group1-class-b"],
        "own_limits": [{ "name": "house", "average": [{ "f": 1.5e5, "level": 200 }, { "f": 3e7, "level": 200 }] }],
        "max_lines": 5,
        "with_schematic": true
    });
    let r = call(args).unwrap();
    assert!(r["lines"].as_array().unwrap().len() <= 5);
    assert_eq!(r["margins"].as_array().unwrap().len(), 3);
    assert!(r["margins"][2]["worst"][0]["margin"].as_f64().unwrap() > 0.0);
    let notes = text(&r["notes"]);
    for part in ["ideal switches", "50 µH", "LISN1", "PE"] {
        assert!(notes.contains(part), "{part}: {notes}");
    }
    assert!(!notes.contains("passed") && !notes.contains("complies"));
    // The returned schematic has it all.
    let again = call(json!({ "schematic": r["schematic"], "max_lines": 5 })).unwrap();
    assert_eq!(again["lines"], r["lines"]);
    assert!(call(json!({ "schematic": r["schematic"], "network": {} })).is_err());
}

#[test]
fn bad_arguments_are_errors() {
    let e = |args: Value| call(args).unwrap_err();
    assert!(e(json!({})).contains("schematic"));
    let with = |more: Value| {
        let mut a = json!({ "schematic": schematic() });
        for (k, v) in more.as_object().unwrap() {
            a[k] = v.clone();
        }
        e(a)
    };
    assert!(with(json!({ "limits": ["cispr25"] })).contains("cispr25"));
    assert!(with(json!({ "parasitics": { "Q9": { "c_case": 1e-10 } } })).contains("Q9"));
    assert!(with(json!({ "parasitics": { "Q1": { "esl": 1e-9 } } })).contains("esl"));
    assert!(with(json!({ "device": "example-detailed-sic-1200v" })).contains("drive"));
    assert!(with(json!({ "l_stray": 1e-8 })).contains("real edges"));
    assert!(with(json!({ "max_lines": 101 })).contains("max_lines"));
    assert!(with(json!({ "own_limits": [{ "name": "x" }] })).contains("quasi-peak"));
}

/// Below 20 kHz the detectors of the receiver read different levels, and each limit line is compared
/// with its own.
#[test]
fn a_low_switching_frequency_is_read_by_the_receiver_model() {
    let spice = "bridge\nV1 in 0 48\nC1 in 0 10u\nS1 in sw g1 0 SW\nS2 sw 0 g2 0 SW\n\
                 L1 sw out 200u\nC2 out 0 100u\nR1 out 0 2\nVg1 g1 0 PULSE(0 1 0 0 0 100u 200u)\n\
                 Vg2 g2 0 PULSE(1 0 0 0 0 100u 200u)\n\
                 .model SW SW(RON=0.01 ROFF=1meg VT=0.5)\n.end\n";
    let s =
        tools::call("schematic_create", &json!({ "spice": spice })).unwrap()["schematic"].clone();
    let r = call(json!({
        "schematic": s, "network": {}, "limits": ["cispr11-group1-class-a"], "max_lines": 60,
        "parasitics": { "S2": { "c_case": 1e-10 }, "C1": { "esr": 0.005 } }
    }))
    .unwrap();
    assert_eq!(r["receiver_model"], true);
    let lines = r["lines"].as_array().unwrap();
    assert!(lines.len() > 20);
    let level = |l: &Value, key: &str| l[key].as_f64().unwrap();
    for l in lines {
        let peak = level(l, "line_1").max(level(l, "line_2"));
        assert!(level(l, "quasi_peak") <= peak + 0.1, "{l}");
        assert!(level(l, "average") <= level(l, "quasi_peak") + 0.1, "{l}");
    }
    // Pulses at 5 kHz in a bandwidth of 9 kHz: the average reads well below the peak.
    let gap = |l: &Value| level(l, "line_1").max(level(l, "line_2")) - level(l, "average");
    assert!(lines.iter().map(gap).fold(0.0, f64::max) > 2.0);
    for m in r["margins"].as_array().unwrap() {
        let key = m["detector"].as_str().unwrap();
        let w = &m["worst"][0];
        if let Some(l) = lines.iter().find(|l| l["f"] == w["f"]) {
            assert!((level(l, key) - level(w, "level")).abs() < 1e-6, "{l} {w}");
        }
    }
}
