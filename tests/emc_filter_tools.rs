//! `emc_filter_response`, `emc_filter_design` and `emc_trade_off` through `tools::call`: they give what
//! `jouleon_io::emc` gives (compared with ngspice and closed forms there and in `jouleon-core`).

use std::f64::consts::PI;

use jouleon_ai::tools::{self, ToolContext};
use serde_json::{json, Value};

const HALF_BRIDGE: &str = include_str!("shared/jouleon-io/data/v16_emc_half_bridge.jouleon");

fn project() -> Value {
    serde_json::from_str(HALF_BRIDGE).unwrap()
}

/// Its smallest margin with two settling periods, from `conducted_emission`.
fn emission(more: Value) -> Value {
    let mut a = json!({ "project": project(), "max_lines": 0 });
    for (k, v) in more.as_object().unwrap() {
        a[k] = v.clone();
    }
    tools::call("conducted_emission", &a).unwrap()
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("no number: {v}"))
}

/// 10 µH in each line and 1 µF between the lines on the converter side, behind a network.
fn lc_filter() -> Value {
    let part = |name: &str, kind: &str, params: Value, x: i32, y: i32, rotation: i32| {
        json!({ "name": name, "kind": kind, "params": params, "position": { "x": x, "y": y },
                "rotation": rotation })
    };
    let label = |net: &str, x: i32, y: i32| {
        json!({ "name": "", "kind": "net_label", "params": { "net": net },
                "position": { "x": x, "y": y } })
    };
    let dc = json!({ "waveform": { "Dc": { "value": 100.0 } } });
    let lisn = json!({ "l": 5e-5, "c_supply": 1e-6, "c_couple": 1e-7, "r_measure": 50.0,
                       "r_bleed": 1e6 });
    let coil = json!({ "l": 1e-5, "i0": 0.0 });
    let wire = |a: [i32; 2], b: [i32; 2]| json!({ "points": [{ "x": a[0], "y": a[1] }, { "x": b[0], "y": b[1] }] });
    json!({
        "format_version": 1,
        "symbols": [
            part("V1", "voltage_source", dc, -14, 0, 0),
            part("LISN1", "lisn", lisn, 0, 0, 0),
            part("L1", "inductor", coil.clone(), 8, -2, 270),
            part("L2", "inductor", coil, 8, 2, 270),
            part("C1", "capacitor", json!({ "c": 1e-6, "v0": 100.0 }), 14, 0, 0),
            { "name": "", "kind": "ground", "position": { "x": 0, "y": 4 } },
            label("out_1", 14, -2), label("out_2", 14, 2),
        ],
        "wires": [
            wire([-14, -2], [-3, -2]), wire([-14, 2], [-3, 2]),
            wire([3, -2], [6, -2]), wire([3, 2], [6, 2]),
            wire([10, -2], [14, -2]), wire([10, 2], [14, 2]),
        ],
        "junctions": []
    })
}

/// Insertion loss of the differential mode and output impedance of the L-C half section in closed
/// form.
#[test]
fn response_of_an_lc_filter_in_closed_form() {
    let r = tools::call(
        "emc_filter_response",
        &json!({ "schematic": lc_filter(), "converter": ["out_1", "out_2"], "points": 30,
                 "parts": ["L1", "L2", "C1"],
                 "operating_point": { "v": 100.0, "p": 100.0 } }),
    )
    .unwrap();
    assert_eq!(r["parts"].as_array().unwrap().len(), 3);
    let (l, c) = (2.0 * 1e-5, 1e-6);
    let points = r["insertion_loss"].as_array().unwrap();
    assert_eq!(points.len(), 30);
    // Terminations of 50 Ω: Z_S + jωL in series, C across the load:
    // IL = |(Z_S + jωL)·(1 + jωC·Z_L) + Z_L|/(Z_S + Z_L).
    let z = 50.0;
    for p in points {
        let w = 2.0 * PI * num(&p["f"]);
        let re = 2.0 * z - w * w * l * c * z;
        let im = w * l + w * c * z * z;
        let want = 20.0 * (re.hypot(im) / (2.0 * z)).log10();
        assert!((num(&p["dm"]) - want).abs() < 1e-3, "{p} instead of {want}");
    }
    for p in r["output_impedance"].as_array().unwrap() {
        let w = 2.0 * PI * num(&p["f"]);
        let want = w * l / (1.0 - w * w * l * c).abs();
        assert!((num(&p["z"]) / want - 1.0).abs() < 1e-3, "{p} {want}");
    }
    // Resonance at 1/(2π√(LC)) = 35.6 kHz without damping: the converter can oscillate.
    let top = &r["impedance_maxima"][0];
    assert!((num(&top["f"]) / 35.59e3 - 1.0).abs() < 0.01, "{top}");
    assert!(num(&r["stability_margin"]) < 0.0);
    let e = |a: Value| tools::call("emc_filter_response", &a).unwrap_err();
    assert!(e(json!({ "schematic": lc_filter() })).contains("converter"));
    assert!(e(json!({ "schematic": lc_filter(), "converter": ["out_1", "x"] })).contains("\"x\""));
    assert!(e(json!({ "schematic": lc_filter(), "convertor": [] })).contains("convertor"));
    for (v, p) in [(0.0, 100.0), (100.0, 0.0), (100.0, -5.0)] {
        let bad = json!({ "schematic": lc_filter(), "converter": ["out_1", "out_2"],
                          "operating_point": { "v": v, "p": p } });
        assert!(e(bad).contains("operating_point"));
    }
    // Both given: the schematic counts, and a note says so.
    let both = json!({ "schematic": lc_filter(), "project": project(), "points": 0,
                       "converter": ["out_1", "out_2"] });
    let r = tools::call("emc_filter_response", &both).unwrap();
    assert!(
        r["notes"].to_string().contains("project was ignored"),
        "{r}"
    );
}

/// The design for the project of the app; its schematic gives the same levels again and its filter
/// has a response.
#[test]
fn the_designed_filter_keeps_the_reserve_in_a_new_calculation() {
    let ctx = ToolContext {
        project: Some(project()),
        ..ToolContext::default()
    };
    let r = tools::call_with(
        "emc_filter_design",
        &json!({ "c_y_max": 47e-9, "stages": 2, "reserve": 6, "with_schematic": true }),
        &ctx,
    )
    .unwrap();
    assert!(num(&r["before"]["smallest_margin"]) < -40.0);
    let after = num(&r["after"]["smallest_margin"]);
    assert!(after >= 6.0, "{after}");
    assert_eq!(r["keeps_the_reserve"], true);
    assert_eq!(r["values"]["stages"], 2);
    // Both stages together stay below the given capacitance,
    // together with the 4.7 nF per line that are drawn.
    assert!((num(&r["c_y_drawn"]) - 4.7e-9).abs() < 1e-15);
    assert_eq!(r["c_y_elsewhere"], json!(["Q2"]));
    assert!(r["notes"].to_string().contains("reference of Q2"));
    assert!(2.0 * num(&r["values"]["c_y"]) <= 47e-9 - 4.7e-9);
    let notes = r["notes"].to_string();
    assert!(notes.contains("assumed") && notes.contains("not measured"));
    assert!(!notes.contains("passed"));

    let mut p = project();
    p["format_version"] = json!(17);
    let mut s = r["schematic"].clone();
    s.as_object_mut().unwrap().remove("format_version");
    p["study"]["schematic"] = s;
    p["study"]["analysis"]["emc"]["filter"] = r["filter"].clone();
    let again = tools::call(
        "conducted_emission",
        &json!({ "project": p, "max_lines": 0 }),
    );
    let again = again.unwrap();
    let margin = again["margins"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| num(&m["worst"][0]["margin"]))
        .fold(f64::INFINITY, f64::min);
    assert!((margin - after).abs() < 1e-6, "{margin} {after}");
    let response = tools::call("emc_filter_response", &json!({ "project": p, "points": 2 }));
    let response = response.unwrap();
    // The damping branch lies between the lines on the converter side, like the DC link.
    let found = |list: &str, name: &Value| response[list].as_array().unwrap().contains(name);
    for name in r["parts"].as_array().unwrap() {
        assert!(found("parts", name) || found("link", name), "{name}");
    }
    assert!(!r["damping"].is_null() && found("link", &json!("C1")));
}

#[test]
fn a_point_of_the_trade_off_is_a_single_calculation() {
    let r = tools::call(
        "emc_trade_off",
        &json!({ "project": project(), "r_g_on": [5, 20], "r_th": 1.0 }),
    )
    .unwrap();
    let points = r["points"].as_array().unwrap();
    assert_eq!(points.len(), 2);
    let edges = &project()["study"]["analysis"]["emc"]["edges"];
    let single = emission(json!({
        "drive": { "v_on": edges["drive"]["v_on"], "v_off": edges["drive"]["v_off"],
                   "r_g_on": 20, "r_g_off": points[1]["r_g_off"],
                   "t_edge": edges["drive"]["t_edge"] },
        "device": edges["device"], "l_stray": edges["l_stray"], "t_dead": edges["t_dead"],
        "r_th": 1.0,
    }));
    let result = &points[1]["result"];
    let p = num(&single["losses"]["devices_total"]);
    assert!((num(&result["p_devices"]) - p).abs() < 1e-9 * p);
    let (l, tol) = (&single["losses"], 1e-9);
    let share = num(&l["total"]) / num(&l["input_power"]);
    assert!(num(&l["total"]) >= p && (num(&l["loss_share"]) - share).abs() < tol);
    let margin = single["margins"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| num(&m["worst"][0]["margin"]))
        .fold(f64::INFINITY, f64::min);
    assert!((num(&result["worst"]["margin"]) - margin).abs() < 1e-9);
    // A larger gate resistance costs losses.
    assert!(num(&result["p_devices"]) > num(&points[0]["result"]["p_devices"]));
    assert!(points.iter().any(|p| p["pareto"] == true));
}

#[test]
fn bad_arguments_are_errors() {
    let e = |tool: &str, more: Value| {
        let mut a = json!({ "project": project() });
        for (k, v) in more.as_object().unwrap() {
            a[k] = v.clone();
        }
        tools::call(tool, &a).unwrap_err()
    };
    let design = "emc_filter_design";
    assert!(e(design, json!({})).contains("c_y_max"));
    let both = json!({ "c_y_max": 1e-9, "leakage": { "i": 1e-3, "v": 230, "f": 50 } });
    assert!(e(design, both).contains("either"));
    assert!(e(design, json!({ "c_y_max": 2e-8, "limits": [] })).contains("limit"));
    assert!(e(design, json!({ "c_y_max": 2e-8, "material": "N87" })).contains("N87"));
    assert!(e(design, json!({ "c_y_max": 2e-8, "stage": 2 })).contains("stage"));
    assert!(e("emc_trade_off", json!({})).contains("r_g_on"));
    let igbt = json!({ "igbt": "example-detailed-igbt-1200v" });
    assert!(e("conducted_emission", igbt).contains("drive"));
    assert!(e(
        "conducted_emission",
        json!({ "igbts": [{ "element": "Q1", "device": "x" }] })
    )
    .contains("real"));
}
