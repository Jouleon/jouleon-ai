//! `circuit_losses`, `nonlinear_characteristic`, the characteristics in `transient_simulate` and
//! `schematic_create`, and the load profile of an own circuit (jouleon/jouleon#421 to #424).
//!
//! The expected values are hand calculations; the models are checked in `jouleon-core` and
//! `jouleon-io`.

use jouleon_ai::tools::{call, call_with, ToolContext};
use serde_json::{json, Value};

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn close(got: f64, want: f64, tolerance: f64) {
    assert!(
        (got / want - 1.0).abs() < tolerance,
        "{got} instead of {want}"
    );
}

/// A symbol: name, kind, params, library part and nets ("0": ground).
type Part<'a> = (&'a str, &'a str, Value, Option<&'a str>, &'a [&'a str]);

/// A project with a schematic of `parts` joined by net labels.
fn project(parts: &[Part], analysis: Value) -> Value {
    let mut symbols = Vec::new();
    for (k, (name, kind, params, part, nets)) in parts.iter().enumerate() {
        let at = json!({ "x": 20 * k, "y": 0 });
        let mut s = json!({ "name": name, "kind": kind, "position": at });
        if !params.is_null() {
            s["params"] = params.clone();
        }
        if let Some(p) = part {
            s["part"] = json!(p);
        }
        let symbol: jouleon_io::schematic::Symbol = serde_json::from_value(s.clone()).unwrap();
        symbols.push(s);
        for (p, net) in symbol.pins().iter().zip(*nets) {
            let position = json!({ "x": p.x, "y": p.y });
            symbols.push(match *net {
                "0" => json!({ "name": "", "kind": "ground", "position": position }),
                net => json!({ "name": "", "kind": "net_label", "params": { "net": net },
                               "position": position }),
            });
        }
    }
    let part = json!({ "id": "p1", "library_id": "example-si-100v", "kind": "mosfet" });
    json!({
        "format_version": 20, "name": "test", "units": "si", "parts": [part],
        "thermal": { "type": "per_device", "t_ambient": 25.0, "devices": [] },
        "study": { "type": "circuit", "analysis": analysis,
                   "schematic": { "format_version": 1, "title": "test", "symbols": symbols,
                                  "wires": [], "junctions": [] } },
        "simulation": { "mode": "analytic" },
    })
}

/// 60 A from source to drain of a synchronous rectifier that conducts all the time (4 mΩ at 25 °C, +0.7 %/K:
/// 14.4 W at 25 °C), its case (Z_th,jc = 0.15 K/W (0.2 ms) + 0.35 K/W (5 ms)) through 1.5 K/W at the ambient.
fn heated(analysis: Value) -> Value {
    mounted("case", analysis)
}

/// [`heated`] with the case on the net `at`: "case" or "amb" (directly at the ambient).
fn mounted(at: &str, analysis: Value) -> Value {
    let gate = json!({ "f_sw": 1e4, "duty": 0.5, "phase": 0.0, "t_dead": 0.0,
                       "complementary": false });
    let mosfet = json!({ "r_on": 4e-3, "r_off": 1e9, "gate": gate, "synchronous_rectifier": true });
    let dc = json!({ "waveform": { "Dc": { "value": 60.0 } } });
    let heat = json!({ "device": "M1", "at": "case" });
    let mut parts = vec![
        ("I1", "current_source", dc, None, &["0", "a"][..]),
        ("M1", "mosfet", mosfet, Some("p1"), &["0", "a"]),
        ("TA", "thermal_ambient", Value::Null, None, &["amb"]),
    ];
    let on = [at];
    parts.push(("Q1", "device_heat", heat, None, &on));
    if at == "case" {
        let r = json!({ "r_th": 1.5 });
        parts.push(("Rt", "thermal_resistor", r, None, &["case", "amb"]));
    }
    project(&parts, analysis)
}

fn short() -> Value {
    json!({ "t_stop": 1e-3, "h_max": 1e-6 })
}

/// With R_th = 2 K/W: ΔT = 2·14.4·(1 + 0.007·ΔT), so ΔT = 28.8/(1 − 0.2016) = 36.07 K.
const RISE: f64 = 28.8 / (1.0 - 0.2016);

#[test]
fn the_steady_state_of_a_drawn_thermal_network() {
    let args = json!({ "project": heated(short()), "signals": ["V(a)"], "max_points": 10 });
    let r = call("circuit_losses", &args).unwrap();
    let d = &r["devices"][0];
    assert_eq!(
        (&d["name"], &d["library_id"]),
        (&json!("M1"), &json!("example-si-100v"))
    );
    close(num(&d["t_j_c"]) - 25.0, RISE, 1e-3);
    close(num(&d["total_w"]), RISE / 2.0, 1e-3);
    assert_eq!(d["t_j_peak_c"], Value::Null);
    let node = |r: &Value, name: &str| {
        let nodes = r["thermal_nodes"].as_array().unwrap();
        num(&nodes.iter().find(|n| n["name"] == name).unwrap()["t_c"])
    };
    close(node(&r, "case") - 25.0, 0.75 * RISE, 1e-3);
    assert_eq!(r["series"]["signals"]["V(a)"]["unit"], "V");
    assert_eq!(r["warnings"], json!([]));
    // The open project is used when none is given, and the app shows the same numbers.
    let ctx = ToolContext::with_project(heated(short())).unwrap();
    let args = json!({ "signals": ["V(a)"], "max_points": 10 });
    assert_eq!(call_with("circuit_losses", &args, &ctx).unwrap(), r);
    let doc = jouleon_io::ProjectDocument::from_json(&heated(short()).to_string()).unwrap();
    let app = jouleon_ai::app_actions::run_result(&doc).unwrap();
    assert_eq!(app["devices"][0]["t_j_c"], d["t_j_c"]);
    assert_eq!(app["thermal_nodes"], r["thermal_nodes"]);
}

/// The on-state resistance stays that of 25 °C during the run and the case at the ambient: T_j follows Z_th,jc.
#[test]
fn the_temperature_over_time_follows_the_impedance() {
    let settings = json!({ "update_interval": 3e-3 });
    let args = json!({ "project": mounted("amb", short()), "t_stop": 3e-3, "dt_max": 3e-6, "period": 1e-3,
                       "junction_over_time": settings, "max_points": 100 });
    let r = call("circuit_losses", &args).unwrap();
    let s = &r["series"];
    let of = |name: &str| s["signals"][name]["values"].as_array().unwrap();
    let t = s["t_s"].as_array().unwrap();
    assert!(t.len() <= 101 && t.len() == of("T(M1)").len());
    for (t, y) in t.iter().zip(of("T(M1)")) {
        let z = |r: f64, tau: f64| r * (1.0 - (-num(t) / tau).exp());
        let want = 25.0 + 14.4 * (z(0.15, 2e-4) + z(0.35, 5e-3));
        assert!(
            (num(y) - want).abs() < 0.03,
            "{y} °C instead of {want} at {t} s"
        );
    }
    close(num(of("P(M1)").last().unwrap()), 14.4, 1e-3);
    assert_eq!(s["signals"]["P(M1)"]["unit"], "W");
    let peak = num(&r["devices"][0]["t_j_peak_c"]);
    assert!(peak > num(&r["devices"][0]["t_j_c"]));
    assert_eq!(r["window_s"], json!([2e-3, 3e-3]));
    // From the steady state nothing changes.
    let args = json!({ "project": heated(short()), "junction_over_time": {
                           "start": { "type": "steady_state" }, "update_interval": 1e-4 } });
    let r = call("circuit_losses", &args).unwrap();
    close(num(&r["devices"][0]["t_j_c"]) - 25.0, RISE, 1e-3);
}

/// 10 W into 3 J/K with 2 K/W to ambient and no circuit at all: τ = 6 s, 25 °C + 20 K·(1 − e^(−t/τ)).
#[test]
fn a_thermal_network_alone() {
    let ends = &["n", "amb"][..];
    let parts = [
        ("P1", "heat_source", json!({ "p": 10.0 }), None, ends),
        (
            "C1",
            "thermal_capacitor",
            json!({ "c_th": 3.0 }),
            None,
            ends,
        ),
        ("Rt", "thermal_resistor", json!({ "r_th": 2.0 }), None, ends),
        ("TA", "thermal_ambient", Value::Null, None, &["amb"]),
    ];
    let p = project(&parts, json!({ "t_stop": 1.0, "h_max": 1e-6 }));
    let r = call("circuit_losses", &json!({ "project": p, "t_stop": 12.0 })).unwrap();
    close(num(&r["thermal_nodes"][0]["t_c"]), 45.0, 1e-9);
    let (t, y) = (&r["series"]["t_s"], &r["series"]["signals"]["T(n)"]);
    assert_eq!(y["unit"], "°C");
    for (t, y) in (t.as_array().unwrap().iter()).zip(y["values"].as_array().unwrap()) {
        close(num(y), 45.0 - 20.0 * (-num(t) / 6.0).exp(), 1e-9);
    }
    // The transient of the circuit alone has nothing to simulate and says so.
    let s = &p["study"]["schematic"];
    let args = json!({ "schematic": s, "t_stop": 1e-3, "dt_max": 1e-6, "sample_times": [1e-3] });
    let e = call("schematic_simulate", &args).unwrap_err();
    assert!(e.contains("circuit_losses"), "{e}");
}

#[test]
fn wrong_settings_of_the_own_circuit_are_errors() {
    let e = |args: Value| call("circuit_losses", &args).unwrap_err();
    let mut fixed = heated(short());
    fixed["study"]["junction_temperature"] = json!(100.0);
    let text = e(json!({ "project": fixed, "junction_over_time": {} }));
    assert!(text.contains("fixed junction temperature"), "{text}");
    let text = e(json!({ "project": heated(short()), "signals": ["T(M1)"] }));
    assert!(text.contains("need junction_over_time"), "{text}");
    let over =
        json!({ "project": heated(short()), "junction_over_time": {}, "signals": ["T(M9)"] });
    let text = e(over);
    assert!(text.contains("T(M1), P(M1)"), "{text}");
    let text = e(json!({ "project": heated(short()), "junction_over_time": { "step": 1.0 } }));
    assert!(text.contains("step"), "{text}");
    let start = json!({ "start": { "type": "ambient", "t": 50.0 } });
    let text = e(json!({ "project": heated(short()), "junction_over_time": start }));
    assert!(text.contains("start: unknown field t"), "{text}");
    let text = e(json!({ "project": heated(short()), "t_stop": -1.0 }));
    assert!(text.contains("t_stop"), "{text}");
}

/// 60 A for 2 s, then 0 A: the end of each step is its steady state.
#[test]
fn a_load_profile_with_a_parameter_of_the_circuit() {
    let csv = "time [s];I1.value [A]\n0;60\n2;0\n4;0\n";
    let args = json!({ "project": heated(short()), "load_profile_csv": csv });
    let r = call("load_profile_simulate", &args).unwrap();
    assert_eq!(r["devices"][0]["part"], "M1");
    close(num(&r["devices"][0]["t_j_max_c"]) - 25.0, RISE, 1e-3);
    let profile = json!({ "channels": [], "time": [0.0, 2.0, 4.0], "values": [[60.0], [0.0], [0.0]],
                          "circuit_channels": [{ "symbol": "I1", "parameter": "value" }] });
    let args = json!({ "project": heated(short()), "load_profile": profile });
    assert_eq!(
        call("load_profile_simulate", &args).unwrap()["devices"],
        r["devices"]
    );
}

/// Without a gap L = µ_0·µ_r·N²·A_e/l_e, and the flux linkage is N·A_e·B.
#[test]
fn the_characteristic_of_a_core() {
    let core = json!({ "core": "example-toroid", "material": "example-ferrite", "turns": 20,
                       "fringing": false, "t_core": 25.0, "i_max": 50.0 });
    let r = call(
        "nonlinear_characteristic",
        &json!({ "core": core.clone(), "points": 51 }),
    )
    .unwrap();
    let g = jouleon_library::find_magnetic_core("example-toroid").unwrap();
    let g = g.core_geometry().unwrap();
    let m = jouleon_library::find_magnetic_material("example-ferrite").unwrap();
    let m = m.design_material().unwrap();
    let mu_0 = 4e-7 * std::f64::consts::PI;
    let l = 400.0 * mu_0 * m.mu_r * g.a_e / g.l_e;
    close(num(&r["symbol"]["params"]["l"]), l, 1e-6);
    let mut same = core.clone();
    same["turns"] = json!(20.0);
    let args = json!({ "core": same, "points": 51 });
    assert_eq!(call("nonlinear_characteristic", &args).unwrap(), r);
    same["turns"] = json!(20.5);
    let text = call("nonlinear_characteristic", &json!({ "core": same })).unwrap_err();
    assert!(text.contains("turns must be an integer"), "{text}");
    let of = |key: &str, k: usize| num(&r["table"][key][k]);
    close(of("l_incremental", 0), l, 5e-3);
    // Far above saturation only the flux of the winding in air grows.
    assert!(of("l_incremental", 50) < 0.05 * l);
    close(of("psi", 50), of("l_apparent", 50) * 50.0, 1e-9);
    let b = of("psi", 50) / (20.0 * g.a_e);
    let want = m.b_sat_at(25.0).unwrap() + mu_0 * 20.0 * 50.0 / g.l_e;
    close(b, want, 1e-2);
}

/// The result goes unchanged into a circuit: 10 V reach the flux linkage 250 µWb after 25 µs.
#[test]
fn a_saturating_inductor_in_a_simulation_and_a_schematic() {
    let knee = json!({ "type": "soft_knee", "i_sat": 20.0, "drop": 0.2, "l_min": 2e-6 });
    let args = json!({ "l": 1e-5, "saturation": knee, "up_to": 20.0, "points": 2 });
    let r = call("nonlinear_characteristic", &args).unwrap();
    close(num(&r["table"]["l_incremental"][1]), 0.8e-5, 5e-3);
    let mut l1 = json!({ "kind": "inductor", "name": "L1", "nodes": ["a", "0"] });
    for (k, v) in r["symbol"]["params"].as_object().unwrap() {
        l1[k] = v.clone();
    }
    let circuit = json!({ "elements": [
        { "kind": "voltage_source", "name": "V1", "nodes": ["a", "0"], "v": 10.0 }, l1 ] });
    let args = json!({ "circuit": circuit, "t_stop": 2.5e-5, "dt_max": 1e-7 });
    let i = num(&call("transient_simulate", &args).unwrap()["final_state"]["L1"]);
    let args = json!({ "l": 1e-5, "saturation": knee, "up_to": i, "points": 2 });
    let r = call("nonlinear_characteristic", &args).unwrap();
    close(num(&r["table"]["psi"][1]), 250e-6, 1e-3);
    // The schematic keeps the data as given.
    let r = call("schematic_create", &json!({ "circuit": circuit })).unwrap();
    let symbols = r["schematic"]["symbols"].as_array().unwrap();
    let l = symbols.iter().find(|s| s["name"] == "L1").unwrap();
    assert_eq!(l["params"]["saturation"], knee);
    assert_eq!(r["elements"][1]["kind"], "inductor");
}

/// 1 A into 22 µF with C(v)/C falling from 1 to 0.8 at 6 V and to 0.5 at 12 V: q(12 V) = C·(6·0.9 + 6·0.65) V.
#[test]
fn a_ceramic_capacitor_with_its_derating() {
    let bias = json!({ "type": "derating", "v": [0.0, 6.0, 12.0], "ratio": [1.0, 0.8, 0.5] });
    let q = 22e-6 * 9.3;
    let r = call(
        "nonlinear_characteristic",
        &json!({ "c": 22e-6, "bias": bias, "up_to": 12.0 }),
    )
    .unwrap();
    close(
        num(r["table"]["q"].as_array().unwrap().last().unwrap()),
        q,
        1e-3,
    );
    assert_eq!(r["symbol"]["kind"], "capacitor");
    let circuit = json!({ "elements": [
        { "kind": "current_source", "name": "I1", "nodes": ["0", "a"], "i": 1.0 },
        { "kind": "capacitor", "name": "C1", "nodes": ["a", "0"], "c": 22e-6, "bias": bias } ] });
    let args = json!({ "circuit": circuit, "t_stop": q, "dt_max": 1e-6 });
    let r = call("transient_simulate", &args).unwrap();
    close(num(&r["final_state"]["C1"]), 12.0, 1e-3);
}

#[test]
fn wrong_characteristics_are_errors() {
    let e = |args: Value| call("nonlinear_characteristic", &args).unwrap_err();
    let knee = json!({ "type": "soft_knee", "i_sat": 20.0, "drop": 0.2, "l_min": 2e-6 });
    for args in [
        json!({}),
        json!({ "l": 1e-5 }),
        json!({ "l": 1e-5, "c": 1e-6, "saturation": knee }),
    ] {
        assert!(e(args).contains("give one of"));
    }
    let text = e(json!({ "l": 1e-5, "saturation": { "type": "soft_knee" } }));
    assert!(
        text.contains("saturation:") && text.contains("i_sat"),
        "{text}"
    );
    let text = e(json!({ "l": 1e-5, "saturation": knee, "up_to": 0.0 }));
    assert!(text.contains("up_to"), "{text}");
    let circuit = json!({ "elements": [
        { "kind": "capacitor", "name": "C1", "nodes": ["a", "0"], "c": 1e-6,
          "bias": { "type": "derating", "v": [0.0, 1.0], "ratio": [1.0, -0.5] } } ] });
    let args = json!({ "circuit": circuit, "t_stop": 1e-3, "dt_max": 1e-6 });
    let text = call("transient_simulate", &args).unwrap_err();
    assert!(text.contains("C1"), "{text}");
    // Neither a misspelt key nor data at the wrong element is ignored.
    let mut typo = knee.clone();
    typo["isat"] = json!(10.0);
    let element = |kind: &str, value: &str, x: f64, saturation: &Value| {
        let mut e = json!({ "kind": kind, "name": "X1", "nodes": ["a", "0"] });
        (e[value], e["saturation"]) = (json!(x), saturation.clone());
        let source =
            json!({ "kind": "voltage_source", "name": "V1", "nodes": ["a", "0"], "v": 1.0 });
        let circuit = json!({ "elements": [source, e] });
        let args = json!({ "circuit": circuit, "t_stop": 1e-3, "dt_max": 1e-6 });
        call("transient_simulate", &args).unwrap_err()
    };
    let text = element("inductor", "l", 1e-5, &typo);
    assert!(text.contains("saturation: unknown field isat"), "{text}");
    let text = element("resistor", "r", 1.0, &knee);
    assert!(
        text.contains("saturation belongs to an element of the kind inductor"),
        "{text}"
    );
}

/// 10 V across 10 Ω at 25 °C on 5 K/W: 75 °C, and with α = 0.004 1/K θ·(1 + α·θ) = 50 K.
#[test]
fn a_resistor_heats_the_drawn_network() {
    let with = |tc: f64| {
        let v = json!({ "waveform": { "Dc": { "value": 10.0 } } });
        let parts = [
            ("V1", "voltage_source", v, None, &["a", "0"][..]),
            (
                "R1",
                "resistor",
                json!({ "r": 10.0, "tc": tc }),
                None,
                &["a", "0"],
            ),
            (
                "H1",
                "device_heat",
                json!({ "device": "R1" }),
                None,
                &["body"],
            ),
            (
                "Rt",
                "thermal_resistor",
                json!({ "r_th": 5.0 }),
                None,
                &["body", "amb"],
            ),
            ("TA", "thermal_ambient", Value::Null, None, &["amb"]),
        ];
        let mut p = project(&parts, short());
        p["format_version"] = json!(24);
        p
    };
    let args = json!({ "project": with(0.0), "junction_over_time": {} });
    let r = call("circuit_losses", &args).unwrap();
    assert_eq!(
        (&r["devices"], &r["device_loss_w"]),
        (&json!([]), &json!(0.0))
    );
    let x = &r["resistors"][0];
    assert_eq!(x["name"], "R1");
    close(num(&x["loss_w"]), 10.0, 1e-9);
    assert_eq!(r["series"]["signals"]["T(R1)"]["unit"], "°C");
    assert_eq!(r["series"]["signals"]["P(R1)"]["unit"], "W");

    let r = call("circuit_losses", &json!({ "project": with(0.004) })).unwrap();
    let x = &r["resistors"][0];
    let rise = (-1.0 + (1.0f64 + 4.0 * 0.004 * 50.0).sqrt()) / (2.0 * 0.004);
    close(num(&x["t_c"]) - 25.0, rise, 1e-4);
    close(num(&x["loss_w"]), rise / 5.0, 1e-4);
    close(num(&x["r_ohm"]), 10.0 * (1.0 + 0.004 * rise), 1e-4);
    let doc = jouleon_io::ProjectDocument::from_json(&with(0.004).to_string()).unwrap();
    let app = jouleon_ai::app_actions::run_result(&doc).unwrap();
    assert_eq!(app["resistors"], r["resistors"]);
}
