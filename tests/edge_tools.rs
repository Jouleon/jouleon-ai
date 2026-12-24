//! `double_pulse_test` and `switching_edge` through `tools::call`: they give what `jouleon_io::detail`
//! gives (verified there and in `jouleon-core`).

use jouleon_ai::tools;
use jouleon_core::circuit::detailed::GateDrive;
use jouleon_io::detail::DoublePulseSetup;
use jouleon_library::find_detailed_mosfet;
use serde_json::{json, Value};

const DEVICE: &str = "example-detailed-sic-1200v";

fn call(tool: &str, args: Value) -> Result<Value, String> {
    tools::call(tool, &args)
}

fn drive() -> Value {
    json!({ "v_on": 15, "v_off": -4, "r_g_on": 10, "r_g_off": 5 })
}

fn pulse() -> Value {
    json!({ "device": DEVICE, "v_bus": 800, "i_load": 30, "drive": drive(), "l_loop": 20e-9 })
}

fn with(mut a: Value, more: Value) -> Value {
    for (k, v) in more.as_object().unwrap() {
        a[k] = v.clone();
    }
    a
}

#[test]
fn double_pulse_is_that_of_the_io_crate() {
    let more = json!({ "currents": [15, 30], "points": 5 });
    let r = call("double_pulse_test", with(pulse(), more)).unwrap();
    let want = DoublePulseSetup {
        v_bus: 800.0,
        i_load: 30.0,
        t_j: 25.0,
        device: find_detailed_mosfet(DEVICE).unwrap(),
        freewheel: None,
        drive: GateDrive {
            v_on: 15.0,
            v_off: -4.0,
            r_g_on: 10.0,
            r_g_off: 5.0,
            t_edge: 5e-9,
        },
        l_loop: 20e-9,
        r_loop: 0.0,
        c_load: 0.0,
    }
    .run()
    .unwrap();
    assert_eq!(r["turn_on"]["energy"], json!(want.on.energy));
    assert_eq!(r["turn_off"]["v_ds_peak"], json!(want.off.v_ds_peak));
    assert_eq!(r["e_rec"], json!(want.e_rec));
    assert_eq!(r["table"][1]["e_off"], json!(want.off.energy));
    assert!(r["table"][0]["e_on"].as_f64() < r["table"][1]["e_on"].as_f64());
    let v = r["waveforms"]["turn_on"]["devices"]["dut"]["v_ds"]
        .as_array()
        .unwrap();
    assert_eq!(v.len(), 5);
    assert!(v[0].as_f64().unwrap() > 790.0 && v[4].as_f64().unwrap() < 50.0);
    assert!(r["notes"].to_string().contains("invented values"));
    assert_eq!(r["loss"], json!(want.loss()));
    assert_eq!(r["table"][1]["loss"], r["loss"]);
    assert_eq!(r["notes"].as_array().unwrap().len(), 2, "{}", r["notes"]);
    let long = call(
        "double_pulse_test",
        with(pulse(), json!({ "l_loop": 100e-9 })),
    )
    .unwrap();
    let notes = long["notes"].to_string();
    assert!(notes.contains("other MOSFET: the peak voltage") && notes.contains("parasitic"));
}

#[test]
fn double_pulse_takes_datasheet_values_and_names_errors() {
    let mut d = serde_json::to_value(find_detailed_mosfet(DEVICE).unwrap()).unwrap();
    let same = call("double_pulse_test", with(pulse(), json!({ "device": d }))).unwrap();
    assert_eq!(
        same["turn_on"],
        call("double_pulse_test", pulse()).unwrap()["turn_on"]
    );
    assert!(same.get("waveforms").is_none() && same.get("table").is_none());
    // A misspelt key is an error, not a device without a body diode.
    let mut wrong = d.clone();
    let body = wrong.as_object_mut().unwrap().remove("body").unwrap();
    wrong["body_diode"] = body.clone();
    let e =
        |d: &Value| call("double_pulse_test", with(pulse(), json!({ "device": d }))).unwrap_err();
    assert!(e(&wrong).contains("unknown key \"body_diode\""));
    let mut wrong = d.clone();
    wrong["body"]["Recovery"] = json!({});
    assert!(e(&wrong).contains("device.body: unknown key"));
    // A part from a datasheet, as the schema describes it.
    let mut part = d.clone();
    part["id"] = json!("PART-1");
    part["source"] = json!({
        "kind": "datasheet", "title": "PART-1", "manufacturer": "M", "revision": "1", "page": "3",
        "extracted_by": { "method": "ai_import", "reviewer": "Ada" },
    });
    let r = call(
        "double_pulse_test",
        with(pulse(), json!({ "device": part })),
    )
    .unwrap();
    assert_eq!(r["turn_on"], same["turn_on"]);
    assert!(!r["notes"].to_string().contains("invented"));
    // A real built-in part: its description names the limits of the record.
    let r = call(
        "double_pulse_test",
        with(pulse(), json!({ "device": "G3R40MT12K" })),
    )
    .unwrap();
    let notes = r["notes"].to_string();
    assert!(notes.contains("G3R40MT12K: ") && notes.contains("175 °C"));
    assert!(!notes.contains("invented"));
    // Two real parts: a note for each; the same part twice: one note.
    let notes = |more: Value| -> Vec<String> {
        let r = call("double_pulse_test", with(pulse(), more)).unwrap();
        let notes = r["notes"].as_array().unwrap().iter();
        notes
            .map(|n| n.as_str().unwrap().to_owned())
            .filter(|n| n.starts_with("G3") || n.starts_with("example-"))
            .collect()
    };
    let n = notes(json!({ "device": "G3F25MT06K", "freewheel": "G3R40MT12K" }));
    assert_eq!(n.len(), 2, "{n:?}");
    assert!(n[0].starts_with("G3F25MT06K: ") && n[0].contains("8 Ω"));
    assert!(n[1].starts_with("G3R40MT12K: ") && n[1].contains("175 °C"));
    let n = notes(json!({ "device": "G3R40MT12K", "freewheel": "G3R40MT12K" }));
    assert_eq!(n.len(), 1, "{n:?}");
    let n = notes(json!({ "device": "G3R40MT12K", "freewheel": DEVICE }));
    assert!(n.len() == 2 && n[1].contains("invented"), "{n:?}");
    // The caller's own values under the name of a built-in part.
    let mut own = serde_json::to_value(find_detailed_mosfet("G3R40MT12K").unwrap()).unwrap();
    own["r_g_int"] = json!(2);
    let n = notes(json!({ "device": own }));
    assert_eq!(
        n,
        ["G3R40MT12K: values given here, not those of the built-in part"]
    );
    d["r_g_int"] = json!(-1);
    let e = |more: Value| call("double_pulse_test", with(pulse(), more)).unwrap_err();
    assert!(e(json!({ "device": d })).contains("r_g_int"));
    assert!(e(json!({ "device": "NO-SUCH-PART" })).contains("datasheet values"));
    assert!(e(json!({ "device": 4 })).contains("device"));
    assert!(e(json!({ "l_loop": 0 })).contains("l_loop"));
    assert!(e(json!({ "points": 201 })).contains("200"));
    assert!(e(json!({ "currents": vec![1; 13] })).contains("12"));
    assert!(e(json!({ "rg": 3 })).contains("rg"));
}

fn buck() -> Value {
    serde_json::from_str(include_str!(
        "shared/jouleon-io/data/schematic_buck.jsch.json"
    ))
    .unwrap()
}

#[test]
fn an_edge_is_listed_and_calculated() {
    let run = json!({ "schematic": buck(), "t_stop": 20e-6, "dt_max": 0.1e-6 });
    let list = call("switching_edge", run.clone()).unwrap();
    let edges = list["edges"].as_array().unwrap();
    assert!(edges.len() > 2, "{list}");
    let edge = edges
        .iter()
        .find(|e| e["on"] == true && e["t"].as_f64().unwrap() > 1e-6)
        .unwrap();
    let (t, name) = (
        edge["t"].as_f64().unwrap(),
        edge["element"].as_str().unwrap(),
    );
    assert!(call(
        "switching_edge",
        with(run.clone(), json!({ "element": "R9" }))
    )
    .unwrap_err()
    .contains("no edge"));
    let look = json!({
        "t_edge": t + 1e-9, "element": name, "device": DEVICE, "drive": drive(),
        "l_stray": 5e-9, "t_dead": 60e-9, "points": 20,
    });
    let r = call("switching_edge", with(run.clone(), look.clone())).unwrap();
    assert_eq!(r["edge"], *edge);
    assert!((r["window"]["t_start"].as_f64().unwrap() - (t - 150e-9)).abs() < 1e-15);
    let d = r["devices"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["element"] == name)
        .unwrap();
    assert!(d["heat"].as_f64().unwrap() > 0.0, "{d}");
    let w = &r["waveforms"]["devices"][name]["v_ds"];
    assert!(
        w[0].as_f64().unwrap() > 40.0 && w[19].as_f64().unwrap() < 5.0,
        "{w}"
    );

    // The limits of a real part that stands in for one MOSFET of the schematic.
    let real = json!({ "devices": [{ "element": name, "device": "G3F25MT06K" }] });
    let r = call(
        "switching_edge",
        with(run.clone(), with(look.clone(), real)),
    )
    .unwrap();
    assert!(r["notes"].to_string().contains("G3F25MT06K: "), "{r}");

    let e = |more: Value| {
        call(
            "switching_edge",
            with(run.clone(), with(look.clone(), more)),
        )
    };
    assert!(e(json!({ "element": "R9" }))
        .unwrap_err()
        .contains("no edge"));
    assert!(e(json!({ "device": null })).unwrap_err().contains("device"));
    let other = json!({ "devices": [{ "element": "R9", "device": DEVICE }] });
    assert!(e(other).unwrap_err().contains("R9"));
}
