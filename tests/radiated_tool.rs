//! `radiated_emission` through `tools::call`: it gives what `jouleon_io::emc` gives (the model is checked in
//! `jouleon-core` against closed forms and an independent calculation, jouleon/jouleon#453).

use jouleon_ai::tools::{self, ToolContext};
use jouleon_core::circuit::Control;
use jouleon_io::emc::{analyse_project_radiated, analyse_radiated, RadiatedSettings};
use jouleon_io::{Project, Study};
use serde_json::{json, Value};

fn call(args: Value) -> Result<Value, String> {
    tools::call("radiated_emission", &args)
}

fn sources() -> Value {
    json!([
        { "name": "DC input", "type": "cable", "length": 1.5,
          "current": { "f": [30e6, 300e6], "level": [30.0, 10.0] } },
        { "name": "Bus bar", "type": "loop", "area": 1e-3 }
    ])
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

#[test]
fn margins_and_allowed_currents_are_those_of_the_calculation() {
    let limits = json!([
        "un-r10-component-1m",
        "fcc15-class-b-3m",
        "cispr11-group1-class-b-10m"
    ]);
    let r = call(json!({ "sources": sources(), "limits": limits, "max_rows": 100 })).unwrap();
    let settings: RadiatedSettings =
        serde_json::from_value(json!({ "sources": sources(), "limits": limits })).unwrap();
    let want = analyse_radiated(&settings).unwrap();
    for (s, w) in r["setups"].as_array().unwrap().iter().zip(&want.setups) {
        assert_eq!(num(&s["distance"]), w.setup.distance);
        assert_eq!(s["limits"].as_array().unwrap().len(), 1);
        for (s, w) in s["sources"].as_array().unwrap().iter().zip(&w.sources) {
            assert_eq!(s["source"], w.source);
            for (a, w) in s["allowed_current"]
                .as_array()
                .unwrap()
                .iter()
                .zip(&w.allowed)
            {
                let smallest = w.smallest().unwrap();
                assert_eq!(num(&a["smallest"]["low"]), smallest.low);
                let rows = a["rows"].as_array().unwrap();
                assert!(rows.len() > 50 && rows.len() <= 100);
                let least = rows.iter().map(|p| num(&p["low"])).fold(f64::MAX, f64::min);
                assert_eq!(least, smallest.low);
            }
            assert_eq!(s["field"].is_null(), w.field.is_none());
            assert_eq!(s["margins"].as_array().unwrap().len(), w.margins.len());
            for (m, w) in s["margins"].as_array().unwrap().iter().zip(&w.margins) {
                assert_eq!(num(&m["worst"][0]["margin"]), w.worst[0].margin);
            }
        }
    }
    let notes = r["notes"].to_string();
    assert!(
        notes.contains("estimate") && notes.contains("far end"),
        "{notes}"
    );
}

/// A curve is cut to a few rows, but its highest point stays.
#[test]
fn few_rows_keep_the_highest_point() {
    let get = |n: usize| {
        let r = call(json!({ "sources": sources(), "max_rows": n })).unwrap();
        r["setups"][1]["sources"][0]["field"]
            .as_array()
            .unwrap()
            .clone()
    };
    let highest = |rows: &[Value]| {
        rows.iter()
            .map(|p| num(&p["high"]))
            .fold(f64::MIN, f64::max)
    };
    let (few, many) = (get(4), get(100));
    assert_eq!(few.len(), 4);
    assert_eq!(highest(&few), highest(&many));
}

#[test]
fn own_limit_at_its_distance() {
    let own = json!([{ "name": "Vehicle", "setup": { "distance": 1, "site": "bench" },
                       "average": [{ "f": 30e6, "level": 40 }, { "f": 300e6, "level": 40 }] }]);
    let r = call(json!({ "sources": sources(), "own_limits": own,
                         "setups": [{ "distance": 1, "site": "bench" }] }))
    .unwrap();
    let s = &r["setups"][0]["sources"][0];
    assert_eq!(s["margins"][0]["detector"], "average");
    let far = call(json!({ "sources": sources(), "own_limits": own,
                           "setups": [{ "distance": 3, "site": "test_site" }] }))
    .unwrap();
    assert_eq!(far["setups"][0]["sources"][0]["margins"], json!([]));
    assert!(far["notes"].to_string().contains("not converted"));
}

/// The open project of the app is used without an argument.
#[test]
fn settings_of_the_project() {
    let mut p: Value = serde_json::from_str(include_str!(
        "shared/jouleon-io/data/v16_emc_half_bridge.jouleon"
    ))
    .unwrap();
    let e = call(json!({ "project": p })).unwrap_err();
    assert!(e.contains("give sources"), "{e}");
    p["format_version"] = json!(18);
    p["study"]["analysis"]["emc"]["radiated"] =
        json!({ "sources": sources(), "limits": ["un-r10-component-1m"] });
    let from_project = call(json!({ "project": p })).unwrap();
    let direct = json!({ "sources": sources(), "limits": ["un-r10-component-1m"] });
    assert_eq!(from_project, call(direct.clone()).unwrap());
    let ctx = ToolContext {
        project: Some(p.clone()),
        ..ToolContext::default()
    };
    let open = tools::call_with("radiated_emission", &json!({}), &ctx).unwrap();
    assert_eq!(open, from_project);
    assert_eq!(
        tools::call_with("radiated_emission", &direct, &ctx).unwrap(),
        from_project
    );
}

/// Currents from the circuit of the project are those of `jouleon_io::emc` (checked there against ngspice).
#[test]
fn currents_from_the_circuit() {
    let p: Value =
        serde_json::from_str(include_str!("shared/jouleon-io/data/v18_radiated.jouleon")).unwrap();
    let sources = json!([
        { "name": "DC input", "type": "cable", "length": 0.5, "circuit": { "from": "supply_cable" } },
        { "name": "Loop", "type": "loop", "area": 1e-4,
          "circuit": { "from": "element", "element": "C2" } }
    ]);
    let args = json!({ "sources": sources, "limits": ["un-r10-component-1m"],
                       "setups": [{ "distance": 1, "site": "bench" }], "max_rows": 100 });
    let e = call(args.clone()).unwrap_err();
    assert!(e.contains("needs a project"), "{e}");
    let ctx = ToolContext {
        project: Some(p.clone()),
        ..ToolContext::default()
    };
    let r = tools::call_with("radiated_emission", &args, &ctx).unwrap();

    let project = Project::from_json(&p.to_string()).unwrap();
    let Study::Circuit { analysis, .. } = &project.study else {
        unreachable!()
    };
    let mut emc = analysis.emc.clone().unwrap();
    emc.radiated = Some(serde_json::from_value(args_of_settings(&args)).unwrap());
    let want = analyse_project_radiated(&project, Some(&emc), &mut |_| Control::Continue).unwrap();
    for (s, w) in r["setups"][0]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .zip(&want.setups[0].sources)
    {
        let c = w.calculated.as_ref().unwrap();
        let rows = s["calculated_current"].as_array().unwrap();
        assert!(rows.len() > 20 && rows.len() <= 100, "{}", rows.len());
        for row in rows {
            let k = c.f.iter().position(|f| *f == num(&row["f"])).unwrap();
            assert_eq!(num(&row["peak"]), c.readings.peak[k]);
            assert_eq!(num(&row["quasi_peak"]), c.readings.quasi_peak[k]);
            assert_eq!(num(&row["average"]), c.readings.average[k]);
        }
        assert!(!s["average_field"].as_array().unwrap().is_empty());
        assert_eq!(s["margins"].as_array().unwrap().len(), w.margins.len());
        assert!(!w.margins.is_empty());
        for (m, w) in s["margins"].as_array().unwrap().iter().zip(&w.margins) {
            assert_eq!(num(&m["worst"][0]["margin"]), w.worst[0].margin);
        }
    }
    for n in want.notes.iter().map(ToString::to_string) {
        assert!(r["notes"].as_array().unwrap().contains(&json!(n)), "{n}");
    }
}

/// The part of the arguments that is `RadiatedSettings`.
fn args_of_settings(args: &Value) -> Value {
    json!({ "sources": args["sources"], "limits": args["limits"], "setups": args["setups"] })
}

#[test]
fn bad_arguments_are_errors() {
    let e = |a: Value| call(a).unwrap_err();
    assert!(e(json!({})).contains("sources"));
    assert!(e(json!({ "sources": null })).contains("give sources"));
    assert!(e(json!({ "sources": sources(), "distance": 1 })).contains("distance"));
    let one = |v: Value| json!({ "sources": [v] });
    assert!(e(one(
        json!({ "name": "a", "type": "cable", "length": 1, "area": 1 })
    ))
    .contains("area"));
    // A key with a typo is not silently ignored.
    let typo = json!({ "f": [30e6], "level": [1.0], "detectors": "average" });
    assert!(e(one(
        json!({ "name": "a", "type": "cable", "length": 1, "current": typo })
    ))
    .contains("detectors"));
    let typo = json!({ "from": "supply_cable", "element": "C1" });
    assert!(e(one(
        json!({ "name": "a", "type": "cable", "length": 1, "circuit": typo })
    ))
    .contains("element"));
    let setup = json!([{ "distance": 1, "site": "bench", "height": 1 }]);
    assert!(e(json!({ "sources": sources(), "setups": setup })).contains("height"));
    assert!(e(one(json!({ "name": "a", "type": "wire", "length": 1 }))).contains("cable or loop"));
    assert!(e(one(json!({ "name": "a", "type": "cable" }))).contains("length"));
    assert!(e(json!({ "sources": sources(), "limits": ["x"] })).contains("x"));
    assert!(e(json!({ "sources": sources(), "max_rows": 0 })).contains("max_rows"));
}
