//! `controller_design` through `tools::call` and `controller.steps` of a simulated run.
//!
//! Expected figures: `tests/oracle/v38_control_design.py` of the umbrella repo (eigenvalues of the
//! closed loop and finite differences, independent of jouleon-core).

use jouleon_ai::app_actions::{AppAction, AppHost, HeadlessApp};
use jouleon_ai::tools::call;
use serde_json::{json, Value};

fn close(got: &Value, want: f64, rel: f64) {
    let got = got.as_f64().unwrap_or_else(|| panic!("number: {got}"));
    assert!((got - want).abs() <= rel * want.abs(), "{got} != {want}");
}

/// 48 V to 12 V, 20 A, 200 kHz, 4.7 µH, 200 µF.
fn buck() -> Value {
    json!({
        "topology": "buck", "v_in": 48, "v_out": 12, "i_out": 20, "l": 4.7e-6, "c_out": 200e-6,
        "r_l": 5e-3, "r_esr": 2e-3, "f_sw": 200e3
    })
}

fn with(mut a: Value, more: Value) -> Value {
    for (k, v) in more.as_object().unwrap() {
        a[k] = v.clone();
    }
    a
}

#[test]
fn figures_of_given_gains_match_the_oracle() {
    let r = call(
        "controller_design",
        &with(
            buck(),
            json!({ "kp": 4e-3, "ki": 300, "kd": 6e-7, "t_f": 2.5e-6 }),
        ),
    )
    .unwrap();
    close(&r["duty"], 0.252083333, 1e-8);
    let f = &r["full_load"];
    close(&f["f_crossover_hz"], 7352.831, 1e-6);
    close(&f["phase_margin_deg"], 68.90014, 1e-6);
    close(&f["gain_margin"], 5.710268, 1e-6);
    close(&f["m_s"], 1.348909, 1e-6);
    close(&f["deviation_v_per_a"], 0.08574275, 1e-6);
    close(&f["t_recovery_s"], 1.85e-4, 1e-9);
    assert_eq!(r["law"], "pid");
    // PI at the smaller load.
    let r = call(
        "controller_design",
        &with(buck(), json!({ "i_out_min": 10, "kp": 1e-3, "ki": 40 })),
    )
    .unwrap();
    assert_eq!(r["law"], "pi");
    close(&r["min_load"]["gain_margin"], 2.81871, 1e-6);
    close(&r["min_load"]["phase_margin_deg"], 91.794, 1e-6);
    assert_eq!(r["full_load"]["i_out_a"], json!(20.0));
    assert_eq!(r["min_load"]["i_out_a"], json!(10.0));
}

#[test]
fn a_design_keeps_the_asked_margins() {
    let r = call(
        "controller_design",
        &with(buck(), json!({ "i_out_min": 5, "phase_margin_deg": 50 })),
    )
    .unwrap();
    for f in [&r["full_load"], &r["min_load"]] {
        assert_eq!(f["stable"], json!(true));
        assert!(f["phase_margin_deg"].as_f64().unwrap() > 49.9, "{r}");
        assert!(f["gain_margin"].as_f64().unwrap() > 1.99, "{r}");
    }
    let names: Vec<&str> = r["changes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["parameter"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "controller",
            "controller.v_ref",
            "controller.kp",
            "controller.ki",
            "controller.kd",
            "controller.t_f",
            "controller.t_sample",
            "controller.t_delay"
        ]
    );
    // The gains hold for these times only, so a default is written into the controller as well.
    let assumed = &r["assumed"];
    assert_eq!(r["changes"][6]["value"], assumed["t_sample_s"]);
    close(&assumed["t_sample_s"], 5e-6, 1e-12);
    close(&assumed["t_delay_s"], 5e-6, 1e-12);
    close(&assumed["r_l_ohm"], 5e-3, 0.0);
    close(&assumed["r_esr_ohm"], 2e-3, 0.0);
    assert_eq!(r["changes"][2]["value"], r["gains"]["kp"]);
    assert!(r["applied"].as_str().unwrap().starts_with("no"));
    let r = call(
        "controller_design",
        &with(
            buck(),
            json!({ "law": "pi", "t_sample": 1e-5, "t_delay": 5e-6 }),
        ),
    )
    .unwrap();
    let changes = r["changes"].to_string();
    assert!(!changes.contains("controller.kd"));
    close(&r["changes"][4]["value"], 1e-5, 0.0);
    close(&r["changes"][5]["value"], 5e-6, 0.0);
}

#[test]
fn warnings_and_errors() {
    // The CCM boundary is 9/1.88 = 4.79 A.
    let r = call(
        "controller_design",
        &with(buck(), json!({ "i_out_min": 4 })),
    )
    .unwrap();
    assert!(r["warnings"].to_string().contains("4.787"), "{r}");
    let r = call("controller_design", &buck()).unwrap();
    assert!(!r["warnings"].to_string().contains("conduction"), "{r}");
    // 48 V to 45 V: the template limits the duty cycle to 0.9.
    let r = call("controller_design", &with(buck(), json!({ "v_out": 45 }))).unwrap();
    assert!(r["warnings"].to_string().contains("d_max"), "{r}");
    // Resistances that were not given are named.
    let ideal = json!({ "topology": "buck", "v_in": 48, "v_out": 12, "i_out": 20, "l": 4.7e-6,
                        "c_out": 200e-6, "f_sw": 200e3 });
    let r = call("controller_design", &ideal).unwrap();
    assert!(r["warnings"].to_string().contains("r_l and r_esr"), "{r}");
    // An unstable loop has no margins and one clear warning.
    let unstable = json!({ "i_out": 2, "kp": 1e-4, "ki": 75 });
    let r = call("controller_design", &with(buck(), unstable)).unwrap();
    assert_eq!(r["full_load"]["stable"], json!(false));
    for key in ["phase_margin_deg", "gain_margin", "m_s", "f_crossover_hz"] {
        assert!(r["full_load"][key].is_null(), "{key}: {r}");
    }
    let w = r["warnings"].to_string();
    assert!(w.contains("unstable at a load of 2 A: do not"), "{w}");
    assert!(!w.contains("without load"), "{w}");
    for (more, text) in [
        (json!({ "topology": "sepic" }), "topology"),
        (json!({ "law": "pid", "kp": 4e-3, "ki": 300 }), "kd > 0"),
        (
            json!({ "law": "pi", "kp": 4e-3, "ki": 300, "kd": 6e-7 }),
            "leave out kd",
        ),
        (json!({ "kp": 1e-3, "ki": 40, "t_f": 1e-6 }), "t_f"),
        (
            json!({ "kp": 1e-3, "ki": 40, "phase_margin_deg": 45 }),
            "phase_margin_deg",
        ),
        (json!({ "law": "pd" }), "law"),
        (json!({ "kp": 0.01 }), "kp and ki"),
        (json!({ "kd": 1e-6 }), "kp and ki"),
        (json!({ "v_out": 50 }), "v_out < v_in"),
        (json!({ "l": 0 }), "l must be > 0"),
        (json!({ "r_l": "5m" }), "r_l must be a number"),
        (json!({ "i_out_min": 30 }), "i_out_min"),
        (json!({ "i_out_min": 30, "kp": 1e-3, "ki": 1 }), "i_out_min"),
        (json!({ "t_sample": 7e-6 }), "t_sample"),
        (
            json!({ "law": "pi", "r_l": 0, "r_esr": 0, "i_out_min": 0 }),
            "PID",
        ),
    ] {
        let e = call("controller_design", &with(buck(), more.clone())).unwrap_err();
        assert!(e.contains(text), "{more}: {e}");
    }
}

/// The way of the assistant: design, put the changes into the open circuit unchanged, read the
/// answer to the load step from the result. The deviation agrees with the design's prediction
/// (loads 10 A and 20 A bracket it).
#[test]
fn a_designed_controller_goes_into_the_open_circuit() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shared/examples/projects/controlled-buck.jouleon"
    );
    let doc =
        jouleon_io::ProjectDocument::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
    let app = HeadlessApp::new(Some(doc));
    let run = |name: &str, args: Value| AppAction::parse(name, &args).and_then(|a| app.run(a));
    let design = call(
        "controller_design",
        &with(buck(), json!({ "i_out_min": 10, "r_l": 4e-3, "r_esr": 0 })),
    )
    .unwrap();
    run(
        "app_change_project",
        json!({ "changes": design["changes"] }),
    )
    .unwrap();
    // What the user made of the controller stays: it starts at the operating point.
    let c = &app.project().unwrap()["study"]["analysis"]["controller"];
    let has = |name: &str| {
        c["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["name"] == name)
    };
    assert!(has("d_start") && has("kd"), "{c}");
    assert_eq!(c["outputs"][0]["initial"], json!(0.25));
    let r = run("app_calculate", json!({})).unwrap();
    let steps = r["controller"]["steps"].as_array().unwrap();
    let start = steps[0]["undershoot"].as_f64().unwrap();
    assert!(start < 0.5, "{start} V after the start");
    let load = steps.last().unwrap();
    assert_eq!(load["caused_by"], json!(["S_step"]), "{r}");
    close(&load["t_s"], 2e-3, 1e-9);
    close(&load["reference"], 12.0, 0.0);
    let per_ampere = load["undershoot"].as_f64().unwrap() / 10.0;
    let expect = |l: &str| design[l]["deviation_v_per_a"].as_f64().unwrap();
    assert!(
        per_ampere > 0.93 * expect("full_load") && per_ampere < 1.07 * expect("min_load"),
        "{per_ampere}: {design}"
    );
    assert!(load["t_settling_s"].as_f64().unwrap() < 0.5e-3, "{load}");
    assert!(load["final_ripple"].as_f64().unwrap() < 1e-3);
}

/// A model that answers with the design is asked once to put it into the circuit. It may still
/// answer (a user who only wants the gains), and without an open circuit it is not asked.
#[test]
fn a_design_that_is_only_talked_about_is_asked_for_once() {
    use jouleon_ai::assistant::{Assistant, AssistantConfig, AssistantEvent, Language};
    use jouleon_ai::assistant::{ScriptedBackend, ScriptedTurn};
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shared/examples/projects/controlled-buck.jouleon"
    );
    let doc =
        jouleon_io::ProjectDocument::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
    let args = with(buck(), json!({ "i_out_min": 10 }));
    let changes = call("controller_design", &args).unwrap()["changes"].clone();
    let no_tool = || ScriptedTurn::call(jouleon_ai::NO_TOOL, json!({ "reason": "only gains" }));
    let run_with = |turns: Vec<ScriptedTurn>, open: Option<jouleon_io::ProjectDocument>, config| {
        let app = std::sync::Arc::new(HeadlessApp::new(open));
        let backend = ScriptedBackend::new(turns);
        let log = backend.log();
        let mut a = Assistant::new(Box::new(backend), config);
        a.set_project(app.project()).unwrap();
        a.set_app_host(Some(app.clone()));
        let mut retries = 0;
        let answer = a
            .run_turn("Design a PID controller for the circuit", &mut |e| {
                retries += usize::from(
                    matches!(e, AssistantEvent::Retry { reason } if reason.contains("controller design")),
                );
                true
            })
            .unwrap();
        let names: Vec<String> = answer.tool_calls.iter().map(|r| r.name.clone()).collect();
        // The turn after the hint, and only that one, has to be a tool call.
        if retries == 1 {
            let log = log.lock().unwrap();
            let hint = AssistantConfig::local(Language::English)
                .language
                .apply_design_hint();
            assert!(log[2].options.require_tool_call && !log[1].options.require_tool_call);
            assert_eq!(log[2].messages.last().unwrap().content, hint);
        }
        (answer.text, names, retries)
    };
    let local = || AssistantConfig::local(Language::English);
    let run =
        |turns: Vec<ScriptedTurn>, open: bool| run_with(turns, open.then(|| doc.clone()), local());
    let design = || ScriptedTurn::call("controller_design", args.clone());
    let talk = || ScriptedTurn::text("Please call app_change_project.");
    let change = || ScriptedTurn::call("app_change_project", json!({ "changes": changes }));

    let (text, names, retries) = run(
        vec![design(), talk(), change(), ScriptedTurn::text("Done.")],
        true,
    );
    assert_eq!((text.as_str(), retries), ("Done.", 1));
    assert_eq!(names, ["controller_design", "app_change_project"]);

    let (text, names, retries) = run(vec![design(), talk(), no_tool(), talk()], true);
    assert_eq!(
        (text.as_str(), retries),
        ("Please call app_change_project.", 1)
    );
    assert_eq!(names, ["controller_design"]);

    let direct = vec![design(), change(), ScriptedTurn::text("Done.")];
    assert_eq!(run(direct, true).2, 0);
    assert_eq!(run(vec![design(), talk()], false).2, 0);

    // A change that failed was tried: not asked again for the design, only for the failed call.
    let failed = ScriptedTurn::call("app_change_project", json!({ "changes": [] }));
    let r = run(
        vec![design(), failed, no_tool(), talk(), no_tool(), talk()],
        true,
    );
    assert_eq!(r.1, ["controller_design", "app_change_project"]);
    assert_eq!(r.2, 0);
    // Another converter, a template project, a check of given gains, a cloud model.
    let other = with(args.clone(), json!({ "l": 10e-6 }));
    let other = || ScriptedTurn::call("controller_design", other.clone());
    assert_eq!(run(vec![other(), talk()], true).2, 0);
    let template = jouleon_io::template_default_project(jouleon_io::TemplateTopology::Buck);
    let r = run_with(vec![design(), talk()], Some(template.into()), local());
    assert_eq!(r.2, 0);
    let mut full = local();
    full.tool_set = jouleon_ai::assistant::ToolSet::Full;
    let given = with(args.clone(), json!({ "kp": 0.002, "ki": 40 }));
    let given = ScriptedTurn::call("controller_design", given);
    let r = run_with(vec![given, talk()], Some(doc.clone()), full);
    assert_eq!(r.2, 0);
    let mut free = local();
    free.require_first_tool_call = false;
    let r = run_with(vec![design(), talk()], Some(doc.clone()), free);
    assert_eq!(r.2, 0);
}

/// The load resistance is no winding resistance: 12 V at 10 A or 20 A.
#[test]
fn the_load_resistance_as_r_l_is_an_error() {
    for r_l in [0.6, 1.2] {
        let e = call("controller_design", &with(buck(), json!({ "r_l": r_l }))).unwrap_err();
        assert!(e.contains("not the load resistance"), "{e}");
    }
    call("controller_design", &with(buck(), json!({ "r_l": 0.03 }))).unwrap();
}

/// A design for the open circuit keeps the times of its controller, unless they are given.
#[test]
fn a_design_keeps_the_times_of_the_open_controller() {
    use jouleon_ai::tools::{call_with, ToolContext};
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shared/examples/projects/controlled-buck.jouleon"
    );
    let mut project: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    project["study"]["analysis"]["controller"]["t_sample"] = json!(10e-6);
    project["study"]["analysis"]["controller"]["t_delay"] = json!(2e-6);
    let ctx = ToolContext::with_project(project).unwrap();
    let times = |extra: Value| {
        let r = call_with("controller_design", &with(buck(), extra), &ctx).unwrap();
        let t = |k: &str| r["assumed"][k].as_f64().unwrap();
        (t("t_sample_s"), t("t_delay_s"))
    };
    assert_eq!(times(json!({})), (10e-6, 2e-6));
    assert_eq!(times(json!({ "t_delay": 1e-6 })), (10e-6, 1e-6));
    assert_eq!(times(json!({ "t_sample": 5e-6 })), (5e-6, 5e-6));
    assert_eq!(
        times(json!({ "l": 10e-6 })),
        (5e-6, 5e-6),
        "another converter"
    );
}

/// The assistant sees the values that the design needs in its system prompt, without the script.
#[test]
fn the_summary_of_a_circuit_has_its_values() {
    use jouleon_ai::assistant::context::{project_summary, PROJECT_SUMMARY_MAX_CHARS};
    use jouleon_ai::assistant::Language;
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shared/examples/projects/controlled-buck.jouleon"
    );
    let project: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let ctx = jouleon_ai::tools::ToolContext::with_project(project).unwrap();
    for language in [Language::English, Language::German] {
        let s = project_summary(&ctx, language).unwrap();
        for want in [
            "V_in.value = 48.0 V",
            "L.l = 4.7e-6 H",
            "C.c = 0.0002 F",
            "R_load.r = 1.2 Ω",
            "HS.f_sw = 200000.0 Hz",
            "controller.inputs = v_out = v(out), i_l = i(L)",
            "controller.kp = 0.02",
        ] {
            assert!(s.contains(want), "{want}: {s}");
        }
        assert!(!s.contains("fn control") && !s.contains("r_off"), "{s}");
        assert!(s.chars().count() <= PROJECT_SUMMARY_MAX_CHARS);
    }
}
