//! App actions and typed commands without an app (jouleon/jouleon#380, #381): the same steps by
//! action, by command and by hand give the same project file.

use std::sync::Arc;

use jouleon_ai::app_actions::{app_specs, AppAction, AppHost, HeadlessApp, NewProject, APP_VIEWS};
use jouleon_ai::assistant::{
    Assistant, AssistantConfig, AssistantEvent, Language, ScriptedBackend, ScriptedTurn, ToolSet,
};
use jouleon_ai::commands::{complete, number, parse, CommandContext, CommandError};
use jouleon_ai::tools;
use jouleon_io::{
    set_template_value, template_default_project, Edit, ProjectDocument, SimulationMode, Study,
    TemplateTopology, ThermalSetup,
};
use serde_json::{json, Value};

fn run(app: &HeadlessApp, name: &str, args: Value) -> Result<Value, String> {
    AppAction::parse(name, &args).and_then(|a| app.run(a))
}

fn command(app: &HeadlessApp, text: &str) -> Value {
    let doc = app.document();
    let context = CommandContext {
        project: doc.as_ref().map(|d| &d.project),
        ..CommandContext::default()
    };
    let action = parse(text, &context)
        .unwrap_or_else(|| panic!("{text} is not a command"))
        .unwrap_or_else(|e| panic!("{text}: {e:?}"));
    app.run(action).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn file(doc: &ProjectDocument) -> String {
    doc.to_json().unwrap()
}

/// The acceptance test of U4: create, change, calculate and undo by action and by command give
/// the file that writing the same fields by hand gives.
#[test]
fn actions_and_commands_give_the_project_made_by_hand() {
    // By hand: the fields of the project structs.
    let mut created: ProjectDocument =
        template_default_project(TemplateTopology::HalfBridge).into();
    created.project.name = "Half bridge".into();
    set_template_value(&mut created.project.study, "v_dc", Some(400.0)).unwrap();
    set_template_value(&mut created.project.study, "v_out", Some(200.0)).unwrap();
    let mut changed = created.clone();
    set_template_value(&mut changed.project.study, "f_sw", Some(150e3)).unwrap();
    let ThermalSetup::PerDevice { t_ambient, .. } = &mut changed.project.thermal else {
        panic!()
    };
    *t_ambient = 55.0;

    let app = HeadlessApp::new(None);
    run(&app, "app_new_project", json!({
        "template": "half_bridge",
        "values": [{ "parameter": "v_dc", "value": 400 }, { "parameter": "v_out", "value": 200 }],
    }))
    .unwrap();
    assert_eq!(file(&app.document().unwrap()), file(&created));
    let r = run(&app, "app_change_project", json!({
        "changes": [{ "parameter": "f_sw", "value": 150e3 }, { "parameter": "t_ambient", "value": 55 }],
    }))
    .unwrap();
    assert_eq!(r["status"], "applied");
    assert_eq!(r["changes"].as_array().unwrap().len(), 2);
    assert_eq!(file(&app.document().unwrap()), file(&changed));
    let calculated = run(&app, "app_calculate", json!({})).unwrap();
    assert_eq!(r["result"], calculated);
    assert_eq!(file(&app.document().unwrap()), file(&changed));
    let u = run(&app, "app_undo", json!({})).unwrap();
    assert_eq!(u["undone"].as_array().unwrap().len(), 2);
    assert_eq!(file(&app.document().unwrap()), file(&created));
    assert!(run(&app, "app_undo", json!({}))
        .unwrap_err()
        .contains("no change"));

    let app = HeadlessApp::new(None);
    command(&app, "/new half bridge v_dc=400 v_out=200");
    assert_eq!(file(&app.document().unwrap()), file(&created));
    command(&app, "f_sw 150k, T_amb 55 °C");
    assert_eq!(file(&app.document().unwrap()), file(&changed));
    assert_eq!(command(&app, "/calc"), calculated);
    command(&app, "/undo");
    assert_eq!(file(&app.document().unwrap()), file(&created));
}

/// The numbers of `app_calculate` are those of the tool `evaluate_project`.
#[test]
fn the_result_is_the_one_of_the_tools() {
    let doc: ProjectDocument = template_default_project(TemplateTopology::Buck).into();
    let project: Value = serde_json::from_str(&file(&doc)).unwrap();
    let tool = tools::call("evaluate_project", &json!({ "project": project })).unwrap();
    let app = HeadlessApp::new(Some(doc));
    let r = run(&app, "app_calculate", json!({})).unwrap();
    assert_eq!(r["total_loss_w"], tool["total_loss_w"]);
    assert_eq!(r["efficiency"], tool["efficiency"]);
    assert_eq!(r["devices"][0]["t_j_c"], tool["devices"][0]["t_j_c"]);
    assert_eq!(app.view().as_deref(), Some("results"));
}

/// MCP and Python offer `tools::specs()`; the app actions are not in it, cannot be called
/// through it, and there is none that touches files, versions, settings or keys.
#[test]
fn app_actions_are_no_tools_and_stay_harmless() {
    let names: Vec<&str> = app_specs().iter().map(|s| s.name).collect();
    assert_eq!(
        names,
        [
            "app_open_view",
            "app_calculate",
            "app_plot",
            "app_new_project",
            "app_open_project",
            "app_change_project",
            "app_undo",
        ]
    );
    for spec in tools::specs() {
        assert!(!spec.name.starts_with("app_"), "{}", spec.name);
    }
    for spec in app_specs() {
        assert!(tools::call(spec.name, &json!({})).is_err(), "{}", spec.name);
        assert_eq!(spec.input_schema["additionalProperties"], json!(false));
    }
}

#[test]
fn malformed_arguments_are_errors_for_the_model() {
    for (name, args, part) in [
        ("app_open_view", json!({}), "view"),
        (
            "app_open_view",
            json!({ "view": "terminal" }),
            "there is no view",
        ),
        (
            "app_open_view",
            json!({ "view": "plot", "x": 1 }),
            "unknown field",
        ),
        ("app_calculate", json!({ "project": {} }), "unknown field"),
        ("app_plot", json!({ "signals": [] }), "1 to 8"),
        ("app_plot", json!({ "signals": [" "] }), "blank"),
        ("app_new_project", json!({}), "exactly one"),
        (
            "app_new_project",
            json!({ "template": "buck", "netlist": "x", "values": [{ "parameter": "v_in", "value": 1 }] }),
            "exactly one",
        ),
        (
            "app_new_project",
            json!({ "template": "zeta" }),
            "no template",
        ),
        (
            "app_open_project",
            json!({ "example": "a", "recent": 0 }),
            "exactly one",
        ),
        ("app_open_project", json!({ "recent": -1 }), "invalid"),
        ("app_change_project", json!({ "changes": [] }), "empty"),
        (
            "app_change_project",
            json!({ "changes": [{ "parameter": "v_in" }] }),
            "value",
        ),
        ("app_delete_file", json!({}), "no app action"),
    ] {
        let e = AppAction::parse(name, &args).unwrap_err();
        assert!(e.contains(part), "{name} {args}: {e}");
    }
    assert_eq!(
        AppAction::parse("app_undo", &Value::Null),
        Ok(AppAction::Undo)
    );
    let empty = HeadlessApp::new(None);
    for name in ["app_calculate", "app_undo"] {
        assert!(run(&empty, name, json!({})).is_err());
    }
}

#[test]
fn every_wrong_key_is_named_at_once() {
    let app = HeadlessApp::default();
    // The call Qwen2.5 7B made for a B6 inverter in the evaluation of 3.3.0.
    let e = run(
        &app,
        "app_new_project",
        json!({ "template": "b6", "values": [
            { "parameter": "v_in", "value": 700 },
            { "parameter": "f_sw", "value": 10000 },
            { "parameter": "high_side", "value": "example-igbt-1200v" },
            { "parameter": "i_peak", "value": -1 },
        ] }),
    )
    .unwrap_err();
    assert!(e.contains("\"v_in\"") && e.contains("\"high_side\""), "{e}");
    assert!(e.contains("i_peak"), "{e}");
    assert!(
        !e.contains("f_sw =") && e.matches("it has:").count() == 1,
        "{e}"
    );
    assert!(e.contains("v_dc, i_peak"), "{e}");
    // The same for a change; one wrong value alone keeps its own text.
    run(&app, "app_new_project", json!({ "template": "b6" })).unwrap();
    let change = |keys: &[&str]| {
        let changes: Vec<Value> = keys
            .iter()
            .map(|k| json!({ "parameter": k, "value": 1 }))
            .collect();
        run(&app, "app_change_project", json!({ "changes": changes })).unwrap_err()
    };
    let e = change(&["v_in", "v_out", "m"]);
    assert!(e.contains("\"v_in\"") && e.contains("\"v_out\""), "{e}");
    let one = change(&["v_in"]);
    assert_eq!(one.matches("no parameter").count(), 1, "{one}");
}

#[test]
fn the_tool_names_the_keys_of_every_template() {
    let specs = app_specs();
    let new = specs.iter().find(|s| s.name == "app_new_project").unwrap();
    let text = new.input_schema["properties"]["template"]["description"]
        .as_str()
        .unwrap();
    for info in jouleon_io::templates() {
        assert!(text.contains(&format!("{}: ", info.key)), "{}", info.key);
        for p in info.parameters {
            assert!(text.contains(p.key), "{}", p.key);
        }
    }
    assert!(text.contains("b6: v_dc i_peak m cos_phi f_sw;"), "{text}");
}

#[test]
fn the_assistant_can_write_a_controller() {
    let mut app_project =
        jouleon_io::new_circuit_project("RC\nV1 in 0 DC 1\nR1 in out 1k\nC1 out 0 1u\n", None)
            .unwrap();
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shared/jouleon-io/data/schematic_buck.jsch.json"
    );
    let Study::Circuit { schematic, .. } = &mut app_project.project.study else {
        panic!("own circuit");
    };
    *schematic =
        jouleon_io::schematic::Schematic::from_json(&std::fs::read_to_string(path).unwrap())
            .unwrap();
    let app = HeadlessApp::new(Some(app_project));
    let change = |changes: Value| run(&app, "app_change_project", json!({ "changes": changes }));
    let set = |p: &str, v: Value| json!({ "parameter": p, "value": v });
    let r = change(json!([
        set("t_stop", json!(1e-4)),
        set("h_max", json!(5e-7)),
        set("controller", json!("pi")),
        set("controller.v_ref", json!(5.0)),
        set(
            "controller.script",
            json!("fn control(m, p) {\n  #{ duty: 0.4, e: p.v_ref - m.v_out }\n}")
        ),
    ]))
    .unwrap();
    assert!(r.to_string().contains("controller: none → on"), "{r}");
    let r = run(&app, "app_calculate", json!({})).unwrap();
    let c = &r["controller"];
    assert_eq!(c["outputs"]["duty"]["last"], json!(0.4), "{r}");
    // The first sample is the start value of the capacitor, 12 V: 5 V - 12 V.
    assert_eq!(c["signals"]["e"]["first"], json!(-7.0), "{r}");
    assert!(c["outputs"]["duty"].get("values").is_none());
    // A mistake in the script comes back with its line.
    let r = change(json!([set(
        "controller.script",
        json!("fn control(m, p) {\n  m.x\n}")
    )]));
    let text = match r {
        Ok(v) if !v.to_string().contains("line 2") => {
            run(&app, "app_calculate", json!({})).unwrap_err()
        }
        Ok(v) => v.to_string(),
        Err(e) => e,
    };
    assert!(
        text.contains("line 2") && text.contains("no value"),
        "{text}"
    );
}

#[test]
fn a_netlist_is_opened_and_simulated() {
    let app = HeadlessApp::new(None);
    let net = "Divider\nV1 in 0 10\nR1 in out 1k\nR2 out 0 1k\n.tran 1u 1m\n.end\n";
    let r = run(&app, "app_new_project", json!({ "netlist": net })).unwrap();
    assert_eq!(r["name"], "Divider");
    assert_eq!(r["inputs"]["R1.r"], json!(1000.0));
    assert!(
        r.get("result").is_none(),
        "a simulation is not started by itself"
    );
    let r = run(&app, "app_calculate", json!({})).unwrap();
    // 10 V over 2 kΩ: 50 mW.
    let p = r["source_power_w"].as_f64().unwrap();
    assert!((p - 0.05).abs() < 1e-9, "{p}");
}

/// The assistant offers the actions only with a host, runs them through it and works with the
/// changed project in the same turn.
#[test]
fn the_assistant_operates_the_app() {
    let doc: ProjectDocument = template_default_project(TemplateTopology::Buck).into();
    let app = Arc::new(HeadlessApp::new(Some(doc)));
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call(
            "app_change_project",
            json!({ "changes": [{ "parameter": "f_sw", "value": 400e3 }] }),
        ),
        ScriptedTurn::call("evaluate_project", json!({})),
        ScriptedTurn::text("Die Schaltfrequenz ist jetzt 400 kHz statt 200 kHz."),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::German));
    assert!(!a.tool_specs().iter().any(|s| s.name.starts_with("app_")));
    a.set_project(app.project()).unwrap();
    a.set_app_host(Some(app.clone()));
    assert!(a.messages()[0].content.contains("app_change_project"));
    let answer = a
        .run_turn(
            "Stell die Schaltfrequenz auf 400 kHz",
            &mut |_: AssistantEvent| true,
        )
        .unwrap();
    assert!(
        answer.unverified_numbers.is_empty(),
        "{:?}",
        answer.unverified_numbers
    );
    // evaluate_project without argument saw the new frequency.
    let r = |i: usize| answer.tool_calls[i].result.clone().unwrap();
    assert_eq!(r(0)["result"]["total_loss_w"], r(1)["total_loss_w"]);
    assert!(a.messages()[0].content.contains("f_sw = 400000"));
    assert!(log.lock().unwrap()[0]
        .tools
        .contains(&"app_undo".to_string()));

    a.set_app_host(None);
    assert!(!a.tool_specs().iter().any(|s| s.name.starts_with("app_")));
    assert!(!a.messages()[0].content.contains("app_change_project"));
    assert!(ToolSet::Full.specs_with_app().len() > ToolSet::Full.specs().len());
}

/// The rule for designing a controller is there with an own circuit and the tool for it, and
/// nowhere else: not with a template, and not in a small context window without the tool.
#[test]
fn the_controller_rule_comes_with_the_circuit_and_the_tool() {
    let circuit = jouleon_io::new_circuit_project("RC\nV1 in 0 DC 1\nR1 in 0 1k\n", None).unwrap();
    let template: ProjectDocument = template_default_project(TemplateTopology::Buck).into();
    let prompt = |doc: &ProjectDocument, tokens: u32| {
        let app = Arc::new(HeadlessApp::new(Some(doc.clone())));
        let backend = ScriptedBackend::new(Vec::new());
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
        a.set_project(app.project()).unwrap();
        a.set_app_host(Some(app));
        a.fit_context(tokens);
        a.messages()[0].content.contains("controller_design")
    };
    assert!(prompt(&circuit, 12_288));
    assert!(!prompt(&circuit, 4_000));
    assert!(!prompt(&template, 12_288));
}

/// A window of 4 000 tokens (Gemini Nano on many phones) holds the system prompt, the tools and
/// the app actions with room for the conversation; the compact set alone would fill it.
#[test]
fn a_small_context_window_keeps_the_app_actions() {
    let doc: ProjectDocument = template_default_project(TemplateTopology::HalfBridge).into();
    let app = Arc::new(HeadlessApp::new(Some(doc)));
    let assistant = |tokens: u32| {
        let backend = ScriptedBackend::new(vec![
            ScriptedTurn::call("app_calculate", json!({})),
            ScriptedTurn::text("Fertig."),
        ]);
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::German));
        a.set_project(app.project()).unwrap();
        a.set_app_host(Some(app.clone()));
        a.fit_context(tokens);
        a
    };
    let names =
        |a: &Assistant| -> Vec<&'static str> { a.tool_specs().iter().map(|s| s.name).collect() };
    let chars = |a: &Assistant| -> usize {
        a.messages()[0].content.chars().count()
            + a.tool_specs()
                .iter()
                .map(|s| {
                    s.name.len()
                        + s.description.chars().count()
                        + s.input_schema.to_string().chars().count()
                })
                .sum::<usize>()
    };

    let mut small = assistant(4_000);
    for spec in app_specs() {
        assert!(names(&small).contains(&spec.name), "{}", spec.name);
    }
    assert!(names(&small).contains(&"evaluate_project"));
    assert!(!names(&small).contains(&"magnetics_losses"));
    // About 3.5 characters per token of JSON and German text: at most 3 000 of 4 000 tokens.
    let n = chars(&small);
    assert!(n <= 10_500, "{n} characters");
    assert_eq!(small.config().generate.max_tokens, 512);
    let answer = small
        .run_turn("Rechne", &mut |_: AssistantEvent| true)
        .unwrap();
    assert!(answer.tool_calls[0].result.is_ok());

    // The set stays small when the project or the host changes.
    small.set_project(None).unwrap();
    assert!(!names(&small).contains(&"magnetics_losses"));

    let large = assistant(32_000);
    assert!(names(&large).contains(&"magnetics_losses"));
    assert_eq!(large.config(), &AssistantConfig::local(Language::German));
}

/// A host that refuses: the model reads "discarded" and the project stays.
#[test]
fn a_discarded_change_reaches_the_model() {
    struct Refuses(HeadlessApp);
    impl AppHost for Refuses {
        fn run(&self, action: AppAction) -> Result<Value, String> {
            assert_eq!(
                action,
                AppAction::ChangeProject(vec![Edit::new("v_in", 60.0)])
            );
            Ok(json!({ "status": "discarded" }))
        }
        fn project(&self) -> Option<Value> {
            self.0.project()
        }
    }
    let doc: ProjectDocument = template_default_project(TemplateTopology::Buck).into();
    let host = Arc::new(Refuses(HeadlessApp::new(Some(doc))));
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call(
            "app_change_project",
            json!({ "changes": [{ "parameter": "v_in", "value": 60 }] }),
        ),
        ScriptedTurn::text("Es bleibt bei den alten Werten."),
    ]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::cloud(Language::German));
    a.set_app_host(Some(host));
    let answer = a
        .run_turn("v_in auf 60 V", &mut |_: AssistantEvent| true)
        .unwrap();
    assert_eq!(
        answer.tool_calls[0].result,
        Ok(json!({ "status": "discarded" }))
    );
    assert!(a.messages()[0].content.contains("v_in = 48"));
}

/// The call Qwen2.5 7B made in the evaluation: a template next to the netlist, and the title line
/// left out. SPICE would take the voltage source as the title.
#[test]
fn a_netlist_without_title_keeps_its_first_element() {
    let new = |netlist: &str, template: Option<&str>| {
        let app = HeadlessApp::default();
        let mut args = json!({ "name": "RC", "netlist": netlist });
        if let Some(t) = template {
            args["template"] = json!(t);
        }
        run(&app, "app_new_project", args).map(|r| r["inputs"].clone())
    };
    let cards = "V1 in 0 10\nR1 in out 1k\nC1 out 0 1u\n.tran 1u 5m\n.end";
    let titled = new(&format!("RC low-pass\n{cards}"), None).unwrap();
    assert_eq!(titled["V1.value"], json!(10.0));
    assert_eq!(new(cards, Some("buck")).unwrap(), titled);
    // Titles that begin like an element stay titles.
    for title in ["R1 is the load", "Low-pass 1 k 1 u", "C filter", ""] {
        assert_eq!(
            new(&format!("{title}\n{cards}"), None).unwrap(),
            titled,
            "{title}"
        );
    }
    // Values belong to a template: both together stay an error.
    let both = json!({ "template": "buck", "netlist": cards,
        "values": [{ "parameter": "v_in", "value": 1 }] });
    assert!(run(&HeadlessApp::default(), "app_new_project", both).is_err());
}

/// The first project of a conversation leaves the tool list as it is (a local model would read
/// all of it again), and a failed new project tells the model to leave out what nobody asked for.
#[test]
fn a_new_project_with_invented_values() {
    let call = |values: Value| {
        ScriptedTurn::call(
            "app_new_project",
            json!({ "template": "b6", "values": values }),
        )
    };
    let v_dc = json!({ "parameter": "v_dc", "value": 700 });
    let backend = ScriptedBackend::new(vec![
        call(json!([v_dc, { "parameter": "igbts", "value": "example-igbt-700v" }])),
        call(json!([v_dc])),
        ScriptedTurn::text("Der B6-Umrichter ist angelegt."),
    ]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::German));
    a.set_app_host(Some(Arc::new(HeadlessApp::default())));
    let before = a.tool_specs().to_vec();
    let answer = a
        .run_turn("Neuer B6 mit 700 V", &mut |_: AssistantEvent| true)
        .unwrap();
    let e = answer.tool_calls[0].result.clone().unwrap_err();
    assert!(
        e.contains("example-igbt-700v") && e.contains("only the values the user named"),
        "{e}"
    );
    assert!(answer.tool_calls[1].result.is_ok());
    assert!(a.project().is_some());
    assert!(before
        .iter()
        .zip(a.tool_specs())
        .all(|(x, y)| x.name == y.name
            && x.description == y.description
            && x.input_schema == y.input_schema));
}

#[test]
fn commands_in_both_languages() {
    let names = [
        ("Ergebnisse".to_string(), "results".to_string()),
        ("Schaltfrequenz".to_string(), "f_sw".to_string()),
        ("Tiefsetzsteller".to_string(), "buck".to_string()),
    ];
    let project = template_default_project(TemplateTopology::Buck);
    let context = CommandContext {
        project: Some(&project),
        names: &names,
        examples: &[],
    };
    let ok = |t: &str| parse(t, &context).unwrap().unwrap();
    let change = |k: &str, x: f64| AppAction::ChangeProject(vec![Edit::new(k, x)]);
    assert_eq!(ok("/calc"), AppAction::Calculate);
    assert_eq!(ok("/Rechnen"), AppAction::Calculate);
    assert_eq!(ok("/rückgängig"), AppAction::Undo);
    assert_eq!(
        ok("/show Ergebnisse"),
        AppAction::OpenView("results".into())
    );
    assert_eq!(ok("/zeige plot"), AppAction::OpenView("plot".into()));
    assert_eq!(ok("/bericht"), AppAction::OpenView("report".into()));
    assert_eq!(
        ok("/plot v(a,b), i(L1)*2"),
        AppAction::Plot(vec!["v(a,b)".into(), "i(L1)*2".into()])
    );
    assert_eq!(ok("/open 1"), ok_open_recent(0));
    assert_eq!(ok("Schaltfrequenz 400 kHz"), change("f_sw", 400e3));
    assert_eq!(ok("switching frequency 400k"), change("f_sw", 400e3));
    assert_eq!(ok("f_sw=400000"), change("f_sw", 400e3));
    assert_eq!(ok("l 4,7 µH"), change("l", 4.7e-6));
    assert_eq!(ok("r_case_ambient 1.5 K/W"), change("r_case_ambient", 1.5));
    assert_eq!(
        ok("mode switching; high_side example-gan-650v"),
        AppAction::ChangeProject(vec![
            Edit::new("mode", "switching"),
            Edit::new("high_side", "example-gan-650v"),
        ])
    );
    let AppAction::NewProject { source, .. } = ok("/neu Tiefsetzsteller v_in=36 V v_out=5") else {
        panic!()
    };
    assert_eq!(
        source,
        NewProject::Template {
            topology: TemplateTopology::Buck,
            values: vec![Edit::new("v_in", 36.0), Edit::new("v_out", 5.0)],
        }
    );
    // Questions stay questions.
    for text in [
        "",
        "Warum ist f_sw so hoch?",
        "v_in is too high",
        "v_in 48 V und dann?",
        "high_side losses",
        "name this converter",
        "Buck 48 V auf 12 V, 20 A",
        "mode 2 or mode 3?",
    ] {
        assert_eq!(parse(text, &context), None, "{text}");
    }
    let err = |t: &str| parse(t, &context).unwrap().unwrap_err();
    assert_eq!(
        err("/löschen"),
        CommandError::UnknownCommand("/löschen".into())
    );
    assert!(matches!(err("/new"), CommandError::Incomplete(_)));
    assert_eq!(
        err("/new sepic"),
        CommandError::UnknownTemplate("sepic".into())
    );
    assert_eq!(
        err("/show settings2"),
        CommandError::UnknownView("settings2".into())
    );
    assert!(matches!(
        err("f_sw 400 kV"),
        CommandError::NotANumber { .. }
    ));
    assert!(err("f_sw 200.000")
        .message(Language::German)
        .contains("200000 oder 200k"));
    for t in [
        "/löschen",
        "/new",
        "/new sepic",
        "/show x",
        "f_sw 400 kV",
        "f_sw 200.000",
    ] {
        let e = err(t);
        assert_ne!(
            e.message(Language::German),
            e.message(Language::English),
            "{t}"
        );
    }
}

fn ok_open_recent(n: usize) -> AppAction {
    AppAction::OpenProject(jouleon_ai::app_actions::OpenProject::Recent(n))
}

/// The default name of a template tells its default values, so other values get a plain name.
#[test]
fn a_new_project_is_not_named_after_values_it_does_not_have() {
    let name = |topology, values: Vec<Edit>, name: Option<&str>| {
        let source = NewProject::Template { topology, values };
        let o = jouleon_ai::app_actions::new_document(&source, name, &Default::default()).unwrap();
        o.document.project.name
    };
    let buck = TemplateTopology::Buck;
    assert_eq!(name(buck, vec![], None), "Buck 48→12 V, 20 A");
    assert_eq!(name(buck, vec![Edit::new("v_in", 24.0)], None), "Buck");
    assert_eq!(name(buck, vec![Edit::new("v_in", 24.0)], Some("X")), "X");
    assert_eq!(name(buck, vec![Edit::new("name", "Y")], None), "Y");
    let b6 = TemplateTopology::B6;
    assert_eq!(name(b6, vec![Edit::new("t_ambient", 50.0)], None), "B6");
}

#[test]
fn numbers_with_prefix_and_unit() {
    for (text, unit, want) in [
        ("400k", "Hz", Some(400e3)),
        ("400 kHz", "Hz", Some(400e3)),
        ("4,7µ", "H", Some(4.7e-6)),
        ("4.7uH", "H", Some(4.7e-6)),
        ("10m", "Ω", Some(10e-3)),
        ("10 mOhm", "Ω", Some(10e-3)),
        ("0.5 mm", "m", Some(0.5e-3)),
        ("2 m", "m", Some(2.0)),
        ("2e3", "V", Some(2e3)),
        ("-5", "V", Some(-5.0)),
        ("55 °C", "°C", Some(55.0)),
        ("50 %", "1", Some(0.5)),
        ("0,9", "1", Some(0.9)),
        ("1.5 K/W", "K/W", Some(1.5)),
        ("1.5 k", "K/W", None),
        ("400 kV", "Hz", None),
        ("48 V 3", "V", None),
        ("", "V", None),
        ("abc", "V", None),
        ("1.2.3", "V", None),
        // Thousands or decimals? Refused, unless a prefix or the unit settles it.
        ("200.000", "Hz", None),
        ("200,000 Hz", "Hz", None),
        ("1,000,000", "Hz", None),
        ("-12.500", "V", None),
        ("48.1250", "V", Some(48.125)),
        ("0.125", "V", Some(0.125)),
        ("1.234k", "Hz", Some(1234.0)),
        ("1.234 kHz", "Hz", Some(1234.0)),
        ("1.125", "1", Some(1.125)),
        ("1.125 K/W", "K/W", Some(1.125)),
        ("2.125e3", "V", Some(2125.0)),
    ] {
        assert_eq!(number(text, unit), want, "{text} in {unit}");
    }
}

#[test]
fn completion_offers_what_fits() {
    let project = template_default_project(TemplateTopology::Buck);
    let names = [("Schaltfrequenz".to_string(), "f_sw".to_string())];
    let examples = ["buck-inductor".to_string(), "half-bridge".to_string()];
    let context = CommandContext {
        project: Some(&project),
        names: &names,
        examples: &examples,
    };
    let texts = |t: &str, l| -> Vec<String> {
        complete(t, &context, l)
            .into_iter()
            .map(|c| c.text)
            .collect()
    };
    let en = |t: &str| texts(t, Language::English);
    assert_eq!(en("/ne"), ["/new "]);
    assert_eq!(texts("/ne", Language::German), ["/neu "]);
    assert_eq!(en("/").len(), 8);
    assert_eq!(en("/show ma"), ["/show magnetics"]);
    assert_eq!(en("/open bu"), ["/open buck-inductor"]);
    assert_eq!(en("/new half"), ["/new half_bridge "]);
    assert_eq!(en("f_"), ["f_sw "]);
    assert_eq!(en("v_in 48, Schalt"), ["v_in 48, f_sw "]);
    let c = &complete("schaltf", &context, Language::German)[0];
    assert_eq!(c.detail, "Schaltfrequenz, 200 kHz");
    assert!(en("Warum ist das so?").is_empty());
    assert!(en("").is_empty());
}

#[test]
fn every_view_name_can_be_shown() {
    for v in APP_VIEWS {
        let a = parse(&format!("/show {v}"), &CommandContext::default());
        assert_eq!(a, Some(Ok(AppAction::OpenView(v.into()))));
    }
}

/// A change to a simulated project is calculated as well, in its own mode.
#[test]
fn a_change_calculates_in_the_mode_of_the_project() {
    let mut doc: ProjectDocument = template_default_project(TemplateTopology::Buck).into();
    doc.project.simulation.mode = SimulationMode::Shooting;
    doc.project.simulation.c_out = Some(100e-6);
    assert!(matches!(doc.project.study, Study::Buck { .. }));
    let app = HeadlessApp::new(Some(doc));
    let r = run(
        &app,
        "app_change_project",
        json!({ "changes": [{ "parameter": "i_out", "value": 10 }] }),
    );
    assert!(r.unwrap()["result"]["total_loss_w"].as_f64().unwrap() > 0.0);
}
