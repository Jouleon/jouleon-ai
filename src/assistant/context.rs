//! The open project as assistant context (task V1-AI-01): a bounded summary for the system
//! prompt and the tool specs of a session that has a project.
//!
//! The summary only copies values from the project JSON (names, ids, the operating point as
//! written); nothing is computed. It is cut at [`PROJECT_SUMMARY_MAX_CHARS`] so a large project
//! does not fill a small model's context; the full project reaches the tools through
//! [`crate::tools::ToolContext`].

use serde_json::Value;

use super::Language;
use crate::tools::{ToolContext, ToolSpec};

/// Largest length of the project summary in the system prompt, in characters (Unicode scalar
/// values).
pub const PROJECT_SUMMARY_MAX_CHARS: usize = 1_200;

/// Largest length of one value or list in the summary, in characters.
const ITEM_MAX_CHARS: usize = 300;

/// Largest length of the list of the values of an own circuit, in characters.
const CIRCUIT_MAX_CHARS: usize = 700;

/// Tools that take the open project when their `project` argument is omitted.
pub const PROJECT_TOOLS: [&str; 7] = [
    "validate_project",
    "evaluate_project",
    "load_profile_simulate",
    "circuit_losses",
    "circuit_frequency_response",
    "magnetics_design",
    "optimize_design",
];

/// `specs` for a session with an open project: `project` of [`PROJECT_TOOLS`] becomes
/// optional and its description says that omitting it uses the open project. Other tools are
/// unchanged.
pub fn specs_with_project(mut specs: Vec<ToolSpec>) -> Vec<ToolSpec> {
    for spec in specs.iter_mut().filter(|s| PROJECT_TOOLS.contains(&s.name)) {
        let schema = &mut spec.input_schema;
        if let Some(Value::Array(required)) = schema.get_mut("required") {
            required.retain(|r| r != "project");
        }
        if let Some(Value::Object(p)) = schema
            .get_mut("properties")
            .and_then(|p| p.get_mut("project"))
        {
            p.insert(
                "description".into(),
                Value::from(
                    "Omit this to use the project that is open in Jouleon (see the system \
                     prompt). Only for another project: its JSON object (.jouleon file), \
                     unchanged, numbers in SI units (V, A, H, Hz, °C, K/W, s)",
                ),
            );
        }
    }
    specs
}

/// Cuts `s` to at most `max` characters, marking a cut with `…`.
fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// A scalar JSON value as written in the file (strings without quotes).
fn scalar(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

/// `key = value` of the scalar members of an object: `type` first, then by key.
fn members(v: &Value) -> String {
    let Some(o) = v.as_object() else {
        return String::new();
    };
    let mut items: Vec<(&String, String)> = o
        .iter()
        .filter_map(|(k, x)| scalar(x).map(|s| (k, s)))
        .collect();
    items.sort_by_key(|(k, _)| (k.as_str() != "type", k.as_str()));
    items
        .iter()
        .map(|(k, s)| format!("{k} = {s}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The element values of an own circuit with the keys and units of `app_change_project`, and the
/// connections, timing and numbers of its controller. Left out: what is at its neutral value
/// (0), the blocking resistance of switches, and long texts. `None` for a template project.
fn circuit_values(p: &Value) -> Option<String> {
    if p["study"]["type"] != "circuit" {
        return None;
    }
    let doc = jouleon_io::ProjectDocument::from_json(&p.to_string()).ok()?;
    let items: Vec<String> = jouleon_io::editable_parameters(&doc.project)
        .into_iter()
        .filter(|q| q.key.contains('.') && !q.key.ends_with(".r_off"))
        .filter_map(|q| {
            let value = match q.value? {
                jouleon_io::EditValue::Number(0.0) => return None,
                jouleon_io::EditValue::Number(x) => serde_json::Number::from_f64(x)?.to_string(),
                jouleon_io::EditValue::Text(s) if q.key == "controller.script" => {
                    format!("{} lines", s.lines().count())
                }
                jouleon_io::EditValue::Text(s) => clip(&s, 60),
            };
            let unit = if q.unit == "1" { "" } else { q.unit };
            Some(format!("{} = {value} {unit}", q.key).trim_end().to_string())
        })
        .collect();
    (!items.is_empty()).then(|| clip(&items.join(", "), CIRCUIT_MAX_CHARS))
}

/// Beginning of [`project_summary`] in English and German.
const SUMMARY_START_EN: &str = "Open project in Jouleon: ";
const SUMMARY_START_DE: &str = "In Jouleon geöffnetes Projekt: ";

/// Splits a system prompt of the assistant before its [`project_summary`]: the part that stays
/// the same and the one that changes with the project (empty without a project). A backend that
/// evaluates a prompt from its first changed token on puts the long tool list between the two.
pub fn split_project_summary(system: &str) -> (&str, &str) {
    let start = [SUMMARY_START_EN, SUMMARY_START_DE]
        .iter()
        .filter_map(|s| system.find(&format!("\n\n{s}")))
        .min();
    match start {
        Some(i) => (&system[..i], &system[i + 2..]),
        None => (system, ""),
    }
}

/// The summary of the open project for the system prompt, at most
/// [`PROJECT_SUMMARY_MAX_CHARS`] characters: name and format version, study type and its
/// scalar settings (operating point as written, SI units), the element values of an own circuit,
/// parts with their library ids, thermal setup, embedded components, and how to evaluate it.
pub fn project_summary(ctx: &ToolContext, language: Language) -> Option<String> {
    summary(ctx, language, false)
}

/// [`project_summary`]; with `app` the assistant operates the app, and the last line names the
/// app actions for the open project.
pub(super) fn summary(ctx: &ToolContext, language: Language, app: bool) -> Option<String> {
    let p = ctx.project.as_ref()?;
    let mut lines = Vec::new();
    let name = p.get("name").and_then(scalar).unwrap_or_default();
    let version = p.get("format_version").and_then(scalar).unwrap_or_default();
    lines.push(match language {
        Language::English => format!(
            "{SUMMARY_START_EN}\"{}\" (format_version {version}). Its numbers are in SI \
             units (V, A, H, Hz, °C, K/W).",
            clip(&name, 120)
        ),
        Language::German => format!(
            "{SUMMARY_START_DE}\"{}\" (format_version {version}). Seine Zahlen \
             sind in SI-Einheiten (V, A, H, Hz, °C, K/W).",
            clip(&name, 120)
        ),
    });
    if let Some(study) = p.get("study") {
        let mut s = members(study);
        if let Some(op) = study.get("operating_point") {
            s.push_str(&format!("; operating_point: {}", members(op)));
        }
        lines.push(format!("study: {}", clip(&s, ITEM_MAX_CHARS)));
    }
    if let Some(values) = circuit_values(p) {
        lines.push(format!("circuit: {values}"));
    }
    if let Some(parts) = p.get("parts").and_then(Value::as_array) {
        let list: Vec<String> = parts
            .iter()
            .map(|part| {
                let id = part.get("id").and_then(scalar).unwrap_or_default();
                let lib = part.get("library_id").and_then(scalar).unwrap_or_default();
                let kind = part.get("kind").and_then(scalar).unwrap_or_default();
                format!("{id} = {lib} ({kind})")
            })
            .collect();
        lines.push(format!("parts: {}", clip(&list.join(", "), ITEM_MAX_CHARS)));
    }
    if let Some(thermal) = p.get("thermal") {
        lines.push(format!(
            "thermal: {}",
            clip(&members(thermal), ITEM_MAX_CHARS)
        ));
    }
    let components: Vec<String> = ctx
        .components
        .parts
        .iter()
        .map(|s| format!("{} (mosfet)", s.id))
        .chain(
            ctx.components
                .igbts
                .iter()
                .map(|r| format!("{} (igbt)", r.id)),
        )
        .collect();
    if !components.is_empty() {
        lines.push(format!(
            "components embedded in the project (list_components / get_component): {}",
            clip(&components.join(", "), ITEM_MAX_CHARS)
        ));
    }
    // Sections of format version 8 and the tool that uses each (names only, no values).
    let sections: Vec<&str> = [
        (
            p.get("load_profile"),
            "load_profile (mode 4: load_profile_simulate)",
        ),
        (p.get("optimizer"), "optimizer (optimize_design)"),
        (
            p.get("study")
                .and_then(|s| s.get("inductor"))
                .and_then(|i| i.get("design")),
            "study.inductor.design (magnetics_design)",
        ),
    ]
    .into_iter()
    .filter(|(v, _)| v.is_some_and(|v| !v.is_null()))
    .map(|(_, s)| s)
    .collect();
    if !sections.is_empty() {
        lines.push(format!("sections: {}", sections.join(", ")));
    }
    let how = match language {
        Language::English if app => {
            "This project is open in the app: app_calculate runs it, app_change_project changes \
             it (keys as above)."
        }
        Language::German if app => {
            "Dieses Projekt ist in der App offen: app_calculate rechnet es, app_change_project \
             ändert es (Schlüssel wie oben)."
        }
        Language::English => {
            "To evaluate or check this project, call evaluate_project or validate_project \
             without the project argument (also load_profile_simulate, magnetics_design, \
             optimize_design)."
        }
        Language::German => {
            "Um dieses Projekt auszuwerten oder zu prüfen, rufe evaluate_project oder \
             validate_project ohne das Argument project auf (ebenso load_profile_simulate, \
             magnetics_design, optimize_design)."
        }
    };
    // The instruction line always survives the cut.
    let budget = PROJECT_SUMMARY_MAX_CHARS - how.chars().count() - 1;
    let body = clip(&lines.join("\n"), budget);
    Some(format!("{body}\n{how}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools;
    use serde_json::json;

    fn project() -> Value {
        json!({
            "format_version": 6, "name": "Half bridge", "units": "si",
            "parts": [
                { "id": "high_side", "library_id": "example-sic-1200v", "kind": "mosfet" },
                { "id": "low_side", "library_id": "example-sic-1200v", "kind": "mosfet" }
            ],
            "thermal": { "type": "per_device", "t_ambient": 40.0,
                         "devices": [{ "part": "high_side", "r_case_ambient": 1.0 }] },
            "study": { "type": "half_bridge",
                       "operating_point": { "v_dc": 800.0, "v_out": 400.0, "f_sw": 50000.0 },
                       "high_side": "high_side", "low_side": "low_side" }
        })
    }

    #[test]
    fn summary_quotes_the_project() {
        let ctx = ToolContext::with_project(project()).unwrap();
        let s = project_summary(&ctx, Language::English).unwrap();
        for want in [
            "\"Half bridge\" (format_version 6)",
            "study: type = half_bridge, high_side = high_side, low_side = low_side; \
             operating_point: f_sw = 50000.0, v_dc = 800.0, v_out = 400.0",
            "parts: high_side = example-sic-1200v (mosfet), low_side = example-sic-1200v (mosfet)",
            "thermal: type = per_device, t_ambient = 40.0",
            "without the project argument",
        ] {
            assert!(s.contains(want), "{want}\n{s}");
        }
        assert!(project_summary(&ToolContext::default(), Language::English).is_none());
        let de = project_summary(&ctx, Language::German).unwrap();
        assert!(de.contains("ohne das Argument project"), "{de}");
    }

    #[test]
    fn a_system_prompt_splits_before_the_summary() {
        let ctx = ToolContext::with_project(project()).unwrap();
        for language in [Language::English, Language::German] {
            let summary = project_summary(&ctx, language).unwrap();
            let rules = language.system_prompt();
            assert_eq!(
                split_project_summary(&format!("{rules}\n\n{summary}")),
                (rules, summary.as_str())
            );
            assert_eq!(split_project_summary(rules), (rules, ""));
        }
    }

    #[test]
    fn summary_is_bounded() {
        let mut p = project();
        p["name"] = json!("n".repeat(5_000));
        p["parts"] = json!((0..500)
            .map(|i| json!({ "id": format!("p{i}"), "library_id": "example-si-100v", "kind": "mosfet" }))
            .collect::<Vec<_>>());
        p["study"]["operating_point"] = json!((0..500)
            .map(|i| (format!("k{i}"), json!(i)))
            .collect::<serde_json::Map<_, _>>());
        let s = project_summary(&ToolContext::with_project(p).unwrap(), Language::German).unwrap();
        assert!(
            s.chars().count() <= PROJECT_SUMMARY_MAX_CHARS,
            "{}",
            s.len()
        );
        assert!(s.ends_with("optimize_design)."));
    }

    #[test]
    fn summary_names_the_version_8_sections() {
        let mut p = project();
        p["format_version"] = json!(8);
        p["load_profile"] =
            json!({ "channels": ["load_current"], "time": [0.0, 1.0], "values": [[1.0], [2.0]] });
        let s = project_summary(&ToolContext::with_project(p).unwrap(), Language::English).unwrap();
        assert!(
            s.contains("load_profile (mode 4: load_profile_simulate)"),
            "{s}"
        );
        assert!(!s.contains("optimizer (optimize_design)"), "{s}");
    }

    #[test]
    fn project_becomes_optional() {
        let specs = specs_with_project(tools::specs());
        for name in PROJECT_TOOLS {
            let s = specs.iter().find(|s| s.name == name).unwrap();
            assert!(!s.input_schema["required"]
                .as_array()
                .is_some_and(|r| r.contains(&json!("project"))));
            assert!(s.input_schema["properties"]["project"]["description"]
                .as_str()
                .unwrap()
                .starts_with("Omit this"));
        }
        let full = tools::specs();
        let b = |v: &[ToolSpec]| v.iter().find(|s| s.name == "buck_losses").cloned();
        assert_eq!(b(&specs), b(&full));
    }
}
