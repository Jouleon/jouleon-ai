//! Checks the arguments of a call against the input schema of the tool, before the tool reads
//! them (jouleon/jouleon-ai#24): a misspelled name or a value of a wrong type would otherwise look
//! like a missing argument, and the tool would calculate with its default.
//!
//! Checked are the names at the top level and the types that the schema states at any depth.
//! Everything else (required arguments, ranges, choices, names inside objects) stays with the
//! tools, whose messages know more.

use super::{ToolSpec, TOP_LEVEL_COMBINATORS};
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::OnceLock;

/// Checks `args` for the tool `name`. `null` counts as not given, also for `args` itself; an
/// unknown tool is left to the caller.
///
/// # Errors
///
/// A message for the caller of the tool, which names the argument and, for a misspelled name,
/// the closest one.
pub(super) fn check(name: &str, args: &Value) -> Result<(), String> {
    static SPECS: OnceLock<Vec<ToolSpec>> = OnceLock::new();
    let specs = SPECS.get_or_init(super::specs);
    let Some(spec) = specs.iter().find(|s| s.name == name) else {
        return Ok(());
    };
    let args = match args {
        Value::Null => return Ok(()),
        Value::Object(m) => m,
        other => {
            return Err(format!(
                "the arguments must be an object, got {}",
                kind(other)
            ))
        }
    };
    let mut schemas = vec![&spec.input_schema];
    schemas.extend(
        borrowed_from(name, args)
            .and_then(|other| specs.iter().find(|s| s.name == other))
            .map(|s| &s.input_schema),
    );
    check_template(&spec.input_schema, args)?;
    check_names(name, &schemas, args)?;
    schemas.iter().try_for_each(|s| check_types(s, args, ""))
}

/// `args` without the arguments that are `null`: some clients write one that is not given like
/// that, and not every tool looks for it.
pub(super) fn given(args: &Value) -> Cow<'_, Value> {
    match args {
        Value::Object(m) if m.values().any(Value::is_null) => Cow::Owned(Value::Object(
            m.iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        )),
        _ => Cow::Borrowed(args),
    }
}

/// Refuses a template that the tool does not have before its arguments are looked at: which ones
/// it takes depends on the template.
fn check_template(schema: &Value, args: &Map<String, Value>) -> Result<(), String> {
    let known = schema.pointer("/properties/template/enum");
    match (known.and_then(Value::as_array), args.get("template")) {
        (Some(known), Some(t @ Value::String(name))) if !known.contains(t) => {
            let known: Vec<&str> = known.iter().filter_map(Value::as_str).collect();
            Err(format!(
                "unknown template: {name} (supported: {})",
                known.join(", ")
            ))
        }
        _ => Ok(()),
    }
}

/// The tool whose arguments `name` takes as well, as its schema says: `periodic_steady_state`
/// reads the operating point and devices of most templates like their `*_losses` tool.
fn borrowed_from(name: &str, args: &Map<String, Value>) -> Option<String> {
    let template = args.get("template")?.as_str()?;
    let own = ["buck", "half_bridge", "b6"].contains(&template);
    (name == "periodic_steady_state" && !own).then(|| format!("{template}_losses"))
}

fn check_names(tool: &str, schemas: &[&Value], args: &Map<String, Value>) -> Result<(), String> {
    let mut known = BTreeSet::new();
    for s in schemas {
        collect_names(s, &mut known);
    }
    for key in args.keys() {
        if known.contains(key.as_str()) {
            continue;
        }
        let closest = known
            .iter()
            .map(|k| (distance(key, k), *k))
            .min()
            .filter(|(d, k)| *d <= 1 + k.chars().count() / 4);
        return Err(match closest {
            Some((_, k)) => format!("unknown argument: {key} (did you mean {k}?)"),
            None if known.is_empty() => {
                format!("unknown argument: {key} ({tool} takes no arguments)")
            }
            None => format!(
                "unknown argument: {key} ({tool} takes {})",
                known.into_iter().collect::<Vec<_>>().join(", ")
            ),
        });
    }
    Ok(())
}

/// The property names of `schema`, also those that only one of its alternatives states.
fn collect_names<'a>(schema: &'a Value, out: &mut BTreeSet<&'a str>) {
    if let Some(p) = schema.get("properties").and_then(Value::as_object) {
        out.extend(p.keys().map(String::as_str));
    }
    for k in TOP_LEVEL_COMBINATORS {
        match schema.get(*k) {
            Some(Value::Array(list)) => list.iter().for_each(|s| collect_names(s, out)),
            Some(s) => collect_names(s, out),
            None => {}
        }
    }
}

fn check_types(schema: &Value, args: &Map<String, Value>, prefix: &str) -> Result<(), String> {
    let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
        return Ok(());
    };
    for (key, v) in args {
        if let Some(s) = properties.get(key) {
            check_type(s, v, &format!("{prefix}{key}"))?;
        }
    }
    Ok(())
}

fn check_type(schema: &Value, v: &Value, path: &str) -> Result<(), String> {
    let types: Vec<&str> = match schema.get("type") {
        Some(Value::String(t)) => vec![t],
        Some(Value::Array(list)) => list.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    if v.is_null() {
        return Ok(());
    }
    if !types.is_empty() && !types.iter().any(|t| is(v, t)) {
        let want: Vec<&str> = types
            .iter()
            .filter(|t| **t != "null")
            .map(|t| with_article(t))
            .collect();
        let hint = match v {
            Value::String(s) if s.trim().parse::<f64>().is_ok() => " (write it without quotes)",
            _ => "",
        };
        return Err(format!(
            "{path} must be {}, got {}{hint}",
            want.join(" or "),
            kind(v)
        ));
    }
    match v {
        Value::Object(m) => check_types(schema, m, &format!("{path}.")),
        Value::Array(items) => match schema.get("items") {
            Some(s) => items
                .iter()
                .enumerate()
                .try_for_each(|(k, x)| check_type(s, x, &format!("{path}[{k}]"))),
            None => Ok(()),
        },
        _ => Ok(()),
    }
}

/// Whether `v` has the JSON Schema type `t`. A number with a fraction where an integer is
/// wanted is left to the tool, which also knows the range.
fn is(v: &Value, t: &str) -> bool {
    match t {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "number" | "integer" => v.is_number(),
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        _ => true,
    }
}

fn with_article(t: &str) -> &'static str {
    match t {
        "object" => "an object",
        "array" => "an array",
        "string" => "a string",
        "number" => "a number",
        "integer" => "an integer",
        "boolean" => "true or false",
        _ => "another type",
    }
}

fn kind(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) if s.chars().count() <= 40 => format!("the string {s:?}"),
        Value::String(_) => "a string".into(),
        Value::Array(_) => "an array".into(),
        Value::Object(_) => "an object".into(),
    }
}

/// Edit distance (Levenshtein: insert, delete and replace one character).
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let replaced = diagonal + usize::from(x != *y);
            diagonal = row[j + 1];
            row[j + 1] = replaced.min(row[j] + 1).min(diagonal + 1);
        }
    }
    row[b.len()]
}

#[cfg(test)]
mod tests {
    use super::super::{call, specs};
    use super::*;
    use serde_json::json;

    fn buck(key: &str, v: Value) -> Result<Value, String> {
        let mut args = json!({
            "v_in": 48.0, "v_out": 12.0, "i_out": 20.0, "i_ripple": 8.0, "f_sw": 200e3,
            "high_side": "example-si-100v", "low_side": "example-si-100v",
            "r_th_case_ambient": 2.0
        });
        args[key] = v;
        call("buck_losses", &args)
    }

    #[test]
    fn a_misspelled_or_wrongly_typed_argument_is_an_error() {
        // The cases of jouleon/jouleon-ai#24: both used 25 °C before.
        assert!(buck("t_ambient", json!(85.0)).is_ok());
        assert_eq!(
            buck("t_ambient", json!("85")).unwrap_err(),
            "t_ambient must be a number, got the string \"85\" (write it without quotes)"
        );
        assert_eq!(
            buck("t_ambiant", json!(85.0)).unwrap_err(),
            "unknown argument: t_ambiant (did you mean t_ambient?)"
        );
        for v in [json!(true), json!([85.0]), json!({"value": 85.0})] {
            assert!(buck("t_ambient", v).unwrap_err().contains("a number"));
        }
        // Not given, as some clients write it.
        assert_eq!(
            buck("t_ambient", Value::Null).unwrap(),
            buck("t_ambient", json!(25.0)).unwrap()
        );
    }

    #[test]
    fn names_without_a_close_one_list_the_arguments() {
        let e = buck("colour", json!(1)).unwrap_err();
        assert!(e.contains("buck_losses takes") && e.contains("f_sw"), "{e}");
        let e = call("list_components", &json!({"filter": "sic"})).unwrap_err();
        assert!(e.contains("takes no arguments"), "{e}");
        assert!(call("list_components", &Value::Null).is_ok());
        assert!(call("list_components", &json!([1])).is_err());
    }

    #[test]
    fn types_inside_objects_and_lists_are_checked() {
        let args = json!({
            "template": "microstrip", "geometry": {"width": 1.9e-3, "height": "0.001"},
            "materials": {"eps_r": 4.4}
        });
        let e = call("field2d_capacitance", &args).unwrap_err();
        assert!(e.contains("height must be a number"), "{e}");
    }

    /// The other tests with these templates are in `tests/`.
    #[test]
    fn a_template_takes_the_arguments_of_its_loss_tool() {
        let e = |a: Value| call("periodic_steady_state", &a).unwrap_err();
        let e_dab = e(json!({"template": "dab", "l_s": "2e-5"}));
        assert!(e_dab.starts_with("l_s must be a number"), "{e_dab}");
        let e_buck = e(json!({"template": "buck", "l_s": 2e-5}));
        assert!(e_buck.starts_with("unknown argument: l_s"), "{e_buck}");
        // The template is what is wrong, not the argument.
        let e_dba = e(json!({"template": "dba", "l_s": 2e-5}));
        assert!(e_dba.starts_with("unknown template"), "{e_dba}");
    }

    /// Also for the arguments that a tool reads without a look at `null`.
    #[test]
    fn null_is_not_given_for_every_tool() {
        assert_eq!(
            buck("l", Value::Null).unwrap(),
            buck("t_ambient", json!(25.0)).unwrap()
        );
        let line = |refinement: Option<Value>| {
            let mut args = json!({
                "template": "microstrip", "geometry": {"width": 1.9e-3, "height": 1e-3},
                "materials": {"eps_r": 4.4}, "fineness": 0.25
            });
            if let Some(r) = refinement {
                args["refinement"] = r;
            }
            call("field2d_capacitance", &args).unwrap()
        };
        assert_eq!(line(Some(Value::Null)), line(None));
    }

    /// Every tool refuses an unknown name, and says so before anything else.
    #[test]
    fn every_tool_checks_the_names() {
        for s in specs() {
            let e = call(s.name, &json!({"no_such_argument": 1})).unwrap_err();
            assert!(e.starts_with("unknown argument"), "{}: {e}", s.name);
        }
    }

    #[test]
    fn distances() {
        for (a, b, d) in [
            ("", "abc", 3),
            ("t_ambiant", "t_ambient", 1),
            ("fsw", "f_sw", 1),
            ("kitten", "sitting", 3),
            ("v_in", "v_in", 0),
        ] {
            assert_eq!(distance(a, b), d, "{a} {b}");
            assert_eq!(distance(b, a), d, "{b} {a}");
        }
    }
}
