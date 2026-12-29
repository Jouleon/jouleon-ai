//! Contract tests for `jouleon_ai::tools::specs()` (task P1-AI-01).
//!
//! - Every tool input schema is a valid JSON Schema (draft 2020-12, the dialect MCP uses for
//!   `inputSchema`). Instead of a full meta-schema validator dependency, [`check_schema`] checks the
//!   subset of draft 2020-12 that tool schemas may use and rejects every other keyword, so a typo
//!   such as `"require"` or an unsupported construct fails loudly.
//! - Every numeric field (`"type": "number"` or `"integer"`) states its unit in the description
//!   (see [`has_unit`] for the accepted forms).
//! - Tool names are unique `snake_case` and every name is accepted by `tools::call`.
//!
//! The checkers are tested against hand-written bad schemas below, so a schema that breaks a rule
//! is shown to make the test fail.

use jouleon_ai::tools;
use serde_json::{json, Map, Value};

/// The JSON Schema dialect tool schemas are written in. A schema may declare it with `$schema`;
/// no other dialect is accepted.
const DIALECT: &str = "https://json-schema.org/draft/2020-12/schema";

/// The seven instance types of JSON Schema (draft 2020-12, Validation §6.1.1).
const TYPES: &[&str] = &[
    "null", "boolean", "object", "array", "number", "integer", "string",
];

/// SI unit atoms accepted in descriptions (AGENTS.md rule 4). Compound units combine atoms with
/// `/`, `·` or `*` and optional exponents (`²`, `³`, `^n`), e.g. `K/W`, `J/K`, `S/m`, `W/m²`.
/// `°C` is for absolute temperatures, `K` for temperature differences, `°` for a phase margin
/// (3.7.0; the unit of every textbook and datasheet, accepted for use with the SI), `dBµV` for the
/// level of a disturbance voltage (3.14.0; the unit of every EMC standard) and `dBµA` for that of a
/// current (3.17.0). `rad` is the SI unit of the plane angle, for firing angles (3.21.0).
const UNIT_ATOMS: &[&str] = &[
    "V", "A", "W", "Ω", "H", "F", "J", "s", "Hz", "K", "°C", "S", "m", "kg", "C", "T", "Wb", "N",
    "Pa", "°", "rad", "dB", "dBµV", "dBµA",
];

/// Words that mark a number as dimensionless. `1` is the SI notation for a dimensionless
/// quantity; `count` is meant for integers such as a number of parallel devices.
const DIMENSIONLESS: &[&str] = &["1", "dimensionless", "ratio", "count"];

/// Returns true if `unit` is an SI unit expression built from [`UNIT_ATOMS`] or is a
/// dimensionless marker from [`DIMENSIONLESS`].
fn is_unit(unit: &str) -> bool {
    if DIMENSIONLESS.contains(&unit) {
        return true;
    }
    !unit.is_empty()
        && unit.split(['/', '·', '*']).all(|atom| {
            let base = atom
                .split('^')
                .next()
                .unwrap_or_default()
                .trim_end_matches(['²', '³']);
            let exp_ok = match atom.split_once('^') {
                Some((_, e)) => e.trim_start_matches('-').parse::<u32>().is_ok(),
                None => true,
            };
            exp_ok && UNIT_ATOMS.contains(&base)
        })
}

/// Accepted ways to state a unit in a description:
/// - `... in <unit>` (the house style: "Input voltage in V", "Thermal resistance in K/W"),
/// - `... [<unit>]` or `... (<unit>)`,
/// - one of the dimensionless words in [`DIMENSIONLESS`] (other than `1`, which needs one of the
///   forms above, e.g. "Duty cycle in 1").
fn has_unit(description: &str) -> bool {
    let words: Vec<&str> = description.split_whitespace().collect();
    let trim = |w: &str| w.trim_end_matches([',', '.', ';', ':']).to_owned();
    let after_in = words
        .windows(2)
        .any(|w| w[0] == "in" && is_unit(&trim(w[1])));
    let bracketed = words.iter().any(|w| {
        let w = trim(w);
        let inner = w
            .strip_prefix('[')
            .and_then(|r| r.strip_suffix(']'))
            .or_else(|| w.strip_prefix('(').and_then(|r| r.strip_suffix(')')));
        inner.is_some_and(is_unit)
    });
    let dimensionless_word = words.iter().any(|w| {
        let w = trim(w).to_lowercase();
        w != "1" && DIMENSIONLESS.contains(&w.as_str())
    });
    after_in || bracketed || dimensionless_word
}

/// True if `v` is an instance of the JSON Schema type `t`.
fn instance_of(v: &Value, t: &str) -> bool {
    match t {
        "null" => v.is_null(),
        "boolean" => v.is_boolean(),
        "object" => v.is_object(),
        "array" => v.is_array(),
        "number" => v.is_number(),
        "integer" => v.as_f64().is_some_and(|x| x.fract() == 0.0),
        "string" => v.is_string(),
        _ => false,
    }
}

/// Checks `schema` against the draft 2020-12 subset allowed for tool schemas, plus the unit rule.
/// Pushes one message per problem to `errs`, prefixed with the JSON pointer `at`.
fn check_schema(schema: &Value, at: &str, errs: &mut Vec<String>) {
    check_schema_in(schema, at, None, errs);
}

/// [`check_schema`] for a schema that may sit inside a combinator (`allOf`, `anyOf`, `oneOf`,
/// `if`, `then`, `else`) of an object schema: `outer` are the properties of that object, so a
/// `required` name may refer to them (`{"oneOf": [{"required": ["a"]}, ...]}`).
fn check_schema_in(
    schema: &Value,
    at: &str,
    outer: Option<&Map<String, Value>>,
    errs: &mut Vec<String>,
) {
    let Some(obj) = schema.as_object() else {
        // `true` / `false` are valid schemas in draft 2020-12.
        if !schema.is_boolean() {
            errs.push(format!("{at}: a schema must be an object or a boolean"));
        }
        return;
    };
    let types = check_type(obj, at, errs);

    for (key, value) in obj {
        let here = format!("{at}/{key}");
        match key.as_str() {
            "type" => {}
            "$schema" => {
                if at.is_empty() {
                    if value != DIALECT {
                        errs.push(format!("{here}: dialect must be {DIALECT}, got {value}"));
                    }
                } else {
                    errs.push(format!("{here}: `$schema` only at the root"));
                }
            }
            "title" | "description" => {
                if !value.is_string() {
                    errs.push(format!("{here}: must be a string"));
                }
            }
            "properties" => match value.as_object() {
                Some(props) => {
                    for (name, sub) in props {
                        // Inside a combinator a property schema may overlay the declared one.
                        let nested = outer
                            .and_then(|o| o.get(name))
                            .and_then(|p| p.get("properties"))
                            .and_then(Value::as_object);
                        check_schema_in(sub, &format!("{here}/{name}"), nested, errs);
                    }
                }
                None => errs.push(format!("{here}: must be an object")),
            },
            "required" => check_required(obj, outer, value, &here, errs),
            "allOf" | "anyOf" | "oneOf" => match value.as_array() {
                Some(items) if !items.is_empty() => {
                    let props = obj.get("properties").and_then(Value::as_object).or(outer);
                    for (i, sub) in items.iter().enumerate() {
                        check_schema_in(sub, &format!("{here}/{i}"), props, errs);
                    }
                }
                _ => errs.push(format!("{here}: must be a non-empty array of schemas")),
            },
            "if" | "then" | "else" => {
                let props = obj.get("properties").and_then(Value::as_object).or(outer);
                check_schema_in(value, &here, props, errs);
            }
            "const" => {}
            "additionalProperties" | "items" => check_schema(value, &here, errs),
            "enum" => {
                if !value.as_array().is_some_and(|a| !a.is_empty()) {
                    errs.push(format!("{here}: must be a non-empty array"));
                }
            }
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
                if !value.is_number() {
                    errs.push(format!("{here}: must be a number"));
                }
            }
            "minItems" | "maxItems" | "minLength" | "maxLength" => {
                if value.as_u64().is_none() {
                    errs.push(format!("{here}: must be a non-negative integer"));
                }
            }
            "default" | "examples" => {}
            other => errs.push(format!(
                "{here}: keyword `{other}` is not in the allowed draft 2020-12 subset"
            )),
        }
    }

    if let Some(default) = obj.get("default") {
        if !types.is_empty() && !types.iter().any(|t| instance_of(default, t)) {
            errs.push(format!(
                "{at}/default: {default} does not match type {types:?}"
            ));
        }
    }

    let numeric = types.iter().any(|t| *t == "number" || *t == "integer");
    if numeric && !at.is_empty() {
        match obj.get("description").and_then(Value::as_str) {
            None => errs.push(format!("{at}: numeric field without description (unit)")),
            Some(d) if !has_unit(d) => {
                errs.push(format!("{at}: description states no unit: {d:?}"))
            }
            Some(_) => {}
        }
    }
}

/// Validates `type` and returns the listed type names.
fn check_type<'a>(obj: &'a Map<String, Value>, at: &str, errs: &mut Vec<String>) -> Vec<&'a str> {
    let types: Vec<&str> = match obj.get("type") {
        None => return Vec::new(),
        Some(Value::String(t)) => vec![t.as_str()],
        Some(Value::Array(a)) if !a.is_empty() && a.iter().all(Value::is_string) => {
            a.iter().filter_map(Value::as_str).collect()
        }
        Some(other) => {
            errs.push(format!(
                "{at}/type: must be a type name or array of names, got {other}"
            ));
            return Vec::new();
        }
    };
    for t in &types {
        if !TYPES.contains(t) {
            errs.push(format!("{at}/type: unknown type `{t}`"));
        }
    }
    types
}

/// `required` must be an array of unique strings, each naming a declared property.
fn check_required(
    obj: &Map<String, Value>,
    outer: Option<&Map<String, Value>>,
    value: &Value,
    here: &str,
    errs: &mut Vec<String>,
) {
    let Some(names) = value.as_array() else {
        errs.push(format!("{here}: must be an array"));
        return;
    };
    let own = obj.get("properties").and_then(Value::as_object);
    let declared = |n: &str| {
        own.is_some_and(|p| p.contains_key(n)) || outer.is_some_and(|p| p.contains_key(n))
    };
    let mut seen = std::collections::BTreeSet::new();
    for n in names {
        let Some(n) = n.as_str() else {
            errs.push(format!("{here}: entries must be strings, got {n}"));
            continue;
        };
        if !seen.insert(n) {
            errs.push(format!("{here}: `{n}` listed twice"));
        }
        if !declared(n) {
            errs.push(format!("{here}: `{n}` is not a declared property"));
        }
    }
}

/// Checks one tool input schema. The root must be an object schema (MCP `inputSchema`).
fn check_tool_schema(schema: &Value) -> Vec<String> {
    let mut errs = Vec::new();
    if schema.get("type") != Some(&json!("object")) {
        errs.push("root: `type` must be \"object\" (MCP inputSchema)".into());
    }
    check_schema(schema, "", &mut errs);
    errs
}

fn is_snake_case(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_lowercase())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && !name.contains("__")
        && !name.ends_with('_')
}

// ---------------------------------------------------------------------------------------------
// Tests on the real tool list
// ---------------------------------------------------------------------------------------------

#[test]
fn every_tool_schema_is_valid_and_states_units() {
    let mut report = String::new();
    for s in tools::specs() {
        for e in check_tool_schema(&s.input_schema) {
            report.push_str(&format!("\n{}: {e}", s.name));
        }
    }
    assert!(report.is_empty(), "tool schema problems:{report}");
}

#[test]
fn tool_names_are_unique_snake_case_and_callable() {
    let specs = tools::specs();
    assert!(!specs.is_empty());
    let mut seen = std::collections::BTreeSet::new();
    for s in &specs {
        assert!(
            is_snake_case(s.name),
            "tool name not snake_case: {}",
            s.name
        );
        assert!(seen.insert(s.name), "duplicate tool name: {}", s.name);
        assert!(
            !s.description.trim().is_empty(),
            "{}: empty description",
            s.name
        );
        assert_ne!(
            tools::call(s.name, &json!({})),
            Err(format!("unknown tool: {}", s.name)),
            "{} is listed in specs() but not handled by call()",
            s.name
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Tests of the checkers: each rule rejects a bad schema
// ---------------------------------------------------------------------------------------------

fn schema_with(field: Value) -> Value {
    json!({ "type": "object", "properties": { "x": field }, "required": ["x"] })
}

#[test]
fn number_without_unit_fails() {
    for field in [
        json!({ "type": "number", "description": "Input voltage" }),
        json!({ "type": "number" }),
        json!({ "type": "integer", "description": "Number of devices" }),
        json!({ "type": "number", "description": "Voltage in volts" }),
        json!({ "type": "number", "description": "Inductance in µH" }),
        json!({ "type": "number", "description": "Temperature in degC" }),
        json!({ "type": ["number", "null"], "description": "Frequency" }),
    ] {
        let errs = check_tool_schema(&schema_with(field.clone()));
        assert!(
            errs.iter().any(|e| e.contains("/properties/x")),
            "not rejected: {field}"
        );
    }
}

#[test]
fn nested_number_without_unit_fails() {
    let s = json!({ "type": "object", "properties": {
        "stages": { "type": "array", "description": "Stages", "items": {
            "type": "object", "properties": { "r": { "type": "number", "description": "Resistance" } }
        } }
    } });
    let errs = check_tool_schema(&s);
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(errs[0].starts_with("/properties/stages/items/properties/r"));
}

#[test]
fn accepted_unit_forms() {
    for d in [
        "Input voltage in V",
        "Ambient temperature in °C",
        "Temperature rise in K",
        "Thermal resistance in K/W.",
        "Heat capacity in J/K",
        "Conductivity in S/m",
        "Heat flux in W/m²",
        "Area in m^2",
        "Resistance in Ω",
        "Switching frequency [Hz]",
        "Time constant (s)",
        "Duty cycle in 1",
        "Duty cycle [1]",
        "Turns ratio",
        "Relative permeability, dimensionless",
        "Parallel devices (count)",
    ] {
        assert!(has_unit(d), "unit not recognised: {d:?}");
    }
    for d in [
        "Voltage",
        "Ripple in percent",
        "Ripple in %",
        "Gap in mm",
        "Capacitance in nF",
        "Time in ms",
        "Read 1 value",
    ] {
        assert!(!has_unit(d), "accepted without SI unit: {d:?}");
    }
}

#[test]
fn invalid_json_schema_fails() {
    let bad = [
        // root must be an object schema
        json!({ "type": "array" }),
        // unknown type name
        schema_with(json!({ "type": "float", "description": "x in V" })),
        // typo in a keyword
        json!({ "type": "object", "properties": {}, "require": [] }),
        // required names an undeclared property
        json!({ "type": "object", "properties": {}, "required": ["v_in"] }),
        // required is not an array of strings
        json!({ "type": "object", "properties": { "a": { "type": "string" } }, "required": "a" }),
        // properties is not an object
        json!({ "type": "object", "properties": [] }),
        // default does not match the type
        schema_with(json!({ "type": "number", "description": "x in V", "default": "zero" })),
        // a schema must be an object or boolean
        schema_with(json!("number")),
        // wrong dialect
        json!({ "$schema": "http://json-schema.org/draft-07/schema#", "type": "object" }),
        // enum must be non-empty
        schema_with(json!({ "type": "string", "enum": [] })),
        // a combinator branch may only require declared properties
        json!({ "type": "object", "properties": { "a": { "type": "string" } },
                "oneOf": [{ "required": ["a"] }, { "required": ["b"] }] }),
        // ... also inside a nested overlay of if/then
        json!({ "type": "object", "properties": { "g": { "type": "object", "properties": {} } },
                "allOf": [{ "if": { "required": ["g"] },
                            "then": { "properties": { "g": { "required": ["x"] } } } }] }),
        // combinators take a non-empty array
        json!({ "type": "object", "properties": {}, "oneOf": [] }),
    ];
    for s in bad {
        assert!(!check_tool_schema(&s).is_empty(), "not rejected: {s}");
    }
}

#[test]
fn valid_schema_passes() {
    let s = json!({
        "$schema": DIALECT,
        "type": "object",
        "properties": {
            "v_in": { "type": "number", "description": "Input voltage in V", "minimum": 0 },
            "n": { "type": "integer", "description": "Parallel devices (count)", "default": 1 },
            "part": { "type": "string", "description": "Component id", "enum": ["a", "b"] },
            "z_th": { "type": "array", "description": "Foster stages", "items": {
                "type": "object", "additionalProperties": false,
                "properties": { "r": { "type": "number", "description": "Thermal resistance in K/W" } },
                "required": ["r"]
            } }
        },
        "required": ["v_in", "part"],
        "additionalProperties": false
    });
    assert_eq!(check_tool_schema(&s), Vec::<String>::new());
}

#[test]
fn combinators_over_declared_properties_pass() {
    let s = json!({
        "type": "object",
        "properties": {
            "kind": { "type": "string", "enum": ["a", "b"] },
            "g": { "type": "object", "properties": { "x": { "type": "number", "description": "x in m" } } },
            "p": { "type": "string" },
            "q": { "type": "string" }
        },
        "required": ["kind"],
        "oneOf": [{ "required": ["p"] }, { "required": ["q"] }],
        "allOf": [{
            "if": { "properties": { "kind": { "const": "a" } }, "required": ["kind"] },
            "then": { "properties": { "g": { "required": ["x"] } }, "required": ["g"] }
        }]
    });
    assert_eq!(check_tool_schema(&s), Vec::<String>::new());
}

/// Tool-use APIs reject combinators at the top level of a tool schema; the schema sent to
/// clients has none (V1-AI-01).
#[test]
fn client_schemas_have_no_top_level_combinators() {
    for s in tools::specs() {
        let c = s.client_input_schema();
        for k in tools::TOP_LEVEL_COMBINATORS {
            assert!(c.get(*k).is_none(), "{}: top-level {k}", s.name);
        }
        let errs = check_tool_schema(&c);
        assert!(errs.is_empty(), "{}: {errs:?}", s.name);
    }
}

/// #166 items 1 and 2: the schemas state the template-dependent geometry fields and that
/// exactly one of `core.steinmetz` and `core.material` is given.
#[test]
fn template_requirements_and_steinmetz_one_of_are_in_the_schemas() {
    let specs = tools::specs();
    let get = |n: &str| {
        specs
            .iter()
            .find(|s| s.name == n)
            .unwrap()
            .input_schema
            .clone()
    };
    for tool in [
        "field2d_extract_rl",
        "field2d_rac_sweep",
        "field2d_field_map",
    ] {
        let s = get(tool);
        let busbar = s["allOf"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["if"]["properties"]["template"]["const"] == "busbar")
            .unwrap_or_else(|| panic!("{tool}: no busbar condition"));
        let g = &busbar["then"]["properties"]["geometry"]["required"];
        for f in ["width", "thickness", "r_return"] {
            assert!(g.as_array().unwrap().contains(&json!(f)), "{tool}: {f}");
        }
    }
    // Kind-dependent fields of waveforms (V1-AI-01 eval: a triangle current without duty).
    let m = get("magnetics_losses");
    let current = &m["properties"]["winding"]["properties"]["current"];
    let triangle = current["allOf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["if"]["properties"]["kind"]["const"] == "triangle")
        .unwrap();
    assert_eq!(
        triangle["then"]["required"],
        json!(["delta_i", "duty", "f"])
    );
    assert!(m["properties"]["core"]["properties"]["flux"]["allOf"].is_array());
    let core = &get("magnetics_losses")["properties"]["core"];
    assert_eq!(
        core["oneOf"],
        json!([{ "required": ["steinmetz"] }, { "required": ["material"] }])
    );
}
