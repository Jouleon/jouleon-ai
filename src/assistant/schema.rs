//! A small JSON Schema check for tool arguments in the eval: the subset the tool schemas use
//! (`type`, `enum`, `const`, `properties`, `required`, `items`, `minItems`, `maxItems`,
//! `minimum`, `maximum`, `anyOf`, `oneOf` (exactly one branch), `allOf`, `if`/`then`/`else`).
//!
//! Stricter than JSON Schema in one point: an object whose schema lists `properties` may not
//! carry other keys (a model that invents `"inductance"` instead of `"l"` fails). Objects
//! without `properties` (the free-form project) accept any key. Subschemas of combinators are
//! overlays on the object they sit in, so the unknown-key rule does not apply inside them.

use serde_json::Value;

/// Problems of `value` against `schema`, with JSON-pointer-like paths; empty if valid.
pub(crate) fn validate(schema: &Value, value: &Value) -> Vec<String> {
    let mut errors = Vec::new();
    check(schema, value, "", true, &mut errors);
    errors
}

/// Like [`validate`], without the unknown-key rule at the top level (combinator branches).
fn validate_overlay(schema: &Value, value: &Value) -> Vec<String> {
    let mut errors = Vec::new();
    check(schema, value, "", false, &mut errors);
    errors
}

fn type_matches(t: &str, v: &Value) -> bool {
    match t {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "number" => v.is_number(),
        "integer" => v.is_i64() || v.is_u64() || v.as_f64().is_some_and(|x| x.fract() == 0.0),
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        _ => true,
    }
}

fn check(schema: &Value, v: &Value, path: &str, strict: bool, errors: &mut Vec<String>) {
    let at = if path.is_empty() { "/" } else { path };
    let matches = |b: &Value| validate_overlay(b, v).is_empty();
    if let Some(branches) = schema.get("anyOf").and_then(Value::as_array) {
        if !branches.iter().any(matches) {
            errors.push(format!("{at}: matches none of anyOf"));
        }
    }
    if let Some(branches) = schema.get("oneOf").and_then(Value::as_array) {
        match branches.iter().filter(|b| matches(b)).count() {
            0 => errors.push(format!("{at}: matches none of oneOf")),
            1 => {}
            n => errors.push(format!("{at}: matches {n} branches of oneOf, expected one")),
        }
    }
    for item in schema
        .get("allOf")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        for e in validate_overlay(item, v) {
            errors.push(format!("{at}: allOf: {e}"));
        }
    }
    if let Some(cond) = schema.get("if") {
        let branch = if matches(cond) {
            schema.get("then")
        } else {
            schema.get("else")
        };
        for e in branch.map(|b| validate_overlay(b, v)).unwrap_or_default() {
            errors.push(format!("{at}: {e}"));
        }
    }
    if let Some(c) = schema.get("const") {
        if c != v {
            errors.push(format!("{at}: {v} is not {c}"));
        }
    }
    let types: Vec<&str> = match schema.get("type") {
        Some(Value::String(t)) => vec![t.as_str()],
        Some(Value::Array(ts)) => ts.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    if !types.is_empty() && !types.iter().any(|t| type_matches(t, v)) {
        errors.push(format!("{at}: expected {}, got {v}", types.join(" or ")));
        return;
    }
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array) {
        if !allowed.contains(v) {
            errors.push(format!(
                "{at}: {v} is not one of {}",
                Value::from(allowed.clone())
            ));
        }
    }
    if let Some(x) = v.as_f64() {
        if let Some(min) = schema.get("minimum").and_then(Value::as_f64) {
            if x < min {
                errors.push(format!("{at}: {x} < minimum {min}"));
            }
        }
        if let Some(max) = schema.get("maximum").and_then(Value::as_f64) {
            if x > max {
                errors.push(format!("{at}: {x} > maximum {max}"));
            }
        }
    }
    if let Some(obj) = v.as_object() {
        for r in schema
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if !obj.contains_key(r) {
                errors.push(format!("{at}: missing required {r}"));
            }
        }
        if let Some(props) = schema.get("properties").and_then(Value::as_object) {
            for (k, item) in obj {
                match props.get(k) {
                    // An overlay's property schema is itself an overlay.
                    Some(s) => check(s, item, &format!("{path}/{k}"), strict, errors),
                    None if strict => errors.push(format!("{at}: unknown property {k}")),
                    None => {}
                }
            }
        }
    }
    if let Some(arr) = v.as_array() {
        if let Some(min) = schema.get("minItems").and_then(Value::as_u64) {
            if (arr.len() as u64) < min {
                errors.push(format!("{at}: fewer than {min} items"));
            }
        }
        if let Some(max) = schema.get("maxItems").and_then(Value::as_u64) {
            if (arr.len() as u64) > max {
                errors.push(format!("{at}: more than {max} items"));
            }
        }
        if let Some(items) = schema.get("items") {
            for (i, item) in arr.iter().enumerate() {
                check(items, item, &format!("{path}/{i}"), strict, errors);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn checks_the_used_subset() {
        let s = json!({
            "type": "object",
            "properties": {
                "f": { "type": "number", "minimum": 0 },
                "n": { "type": "integer", "maximum": 3 },
                "kind": { "type": "string", "enum": ["a", "b"] },
                "xs": { "type": "array", "minItems": 1, "items": { "type": "number" } },
                "c": { "type": ["string", "object"] },
                "free": { "type": "object" }
            },
            "required": ["f"]
        });
        assert!(validate(
            &s,
            &json!({"f": 1.0, "n": 2, "kind": "a", "xs": [1], "c": "x", "free": {"any": 1}})
        )
        .is_empty());
        let e = validate(
            &s,
            &json!({"n": 4, "kind": "z", "xs": [], "c": 1, "extra": true}),
        );
        for want in [
            "missing required f",
            "4 > maximum 3",
            "is not one of",
            "fewer than 1 items",
            "expected string or object",
            "unknown property extra",
        ] {
            assert!(e.iter().any(|x| x.contains(want)), "{want}: {e:?}");
        }
        assert!(!validate(&s, &json!({"f": -1})).is_empty());
        assert!(!validate(&s, &json!({"f": 1, "xs": ["a"]})).is_empty());
    }

    #[test]
    fn combinators() {
        let s = json!({
            "type": "object",
            "properties": {
                "t": { "type": "string", "enum": ["a", "b"] },
                "g": { "type": "object", "properties": { "x": { "type": "number" } } },
                "p": { "type": "string" },
                "q": { "type": "string" }
            },
            "required": ["t"],
            "oneOf": [{ "required": ["p"] }, { "required": ["q"] }],
            "allOf": [{
                "if": { "properties": { "t": { "const": "a" } }, "required": ["t"] },
                "then": { "properties": { "g": { "required": ["x"] } }, "required": ["g"] }
            }]
        });
        assert!(validate(&s, &json!({"t": "a", "g": {"x": 1}, "p": "1"})).is_empty());
        assert!(validate(&s, &json!({"t": "b", "q": "1"})).is_empty());
        let e = validate(&s, &json!({"t": "a", "g": {}, "p": "1", "q": "2"}));
        assert!(e.iter().any(|x| x.contains("missing required x")), "{e:?}");
        assert!(e.iter().any(|x| x.contains("2 branches of oneOf")), "{e:?}");
        let e = validate(&s, &json!({"t": "b"}));
        assert!(e.iter().any(|x| x.contains("none of oneOf")), "{e:?}");
        assert!(validate(&s, &json!({"t": "a", "p": "1"}))
            .iter()
            .any(|x| x.contains("missing required g")));
    }
}
