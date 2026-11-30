//! A small JSON Schema check for tool arguments in the eval: the subset the tool schemas use
//! (`type`, `enum`, `properties`, `required`, `items`, `minItems`, `maxItems`, `minimum`,
//! `maximum`, `anyOf`/`oneOf`).
//!
//! Stricter than JSON Schema in one point: an object whose schema lists `properties` may not
//! carry other keys (a model that invents `"inductance"` instead of `"l"` fails). Objects
//! without `properties` (the free-form project) accept any key.

use serde_json::Value;

/// Problems of `value` against `schema`, with JSON-pointer-like paths; empty if valid.
pub(crate) fn validate(schema: &Value, value: &Value) -> Vec<String> {
    let mut errors = Vec::new();
    check(schema, value, "", &mut errors);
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

fn check(schema: &Value, v: &Value, path: &str, errors: &mut Vec<String>) {
    let at = if path.is_empty() { "/" } else { path };
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = schema.get(key).and_then(Value::as_array) {
            if !branches.iter().any(|b| validate(b, v).is_empty()) {
                errors.push(format!("{at}: matches none of {key}"));
            }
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
                    Some(s) => check(s, item, &format!("{path}/{k}"), errors),
                    None => errors.push(format!("{at}: unknown property {k}")),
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
                check(items, item, &format!("{path}/{i}"), errors);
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
}
