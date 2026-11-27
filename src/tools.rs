//! Tool definitions shared by the AI assistant and the MCP server.

use jouleon_core::topology::BuckOperatingPoint;
use serde_json::{json, Value};

/// Description of a tool with a JSON schema for its input.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub input_schema: Value,
}

/// All tools that Jouleon offers.
pub fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "list_components",
            description: "List the semiconductor switches in the Jouleon component library.",
            input_schema: json!({ "type": "object", "properties": {} }),
        },
        ToolSpec {
            name: "buck_losses",
            description: "Calculate conduction and switching losses and junction temperatures of a \
                          synchronous buck converter with electro-thermal coupling. Units: V, A, Hz, °C, K/W.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "v_in": { "type": "number", "description": "Input voltage in V" },
                    "v_out": { "type": "number", "description": "Output voltage in V" },
                    "i_out": { "type": "number", "description": "Output current in A" },
                    "i_ripple": { "type": "number", "description": "Peak-to-peak inductor ripple in A", "default": 0 },
                    "f_sw": { "type": "number", "description": "Switching frequency in Hz" },
                    "high_side": { "type": "string", "description": "Component id of the high-side switch" },
                    "low_side": { "type": "string", "description": "Component id of the low-side switch" },
                    "t_ambient": { "type": "number", "description": "Ambient temperature in °C", "default": 25 },
                    "r_th_case_ambient": { "type": "number", "description": "Case to ambient thermal resistance per switch in K/W" }
                },
                "required": ["v_in", "v_out", "i_out", "f_sw", "high_side", "low_side", "r_th_case_ambient"]
            }),
        },
    ]
}

/// Executes a tool. Returns a JSON result or an error message for the caller.
pub fn call(name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "list_components" => Ok(json!(jouleon_library::builtin()
            .iter()
            .map(|s| json!({
                "id": s.id,
                "description": s.description,
                "technology": s.technology,
                "v_ds_max": s.v_ds_max,
                "r_ds_on_25": s.electrical.r_ds_on_25,
                "r_th_jc": s.z_th_jc.r_th(),
            }))
            .collect::<Vec<_>>())),
        "buck_losses" => buck_losses(args),
        other => Err(format!("unknown tool: {other}")),
    }
}

fn num(args: &Value, key: &str, default: Option<f64>) -> Result<f64, String> {
    match args.get(key).and_then(Value::as_f64) {
        Some(v) => Ok(v),
        None => default.ok_or_else(|| format!("missing number: {key}")),
    }
}

fn part(args: &Value, key: &str) -> Result<jouleon_library::Switch, String> {
    let id = args
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string: {key}"))?;
    jouleon_library::find(id).ok_or_else(|| format!("unknown component: {id}"))
}

fn buck_losses(args: &Value) -> Result<Value, String> {
    let op = BuckOperatingPoint {
        v_in: num(args, "v_in", None)?,
        v_out: num(args, "v_out", None)?,
        i_out: num(args, "i_out", None)?,
        i_ripple: num(args, "i_ripple", Some(0.0))?,
        f_sw: num(args, "f_sw", None)?,
    };
    let hs = part(args, "high_side")?;
    let ls = part(args, "low_side")?;
    let r_ca = num(args, "r_th_case_ambient", None)?;
    let t_a = num(args, "t_ambient", Some(25.0))?;
    let r = op
        .losses_coupled(
            &hs.electrical,
            &ls.electrical,
            (hs.z_th_jc.r_th() + r_ca, ls.z_th_jc.r_th() + r_ca),
            t_a,
        )
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "duty": op.duty(),
        "high_side": { "conduction_w": r.losses.high_side.conduction, "switching_w": r.losses.high_side.switching, "t_j_c": r.t_j_high_side },
        "low_side": { "conduction_w": r.losses.low_side.conduction, "switching_w": r.losses.low_side.switching, "t_j_c": r.t_j_low_side },
        "total_w": r.losses.total(),
        "efficiency_switches_only": (op.v_out * op.i_out) / (op.v_out * op.i_out + r.losses.total()),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_spec_is_callable() {
        for s in specs() {
            assert_ne!(
                call(s.name, &json!({})),
                Err(format!("unknown tool: {}", s.name))
            );
        }
    }

    #[test]
    fn buck_tool() {
        let r = call(
            "buck_losses",
            &json!({ "v_in": 48, "v_out": 12, "i_out": 20, "i_ripple": 4, "f_sw": 200e3,
                     "high_side": "example-si-100v", "low_side": "example-si-100v", "r_th_case_ambient": 2.0 }),
        )
        .unwrap();
        assert!(r["total_w"].as_f64().unwrap() > 0.0);
        assert!(r["high_side"]["t_j_c"].as_f64().unwrap() > 25.0);
    }

    #[test]
    fn missing_argument_is_an_error() {
        assert!(call("buck_losses", &json!({ "v_in": 48 })).is_err());
    }
}
