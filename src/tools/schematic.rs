//! `schematic_to_netlist` and `schematic_simulate`: the schematic editor's file format
//! (`*.jsch.json`, `jouleon_io::schematic`) for the AI (V20-AI-01).
//!
//! Only mapping: net extraction, validation, SPICE export and the automatic placement of a
//! SPICE netlist are `jouleon_io::schematic`; the simulation is the `transient_simulate` path
//! (`jouleon_core::circuit::Circuit::switching_transient`) on the extracted circuit.

use jouleon_core::circuit::{Circuit, ElementKind, NodeId};
use jouleon_io::schematic::{Diagnostic, Schematic, SchematicNetlist};
use serde_json::{json, Value};

use super::circuit;

/// Description of `schematic_to_netlist`.
pub(super) const NETLIST_DESCRIPTION: &str = "Schematic (file format of the Jouleon schematic \
     editor, *.jsch.json, format_version 1: symbols on an integer grid, wires, junctions, net \
     labels, ground, probes; parameters SI: Ω, F, H, V, A, s, Hz) to netlist, or a SPICE \
     netlist to a placed schematic. With schematic: extracts the nets and returns title, \
     spice (SPICE netlist text that the SPICE import reads back), nodes (node names; node 0 \
     is ground), elements [{name, kind, nodes [a, b]}], probes [{name, node}] and warnings; \
     an invalid schematic is a tool error listing every problem with its symbol. With spice \
     (netlist text, subset R C L V I S D; title line first): returns the automatically placed \
     schematic object (save it as *.jsch.json) plus the same netlist fields. Units: SI.";

/// Description of `schematic_simulate`.
pub(super) const SIMULATE_DESCRIPTION: &str = "Time-domain simulation of a schematic of the \
     Jouleon schematic editor (*.jsch.json object, format_version 1): the nets are extracted \
     (as schematic_to_netlist) and the circuit is simulated like transient_simulate (adaptive \
     trapezoidal steps up to dt_max, exact switching events of switches, MOSFETs, IGBTs and \
     diodes). Every probe symbol of the schematic is a voltage probe of its node against \
     ground (named like the symbol); probes adds further probes by node names (see nodes of \
     schematic_to_netlist) or element names. Returns the transient_simulate result \
     (samples at sample_times, optional min/max-decimated waveforms with max_points, \
     measures, switching events, final_state, step counts, warnings) plus nodes and the \
     schematic warnings. Units: V, A, Ω, H, F, s, Hz.";

/// Schema of the `schematic` argument.
fn schematic_schema() -> Value {
    json!({
        "type": "object",
        "description": "Schematic file content (*.jsch.json) as JSON object: format_version 1, title, symbols [{name, kind, params, position {x, y}, rotation, mirror}], wires [{points}], junctions; parameters in SI units (Ω, F, H, V, A, s, Hz). Pass it unchanged"
    })
}

/// Input schema of `schematic_to_netlist`.
pub(super) fn netlist_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "schematic": schematic_schema(),
            "spice": { "type": "string", "description": "SPICE netlist text instead of schematic (title line first; values with SI prefixes such as 10u or 1k)" }
        }
    })
}

/// Input schema of `schematic_simulate`: the options of `transient_simulate` with `schematic`
/// instead of `circuit`.
pub(super) fn simulate_schema(transient: &Value) -> Value {
    let mut props = transient["properties"].clone();
    if let Value::Object(p) = &mut props {
        p.remove("circuit");
        p.insert("schematic".into(), schematic_schema());
        if let Some(probes) = p.get_mut("probes") {
            probes["description"] = json!("Extra signals besides the schematic's probe symbols: kind voltage {nodes: [a, b]} gives v(a) - v(b) in V (node names as schematic_to_netlist returns them, \"0\" = ground), kind current {element} the element current n_plus -> n_minus in A");
        }
    }
    json!({
        "type": "object",
        "properties": props,
        "required": ["schematic", "t_stop", "dt_max"]
    })
}

fn diag_json(d: &Diagnostic) -> Value {
    json!({
        "severity": serde_json::to_value(d.severity).unwrap_or(Value::Null),
        "symbol": d.symbol,
        "message": d.message,
    })
}

fn schematic_arg(args: &Value) -> Result<Schematic, String> {
    let s = args.get("schematic").ok_or("missing object: schematic")?;
    if !s.is_object() {
        return Err("schematic must be an object (the JSON content of a *.jsch.json file)".into());
    }
    Schematic::from_json(&s.to_string()).map_err(|e| e.to_string())
}

fn node_name(c: &Circuit, n: NodeId) -> String {
    if n == NodeId::GROUND {
        "0".into()
    } else {
        c.nodes.get(n.0 - 1).cloned().unwrap_or_default()
    }
}

fn kind_name(k: &ElementKind) -> &'static str {
    match k {
        ElementKind::Resistor { .. } => "resistor",
        ElementKind::Capacitor { .. } => "capacitor",
        ElementKind::Inductor { .. } => "inductor",
        ElementKind::VoltageSource(_) => "voltage_source",
        ElementKind::CurrentSource(_) => "current_source",
        ElementKind::Switch { .. } => "switch",
        ElementKind::Diode { .. } => "diode",
        ElementKind::Igbt { .. } => "igbt",
        _ => "other",
    }
}

fn netlist_json(s: &Schematic, n: &SchematicNetlist) -> Result<Value, String> {
    let c = &n.circuit;
    let spice = s.to_spice().map_err(|e| e.to_string())?;
    Ok(json!({
        "title": s.title,
        "spice": spice,
        "nodes": c.nodes,
        "elements": c.elements.iter().map(|e| json!({
            "name": e.name,
            "kind": kind_name(&e.kind),
            "nodes": [node_name(c, e.a), node_name(c, e.b)],
        })).collect::<Vec<_>>(),
        "probes": n.probes.iter().map(|p| json!({ "name": p.name, "node": node_name(c, p.node) })).collect::<Vec<_>>(),
        "warnings": n.warnings.iter().map(diag_json).collect::<Vec<_>>(),
    }))
}

/// `schematic_to_netlist`.
pub(super) fn schematic_to_netlist(args: &Value) -> Result<Value, String> {
    match (args.get("schematic"), args.get("spice")) {
        (Some(_), Some(_)) => Err("give either schematic or spice, not both".into()),
        (None, None) => Err("give schematic (object) or spice (netlist text)".into()),
        (Some(_), None) => {
            let s = schematic_arg(args)?;
            let n = s.to_circuit().map_err(|e| e.to_string())?;
            netlist_json(&s, &n)
        }
        (None, Some(text)) => {
            let text = text
                .as_str()
                .ok_or("spice must be a string (netlist text)")?;
            let s = Schematic::from_spice(text).map_err(|e| e.to_string())?;
            let n = s.to_circuit().map_err(|e| e.to_string())?;
            let mut out = netlist_json(&s, &n)?;
            out["schematic"] =
                serde_json::from_str(&s.to_json()).map_err(|e| format!("schematic: {e}"))?;
            Ok(out)
        }
    }
}

/// `schematic_simulate`.
pub(super) fn schematic_simulate(args: &Value) -> Result<Value, String> {
    let s = schematic_arg(args)?;
    let n = s.to_circuit().map_err(|e| e.to_string())?;
    let probes = n.probes.iter().map(|p| (p.name.clone(), p.node)).collect();
    let nodes = n.circuit.nodes.clone();
    let mut out = circuit::transient_of_circuit(n.circuit, args, probes)?;
    out["nodes"] = json!(nodes);
    out["schematic_warnings"] = json!(n.warnings.iter().map(diag_json).collect::<Vec<_>>());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use crate::tools::call;
    use jouleon_io::schematic::Schematic;
    use serde_json::{json, Value};

    fn buck() -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/shared/jouleon-io/data/schematic_buck.jsch.json");
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    #[test]
    fn netlist_passes_the_io_extraction_through() {
        let r = call("schematic_to_netlist", &json!({ "schematic": buck() })).unwrap();
        let s = Schematic::from_json(&buck().to_string()).unwrap();
        let n = s.to_circuit().unwrap();
        assert_eq!(r["spice"], json!(s.to_spice().unwrap()));
        assert_eq!(r["nodes"], json!(n.circuit.nodes));
        assert_eq!(
            r["elements"].as_array().unwrap().len(),
            n.circuit.elements.len()
        );
        assert_eq!(r["elements"][0]["name"], json!(n.circuit.elements[0].name));
        // The SPICE text places back into a schematic with the same netlist.
        let back = call(
            "schematic_to_netlist",
            &json!({ "spice": r["spice"].as_str().unwrap() }),
        )
        .unwrap();
        // SPICE models a gate as a control voltage source (S_* switch + VG_* source), so the
        // switch names change; the passive elements and sources keep their nets.
        for name in ["V_in", "L", "C", "I_load"] {
            let find = |v: &Value| {
                v["elements"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|e| e["name"] == json!(name))
                    .cloned()
            };
            assert_eq!(find(&back), find(&r), "{name}");
        }
        assert_eq!(back["schematic"]["format_version"], json!(1));
    }

    #[test]
    fn simulate_equals_transient_simulate_of_the_extracted_circuit() {
        let opts = json!({ "t_stop": 2e-5, "dt_max": 1e-7, "sample_times": [1e-5, 2e-5] });
        let mut a = opts.clone();
        a["schematic"] = buck();
        let nl = call("schematic_to_netlist", &json!({ "schematic": buck() })).unwrap();
        let out_node = nl["nodes"][nl["nodes"].as_array().unwrap().len() - 1].clone();
        a["probes"] = json!([{ "name": "v_last", "kind": "voltage", "nodes": [out_node, "0"] }]);
        let r = call("schematic_simulate", &a).unwrap();
        // Same circuit through the core directly.
        let s = Schematic::from_json(&buck().to_string()).unwrap();
        let n = s.to_circuit().unwrap();
        let opts_core = jouleon_core::circuit::SwitchingOptions::new(2e-5, 1e-7);
        let res = n.circuit.switching_transient(&opts_core, None).unwrap();
        let k = n.circuit.nodes.len();
        let v = res.voltage(jouleon_core::circuit::NodeId(k));
        assert_eq!(r["samples"]["v_last"][1], json!(res.interpolate(&v, 2e-5)));
        assert_eq!(r["steps_accepted"], json!(res.steps_accepted));
        for p in &n.probes {
            assert!(r["samples"].get(&p.name).is_some(), "{}", p.name);
        }
        assert_eq!(r["nodes"], json!(n.circuit.nodes));
    }

    #[test]
    fn schematic_tools_reject_bad_input() {
        let err = |t: &str, a: Value| call(t, &a).unwrap_err();
        assert!(err("schematic_to_netlist", json!({})).contains("schematic"));
        assert!(err(
            "schematic_to_netlist",
            json!({ "schematic": buck(), "spice": "x" })
        )
        .contains("not both"));
        let mut s = buck();
        s["format_version"] = json!(99);
        assert!(err("schematic_to_netlist", json!({ "schematic": s })).contains("99"));
        // A symbol without ground: every problem is listed.
        let mut s = buck();
        s["symbols"] = json!(s["symbols"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|x| x["kind"] != json!("ground"))
            .cloned()
            .collect::<Vec<_>>());
        let e = err("schematic_to_netlist", json!({ "schematic": s }));
        assert!(e.contains("invalid schematic"), "{e}");
        let e = err("schematic_simulate", json!({ "schematic": buck() }));
        assert!(e.contains("t_stop"), "{e}");
        let e = err(
            "schematic_simulate",
            json!({ "schematic": buck(), "t_stop": 1e-6, "dt_max": 1e-8,
                    "probes": [{ "name": "x", "kind": "voltage", "nodes": ["nope", "0"] }] }),
        );
        assert!(e.contains("nope"), "{e}");
    }
}
