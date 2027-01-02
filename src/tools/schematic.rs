//! `schematic_create`, `schematic_to_netlist` and `schematic_simulate`: the schematic editor's
//! file format (`*.jsch.json`, `jouleon_io::schematic`) for the AI (V20-AI-01).
//!
//! Only mapping: net extraction, validation, SPICE export and the automatic placement of a
//! SPICE netlist are `jouleon_io::schematic`; the simulation is the `transient_simulate` path
//! (`jouleon_core::circuit::Circuit::switching_transient`) on the extracted circuit.

use jouleon_core::circuit::{Circuit, ElementKind, NodeId};
use jouleon_io::schematic::{
    Diagnostic, GridPoint, Rotation, Schematic, SchematicNetlist, Symbol, SymbolData, Wire,
};
use jouleon_io::{
    controller_steps, simulate_controlled, CircuitController, ControllerSeries, ControllerTrace,
};
use serde_json::{json, Value};

use super::{cancel, circuit, controller::steps_json};

/// Description of `schematic_create`.
pub(super) const CREATE_DESCRIPTION: &str = "Create a new schematic from scratch: a circuit \
     given as a netlist is placed and wired automatically and returned as a schematic of the \
     Jouleon schematic editor. Give circuit (the same object as for transient_simulate) or spice \
     (netlist text, subset R C L K V I S D; also for transformers, which circuit does not have). A switch \
     directly followed by a diode named <switch>.body with nodes [source, drain] and the same \
     r_off becomes one MOSFET symbol with body diode, an igbt followed by <igbt>.diode likewise. \
     vcvs, vccs and op_amp cannot be placed automatically (simulate them with \
     transient_simulate). Ground is \"0\"; do not name another node gnd. Suggested order: get the circuit right with transient_simulate, then \
     create the schematic from the same circuit. Returns schematic (the object to save as \
     <name>.jsch.json, which the Jouleon app opens, and to pass to schematic_simulate and \
     switching_edge), nodes, elements [{name, kind, nodes [a, b]}], probes [{name, node}] and \
     warnings. Nothing is saved by the tool. Units: SI (V, A, Ω, H, F, s, Hz).";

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
     schematic warnings. With controller a Rhai script sets duty cycles, frequencies, phase shifts or \
     switch states (closed loop), once per sampling period and at the crossings of its comparators; the \
     result then has controller: {samples, comparator_calls (counts), t_s, inputs, outputs, signals, steps}, each signal with unit, first, last, min, \
     max and values at t_s (at most 1000 evenly spaced samples); steps: after the start and each \
     load or source step the overshoot, undershoot (in unit), t_settling_s (into ±1 % of the set \
     point, null = not reached), final_error and final_ripple of an input with a set point \
     (parameter v_ref for v_out; without one steps is empty). A start from 0 V counts as an \
     undershoot of the whole set point. Units: V, A, Ω, H, F, s, Hz.";

/// Schema of the `schematic` argument.
pub(super) fn schematic_schema() -> Value {
    json!({
        "type": "object",
        "description": "Schematic file content (*.jsch.json; schematic_create and propose_schematic return one) as JSON object: format_version 1, title, symbols [{name, kind, params, position {x, y}, rotation, mirror}], wires [{points}], junctions; parameters in SI units (Ω, F, H, V, A, s, Hz). A resistor may have params.tc (temperature coefficient in 1/K) and t_ref (°C, default 25), which act only with a device_heat symbol. An inductor may have params.saturation, a capacitor params.bias (nonlinear_characteristic makes both). thyristor {r_on, r_off, v_t0, t_q, firing {f_line in Hz, natural, alpha, width in rad, follows: name of the thyristor whose firing angle it takes}}: one alpha sets a whole bridge. Thermal symbols are on nets of their own: thermal_resistor {r_th} in K/W, thermal_capacitor {c_th} in J/K, heat_source {p} in W, fixed_temperature {t} in °C, thermal_ambient, device_heat {device, at: case | junction} (the net that a semiconductor heats, or with the name of a resistor as device the body of the resistor). thermal_capacitor and heat_source have the pins t (0, -2) and ref (0, 2): ref closes the circuit, for a capacitor at thermal_ambient or a fixed temperature, for a source at the net that it takes the heat from. Thermal symbols act only in a project (circuit_losses), with a circuit or alone. Pass it unchanged"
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

/// Input schema of `schematic_create`; `circuit` as in `transient_simulate`.
pub(super) fn create_schema(transient: &Value) -> Value {
    json!({
        "type": "object",
        "properties": {
            "title": { "type": "string", "description": "Title of the schematic; default: the title line of spice, else \"Circuit\"" },
            "circuit": transient["properties"]["circuit"],
            "spice": { "type": "string", "description": "SPICE netlist text instead of circuit (title line first; values with SI prefixes such as 10u or 1k; a switch S needs a PULSE source at its control nodes)" },
            "probes": {
                "type": "array",
                "description": "Node names that get a voltage probe symbol against ground, named v_<node>; schematic_simulate reports them and the app plots them",
                "items": { "type": "string", "description": "Node name of the circuit, not ground" }
            }
        }
    })
}

/// Schema of the `controller` argument: `analysis.controller` of a project file.
fn controller_schema() -> Value {
    let name =
        json!({ "type": "string", "description": "Name in the script (letters, digits, _)" });
    json!({
        "type": "object",
        "description": "Digital controller that sets duty cycles, frequencies, phase shifts or switch states while the circuit runs (the analysis.controller object of a Jouleon project)",
        "properties": {
            "enabled": { "type": "boolean", "description": "false: run open loop, the controller is ignored", "default": true },
            "script": {
                "type": ["string", "array"],
                "items": { "type": "string" },
                "description": "Rhai source, one text or an array of lines. fn control(m, p) is called once per sample: m.<input> measured values (V, A), m.t time in s, p.<parameter>, p.t_s sampling period in s, `this` the state kept between samples; m.event is the name of the comparator that called, \"\" at a sample; it returns a map with one value per output (duty cycle 0 to 1, Hz, periods, state 1 or 0, threshold), further numbers are recorded. Optional fn init(p) returns the start state. Example: fn init(p) { #{ i: 0.0 } } fn control(m, p) { let e = p.v_ref - m.v_out; this.i = clamp(this.i + p.ki * p.t_s * e, 0.0, 0.9); #{ duty: clamp(this.i + p.kp * e, 0.0, 0.9) } }"
            },
            "inputs": {
                "type": "array", "description": "Measured signals",
                "items": { "type": "object", "properties": {
                    "name": name,
                    "signal": { "type": "string", "description": "v(net) or v(net, net) in V (net label or probe name), i(element) in A; t(device): junction temperature in °C, only in a project with junction_over_time" }
                }, "required": ["name", "signal"] }
            },
            "outputs": {
                "type": "array", "description": "What the script sets",
                "items": { "type": "object", "properties": {
                    "name": name,
                    "kind": { "type": "object", "description": "Default: duty cycle", "properties": {
                        "type": { "type": "string", "enum": ["duty", "frequency", "phase", "state", "level"], "description": "duty: duty cycle (1); frequency: switching frequency in Hz; phase: shift in periods, added to the drawn phase (thyristor: added to the drawn alpha, 0.25 = 90 degrees later); state: switches on (1) or off (0) at once; level: threshold of a comparator, without gates" },
                        "min": { "type": "number", "description": "frequency in Hz, phase in periods: smallest value" },
                        "max": { "type": "number", "description": "frequency in Hz, phase in periods: largest value" }
                    }, "required": ["type"] },
                    "gates": { "type": "array", "items": { "type": "string" }, "description": "Names of the switches that follow it, [] for a level; give both switches of a phase leg (the complementary one is on for the rest of the period)" },
                    "initial": { "type": "number", "description": "Value until the first result acts: duty cycle in 1, frequency in Hz, phase in periods, state 0 or 1, level in the unit of its signal; default: duty cycle or frequency of the symbol, 0 for the other kinds" }
                }, "required": ["name", "gates"] }
            },
            "comparators": {
                "type": "array", "description": "Call the script between the samples, at the instant at which a signal crosses a threshold: hysteresis, peak current or zero-current control",
                "items": { "type": "object", "properties": {
                    "name": name,
                    "signal": { "type": "string", "description": "As for inputs" },
                    "level": { "type": ["number", "string"], "description": "Threshold in V for v(...), in A for i(...), or the name of an output of the kind level" },
                    "slope": { "type": "number", "description": "Slope of the threshold after each sample in V/s or A/s (slope compensation)", "default": 0 },
                    "edge": { "type": "string", "enum": ["rising", "falling", "both"], "description": "Which crossings call" }
                }, "required": ["name", "signal", "level", "edge"] }
            },
            "t_comparator": { "type": "number", "description": "Time in s, >= 0, from a crossing until the result acts", "default": 0 },
            "parameters": {
                "type": "array", "description": "Numbers the script reads as p.<name>",
                "items": { "type": "object", "properties": {
                    "name": name,
                    "value": { "type": "number", "description": "Value in V, A, s, 1 or another SI unit, as the script expects it" }
                }, "required": ["name", "value"] }
            },
            "t_sample": { "type": "number", "description": "Sampling period in s, > 0; default: the PWM period of the first gate" },
            "t_offset": { "type": "number", "description": "Time of the first sample in s", "default": 0 },
            "t_delay": { "type": "number", "description": "Time from a sample until its duty cycle can act in s, >= 0 (it is taken at the next start of a PWM period); default: one sampling period" }
        },
        "required": ["script", "inputs", "outputs"]
    })
}

/// Largest number of samples per controller series in a result (count).
const MAX_CONTROLLER_VALUES: usize = 1000;

/// The controller's samples of a run of `schematic` for a result: `values` thinned out evenly to
/// `limit` samples (0: left out), first, last, smallest and largest value of all samples, and the
/// answers to the steps in the circuit.
pub(crate) fn controller_json(
    schematic: &Schematic,
    controller: &CircuitController,
    c: &ControllerTrace,
    limit: usize,
) -> Value {
    let every = c.times.len().div_ceil(limit.max(1)).max(1);
    let thin = |x: &[f64]| -> Vec<f64> { x.iter().step_by(every).copied().collect() };
    let group = |series: &[ControllerSeries]| -> Value {
        series
            .iter()
            .map(|s| {
                let v = &s.values;
                let mut out = json!({
                    "unit": s.unit,
                    "first": v.first(),
                    "last": v.last(),
                    "min": v.iter().copied().reduce(f64::min),
                    "max": v.iter().copied().reduce(f64::max),
                });
                if limit > 0 {
                    out["values"] = json!(thin(v));
                }
                (s.name.clone(), out)
            })
            .collect::<serde_json::Map<_, _>>()
            .into()
    };
    let events = c.events.iter().flatten().count();
    let mut out = json!({
        "samples": c.times.len() - events,
        "comparator_calls": events,
        "inputs": group(&c.inputs),
        "outputs": group(&c.outputs),
        "signals": group(&c.signals),
        "steps": steps_json(&controller_steps(schematic, controller, c)),
    });
    if limit > 0 {
        out["t_s"] = json!(thin(&c.times));
    }
    out
}

/// Input schema of `schematic_simulate`: the options of `transient_simulate` with `schematic`
/// instead of `circuit`.
pub(super) fn simulate_schema(transient: &Value) -> Value {
    let mut props = transient["properties"].clone();
    if let Value::Object(p) = &mut props {
        p.remove("circuit");
        p.insert("schematic".into(), schematic_schema());
        p.insert("controller".into(), controller_schema());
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
        ElementKind::Capacitor { .. } | ElementKind::NonlinearCapacitor { .. } => "capacitor",
        ElementKind::Inductor { .. } | ElementKind::SaturableInductor { .. } => "inductor",
        ElementKind::VoltageSource(_) => "voltage_source",
        ElementKind::CurrentSource(_) => "current_source",
        ElementKind::Switch { .. } => "switch",
        ElementKind::Diode { .. } => "diode",
        ElementKind::Igbt { .. } => "igbt",
        ElementKind::Thyristor { .. } => "thyristor",
        _ => "other",
    }
}

/// Title, nodes, elements, probes and warnings of an extracted schematic.
fn netlist_json(s: &Schematic, n: &SchematicNetlist) -> Value {
    let c = &n.circuit;
    json!({
        "title": s.title,
        "nodes": c.nodes,
        "elements": c.elements.iter().map(|e| json!({
            "name": e.name,
            "kind": kind_name(&e.kind),
            "nodes": [node_name(c, e.a), node_name(c, e.b)],
        })).collect::<Vec<_>>(),
        "probes": n.probes.iter().map(|p| json!({ "name": p.name, "node": node_name(c, p.node) })).collect::<Vec<_>>(),
        "warnings": n.warnings.iter().map(diag_json).collect::<Vec<_>>(),
    })
}

/// [`netlist_json`] with the SPICE text; an error for a circuit that SPICE cannot express (e.g. a
/// gate with dead time).
fn netlist_with_spice_json(s: &Schematic, n: &SchematicNetlist) -> Result<Value, String> {
    let spice = s.to_spice().map_err(|e| e.to_string())?;
    let mut out = netlist_json(s, n);
    out["spice"] = json!(spice);
    Ok(out)
}

/// Columns between the net label of an automatically placed bus and its probe symbol, in grid
/// units: a multiple of the 4 columns per element, so that the probe sits, like the label, in a
/// column without vertical wires.
const PROBE_COLUMNS: i32 = 4;

/// Adds a probe symbol `v_<node>` to the net of `node` of an automatically placed schematic
/// ([`Schematic::from_circuit`]: every net has one label at the left end of its bus).
fn add_probe(s: &mut Schematic, node: &str) -> Result<(), String> {
    let labels: Vec<(&str, GridPoint)> = s
        .symbols
        .iter()
        .filter_map(|x| match &x.data {
            SymbolData::NetLabel { net } => Some((net.as_str(), x.position)),
            _ => None,
        })
        .collect();
    // SPICE node names are stored in lower case.
    let (net, at) = labels
        .iter()
        .find(|(n, _)| *n == node)
        .or_else(|| labels.iter().find(|(n, _)| n.eq_ignore_ascii_case(node)))
        .copied()
        .ok_or_else(|| {
            let known: Vec<&str> = labels.iter().map(|(n, _)| *n).collect();
            format!(
                "probes: unknown node {node:?}; the circuit has {}",
                known.join(", ")
            )
        })?;
    let name = format!("v_{net}");
    if s.symbols.iter().any(|x| x.name == name) {
        return Err(format!(
            "probes: the name {name:?} of the probe at node {net:?} is already taken; name the \
             node only once and give no element this name"
        ));
    }
    let position = GridPoint::new(at.x - PROBE_COLUMNS, at.y);
    s.wires.push(Wire {
        points: vec![position, at],
    });
    s.symbols.push(Symbol {
        name,
        data: SymbolData::Probe,
        position,
        rotation: Rotation::R0,
        mirror: false,
        part: None,
        parasitics: Default::default(),
    });
    Ok(())
}

/// `schematic_create`.
pub(super) fn schematic_create(args: &Value) -> Result<Value, String> {
    let title = match args.get("title") {
        None | Some(Value::Null) => None,
        Some(t) => Some(t.as_str().ok_or("title must be a string")?.trim()),
    }
    .filter(|t| !t.is_empty());
    let given = |key: &str| args.get(key).filter(|v| !v.is_null());
    let mut s = match (given("circuit"), given("spice")) {
        (Some(_), Some(_)) => return Err("give either circuit or spice, not both".into()),
        (None, None) => {
            return Err("give circuit (object with elements) or spice (netlist text)".into())
        }
        (Some(_), None) => {
            let c = circuit::circuit_arg(args)?;
            if let Some(e) = c.elements.iter().find(|e| {
                matches!(
                    e.kind,
                    ElementKind::Vcvs { .. } | ElementKind::Vccs { .. } | ElementKind::OpAmp { .. }
                )
            }) {
                return Err(format!(
                    "{}: vcvs, vccs and op_amp cannot be placed automatically; simulate this \
                     circuit with transient_simulate, the user can draw it in the schematic editor",
                    e.name
                ));
            }
            let mut s = Schematic::from_circuit(&c, title.unwrap_or("Circuit"))
                .map_err(|e| e.to_string())?;
            // As given: the characteristic, not the table it became in the circuit; the firing angle, not
            // its sum with the natural commutation point.
            for (name, data) in circuit::characteristics(args)? {
                if let Some(x) = s.symbols.iter_mut().find(|x| x.name == name) {
                    x.data = data;
                }
            }
            for (name, given) in circuit::firings(args)? {
                if let Some(SymbolData::Thyristor { firing, .. }) =
                    (s.symbols.iter_mut().find(|x| x.name == name)).map(|x| &mut x.data)
                {
                    *firing = given;
                }
            }
            s
        }
        (None, Some(text)) => {
            let text = text
                .as_str()
                .ok_or("spice must be a string (netlist text)")?;
            Schematic::from_spice(text).map_err(|e| e.to_string())?
        }
    };
    if let Some(t) = title {
        s.title = t.to_string();
    }
    let probes = match args.get("probes") {
        None | Some(Value::Null) => &[],
        Some(p) => p
            .as_array()
            .ok_or("probes must be an array of node names")?
            .as_slice(),
    };
    for p in probes {
        add_probe(
            &mut s,
            p.as_str().ok_or("probes: node names must be strings")?,
        )?;
    }
    let n = s.to_circuit().map_err(|e| e.to_string())?;
    // Without SPICE text: it would only repeat the schematic, and not every circuit has one.
    let mut out = netlist_json(&s, &n);
    out["schematic"] = serde_json::from_str(&s.to_json()).map_err(|e| format!("schematic: {e}"))?;
    out["saved"] = json!(false);
    Ok(out)
}

/// `schematic_to_netlist`.
pub(super) fn schematic_to_netlist(args: &Value) -> Result<Value, String> {
    match (args.get("schematic"), args.get("spice")) {
        (Some(_), Some(_)) => Err("give either schematic or spice, not both".into()),
        (None, None) => Err("give schematic (object) or spice (netlist text)".into()),
        (Some(_), None) => {
            let s = schematic_arg(args)?;
            let n = s.to_circuit().map_err(|e| e.to_string())?;
            netlist_with_spice_json(&s, &n)
        }
        (None, Some(text)) => {
            let text = text
                .as_str()
                .ok_or("spice must be a string (netlist text)")?;
            let s = Schematic::from_spice(text).map_err(|e| e.to_string())?;
            let n = s.to_circuit().map_err(|e| e.to_string())?;
            let mut out = netlist_with_spice_json(&s, &n)?;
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
    if n.circuit.elements.is_empty() && !n.thermal.is_empty() {
        return Err(
            "the schematic has only a thermal network: circuit_losses calculates it in a project"
                .into(),
        );
    }
    let probes = n.probes.iter().map(|p| (p.name.clone(), p.node)).collect();
    let nodes = n.circuit.nodes.clone();
    let controller = args
        .get("controller")
        .filter(|c| !c.is_null())
        .map(|c| serde_json::from_value::<CircuitController>(c.clone()))
        .transpose()
        .map_err(|e| format!("controller: {e}"))?;
    let mut out = match controller.filter(|c| c.enabled) {
        None => circuit::transient_of_circuit(n.circuit, args, probes, None)?,
        Some(c) => circuit::transient_of_circuit(
            n.circuit.clone(),
            args,
            probes,
            Some(&|_, opts, x0| {
                let (r, trace) = simulate_controlled(&s, &n, &c, opts, x0, &mut cancel::observer())
                    .map_err(|e| e.to_string())?;
                Ok((r, controller_json(&s, &c, &trace, MAX_CONTROLLER_VALUES)))
            }),
        )?,
    };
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

    /// Boost converter 24 V, D = 0.5, as a circuit of `transient_simulate`.
    fn boost() -> Value {
        json!({ "elements": [
            { "kind": "voltage_source", "name": "Vin", "nodes": ["in", "0"], "v": 24.0 },
            { "kind": "inductor", "name": "L1", "nodes": ["in", "sw"], "l": 100e-6, "i0": 4.0 },
            { "kind": "switch", "name": "M1", "nodes": ["sw", "0"], "r_on": 1e-3, "r_off": 1e6,
              "gate": { "f_sw": 100e3, "duty": 0.5 } },
            { "kind": "diode", "name": "M1.body", "nodes": ["0", "sw"], "r_on": 1e-3, "r_off": 1e6, "v_f0": 0.8 },
            { "kind": "diode", "name": "D1", "nodes": ["sw", "out"], "r_on": 1e-3, "r_off": 1e6 },
            { "kind": "capacitor", "name": "C1", "nodes": ["out", "0"], "c": 100e-6, "v0": 48.0 },
            { "kind": "resistor", "name": "R1", "nodes": ["out", "0"], "r": 24.0 }
        ] })
    }

    #[test]
    fn create_places_a_new_circuit_that_simulates_like_the_netlist() {
        let r = call(
            "schematic_create",
            &json!({ "title": "Boost", "circuit": boost(), "probes": ["out", "sw"] }),
        )
        .unwrap();
        assert_eq!(r["title"], "Boost");
        assert_eq!(r["schematic"]["title"], "Boost");
        assert_eq!(r["saved"], false);
        assert_eq!(r["nodes"], json!(["in", "sw", "out"]));
        assert_eq!(
            r["probes"],
            json!([{ "name": "v_out", "node": "out" }, { "name": "v_sw", "node": "sw" }])
        );
        // Switch and body diode are one MOSFET symbol, two elements of the netlist.
        let symbols = r["schematic"]["symbols"].as_array().unwrap();
        let m1 = symbols.iter().find(|s| s["name"] == "M1").unwrap();
        assert_eq!(m1["kind"], "mosfet");
        assert_eq!(m1["params"]["body_diode"]["v_f0"], 0.8);
        assert!(!symbols.iter().any(|s| s["name"] == "M1.body"));
        assert_eq!(r["elements"].as_array().unwrap().len(), 7);
        assert_eq!(r["warnings"], json!([]));

        // The schematic runs and gives the same waveform as the netlist itself.
        let grid = json!({ "t_start": 1.9e-3, "t_stop": 2e-3, "n": 201 });
        let sch = call(
            "schematic_simulate",
            &json!({ "schematic": r["schematic"], "t_stop": 2e-3, "dt_max": 1e-6,
                     "sample_grid": grid, "max_events": 0 }),
        )
        .unwrap();
        let net = call(
            "transient_simulate",
            &json!({ "circuit": boost(), "t_stop": 2e-3, "dt_max": 1e-6, "sample_grid": grid,
                     "max_events": 0,
                     "probes": [{ "name": "v_out", "kind": "voltage", "nodes": ["out", "0"] }] }),
        )
        .unwrap();
        assert_eq!(sch["samples"]["v_out"], net["samples"]["v_out"]);
        // Closed form of the ideal boost converter in continuous conduction (Erickson and
        // Maksimović, Fundamentals of Power Electronics, section 2.3): V_out = V_in / (1 - D)
        // = 48 V; the 1 mΩ resistances change it by less than 0.1 %.
        let v: Vec<f64> = serde_json::from_value(sch["samples"]["v_out"].clone()).unwrap();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        assert!((mean - 48.0).abs() < 0.25, "{mean}");
    }

    #[test]
    fn create_reads_spice_and_places_every_probe_on_its_own_net() {
        // A transformer (coupled inductors) and seven nodes: the probes must not touch the
        // wires of other nets.
        let spice = "Flyback\nVin in 0 48\nLp in d 100u\nLs 0 s 25u\nK1 Lp Ls 0.98\n\
                     S1 d 0 g 0 sm\nVg g 0 PULSE(0 1 0 0 0 4u 10u)\nD1 s OUT dm\n\
                     C1 out 0 100u IC=12\nR1 out x 5\nR2 x 0 5\n\
                     .model sm SW(RON=10m ROFF=1meg VT=0.5)\n.model dm D(RON=10m ROFF=1meg)\n";
        let plain = call("schematic_create", &json!({ "spice": spice })).unwrap();
        assert_eq!(plain["title"], "Flyback");
        assert_eq!(plain["probes"], json!([]));
        let nodes = plain["nodes"].as_array().unwrap().clone();
        assert!(nodes.len() >= 6, "{nodes:?}");
        let r = call(
            "schematic_create",
            &json!({ "spice": spice, "probes": nodes }),
        )
        .unwrap();
        assert_eq!(r["elements"], plain["elements"]);
        assert_eq!(r["nodes"], plain["nodes"]);
        for (p, n) in r["probes"].as_array().unwrap().iter().zip(&nodes) {
            assert_eq!(p["node"], *n);
            assert_eq!(p["name"], format!("v_{}", n.as_str().unwrap()));
        }
        assert_eq!(r["probes"].as_array().unwrap().len(), nodes.len());
        // Node names of a netlist are not case-sensitive.
        let r = call(
            "schematic_create",
            &json!({ "spice": spice, "probes": ["Out"] }),
        )
        .unwrap();
        assert_eq!(r["probes"], json!([{ "name": "v_out", "node": "out" }]));
    }

    #[test]
    fn create_names_what_is_wrong() {
        let err = |a: Value| call("schematic_create", &a).unwrap_err().to_string();
        assert!(err(json!({})).contains("circuit"));
        assert!(err(json!({ "circuit": boost(), "spice": "t\nR1 a 0 1\n" })).contains("not both"));
        let e = err(json!({ "circuit": boost(), "probes": ["vout"] }));
        assert!(e.contains("vout") && e.contains("in, sw, out"), "{e}");
        assert!(err(json!({ "circuit": boost(), "probes": ["0"] })).contains("unknown node"));
        assert!(err(json!({ "circuit": boost(), "probes": ["out", "out"] })).contains("v_out"));
        assert!(err(json!({ "circuit": boost(), "probes": "out" })).contains("array"));
        assert!(err(json!({ "circuit": boost(), "title": 1 })).contains("title"));
        // An element that has no automatic placement is named.
        let mut c = boost();
        c["elements"].as_array_mut().unwrap().push(json!(
            { "kind": "vcvs", "name": "E1", "nodes": ["x", "0"], "control": ["out", "0"], "gain": 1.0 }));
        let e = err(json!({ "circuit": c }));
        assert!(e.contains("E1") && e.contains("transient_simulate"), "{e}");
        // null counts as not given.
        assert!(err(json!({ "circuit": null, "spice": null })).contains("give circuit"));
        let r = call(
            "schematic_create",
            &json!({ "circuit": boost(), "spice": null, "title": null, "probes": null }),
        );
        assert_eq!(r.unwrap()["title"], "Circuit");
    }

    #[test]
    fn create_takes_circuits_without_a_spice_form() {
        // Synchronous half bridge with dead time and a load step before t = 0: neither has a SPICE
        // PULSE form, and the node name with a blank is no SPICE name.
        let gate = |complementary: bool| {
            json!({ "f_sw": 100e3, "duty": 0.5, "t_dead": 2e-7,
                                                "complementary": complementary })
        };
        let circuit = json!({ "elements": [
            { "kind": "voltage_source", "name": "Vdc", "nodes": ["dc", "0"], "v": 48.0 },
            { "kind": "switch", "name": "HS", "nodes": ["dc", "sw node"], "r_on": 1e-3, "r_off": 1e6,
              "gate": gate(false) },
            { "kind": "diode", "name": "HS.body", "nodes": ["sw node", "dc"], "r_on": 1e-3, "r_off": 1e6, "v_f0": 0.8 },
            { "kind": "switch", "name": "LS", "nodes": ["sw node", "0"], "r_on": 1e-3, "r_off": 1e6,
              "gate": gate(true) },
            { "kind": "diode", "name": "LS.body", "nodes": ["0", "sw node"], "r_on": 1e-3, "r_off": 1e6, "v_f0": 0.8 },
            { "kind": "inductor", "name": "L1", "nodes": ["sw node", "out"], "l": 47e-6, "i0": 4.0 },
            { "kind": "capacitor", "name": "C1", "nodes": ["out", "0"], "c": 100e-6, "v0": 24.0 },
            { "kind": "current_source", "name": "I1", "nodes": ["out", "0"],
              "waveform": { "kind": "step", "v0": 0.0, "v1": 4.0, "t0": -1e-6 } }
        ] });
        let r = call(
            "schematic_create",
            &json!({ "circuit": circuit, "probes": ["sw node", "out"] }),
        )
        .unwrap();
        let run = json!({ "t_stop": 1e-4, "dt_max": 1e-7, "max_events": 0,
                          "sample_grid": { "t_start": 0.0, "t_stop": 1e-4, "n": 501 } });
        let with = |extra: Value| {
            let mut a = run.clone();
            let a_map = a.as_object_mut().unwrap();
            a_map.extend(extra.as_object().unwrap().clone());
            a
        };
        let sch = call(
            "schematic_simulate",
            &with(json!({ "schematic": r["schematic"] })),
        )
        .unwrap();
        let net = call(
            "transient_simulate",
            &with(json!({ "circuit": circuit, "probes": [
                { "name": "v_sw node", "kind": "voltage", "nodes": ["sw node", "0"] },
                { "name": "v_out", "kind": "voltage", "nodes": ["out", "0"] }] })),
        )
        .unwrap();
        assert_eq!(sch["samples"], net["samples"]);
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

    /// The controller of the tool is the one of `jouleon-io`, sample by sample; its duty cycles
    /// replace those of the drawing.
    #[test]
    fn simulate_with_a_controller_is_the_closed_loop_of_the_io_crate() {
        use jouleon_io::{new_controller, simulate_controlled, ControllerTemplate};
        let s = Schematic::from_json(&buck().to_string()).unwrap();
        let mut c = new_controller(&s, ControllerTemplate::Pi);
        c.parameters[0].value = 5.0;
        let (t_stop, dt_max) = (100e-6, 0.5e-6);
        let args = json!({
            "schematic": buck(), "t_stop": t_stop, "dt_max": dt_max, "controller": c,
        });
        let r = call("schematic_simulate", &args).unwrap();
        let opts = jouleon_core::circuit::SwitchingOptions::new(t_stop, dt_max);
        let n = s.to_circuit().unwrap();
        let go = &mut |_| jouleon_core::circuit::Control::Continue;
        let (_, t) = simulate_controlled(&s, &n, &c, &opts, None, go).unwrap();
        let got = &r["controller"];
        assert_eq!(got["samples"], json!(t.times.len()));
        assert_eq!(got["t_s"], json!(t.times));
        assert_eq!(got["outputs"]["duty"]["values"], json!(t.outputs[0].values));
        assert_eq!(got["outputs"]["duty"]["unit"], "1");
        assert_eq!(
            got["inputs"]["v_out"]["last"],
            json!(t.inputs[0].values.last())
        );
        assert!(got["signals"]["error"]["max"].is_number());

        // The script as lines, or switched off; errors name the place.
        let mut open = args.clone();
        open["controller"]["enabled"] = json!(false);
        let open = call("schematic_simulate", &open).unwrap();
        assert!(open.get("controller").is_none());
        assert_ne!(open["final_state"], r["final_state"]);
        let mut bad = args;
        bad["controller"]["script"] = json!("fn control(m, p) {\n  m.v_aus\n}");
        let e = call("schematic_simulate", &bad).unwrap_err();
        assert!(e.contains("line 2") && e.contains("v_aus"), "{e}");
        bad["controller"] = json!({ "script": "x" });
        let e = call("schematic_simulate", &bad).unwrap_err();
        assert!(e.contains("controller") && e.contains("inputs"), "{e}");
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
