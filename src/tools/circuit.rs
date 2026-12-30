//! `transient_simulate` and `periodic_steady_state`: JSON ↔ `jouleon_core::circuit`.
//!
//! Only mapping: netlists and templates are built from the arguments, the core simulates
//! ([`Circuit::switching_transient`], [`simulate_periodic`]) and its waveforms, statistics,
//! powers and losses are returned. The few sums and sign flips here are bookkeeping of core
//! results (a total of reported losses, the current direction of the case convention).

use std::collections::BTreeMap;

use jouleon_core::circuit::templates::{
    simulate_periodic_observed, B6Template, BidirectionalCllTemplate, BoostTemplate, BuckLoad,
    BuckTemplate, CllcTemplate, DabTemplate, FlybackTemplate, FullBridgeTemplate,
    HalfBridgeTemplate, JunctionTemperature, PeriodicResult, PeriodicTemplate, PushPullTemplate,
    SignalStats, TemplateDevice, TemplateThermal, TEMPLATE_R_OFF,
};
use jouleon_core::circuit::{
    Circuit, ElementKind, NodeId, OpAmpModel, PeriodicMode, PeriodicOptions, Pwm, Recording,
    SwitchingOptions, SwitchingResult, Waveform,
};
use jouleon_core::coupling::FixedPointOptions;
use jouleon_io::schematic::{Firing, SymbolData};
use serde_json::{json, Map, Value};

use super::own_circuit::{self, capacitor, inductor};
use super::{
    b6_device, cancel, core_error, num, ResultWarnings, B6_DEVICE_NAMES, MAX_SAMPLE_VALUES,
};
use jouleon_core::circuit::waveform::{decimate_min_max, ringdown};

/// Largest number of circuit elements of one `transient_simulate` call (count).
pub(super) const MAX_ELEMENTS: usize = 100_000;

/// `solver_stats` output object: the linear-solver counters of one core integration.
pub(super) fn solver_stats(r: &SwitchingResult) -> Value {
    json!({
        "factorizations": r.factorizations,
        "linear_solves": r.linear_solves,
        "matrix_dim": r.matrix_dim,
        "nnz_lu": r.nnz_lu,
        "steps_sdirk": r.steps_sdirk,
    })
}
/// Largest `max_points` per returned waveform (count).
pub(super) const MAX_POINTS: usize = 100_000;
/// Largest number of probes of one run (count).
pub(super) const MAX_PROBES: usize = 1_000;
/// Largest `max_points` x probes of one run (count): some 300 MB as JSON values.
const MAX_WAVEFORM_POINTS: usize = 4_000_000;
/// Default and largest number of returned switching events (count).
pub(super) const DEFAULT_MAX_EVENTS: usize = 1_000;
pub(super) const MAX_EVENTS: usize = 100_000;

fn opt_num(v: &Value, key: &str, default: f64) -> Result<f64, String> {
    match v.get(key) {
        None => Ok(default),
        Some(x) => x
            .as_f64()
            .ok_or_else(|| format!("{key} must be a number, got {x}")),
    }
}

fn opt_count(v: &Value, key: &str, default: usize, max: usize) -> Result<usize, String> {
    match v.get(key) {
        None => Ok(default),
        Some(x) => x
            .as_u64()
            .filter(|&n| n as usize <= max)
            .map(|n| n as usize)
            .ok_or_else(|| format!("{key} must be an integer 0 to {max} (count), got {x}")),
    }
}

fn string<'a>(v: &'a Value, key: &str, at: &str) -> Result<&'a str, String> {
    v.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{at}: missing string: {key}"))
}

// ---------------------------------------------------------------------------------------------
// transient_simulate
// ---------------------------------------------------------------------------------------------

/// A netlist with the name → node map of its JSON form (`"0"` is ground).
struct Netlist {
    circuit: Circuit,
    nodes: BTreeMap<String, NodeId>,
}

impl Netlist {
    fn node(&mut self, name: &str) -> NodeId {
        if name == "0" {
            return NodeId::GROUND;
        }
        if let Some(&n) = self.nodes.get(name) {
            return n;
        }
        let n = self.circuit.add_node(name);
        self.nodes.insert(name.to_string(), n);
        n
    }

    fn find_node(&self, name: &str, at: &str) -> Result<NodeId, String> {
        if name == "0" {
            return Ok(NodeId::GROUND);
        }
        self.nodes
            .get(name)
            .copied()
            .ok_or_else(|| format!("{at}: unknown node {name:?}"))
    }

    fn element(&self, name: &str, at: &str) -> Result<usize, String> {
        self.circuit
            .elements
            .iter()
            .position(|e| e.name == name)
            .ok_or_else(|| format!("{at}: unknown element {name:?}"))
    }
}

/// Source waveform from `v[value_key]` (DC) or `v.waveform` (object with `kind`).
fn waveform(v: &Value, value_key: &str, at: &str) -> Result<Waveform, String> {
    let w = match (v.get(value_key), v.get("waveform")) {
        (Some(_), Some(_)) => {
            return Err(format!(
                "{at}: give either {value_key} or waveform, not both"
            ))
        }
        (Some(x), None) => {
            let value = x
                .as_f64()
                .ok_or_else(|| format!("{at}: {value_key} must be a number"))?;
            return Ok(Waveform::Dc { value });
        }
        (None, Some(w)) if w.is_object() => w,
        _ => {
            return Err(format!(
                "{at}: missing number {value_key} or object waveform"
            ))
        }
    };
    let at = format!("{at}.waveform");
    let f = |k: &str| num(w, k, None).map_err(|e| format!("{at}: {e}"));
    Ok(match string(w, "kind", &at)? {
        "dc" => Waveform::Dc { value: f("value")? },
        "step" => Waveform::Step {
            v0: f("v0")?,
            v1: f("v1")?,
            t0: f("t0")?,
        },
        "pulse" => Waveform::Pulse {
            v_low: f("v_low")?,
            v_high: f("v_high")?,
            delay: opt_num(w, "delay", 0.0).map_err(|e| format!("{at}: {e}"))?,
            width: f("width")?,
            period: f("period")?,
        },
        "pwl" => {
            let pts = w
                .get("points")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("{at}: missing array: points"))?;
            let points = pts
                .iter()
                .enumerate()
                .map(|(k, p)| match p.as_array().map(Vec::as_slice) {
                    Some([t, y]) => match (t.as_f64(), y.as_f64()) {
                        (Some(t), Some(y)) => Ok((t, y)),
                        _ => Err(format!("{at}.points[{k}]: must be [t, value] numbers")),
                    },
                    _ => Err(format!("{at}.points[{k}]: must be [t, value]")),
                })
                .collect::<Result<_, _>>()?;
            Waveform::Pwl { points }
        }
        "sine" => Waveform::Sine {
            offset: opt_num(w, "offset", 0.0).map_err(|e| format!("{at}: {e}"))?,
            amplitude: f("amplitude")?,
            f: f("f")?,
            phase: opt_num(w, "phase", 0.0).map_err(|e| format!("{at}: {e}"))?,
        },
        other => {
            return Err(format!(
                "{at}: unknown kind {other:?} (dc, step, pulse, pwl, sine)"
            ))
        }
    })
}

/// Gate signal from `v.gate`.
fn gate(v: &Value, at: &str) -> Result<Pwm, String> {
    let g = v
        .get("gate")
        .filter(|g| g.is_object())
        .ok_or_else(|| format!("{at}: missing object: gate"))?;
    let at = format!("{at}.gate");
    let f = |k: &str, d: Option<f64>| num(g, k, d).map_err(|e| format!("{at}: {e}"));
    let complementary = match g.get("complementary") {
        None => false,
        Some(b) => b
            .as_bool()
            .ok_or_else(|| format!("{at}: complementary must be a boolean"))?,
    };
    Ok(Pwm {
        phase: f("phase", Some(0.0))?,
        t_dead: f("t_dead", Some(0.0))?,
        complementary,
        ..Pwm::new(f("f_sw", None)?, f("duty", None)?)
    })
}

/// The two node names in `e[key]` (control nodes of a controlled source, inputs of an
/// operational amplifier) as nodes of the netlist.
fn node_pair(n: &mut Netlist, e: &Value, key: &str, at: &str) -> Result<[NodeId; 2], String> {
    let pair = e
        .get(key)
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .ok_or_else(|| format!("{at}: {key} must be two node names"))?;
    let mut ids = [NodeId::GROUND; 2];
    for (id, x) in ids.iter_mut().zip(pair) {
        let name = x
            .as_str()
            .ok_or_else(|| format!("{at}: {key}: node names must be strings"))?;
        *id = n.node(name);
    }
    Ok(ids)
}

/// Firing pulse of a thyristor from its `firing` object (Hz and rad).
fn firing(v: &Value, at: &str) -> Result<Firing, String> {
    let g = v
        .get("firing")
        .filter(|g| g.is_object())
        .ok_or_else(|| format!("{at}: missing object: firing"))?;
    let f = |key: &str, d: Option<f64>| num(g, key, d).map_err(|e| format!("{at} firing: {e}"));
    let firing = Firing {
        f_line: f("f_line", None)?,
        natural: f("natural", Some(0.0))?,
        alpha: f("alpha", None)?,
        width: f("width", Some(2.0 * std::f64::consts::FRAC_PI_3))?,
        follows: None,
    };
    firing.validate().map_err(|e| format!("{at} firing: {e}"))?;
    Ok(firing)
}

/// Symbol data of the capacitor or inductor `e` with its characteristic, if it has one.
fn reactive_data(e: &Value, kind: &str, at: &str) -> Result<SymbolData, String> {
    let given = |key: &str| e.get(key).filter(|v| !v.is_null());
    match kind {
        "capacitor" => capacitor(num(e, "c", None)?, num(e, "v0", Some(0.0))?, given("bias")),
        _ => inductor(
            num(e, "l", None)?,
            num(e, "i0", Some(0.0))?,
            given("saturation"),
        ),
    }
    .map_err(|x| format!("{at}: {x}"))
}

/// The circuit element of [`reactive_data`].
fn reactive(data: &SymbolData) -> Result<ElementKind, String> {
    let curve = data.characteristic().map_err(|e| e.to_string())?;
    Ok(match (data, curve) {
        (&SymbolData::Capacitor { c, v0, .. }, None) => ElementKind::Capacitor { c, v0 },
        (&SymbolData::Capacitor { v0, .. }, Some(charge)) => {
            ElementKind::NonlinearCapacitor { charge, v0 }
        }
        (&SymbolData::Inductor { l, i0, .. }, None) => ElementKind::Inductor { l, i0 },
        (&SymbolData::Inductor { i0, .. }, Some(flux)) => {
            ElementKind::SaturableInductor { flux, i0 }
        }
        _ => return Err("neither a capacitor nor an inductor".into()),
    })
}

/// Name and symbol data of every element of `args.circuit` with a `saturation` or a `bias`.
/// The thyristors have their firing in [`firings`].
pub(super) fn characteristics(args: &Value) -> Result<Vec<(String, SymbolData)>, String> {
    let elements = args.pointer("/circuit/elements").and_then(Value::as_array);
    let given = |e: &Value, key: &str| e.get(key).is_some_and(|v| !v.is_null());
    elements
        .into_iter()
        .flatten()
        .filter_map(|e| {
            let (name, kind) = (e.get("name")?.as_str()?, e.get("kind")?.as_str()?);
            let nonlinear = match kind {
                "capacitor" => given(e, "bias"),
                "inductor" => given(e, "saturation"),
                _ => false,
            };
            nonlinear.then(|| reactive_data(e, kind, name).map(|d| (name.to_string(), d)))
        })
        .collect()
}

/// Name and firing of every thyristor of `args.circuit`.
pub(super) fn firings(args: &Value) -> Result<Vec<(String, Firing)>, String> {
    let elements = args.pointer("/circuit/elements").and_then(Value::as_array);
    (elements.into_iter().flatten())
        .filter(|e| e.get("kind").and_then(Value::as_str) == Some("thyristor"))
        .filter_map(|e| Some((e, e.get("name")?.as_str()?)))
        .map(|(e, name)| Ok((name.to_string(), firing(e, name)?)))
        .collect()
}

/// Netlist from `args.circuit.elements`.
fn netlist(args: &Value) -> Result<Netlist, String> {
    let elements = args
        .get("circuit")
        .and_then(|c| c.get("elements"))
        .and_then(Value::as_array)
        .ok_or("missing array: circuit.elements")?;
    if elements.is_empty() || elements.len() > MAX_ELEMENTS {
        return Err(format!(
            "circuit.elements: needs 1 to {MAX_ELEMENTS} elements, got {}",
            elements.len()
        ));
    }
    let mut n = Netlist {
        circuit: Circuit::new(),
        nodes: BTreeMap::new(),
    };
    for (k, e) in elements.iter().enumerate() {
        let at = format!("circuit.elements[{k}]");
        let name = string(e, "name", &at)?;
        let at = format!("{at} ({name})");
        let nodes = e
            .get("nodes")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| format!("{at}: nodes must be [n_plus, n_minus]"))?;
        let names: Vec<&str> = nodes
            .iter()
            .map(|x| {
                x.as_str()
                    .ok_or_else(|| format!("{at}: node names must be strings"))
            })
            .collect::<Result<_, _>>()?;
        let (a, b) = (n.node(names[0]), n.node(names[1]));
        let f = |key: &str, d: Option<f64>| num(e, key, d).map_err(|err| format!("{at}: {err}"));
        let kind_name = string(e, "kind", &at)?;
        for (key, owner) in [("saturation", "inductor"), ("bias", "capacitor")] {
            if kind_name != owner && e.get(key).is_some_and(|v| !v.is_null()) {
                return Err(format!(
                    "{at}: {key} belongs to an element of the kind {owner}"
                ));
            }
        }
        // Control nodes of the controlled elements, in the element's own key.
        let control = match kind_name {
            "vcvs" | "vccs" => Some(node_pair(&mut n, e, "control", &at)?),
            "op_amp" => Some(node_pair(&mut n, e, "inputs", &at)?),
            _ => None,
        };
        let control = control.unwrap_or([a, b]);
        if kind_name == "op_amp" && (e.get("a_ol").is_some() || e.get("gbw").is_some()) {
            // Finite gain and one pole: jouleon-core builds it from elements named
            // "<name>.gm", ".r", ".c", ".buf" (and ".ro" with r_out > 0).
            let model = OpAmpModel {
                a_ol: f("a_ol", None)?,
                gbw: f("gbw", None)?,
                r_out: f("r_out", Some(0.0))?,
            };
            // Its internal nodes take the names "<name>.x" and "<name>.o": they must be
            // free, and are then known to later elements and to the probes.
            let internal: Vec<String> = [".x", ".o"]
                .iter()
                .take(if model.r_out > 0.0 { 2 } else { 1 })
                .map(|suffix| format!("{name}{suffix}"))
                .collect();
            if let Some(taken) = internal.iter().find(|x| n.nodes.contains_key(*x)) {
                return Err(format!(
                    "{at}: the node name {taken:?} is reserved for the internal node of this \
                     op_amp; use another node name"
                ));
            }
            n.circuit
                .op_amp_single_pole(name, a, b, control, &model)
                .map_err(|err| format!("{at}: {err}"))?;
            for x in internal {
                if let Some(id) = n.circuit.node(&x) {
                    n.nodes.insert(x, id);
                }
            }
            continue;
        }
        if kind_name == "op_amp" && f("r_out", Some(0.0))? != 0.0 {
            return Err(format!(
                "{at}: r_out needs a_ol and gbw (the ideal op_amp has no output resistance; \
                 add a resistor at the output or give a_ol and gbw)"
            ));
        }
        let kind = match kind_name {
            "resistor" => ElementKind::Resistor { r: f("r", None)? },
            "capacitor" | "inductor" => {
                reactive(&reactive_data(e, kind_name, &at)?).map_err(|x| format!("{at}: {x}"))?
            }
            "voltage_source" => ElementKind::VoltageSource(waveform(e, "v", &at)?),
            "current_source" => ElementKind::CurrentSource(waveform(e, "i", &at)?),
            "switch" => ElementKind::Switch {
                r_on: f("r_on", Some(0.0))?,
                r_off: f("r_off", Some(TEMPLATE_R_OFF))?,
                gate: gate(e, &at)?,
            },
            "diode" => ElementKind::Diode {
                r_on: f("r_on", Some(0.0))?,
                r_off: f("r_off", Some(TEMPLATE_R_OFF))?,
                v_f0: f("v_f0", Some(0.0))?,
            },
            "igbt" => ElementKind::Igbt {
                r_on: f("r_on", Some(0.0))?,
                r_off: f("r_off", Some(TEMPLATE_R_OFF))?,
                v_ce0: f("v_ce0", Some(0.0))?,
                gate: gate(e, &at)?,
            },
            "thyristor" => ElementKind::Thyristor {
                r_on: f("r_on", Some(0.0))?,
                r_off: f("r_off", Some(TEMPLATE_R_OFF))?,
                v_t0: f("v_t0", Some(0.0))?,
                t_q: f("t_q", Some(0.0))?,
                gate: firing(e, &at)?.gate(),
            },
            "vcvs" => ElementKind::Vcvs {
                gain: f("gain", None)?,
                control,
            },
            "vccs" => ElementKind::Vccs {
                gm: f("gm", None)?,
                control,
            },
            "op_amp" => ElementKind::OpAmp { inputs: control },
            other => {
                return Err(format!(
                    "{at}: unknown kind {other:?} (resistor, capacitor, inductor, \
                     voltage_source, current_source, switch, diode, igbt, thyristor, vcvs, vccs, \
                     op_amp)"
                ))
            }
        };
        n.circuit.add(name, a, b, kind);
    }
    n.circuit.validate().map_err(|e| core_error(e, &[]))?;
    Ok(n)
}

/// What a probe reads.
enum ProbeKind {
    /// v(a) − v(b) in V.
    Voltage(NodeId, NodeId),
    /// Current of element j (n+ → n−) in A.
    Current(usize),
}

fn probes_of(args: &Value, net: &Netlist) -> Result<Vec<(String, ProbeKind)>, String> {
    let Some(list) = args.get("probes") else {
        return Ok(Vec::new());
    };
    let list = list.as_array().ok_or("probes must be an array")?;
    let mut out: Vec<(String, ProbeKind)> = Vec::new();
    for (k, p) in list.iter().enumerate() {
        let at = format!("probes[{k}]");
        let name = string(p, "name", &at)?.to_string();
        if out.iter().any(|(n, _)| *n == name) {
            return Err(format!("{at}: probe name {name:?} used twice"));
        }
        let kind = match string(p, "kind", &at)? {
            "voltage" => {
                let nodes = p
                    .get("nodes")
                    .and_then(Value::as_array)
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| format!("{at}: nodes must be [a, b]"))?;
                let node = |x: &Value| {
                    x.as_str()
                        .ok_or_else(|| format!("{at}: node names must be strings"))
                        .and_then(|s| net.find_node(s, &at))
                };
                ProbeKind::Voltage(node(&nodes[0])?, node(&nodes[1])?)
            }
            "current" => ProbeKind::Current(net.element(string(p, "element", &at)?, &at)?),
            other => return Err(format!("{at}: unknown kind {other:?} (voltage, current)")),
        };
        out.push((name, kind));
    }
    Ok(out)
}

fn probe_values(res: &SwitchingResult, net: &Netlist, p: &ProbeKind) -> Vec<f64> {
    match *p {
        ProbeKind::Voltage(a, b) => {
            let (va, vb) = (res.voltage(a), res.voltage(b));
            va.iter().zip(&vb).map(|(x, y)| x - y).collect()
        }
        ProbeKind::Current(j) => {
            let _ = net;
            res.element_currents[j].clone()
        }
    }
}

/// Reads the sample times: either `sample_times` (list, s) or `sample_grid`
/// `{t_start, t_stop, n}` (uniform grid, s, s, count), at most one of them. Pure input
/// translation; the grid is `t_start + (t_stop - t_start) k / (n - 1)`, `k = 0..n`.
fn sample_times(args: &Value, t_stop: f64) -> Result<Vec<f64>, String> {
    match (args.get("sample_times"), args.get("sample_grid")) {
        (Some(_), Some(_)) => Err("give either sample_times or sample_grid, not both".into()),
        (None, None) => Ok(Vec::new()),
        (Some(raw), None) => {
            let raw = raw.as_array().ok_or("sample_times must be an array")?;
            if raw.len() > MAX_SAMPLE_VALUES {
                return Err(format!(
                    "sample_times: at most {MAX_SAMPLE_VALUES} entries, got {}",
                    raw.len()
                ));
            }
            raw.iter()
                .enumerate()
                .map(|(k, t)| match t.as_f64() {
                    Some(t) if (0.0..=t_stop).contains(&t) => Ok(t),
                    _ => Err(format!(
                        "sample_times[{k}]: must be a number in [0, t_stop] s, got {t}"
                    )),
                })
                .collect()
        }
        (None, Some(g)) => {
            let t0 = num(g, "t_start", None).map_err(|e| format!("sample_grid: {e}"))?;
            let t1 = num(g, "t_stop", None).map_err(|e| format!("sample_grid: {e}"))?;
            let n = g
                .get("n")
                .and_then(Value::as_u64)
                .ok_or("sample_grid.n: must be an integer >= 1 (count)")?;
            if !(0.0..=t_stop).contains(&t0) || !(t0..=t_stop).contains(&t1) {
                return Err(format!(
                    "sample_grid: need 0 <= t_start <= t_stop <= t_stop of the run ({t_stop} s), \
                     got t_start = {t0} s, t_stop = {t1} s"
                ));
            }
            if n == 0 || n > MAX_SAMPLE_VALUES as u64 {
                return Err(format!(
                    "sample_grid.n: must be in 1..={MAX_SAMPLE_VALUES} (count), got {n}"
                ));
            }
            let n = n as usize;
            if n == 1 {
                return Ok(vec![t0]);
            }
            let last = (n - 1) as f64;
            Ok((0..n)
                .map(|k| {
                    if k == n - 1 {
                        t1
                    } else {
                        t0 + (t1 - t0) * (k as f64) / last
                    }
                })
                .collect())
        }
    }
}

/// The circuit of the argument `circuit` (as in `transient_simulate`).
pub(super) fn circuit_arg(args: &Value) -> Result<Circuit, String> {
    Ok(netlist(args)?.circuit)
}

/// `transient_simulate`: core [`Circuit::switching_transient`] from the element initial
/// conditions, probes sampled with [`SwitchingResult::interpolate`].
pub(super) fn transient_simulate(args: &Value) -> Result<Value, String> {
    let net = netlist(args)?;
    run_transient(&net, args, Vec::new(), None)
}

/// Runs a circuit with given options and start state in place of the open-loop simulation;
/// returns the waveforms and what to add to the result as `controller`.
pub(super) type Simulate<'a> = &'a dyn Fn(
    &Circuit,
    &SwitchingOptions,
    Option<&[f64]>,
) -> Result<(SwitchingResult, Value), String>;

/// `transient_simulate` of a ready circuit (node names from [`Circuit::nodes`]) with the
/// options of `args` (everything but `circuit`); `node_probes` are voltage probes
/// `(name, node)` to ground reported before the probes of `args` (schematic probe symbols),
/// `simulate` runs the circuit with a controller.
pub(super) fn transient_of_circuit(
    circuit: Circuit,
    args: &Value,
    node_probes: Vec<(String, NodeId)>,
    simulate: Option<Simulate<'_>>,
) -> Result<Value, String> {
    circuit.validate().map_err(|e| core_error(e, &[]))?;
    let nodes = circuit
        .nodes
        .iter()
        .enumerate()
        .map(|(k, n)| (n.clone(), NodeId(k + 1)))
        .collect();
    let net = Netlist { circuit, nodes };
    let probes = node_probes
        .into_iter()
        .map(|(name, n)| (name, ProbeKind::Voltage(n, NodeId::GROUND)))
        .collect();
    run_transient(&net, args, probes, simulate)
}

fn run_transient(
    net: &Netlist,
    args: &Value,
    mut probes: Vec<(String, ProbeKind)>,
    simulate: Option<Simulate<'_>>,
) -> Result<Value, String> {
    let dc_start = match args.get("initial_state").map(|v| v.as_str()) {
        None | Some(Some("element_ic")) => false,
        Some(Some("dc_operating_point")) => true,
        Some(other) => {
            return Err(format!(
                "initial_state must be \"element_ic\" (start from v0 / i0) or \
                 \"dc_operating_point\", got {other:?}"
            ))
        }
    };
    let t_stop = num(args, "t_stop", None)?;
    let dt_max = num(args, "dt_max", None)?;
    let mut opts = SwitchingOptions::new(t_stop, dt_max);
    opts.rel_tol = opt_num(args, "rel_tol", opts.rel_tol)?;
    opts.abs_tol = opt_num(args, "abs_tol", opts.abs_tol)?;
    for (name, kind) in probes_of(args, net)? {
        if probes.iter().any(|(n, _)| *n == name) {
            return Err(format!("probe name {name:?} used twice"));
        }
        probes.push((name, kind));
    }
    if probes.len() > MAX_PROBES {
        return Err(format!(
            "probes: at most {MAX_PROBES} (count), got {}",
            probes.len()
        ));
    }
    let times = sample_times(args, t_stop)?;
    if times.len().saturating_mul(probes.len()) > MAX_SAMPLE_VALUES {
        return Err(format!(
            "sample points x probes: {} points x {} probes = {} > {MAX_SAMPLE_VALUES} values; \
             use fewer points or probes",
            times.len(),
            probes.len(),
            times.len() * probes.len()
        ));
    }
    let max_points = opt_count(args, "max_points", 0, MAX_POINTS)?;
    if (1..4).contains(&max_points) {
        return Err(format!(
            "max_points must be 0 (no waveforms) or >= 4 (count), got {max_points}"
        ));
    }
    if max_points * probes.len() > MAX_WAVEFORM_POINTS {
        return Err(format!(
            "max_points x probes: {max_points} points x {} probes > {MAX_WAVEFORM_POINTS} points; \
             use fewer points or probes",
            probes.len()
        ));
    }
    let max_events = opt_count(args, "max_events", DEFAULT_MAX_EVENTS, MAX_EVENTS)?;
    // Measures are parsed before the run so that a bad measure fails fast.
    let measures: Vec<(String, usize, f64)> = match args.get("measures") {
        None => Vec::new(),
        Some(m) => m
            .as_array()
            .ok_or("measures must be an array")?
            .iter()
            .enumerate()
            .map(|(k, m)| {
                let at = format!("measures[{k}]");
                let name = string(m, "name", &at)?.to_string();
                match string(m, "kind", &at)? {
                    "ringdown" => {}
                    other => return Err(format!("{at}: unknown kind {other:?} (ringdown)")),
                }
                let probe = string(m, "probe", &at)?;
                let p = probes
                    .iter()
                    .position(|(n, _)| n == probe)
                    .ok_or_else(|| format!("{at}: unknown probe {probe:?}"))?;
                let fv = opt_num(m, "final_value", 0.0).map_err(|e| format!("{at}: {e}"))?;
                Ok((name, p, fv))
            })
            .collect::<Result<_, String>>()?,
    };

    // DC start: the core's operating point at t_start (capacitors open, inductors shorted,
    // gates and diodes settled), so constant sources and gates start in equilibrium.
    let x0 = if dc_start {
        Some(
            net.circuit
                .switching_dc_state(opts.t_start, opts.abs_tol)
                .map_err(|e| format!("initial_state dc_operating_point: {}", core_error(e, &[])))?,
        )
    } else {
        None
    };
    let (res, controller) = match simulate {
        Some(run) => run(&net.circuit, &opts, x0.as_deref()).map(|(r, c)| (r, Some(c)))?,
        None => {
            // Only the probes are read below; the other waveforms would cost time and memory.
            let recording = probes.iter().fold(Recording::none(), |r, (_, p)| match *p {
                ProbeKind::Voltage(a, b) => r.voltage(a).voltage(b),
                ProbeKind::Current(j) => r.current(j),
            });
            // And the voltages and states of the thyristors, for their hold-off times.
            let recording = (net.circuit.elements.iter().enumerate())
                .filter(|(_, e)| matches!(e.kind, ElementKind::Thyristor { .. }))
                .fold(recording, |r, (j, e)| {
                    r.voltage(e.a).voltage(e.b).current(j)
                });
            let observer = &mut cancel::observer();
            let run = net.circuit.switching_transient_recorded(
                &opts,
                x0.as_deref(),
                &recording,
                observer,
            );
            (run.map_err(|e| core_error(e, &[]))?, None)
        }
    };

    let mut samples = Map::new();
    let mut waveforms = Map::new();
    let mut ringdowns: Vec<_> = measures.iter().map(|_| None).collect();
    // One probe at a time: each waveform is as long as the run and only needed for its results.
    for (k, (name, probe)) in probes.iter().enumerate() {
        let measured = measures.iter().any(|(_, p, _)| *p == k);
        if times.is_empty() && max_points == 0 && !measured {
            samples.insert(name.clone(), json!([]));
            continue;
        }
        let y = &probe_values(&res, net, probe);
        for ((_, p, fv), r) in measures.iter().zip(&mut ringdowns) {
            if *p == k {
                *r = Some(ringdown(&res.times, y, *fv));
            }
        }
        let s = res.interpolate_all(y, &times);
        samples.insert(name.clone(), json!(s));
        if max_points > 0 {
            let keep = decimate_min_max(&res.times, y, max_points);
            waveforms.insert(
                name.clone(),
                json!({
                    "t_s": keep.iter().map(|&k| res.times[k]).collect::<Vec<_>>(),
                    "values": keep.iter().map(|&k| y[k]).collect::<Vec<_>>(),
                }),
            );
        }
    }
    let mut out_measures = Map::new();
    for ((name, ..), r) in measures.iter().zip(ringdowns.into_iter().flatten()) {
        let r = r.map_err(|e| format!("measure {name}: {e}"))?;
        out_measures.insert(
            name.clone(),
            json!({
                "omega_d_rad_s": r.omega_d,
                "alpha_per_s": r.alpha,
                "zero_crossings": r.crossings,
                "extrema": r.extrema,
            }),
        );
    }
    let c = &net.circuit;
    let events: Vec<Value> = res
        .events
        .iter()
        .take(max_events)
        .map(|e| {
            json!({
                "t_s": e.t,
                "element": c.elements[e.element].name,
                "on": e.on,
                "current_a": e.current,
                "voltage_v": e.voltage,
            })
        })
        .collect();
    let mut warnings = Vec::new();
    if res.events.len() > max_events {
        warnings.push(format!(
            "{} switching events, only the first {max_events} returned (max_events)",
            res.events.len()
        ));
    }
    if res.late_events > 0 {
        warnings.push(format!(
            "{} diode events were applied up to one step late (sign change not located); \
             reduce dt_max",
            res.late_events
        ));
    }
    if res.start_redistributed {
        warnings.push(
            "the capacitor start values did not satisfy the voltage law of a capacitor loop \
             (capacitors in a loop with each other or with voltage sources): the values at \
             t = 0 are those after the charges have redistributed"
                .to_string(),
        );
    }
    let final_state: Map<String, Value> = res
        .state_elements
        .iter()
        .zip(&res.final_state)
        .map(|(&j, &x)| (c.elements[j].name.clone(), json!(x)))
        .collect();
    let holds = jouleon_io::thyristor_hold_offs(c, &res, false).map_err(|e| core_error(e, &[]))?;
    let mut out = json!({
        "sample_times_s": times,
        "samples": samples,
        "measures": out_measures,
        "events": events,
        "thyristors": own_circuit::thyristors(&holds),
        "events_total": res.events.len(),
        "final_state": final_state,
        "steps_accepted": res.steps_accepted,
        "steps_rejected": res.steps_rejected,
        "points": res.times.len(),
        "solver_stats": solver_stats(&res),
        "warnings": warnings,
    });
    if max_points > 0 {
        out["waveforms"] = Value::Object(waveforms);
    }
    if let Some(c) = controller {
        out["controller"] = c;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// periodic_steady_state
// ---------------------------------------------------------------------------------------------

/// A buck / half-bridge switch position: the template device and the library R_th,jc in K/W
/// (`None` for a resistive switch).
fn switch_position(args: &Value, key: &str) -> Result<(TemplateDevice, Option<f64>), String> {
    match args.get(key) {
        Some(Value::String(id)) => {
            let s = jouleon_library::find(id).ok_or_else(|| {
                format!("{key}: unknown library MOSFET {id:?} (see list_components)")
            })?;
            Ok((
                TemplateDevice::Mosfet {
                    params: s.electrical,
                    body_diode: None,
                },
                Some(s.z_th_jc.r_th()),
            ))
        }
        Some(v @ Value::Object(_)) => Ok((
            TemplateDevice::Resistive {
                r_on: num(v, "r_on", None).map_err(|e| format!("{key}: {e}"))?,
            },
            None,
        )),
        _ => Err(format!(
            "missing {key}: a library MOSFET id (string) or {{\"r_on\": Ω}} (object)"
        )),
    }
}

/// Junction-temperature setting from `t_ambient` / `r_th_case_ambient` / `t_j`, with the
/// R_th,jc of each device (K/W) or `None` for devices without a thermal model.
fn junction_temperature(
    args: &Value,
    r_th_jc: &[Option<f64>],
) -> Result<Option<JunctionTemperature>, String> {
    let library = r_th_jc.iter().all(Option::is_some);
    if !library && r_th_jc.iter().any(Option::is_some) {
        return Err(
            "high_side and low_side must both be library parts or both resistive switches".into(),
        );
    }
    let has = |k: &str| args.get(k).is_some();
    if !library {
        if has("r_th_case_ambient") || has("t_j") || has("t_ambient") {
            return Err(
                "t_ambient, r_th_case_ambient and t_j need library parts (resistive \
                        switches have no thermal model)"
                    .into(),
            );
        }
        return Ok(None);
    }
    match (has("r_th_case_ambient"), has("t_j")) {
        (true, true) => {
            Err("give either r_th_case_ambient (electro-thermal) or t_j (fixed), not both".into())
        }
        (true, false) => {
            let r_ca = num(args, "r_th_case_ambient", None)?;
            Ok(Some(JunctionTemperature::Coupled(TemplateThermal {
                t_ambient: num(args, "t_ambient", Some(25.0))?,
                r_th_ja: r_th_jc.iter().map(|r| r.unwrap_or(0.0) + r_ca).collect(),
                options: FixedPointOptions::default(),
            })))
        }
        (false, true) => Ok(Some(JunctionTemperature::Fixed(num(args, "t_j", None)?))),
        (false, false) => Err(
            "library parts need r_th_case_ambient (electro-thermal steady \
                               state, with t_ambient) or t_j (fixed junction temperature)"
                .into(),
        ),
    }
}

fn periodic_options(args: &Value) -> Result<PeriodicOptions, String> {
    let mode = match args.get("mode").map(Value::as_str) {
        None | Some(Some("shooting")) => PeriodicMode::Shooting,
        Some(Some("brute_force")) => PeriodicMode::BruteForce,
        Some(other) => {
            return Err(format!(
                "mode must be \"shooting\" or \"brute_force\", got {other:?}"
            ))
        }
    };
    periodic_overrides(args, PeriodicOptions::new(mode, num(args, "dt_max", None)?))
}

/// The tolerances and limits given in `args` on top of `o` (the core defaults, or a
/// template's recommendation).
fn periodic_overrides(args: &Value, mut o: PeriodicOptions) -> Result<PeriodicOptions, String> {
    o.ss_tol = opt_num(args, "ss_tol", o.ss_tol)?;
    o.rel_tol = opt_num(args, "rel_tol", o.rel_tol)?;
    o.abs_tol = opt_num(args, "abs_tol", o.abs_tol)?;
    o.loss_tol = opt_num(args, "loss_tol", o.loss_tol)?;
    o.max_periods = opt_count(args, "max_periods", o.max_periods, 10_000_000)?;
    o.max_newton = opt_count(args, "max_newton", o.max_newton, 1_000)?;
    Ok(o)
}

fn stats_json(s: SignalStats) -> Value {
    json!({ "avg": s.avg, "rms": s.rms, "min": s.min, "max": s.max, "pp": s.pp() })
}

/// Statistics of the reversed signal −u (case convention of `i_ls`).
fn negated(s: SignalStats) -> SignalStats {
    SignalStats {
        avg: -s.avg,
        rms: s.rms,
        min: -s.max,
        max: -s.min,
    }
}

fn stats(r: &PeriodicResult, element: &str) -> Result<SignalStats, String> {
    r.current_stats(element)
        .ok_or_else(|| format!("internal: template has no element {element}"))
}

fn power(r: &PeriodicResult, element: &str) -> f64 {
    r.power(element).unwrap_or(0.0)
}

fn pss_error(e: jouleon_core::Error, devices: &[&str]) -> String {
    match e {
        jouleon_core::Error::NoConvergence { .. } => format!(
            "{e}: the periodic steady state (mode shooting or brute_force) or the \
             electro-thermal T_j iteration did not converge. Try mode brute_force or a larger \
             max_periods, a smaller dt_max, or check for thermal runaway (thermal resistance × \
             dP/dT_j >= 1)."
        ),
        e => core_error(e, devices),
    }
}

/// `periodic_steady_state`: core [`simulate_periodic`] of a buck, half-bridge or B6 template.
pub(super) fn periodic_steady_state(args: &Value) -> Result<Value, String> {
    let template = args
        .get("template")
        .and_then(Value::as_str)
        .ok_or("missing string: template (buck, half_bridge, b6, boost, dab, full_bridge, flyback, push_pull, cllc, bidirectional_cll)")?;
    let opts = periodic_options(args)?;
    if matches!(
        template,
        "boost" | "dab" | "full_bridge" | "flyback" | "push_pull" | "cllc" | "bidirectional_cll"
    ) {
        return new_template(template, args, &opts);
    }
    // An unknown template fails before its (template-specific) fields are read.
    if !matches!(template, "buck" | "half_bridge" | "b6") {
        return Err(format!(
            "unknown template {template:?} (buck, half_bridge, b6, boost, dab, full_bridge, flyback, push_pull, cllc, bidirectional_cll)"
        ));
    }
    let t_dead = num(args, "t_dead", Some(0.0))?;
    let load = args
        .get("load")
        .filter(|l| l.is_object())
        .ok_or("missing object: load")?;
    let load_num = |k: &str, d: Option<f64>| num(load, k, d).map_err(|e| format!("load: {e}"));
    // Parsed (and its library material resolved) before the simulation so bad input fails
    // fast.
    let inductor = match args.get("inductor") {
        None => None,
        Some(_) if template == "b6" => {
            return Err("inductor is supported for the buck and half_bridge templates".into())
        }
        Some(v) => Some(inductor_arg(v)?),
    };
    match template {
        "buck" | "half_bridge" => {
            let (hs, hs_r) = switch_position(args, "high_side")?;
            let (ls, ls_r) = switch_position(args, "low_side")?;
            let tj = junction_temperature(args, &[hs_r, ls_r])?;
            let t = if template == "buck" {
                let load = match (load.get("r"), load.get("i")) {
                    (Some(_), None) => BuckLoad::Resistor {
                        r: load_num("r", None)?,
                    },
                    (None, Some(_)) => BuckLoad::CurrentSink {
                        i: load_num("i", None)?,
                    },
                    _ => return Err("load: give either r (Ω) or i (A)".into()),
                };
                PeriodicTemplate::Buck(BuckTemplate {
                    v_in: num(args, "v_in", None)?,
                    duty: num(args, "duty", None)?,
                    f_sw: num(args, "f_sw", None)?,
                    t_dead,
                    l: num(args, "l", None)?,
                    r_l: num(args, "r_l", Some(0.0))?,
                    c_out: num(args, "c_out", None)?,
                    esr: num(args, "esr", Some(0.0))?,
                    load,
                    high_side: hs,
                    low_side: ls,
                })
            } else {
                match load.get("to").map(Value::as_str) {
                    None | Some(Some("midpoint")) => {}
                    Some(other) => {
                        return Err(format!("load.to must be \"midpoint\", got {other:?}"))
                    }
                }
                PeriodicTemplate::HalfBridge(HalfBridgeTemplate {
                    v_dc: num(args, "v_dc", None)?,
                    duty: num(args, "duty", None)?,
                    f_sw: num(args, "f_sw", None)?,
                    t_dead,
                    r: load_num("r", None)?,
                    l: load_num("l", None)?,
                    v_emf: load_num("v_emf", Some(0.0))?,
                    high_side: hs,
                    low_side: ls,
                })
            };
            let names = ["high_side", "low_side"];
            let jt = tj.clone().unwrap_or(JunctionTemperature::Fixed(25.0));
            let r = simulate_periodic_observed(&t, &jt, &opts, &mut cancel::observer())
                .map_err(|e| pss_error(e, &names))?;
            let mut out = leg_result(template, &r, tj.is_some())?;
            if let Some(ind) = &inductor {
                let t_a = num(args, "t_ambient", Some(25.0))?;
                out["inductor"] = inductor_result(&r, ind, t_a)?;
            }
            Ok(out)
        }
        "b6" => {
            let fixed = args.get("t_j").is_some();
            let t_j_ref = num(args, "t_j", Some(25.0))?;
            let (igbt, diode) = b6_device(args, t_j_ref)?;
            let tj = if args.get("r_th_case_ambient").is_some() {
                if fixed {
                    return Err(
                        "give either r_th_case_ambient (electro-thermal) or t_j (fixed), not both"
                            .into(),
                    );
                }
                let id = args
                    .get("device_id")
                    .and_then(Value::as_str)
                    .ok_or("r_th_case_ambient needs a library IGBT (device_id): inline devices have no R_th,jc")?;
                let rec = jouleon_library::find_igbt(id)
                    .ok_or_else(|| format!("unknown IGBT in the library: {id}"))?;
                let r_ca = num(args, "r_th_case_ambient", None)?;
                let (r_i, r_d) = (
                    rec.igbt.z_th_jc.r_th() + r_ca,
                    rec.diode.z_th_jc.r_th() + r_ca,
                );
                let mut r_th_ja = vec![r_i; 6];
                r_th_ja.extend([r_d; 6]);
                JunctionTemperature::Coupled(TemplateThermal {
                    t_ambient: num(args, "t_ambient", Some(25.0))?,
                    r_th_ja,
                    options: FixedPointOptions::default(),
                })
            } else {
                JunctionTemperature::Fixed(t_j_ref)
            };
            let t = PeriodicTemplate::B6(B6Template {
                v_dc: num(args, "v_dc", None)?,
                m: num(args, "m", None)?,
                f_out: num(args, "f_out", None)?,
                f_sw: num(args, "f_sw", None)?,
                t_dead,
                r: load_num("r", None)?,
                l: load_num("l", None)?,
                angle: num(args, "angle", Some(0.0))?,
                igbt,
                diode,
            });
            let r = simulate_periodic_observed(&t, &tj, &opts, &mut cancel::observer())
                .map_err(|e| pss_error(e, &B6_DEVICE_NAMES))?;
            b6_result(&r)
        }
        other => Err(format!("unknown template {other:?}")),
    }
}

/// `periodic_steady_state` of the v2.3.0 templates (boost, dab, full_bridge, flyback, push_pull):
/// the mode-1 operating point and inline devices of the matching `*_losses` tool plus the
/// output capacitance `c_out` (boost, full_bridge, flyback; optional for push_pull), at a fixed junction temperature
/// `t_j`. The result lists every element current (`signals.<element>`), the powers, the device
/// losses and the clamp loss of the flyback and the push-pull.
fn new_template(template: &str, args: &Value, opts: &PeriodicOptions) -> Result<Value, String> {
    use super::topology as tp;
    if num(args, "t_dead", Some(0.0))? != 0.0 {
        return Err(format!(
            "t_dead is not supported by the {template} template"
        ));
    }
    for k in ["r_th_case_ambient", "t_ambient", "inductor"] {
        if args.get(k).is_some() {
            return Err(format!(
                "{k} is not supported by the {template} template (fixed t_j only)"
            ));
        }
    }
    let mos = |m: &jouleon_core::losses::MosfetParams| TemplateDevice::Mosfet {
        params: m.clone(),
        body_diode: None,
    };
    // Resonant templates: (CLLC?, f_r in Hz, f_r2 in Hz, V_1, V_2, direction) for the extra
    // result keys of the mode-1 case convention.
    let mut resonant = None;
    let (t, t_j, source, loads): (PeriodicTemplate, f64, &str, &[&str]) = match template {
        "boost" => {
            let a = tp::boost_args(args)?;
            let t = BoostTemplate::from_operating_point(
                &a.op,
                num(args, "c_out", None)?,
                &a.rectifier,
                &a.low_side,
            )
            .map_err(|e| core_error(e, &[]))?;
            (
                PeriodicTemplate::Boost(t),
                a.t_j,
                "V_in",
                &["R_load", "I_load"],
            )
        }
        "dab" => {
            let a = tp::dab_args(args)?;
            let devices = (0..8)
                .map(|k| mos(if k < 4 { &a.primary } else { &a.secondary }))
                .collect();
            let t = DabTemplate::from_operating_point(&a.op, devices)
                .map_err(|e| core_error(e, &[]))?;
            (PeriodicTemplate::Dab(t), a.t_j, "V_1", &["V_2"])
        }
        "full_bridge" => {
            let a = tp::full_bridge_args(args)?;
            let devices = (0..8)
                .map(|k| {
                    if k < 4 {
                        mos(&a.primary)
                    } else {
                        TemplateDevice::Diode(a.rectifier.clone())
                    }
                })
                .collect();
            let t =
                FullBridgeTemplate::from_operating_point(&a.op, num(args, "c_out", None)?, devices)
                    .map_err(|e| core_error(e, &[]))?;
            (PeriodicTemplate::FullBridge(t), a.t_j, "V_in", &["I_load"])
        }
        "flyback" => {
            let a = tp::flyback_args(args)?;
            let t = FlybackTemplate::from_operating_point(
                &a.op,
                num(args, "c_out", None)?,
                &a.switch,
                &a.rectifier,
            )
            .map_err(|e| core_error(e, &[]))?;
            (PeriodicTemplate::Flyback(t), a.t_j, "V_in", &["I_load"])
        }
        "cllc" => {
            let a = tp::cllc_args(args)?;
            let devices = (0..8)
                .map(|k| mos(if k < 4 { &a.primary } else { &a.secondary }))
                .collect();
            let mut t = CllcTemplate::from_operating_point(&a.op, devices)
                .map_err(|e| core_error(e, &[]))?;
            if let Some(k) = args.get("k_snubber") {
                t.k_snubber = k_snubber(k)?;
            }
            let o = &a.op;
            resonant = Some((true, o.f_r1(), Some(o.f_r2()), o.v_in, o.v_out, o.direction));
            (PeriodicTemplate::Cllc(t), a.t_j, "V_1", &["V_2"])
        }
        "bidirectional_cll" => {
            let a = tp::bidirectional_cll_args(args)?;
            let devices = (0..8)
                .map(|k| mos(if k < 4 { &a.primary } else { &a.secondary }))
                .collect();
            let mut t = BidirectionalCllTemplate::from_operating_point(&a.op, devices)
                .map_err(|e| core_error(e, &[]))?;
            if let Some(k) = args.get("k_snubber") {
                t.k_snubber = k_snubber(k)?;
            }
            if let Some(e) = args.get("secondary_leakage_rel") {
                t.secondary_leakage_rel = e
                    .as_f64()
                    .ok_or_else(|| format!("secondary_leakage_rel must be a number, got {e}"))?;
            }
            let o = &a.op;
            resonant = Some((false, o.f_r(), None, o.v_in, o.v_out, o.direction));
            (
                PeriodicTemplate::BidirectionalCll(t),
                a.t_j,
                "V_1",
                &["V_2"],
            )
        }
        _ => {
            let a = tp::push_pull_args(args)?;
            let devices = vec![
                mos(&a.switches),
                mos(&a.switches),
                TemplateDevice::Diode(a.rectifier.clone()),
                TemplateDevice::Diode(a.rectifier.clone()),
            ];
            let c_out = match args.get("c_out") {
                Some(_) => num(args, "c_out", None)?,
                None => PushPullTemplate::nominal_c_out(&a.op).map_err(|e| core_error(e, &[]))?,
            };
            let t = PushPullTemplate::from_operating_point(&a.op, c_out, devices)
                .and_then(|t| t.with_leakage(a.l_lk))
                .map_err(|e| core_error(e, &[]))?;
            (PeriodicTemplate::PushPull(t), a.t_j, "V_in", &["I_load"])
        }
    };
    // Tolerances the template reaches reliably (core recommendation), unless given.
    let opts = periodic_overrides(args, t.recommended_options(opts.mode, opts.h_max))?;
    let r = simulate_periodic_observed(
        &t,
        &JunctionTemperature::Fixed(t_j),
        &opts,
        &mut cancel::observer(),
    )
    .map_err(|e| pss_error(e, &[]))?;
    let mut signals = Map::new();
    for e in &r.template.circuit.elements {
        if let Some(s) = r.current_stats(&e.name) {
            signals.insert(e.name.clone(), stats_json(s));
        }
    }
    let p_in = -power(&r, source);
    let p_out: f64 = loads.iter().map(|l| power(&r, l)).sum();
    // The flyback / push-pull clamp is the source V_cl absorbing power (dissipated in the
    // clamp resistor); `power` is the absorbed power (passive sign convention, as
    // `-power(source)` is the delivered input power above).
    let clamp = if template == "flyback" || template == "push_pull" {
        power(&r, "V_cl")
    } else {
        0.0
    };
    // The resonant templates' numerical snubber R_sn dissipates in the circuit, not in a device.
    let snubber = if resonant.is_some() {
        power(&r, "R_sn")
    } else {
        0.0
    };
    let total = r.losses.total() + clamp + snubber;
    let devices: Vec<Value> = r
        .losses
        .devices
        .iter()
        .enumerate()
        .map(|(k, d)| {
            json!({ "index": k, "conduction_w": d.losses.conduction,
                    "switching_w": d.losses.switching, "turn_on": d.turn_on,
                    "t_j_c": r.t_j[k] })
        })
        .collect();
    let mut out = common(&r);
    out["template"] = json!(template);
    out["signals"] = Value::Object(signals);
    out["power"] =
        json!({ "p_in_w": p_in, "p_out_w": p_out, "energy_residual_w": p_in - p_out - total });
    out["losses"] = json!({ "devices": devices, "clamp_w": clamp, "total_w": total });
    if let Some((cllc, f_r, f_r2, v_in, v_out, direction)) = resonant {
        out["losses"]["snubber_w"] = json!(snubber);
        let extra = tp::resonant_period_result(&r, cllc, f_r, f_r2, v_in, v_out, direction)?;
        for (k, v) in extra {
            out[k] = v;
        }
    }
    Ok(out)
}

/// The `k_snubber` argument: the numerical snubber of the resonant templates, as a fraction of
/// the primary resonant capacitance in 1 (> 0; the core validates the range).
fn k_snubber(v: &Value) -> Result<f64, String> {
    v.as_f64()
        .ok_or_else(|| format!("k_snubber must be a number, got {v}"))
}

/// Inductor of the `inductor` argument: the project file's `study.inductor` object
/// (`jouleon_io::Inductor`, SCHEMA.md), mapped to the core parameters by
/// `jouleon_io::inductor_params` and its fit range by `jouleon_io::inductor_fit_range`.
struct InductorArg {
    /// The project inductor (for its library material's B_sat(T)).
    ind: jouleon_io::Inductor,
    params: jouleon_core::losses::InductorParams,
    fit: Option<jouleon_core::losses::SteinmetzFitRange>,
    r_th: f64,
}

fn inductor_arg(v: &Value) -> Result<InductorArg, String> {
    let ind: jouleon_io::Inductor =
        serde_json::from_value(v.clone()).map_err(|e| format!("inductor: {e}"))?;
    ind.validate().map_err(|e| format!("inductor: {e}"))?;
    if ind.thermal.reference != jouleon_io::ThermalReference::Ambient {
        return Err("inductor.thermal.reference must be \"ambient\" (to t_ambient)".into());
    }
    Ok(InductorArg {
        params: jouleon_io::inductor_params(&ind).map_err(|e| format!("inductor: {e}"))?,
        fit: jouleon_io::inductor_fit_range(&ind).map_err(|e| format!("inductor: {e}"))?,
        r_th: ind.thermal.r_th,
        ind,
    })
}

/// Inductor losses of the simulated current of element `L`:
/// `PeriodicResult::inductor_losses_coupled` (R_th to `t_ambient` in °C).
fn inductor_result(r: &PeriodicResult, ind: &InductorArg, t_ambient: f64) -> Result<Value, String> {
    let w = r
        .inductor_losses_coupled("L", &ind.params, ind.r_th, t_ambient, ind.fit.as_ref())
        .map_err(|e| format!("inductor: {}", core_error(e, &[])))?;
    let l = &w.losses;
    let mut warnings = l.warnings.clone();
    warnings.extend(
        jouleon_io::inductor_saturation_warnings(&ind.ind, l.b_max, w.t_winding)
            .map_err(|e| format!("inductor: {e}"))?,
    );
    let mut out = json!({
        "p_core_w": l.losses.p_core,
        "p_winding_w": l.losses.p_winding,
        "p_winding_extrapolated_w": l.losses.p_winding_extrapolated,
        "winding_extrapolated": l.losses.winding_extrapolated,
        "total_w": l.losses.total(),
        "t_winding_c": w.t_winding,
        "iterations": w.iterations,
        "f_0_hz": l.f_0,
        "b_peak_t": l.b_peak,
        "b_max_t": l.b_max,
        "i_rms_a": l.i_rms,
    });
    ResultWarnings::from_losses(&warnings).insert_into(&mut out);
    Ok(out)
}

fn common(r: &PeriodicResult) -> Value {
    let b = &r.losses.power;
    let mut warnings = ResultWarnings::default();
    if r.solution.waveforms.late_events > 0 {
        warnings.text(format!(
            "{} diode events were applied up to one step late; reduce dt_max",
            r.solution.waveforms.late_events
        ));
    }
    let turn_on = r.losses.devices.iter().map(|d| d.turn_on);
    warnings.losses(&jouleon_io::turn_on_warnings(turn_on));
    let element_losses: Vec<Value> = r
        .element_losses
        .iter()
        .map(|e| {
            json!({
                "element": e.element,
                "device": e.device,
                "conduction_w": e.conduction,
                "switching_w": e.switching,
                "reverse_recovery_w": e.reverse_recovery,
            })
        })
        .collect();
    let mut out = json!({
        "element_losses": element_losses,
        "period_s": r.solution.period,
        "ss_residual": r.solution.residual,
        "circuit_balance": {
            "p_sources_w": b.p_sources,
            "p_dissipated_w": b.p_dissipated,
            "p_stored_w": b.p_stored,
            "residual_w": b.residual,
        },
        "iterations": {
            "newton": r.solution.newton_iterations,
            "period_integrations": r.solution.period_integrations,
            "thermal": r.thermal_iterations,
        },
        "solver_stats": solver_stats(&r.solution.waveforms),
    });
    warnings.insert_into(&mut out);
    out
}

/// Result of a buck or half bridge (case schema in `tests/reference/transient/README.md`).
fn leg_result(template: &str, r: &PeriodicResult, thermal: bool) -> Result<Value, String> {
    let mut signals = Map::new();
    signals.insert("i_l".into(), stats_json(stats(r, "L")?));
    if template == "buck" {
        let v = r
            .voltage_stats("out")
            .ok_or("internal: buck template has no node out")?;
        signals.insert("v_out".into(), stats_json(v));
    }
    signals.insert("i_hs".into(), stats_json(stats(r, "HS")?));
    // The LS element current runs sw → rail; the case convention is rail → sw.
    signals.insert("i_ls".into(), stats_json(negated(stats(r, "LS")?)));
    let (p_in, p_out, inductor, esr) = if template == "buck" {
        (
            -power(r, "V_in"),
            power(r, "R_load") + power(r, "I_load"),
            power(r, "R_L"),
            power(r, "ESR"),
        )
    } else {
        (
            -(power(r, "V_p") + power(r, "V_n")),
            power(r, "R") + power(r, "V_emf"),
            0.0,
            0.0,
        )
    };
    let side = |k: usize| {
        let l = r.losses.devices[k].losses;
        json!({
            "conduction_w": l.conduction,
            "switching_w": l.switching,
            "turn_on": r.losses.devices[k].turn_on,
            "t_j_c": if thermal { json!(r.t_j[k]) } else { Value::Null },
        })
    };
    let total = r.losses.total() + inductor + esr;
    let mut out = common(r);
    out["template"] = json!(template);
    out["signals"] = Value::Object(signals);
    out["power"] = json!({
        "p_in_w": p_in,
        "p_out_w": p_out,
        "energy_residual_w": p_in - p_out - total,
    });
    out["losses"] = json!({
        "high_side": side(0),
        "low_side": side(1),
        "inductor_w": inductor,
        "esr_w": esr,
        "total_w": total,
    });
    Ok(out)
}

fn b6_result(r: &PeriodicResult) -> Result<Value, String> {
    let mut signals = Map::new();
    for leg in ["a", "b", "c"] {
        signals.insert(
            format!("i_{leg}"),
            stats_json(stats(r, &format!("L_{leg}"))?),
        );
    }
    let devices: Vec<Value> = B6_DEVICE_NAMES
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let l = r.losses.devices[k].losses;
            let (sw, rr) = if k < 6 {
                (l.switching, 0.0)
            } else {
                (0.0, l.switching)
            };
            json!({
                "id": name,
                "conduction_w": l.conduction,
                "switching_w": sw,
                "reverse_recovery_w": rr,
                "t_j_c": r.t_j[k],
            })
        })
        .collect();
    let p_in = -(power(r, "V_p") + power(r, "V_n"));
    let p_out = power(r, "R_a") + power(r, "R_b") + power(r, "R_c");
    let total = r.losses.total();
    let mut out = common(r);
    out["template"] = json!("b6");
    out["signals"] = Value::Object(signals);
    out["power"] = json!({
        "p_in_w": p_in,
        "p_out_w": p_out,
        "energy_residual_w": p_in - p_out - total,
    });
    out["losses"] = json!({ "devices": devices, "total_w": total });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::call;
    use jouleon_core::circuit::templates::simulate_periodic;
    use jouleon_core::losses::MosfetParams;

    /// A change of valid arguments that makes them invalid.
    type Mutation = Box<dyn Fn(&mut Value)>;

    fn rc_args() -> Value {
        json!({
            "circuit": { "elements": [
                { "kind": "voltage_source", "name": "V1", "nodes": ["in", "0"], "v": 10.0 },
                { "kind": "resistor", "name": "R1", "nodes": ["in", "out"], "r": 1000.0 },
                { "kind": "capacitor", "name": "C1", "nodes": ["out", "0"], "c": 1e-6 }
            ]},
            "t_stop": 2e-3, "dt_max": 2e-5,
            "probes": [
                { "name": "v_c", "kind": "voltage", "nodes": ["out", "0"] },
                { "name": "i_r", "kind": "current", "element": "R1" }
            ],
            "sample_times": [0.0, 3.3e-4, 1e-3, 2e-3]
        })
    }

    /// Controlled elements through the tool, against closed forms: integrator with an ideal
    /// amplifier (−t/(R·C)), a VCCS into a load (g_m·v·R) and a VCVS (gain·v).
    #[test]
    fn transient_simulate_controlled_elements() {
        let args = json!({
            "circuit": { "elements": [
                { "kind": "voltage_source", "name": "V1", "nodes": ["in", "0"], "v": 1.0 },
                { "kind": "resistor", "name": "R1", "nodes": ["in", "n"], "r": 10e3 },
                { "kind": "capacitor", "name": "C1", "nodes": ["n", "int"], "c": 100e-9 },
                { "kind": "op_amp", "name": "U1", "nodes": ["int", "0"], "inputs": ["0", "n"] },
                { "kind": "vccs", "name": "G1", "nodes": ["0", "g"], "control": ["in", "0"], "gm": 2e-3 },
                { "kind": "resistor", "name": "RG", "nodes": ["g", "0"], "r": 1.5e3 },
                { "kind": "vcvs", "name": "E1", "nodes": ["e", "0"], "control": ["g", "0"], "gain": -2.0 },
                { "kind": "resistor", "name": "RE", "nodes": ["e", "0"], "r": 1e3 }
            ]},
            "t_stop": 2e-3, "dt_max": 2e-5,
            "probes": [
                { "name": "v_int", "kind": "voltage", "nodes": ["int", "0"] },
                { "name": "v_g", "kind": "voltage", "nodes": ["g", "0"] },
                { "name": "v_e", "kind": "voltage", "nodes": ["e", "0"] },
                { "name": "i_g", "kind": "current", "element": "G1" },
                { "name": "i_u", "kind": "current", "element": "U1" }
            ],
            "sample_times": [5e-4, 2e-3]
        });
        let r = call("transient_simulate", &args).unwrap();
        let s = |probe: &str, k: usize| r["samples"][probe][k].as_f64().unwrap();
        for (k, t) in [5e-4, 2e-3].into_iter().enumerate() {
            assert!((s("v_int", k) + t / 1e-3).abs() < 1e-6, "{}", s("v_int", k));
            assert!((s("v_g", k) - 3.0).abs() < 1e-9);
            assert!((s("v_e", k) + 6.0).abs() < 1e-9);
            assert!((s("i_g", k) - 2e-3).abs() < 1e-12);
            // The amplifier sinks the input current 1 V / 10 kΩ.
            assert!((s("i_u", k) - 1e-4).abs() < 1e-9, "{}", s("i_u", k));
        }
    }

    /// Operational amplifier with one pole through the tool: non-inverting amplifier,
    /// β = 1/11, A_OL = 1e5, GBW = 1 MHz: v(t) = G·V·(1 − e^(−t/τ)), G = A/(1 + β·A),
    /// τ = 1/(2π·GBW·(β + 1/A)).
    #[test]
    fn transient_simulate_single_pole_op_amp() {
        let (a_ol, gbw, beta, v) = (1e5, 1e6, 1.0 / 11.0, 0.1);
        let gain = a_ol / (1.0 + beta * a_ol);
        let tau = 1.0 / (2.0 * std::f64::consts::PI * gbw * (beta + 1.0 / a_ol));
        let args = json!({
            "circuit": { "elements": [
                { "kind": "voltage_source", "name": "V1", "nodes": ["in", "0"], "v": v },
                { "kind": "resistor", "name": "R1", "nodes": ["n", "0"], "r": 1e3 },
                { "kind": "resistor", "name": "R2", "nodes": ["n", "out"], "r": 10e3 },
                { "kind": "op_amp", "name": "U1", "nodes": ["out", "0"], "inputs": ["in", "n"],
                  "a_ol": a_ol, "gbw": gbw }
            ]},
            "t_stop": 10.0 * tau, "dt_max": tau / 50.0, "rel_tol": 1e-6,
            "probes": [
                { "name": "v_out", "kind": "voltage", "nodes": ["out", "0"] },
                { "name": "v_x", "kind": "voltage", "nodes": ["U1.x", "0"] },
                { "name": "i_out", "kind": "current", "element": "U1.buf" }
            ],
            "sample_times": [tau, 3.0 * tau, 10.0 * tau]
        });
        let r = call("transient_simulate", &args).unwrap();
        for (k, t) in [tau, 3.0 * tau, 10.0 * tau].into_iter().enumerate() {
            let want = gain * v * (1.0 - (-t / tau).exp());
            let got = r["samples"]["v_out"][k].as_f64().unwrap();
            assert!((got - want).abs() < 1e-4 * gain * v, "{got} {want}");
            // The output sources the current of the feedback divider: −v_out/(R1 + R2).
            let i = r["samples"]["i_out"][k].as_f64().unwrap();
            assert!((i + got / 11e3).abs() < 1e-9, "{i}");
            // The internal node can be probed: the unity buffer copies it to the output.
            let v_x = r["samples"]["v_x"][k].as_f64().unwrap();
            assert!((v_x - got).abs() < 1e-12, "{v_x} {got}");
        }
        // The internal capacitor is a state of the circuit.
        assert!(
            r["final_state"].to_string().contains("U1.c"),
            "{}",
            r["final_state"]
        );
        // With an output resistance the node behind it is "U1.o": the drop across r_out is
        // the delivered current times r_out, v(U1.o) − v(out) = −i(U1.buf)·r_out.
        let mut args = args;
        args["circuit"]["elements"][3]["r_out"] = json!(50.0);
        args["probes"][1]["nodes"] = json!(["U1.o", "out"]);
        let r = call("transient_simulate", &args).unwrap();
        for k in 0..3 {
            let drop = r["samples"]["v_x"][k].as_f64().unwrap();
            let i = r["samples"]["i_out"][k].as_f64().unwrap();
            assert!(i < 0.0 && (drop + 50.0 * i).abs() < 1e-12, "{drop} {i}");
        }
    }

    #[test]
    fn transient_simulate_rejects_bad_controlled_elements() {
        let with = |element: Value| {
            json!({
                "circuit": { "elements": [
                    { "kind": "voltage_source", "name": "V1", "nodes": ["in", "0"], "v": 1.0 },
                    { "kind": "resistor", "name": "R1", "nodes": ["out", "0"], "r": 1e3 },
                    element
                ]},
                "t_stop": 1e-3, "dt_max": 1e-5
            })
        };
        let cases = [
            (
                json!({ "kind": "vcvs", "name": "E", "nodes": ["out", "0"], "gain": 2.0 }),
                "control must be two node names",
            ),
            (
                json!({ "kind": "vcvs", "name": "E", "nodes": ["out", "0"], "control": ["in", "0"] }),
                "gain",
            ),
            (
                json!({ "kind": "vcvs", "name": "E", "nodes": ["out", "0"], "control": ["in", "in"], "gain": 2.0 }),
                "E.control",
            ),
            (
                json!({ "kind": "vcvs", "name": "E", "nodes": ["out", "0"], "control": ["in", 1], "gain": 2.0 }),
                "control[1] must be a string",
            ),
            (
                json!({ "kind": "vccs", "name": "G", "nodes": ["0", "out"], "control": ["in", "0"] }),
                "gm",
            ),
            (
                json!({ "kind": "op_amp", "name": "U", "nodes": ["out", "0"] }),
                "inputs must be two node names",
            ),
            (
                json!({ "kind": "op_amp", "name": "U", "nodes": ["out", "0"], "inputs": ["in", "out"], "a_ol": 1e5 }),
                "gbw",
            ),
            (
                json!({ "kind": "op_amp", "name": "U", "nodes": ["out", "0"], "inputs": ["in", "out"], "gbw": 1e6 }),
                "a_ol",
            ),
            (
                json!({ "kind": "op_amp", "name": "U", "nodes": ["out", "0"], "inputs": ["in", "out"], "a_ol": 1e5, "gbw": 1e6, "r_out": -1.0 }),
                "r_out",
            ),
            // The ideal amplifier has no output resistance: r_out is not silently dropped.
            (
                json!({ "kind": "op_amp", "name": "U", "nodes": ["out", "0"], "inputs": ["in", "out"], "r_out": 10.0 }),
                "r_out needs a_ol and gbw",
            ),
            // A node of an earlier element has the name of the internal node.
            (
                json!({ "kind": "op_amp", "name": "out", "nodes": ["out.x", "0"], "inputs": ["in", "out.x"], "a_ol": 1e5, "gbw": 1e6 }),
                "internal node of this op_amp",
            ),
        ];
        for (element, msg) in cases {
            let e = call("transient_simulate", &with(element.clone())).unwrap_err();
            assert!(e.contains(msg), "{element}: {e}");
        }
        // r_out = 0 (the schema default) is accepted on the ideal amplifier.
        let mut ok = with(
            json!({ "kind": "op_amp", "name": "U", "nodes": ["out", "0"], "inputs": ["in", "out"], "r_out": 0.0 }),
        );
        ok["sample_times"] = json!([1e-3]);
        ok["probes"] = json!([{ "name": "v", "kind": "voltage", "nodes": ["out", "0"] }]);
        let r = call("transient_simulate", &ok).unwrap();
        assert!((r["samples"]["v"][0].as_f64().unwrap() - 1.0).abs() < 1e-12);
        // An ideal amplifier without feedback: the solver reports the singular matrix.
        let e = call(
            "transient_simulate",
            &with(json!({ "kind": "op_amp", "name": "U", "nodes": ["out", "0"], "inputs": ["in", "0"] })),
        )
        .unwrap_err();
        assert!(e.contains("singular"), "{e}");
    }

    #[test]
    fn transient_simulate_passes_core_values_through() {
        let r = call("transient_simulate", &rc_args()).unwrap();
        let mut c = Circuit::new();
        let (n_in, out) = (c.add_node("in"), c.add_node("out"));
        c.voltage_source("V1", n_in, NodeId::GROUND, Waveform::Dc { value: 10.0 });
        c.resistor("R1", n_in, out, 1000.0);
        c.capacitor("C1", out, NodeId::GROUND, 1e-6, 0.0);
        let res = c
            .switching_transient(&SwitchingOptions::new(2e-3, 2e-5), None)
            .unwrap();
        let v = res.voltage(out);
        for (k, t) in [0.0, 3.3e-4, 1e-3, 2e-3].into_iter().enumerate() {
            assert_eq!(r["samples"]["v_c"][k], json!(res.interpolate(&v, t)));
            assert_eq!(
                r["samples"]["i_r"][k],
                json!(res.interpolate(&res.element_currents[1], t))
            );
        }
        assert_eq!(r["final_state"]["C1"], json!(res.final_state[0]));
        assert_eq!(r["steps_accepted"], json!(res.steps_accepted));
        let st = &r["solver_stats"];
        assert!(st["factorizations"].as_u64().unwrap() >= 1);
        assert!(st["linear_solves"].as_u64().unwrap() >= st["factorizations"].as_u64().unwrap());
        assert!(st["matrix_dim"].as_u64().unwrap() > 0);
        assert!(st["nnz_lu"].as_u64().unwrap() > 0);
        assert_eq!(st["factorizations"], json!(res.factorizations));
        assert_eq!(r["points"], json!(res.times.len()));
        assert!(r.get("waveforms").is_none());
        assert_eq!(r["warnings"], json!([]));
    }

    #[test]
    fn sample_grid_gives_the_values_of_the_equivalent_list() {
        let mut g = rc_args();
        g.as_object_mut().unwrap().remove("sample_times");
        g["sample_grid"] = json!({ "t_start": 0.0, "t_stop": 2e-3, "n": 5 });
        let rg = call("transient_simulate", &g).unwrap();
        let mut l = rc_args();
        l["sample_times"] = json!([0.0, 5e-4, 1e-3, 1.5e-3, 2e-3]);
        let rl = call("transient_simulate", &l).unwrap();
        assert_eq!(rg["sample_times_s"], rl["sample_times_s"]);
        assert_eq!(rg["samples"], rl["samples"]);
        g["sample_grid"] = json!({ "t_start": 1e-3, "t_stop": 1e-3, "n": 1 });
        let r1 = call("transient_simulate", &g).unwrap();
        assert_eq!(r1["sample_times_s"], json!([1e-3]));
    }

    #[test]
    fn sample_grid_beyond_the_old_list_limit_and_output_limit() {
        let mut a = rc_args();
        a.as_object_mut().unwrap().remove("sample_times");
        // 20 001 points x 2 probes = 40 002 values, was rejected above 10 000 points.
        a["sample_grid"] = json!({ "t_start": 0.0, "t_stop": 2e-3, "n": 20_001 });
        let r = call("transient_simulate", &a).unwrap();
        assert_eq!(r["samples"]["v_c"].as_array().unwrap().len(), 20_001);
        // 500 001 points x 2 probes = 1 000 002 > 1 000 000.
        a["sample_grid"]["n"] = json!(500_001);
        let e = call("transient_simulate", &a).unwrap_err();
        assert!(
            e.contains("500001 points x 2 probes = 1000002 > 1000000"),
            "{e}"
        );
        // 500 000 x 2 is exactly the limit.
        a["sample_grid"]["n"] = json!(500_000);
        assert!(call("transient_simulate", &a).is_ok());
    }

    #[test]
    fn sample_grid_and_sample_times_are_exclusive_and_validated() {
        let mut a = rc_args();
        a["sample_grid"] = json!({ "t_start": 0.0, "t_stop": 1e-3, "n": 3 });
        let e = call("transient_simulate", &a).unwrap_err();
        assert!(e.contains("not both"), "{e}");
        a.as_object_mut().unwrap().remove("sample_times");
        for (g, want) in [
            (json!({ "t_start": 0.0, "t_stop": 1e-3 }), "n"),
            (
                json!({ "t_start": 0.0, "t_stop": 1e-3, "n": 0 }),
                "sample_grid.n",
            ),
            (
                json!({ "t_start": 0.0, "t_stop": 1e-3, "n": 1.5 }),
                "sample_grid.n",
            ),
            (
                json!({ "t_start": 2e-3, "t_stop": 1e-3, "n": 3 }),
                "t_start",
            ),
            (json!({ "t_start": 0.0, "t_stop": 3.0, "n": 3 }), "t_stop"),
            (
                json!({ "t_start": -1.0, "t_stop": 1e-3, "n": 3 }),
                "t_start",
            ),
        ] {
            a["sample_grid"] = g;
            let e = call("transient_simulate", &a).unwrap_err();
            assert!(e.contains(want), "{want:?} not in {e:?}");
        }
    }

    #[test]
    fn transient_simulate_dc_operating_point_starts_from_the_core_dc_state() {
        let mut a = rc_args();
        a["initial_state"] = json!("dc_operating_point");
        let r = call("transient_simulate", &a).unwrap();
        let mut c = Circuit::new();
        let (n_in, out) = (c.add_node("in"), c.add_node("out"));
        c.voltage_source("V1", n_in, NodeId::GROUND, Waveform::Dc { value: 10.0 });
        c.resistor("R1", n_in, out, 1000.0);
        c.capacitor("C1", out, NodeId::GROUND, 1e-6, 0.0);
        let opts = SwitchingOptions::new(2e-3, 2e-5);
        let x0 = c.switching_dc_state(0.0, opts.abs_tol).unwrap();
        let res = c.switching_transient(&opts, Some(&x0)).unwrap();
        let v = res.voltage(out);
        for (k, t) in [0.0, 3.3e-4, 1e-3, 2e-3].into_iter().enumerate() {
            assert_eq!(r["samples"]["v_c"][k], json!(res.interpolate(&v, t)));
        }
        // Started in equilibrium: the capacitor sits at the source voltage, no RC charge.
        assert_eq!(r["final_state"]["C1"], json!(res.final_state[0]));
        assert!((r["samples"]["v_c"][0].as_f64().unwrap() - 10.0).abs() < 1e-9);
        // A node reached only through capacitors has no DC operating point: core error.
        let a = json!({
            "circuit": { "elements": [
                { "kind": "current_source", "name": "I1", "nodes": ["0", "a"], "i": 1.0 },
                { "kind": "capacitor", "name": "C1", "nodes": ["a", "0"], "c": 1e-6 }
            ]},
            "t_stop": 1e-3, "dt_max": 1e-5, "initial_state": "dc_operating_point"
        });
        let e = call("transient_simulate", &a).unwrap_err();
        assert!(e.contains("dc_operating_point"), "{e}");
    }

    /// Capacitor loop (issue #303): a DC source on a divider of empty capacitors runs, starts
    /// from the redistributed values (10 V·C1/(C1 + C2) = 2.5 V at node b) and says so; a
    /// consistent start has no warning.
    #[test]
    fn transient_simulate_capacitor_loop_redistributes_and_warns() {
        let args = |v0: f64| {
            json!({
                "circuit": { "elements": [
                    { "kind": "voltage_source", "name": "V", "nodes": ["a", "0"], "v": 10.0 },
                    { "kind": "capacitor", "name": "C1", "nodes": ["a", "b"], "c": 1e-6, "v0": v0 },
                    { "kind": "capacitor", "name": "C2", "nodes": ["b", "0"], "c": 3e-6 },
                    { "kind": "resistor", "name": "R", "nodes": ["b", "0"], "r": 1e3 }
                ]},
                "t_stop": 1e-3, "dt_max": 1e-5,
                "probes": [{ "name": "v_b", "kind": "voltage", "nodes": ["b", "0"] }],
                "sample_times": [0.0]
            })
        };
        let r = call("transient_simulate", &args(0.0)).unwrap();
        assert!((r["samples"]["v_b"][0].as_f64().unwrap() - 2.5).abs() < 1e-9);
        let w = r["warnings"].as_array().unwrap();
        assert!(
            w.len() == 1 && w[0].as_str().unwrap().contains("redistributed"),
            "{w:?}"
        );
        // C1 charged to the source voltage: the loop law holds, node b starts at 0 V.
        let r = call("transient_simulate", &args(10.0)).unwrap();
        assert!(r["samples"]["v_b"][0].as_f64().unwrap().abs() < 1e-12);
        assert!(r["warnings"].as_array().unwrap().is_empty());
    }

    /// Open-loop buck with an ideal switch and diode: events, decimated waveforms, truncation.
    #[test]
    fn transient_simulate_switched_circuit_events_and_waveforms() {
        let args = json!({
            "circuit": { "elements": [
                { "kind": "voltage_source", "name": "V", "nodes": ["in", "0"], "v": 48.0 },
                { "kind": "switch", "name": "S", "nodes": ["in", "sw"], "gate": { "f_sw": 100e3, "duty": 0.25 } },
                { "kind": "diode", "name": "D", "nodes": ["0", "sw"] },
                { "kind": "inductor", "name": "L", "nodes": ["sw", "out"], "l": 22e-6 },
                { "kind": "capacitor", "name": "C", "nodes": ["out", "0"], "c": 47e-6, "v0": 12.0 },
                { "kind": "resistor", "name": "R", "nodes": ["out", "0"], "r": 1.2 }
            ]},
            "t_stop": 1e-4, "dt_max": 1e-7,
            "probes": [{ "name": "i_l", "kind": "current", "element": "L" }],
            "max_points": 100, "max_events": 3
        });
        let r = call("transient_simulate", &args).unwrap();
        let total = r["events_total"].as_u64().unwrap();
        assert!(total >= 20, "{total}");
        assert_eq!(r["events"].as_array().unwrap().len(), 3);
        assert_eq!(r["events"][0]["element"], "S");
        assert!(r["warnings"][0].as_str().unwrap().contains("max_events"));
        let w = &r["waveforms"]["i_l"];
        let n = w["t_s"].as_array().unwrap().len();
        assert!((4..=100).contains(&n), "{n}");
        assert_eq!(n, w["values"].as_array().unwrap().len());
        assert_eq!(w["t_s"][n - 1], json!(1e-4));
    }

    #[test]
    fn transient_simulate_rejects_bad_input() {
        let with = |f: &dyn Fn(&mut Value)| {
            let mut a = rc_args();
            f(&mut a);
            call("transient_simulate", &a).unwrap_err()
        };
        let cases: Vec<(Mutation, &str)> = vec![
            (
                Box::new(|a| a["circuit"]["elements"][1]["kind"] = json!("memristor")),
                "unknown kind",
            ),
            (
                Box::new(|a| a["circuit"]["elements"][1]["r"] = json!(-1.0)),
                "R1.r must be finite",
            ),
            (
                Box::new(|a| {
                    a["circuit"]["elements"][1]
                        .as_object_mut()
                        .unwrap()
                        .remove("r");
                }),
                "missing number: r",
            ),
            (
                Box::new(|a| a["circuit"]["elements"][1]["nodes"] = json!(["in"])),
                "nodes must be",
            ),
            (
                Box::new(|a| a["circuit"]["elements"] = json!([])),
                "needs 1 to",
            ),
            (
                Box::new(|a| {
                    a.as_object_mut().unwrap().remove("dt_max");
                }),
                "missing number: dt_max",
            ),
            (Box::new(|a| a["dt_max"] = json!(0.0)), "switching options"),
            (
                Box::new(|a| a["probes"][0]["nodes"] = json!(["nowhere", "0"])),
                "unknown node",
            ),
            (
                Box::new(|a| a["probes"][1]["element"] = json!("R9")),
                "unknown element",
            ),
            (
                Box::new(|a| a["probes"][1]["name"] = json!("v_c")),
                "used twice",
            ),
            (
                Box::new(|a| a["sample_times"] = json!([1.0])),
                "sample_times[0]",
            ),
            (Box::new(|a| a["max_points"] = json!(2)), "max_points"),
            (
                Box::new(|a| a["initial_state"] = json!("dc")),
                "initial_state",
            ),
            (
                Box::new(|a| {
                    a["measures"] = json!([{ "name": "m", "kind": "ringdown", "probe": "x" }])
                }),
                "unknown probe",
            ),
            (
                Box::new(|a| {
                    a["measures"] = json!([{ "name": "m", "kind": "ringdown", "probe": "v_c" }])
                }),
                "zero crossings",
            ),
            (
                Box::new(
                    |a| a["circuit"]["elements"][0] = json!({ "kind": "voltage_source", "name": "V1", "nodes": ["in", "0"], "waveform": { "kind": "pulse", "v_low": 0, "v_high": 1, "width": 2e-3, "period": 1e-3 } }),
                ),
                "width",
            ),
        ];
        for (f, want) in cases {
            let e = with(&*f);
            assert!(e.contains(want), "{want:?} not in {e:?}");
        }
    }

    fn buck_args() -> Value {
        json!({
            "template": "buck", "v_in": 48.0, "duty": 0.25, "f_sw": 100e3, "l": 22e-6,
            "r_l": 0.005, "c_out": 470e-6, "esr": 0.02, "load": { "r": 1.2 },
            "high_side": { "r_on": 0.01 }, "low_side": { "r_on": 0.008 }, "dt_max": 1e-7
        })
    }

    fn buck_template(hs: TemplateDevice, ls: TemplateDevice) -> PeriodicTemplate {
        PeriodicTemplate::Buck(BuckTemplate {
            v_in: 48.0,
            duty: 0.25,
            f_sw: 100e3,
            t_dead: 0.0,
            l: 22e-6,
            r_l: 0.005,
            c_out: 470e-6,
            esr: 0.02,
            load: BuckLoad::Resistor { r: 1.2 },
            high_side: hs,
            low_side: ls,
        })
    }

    #[test]
    fn periodic_buck_inductor_is_the_core_waveform_model() {
        let mut a = buck_args();
        a["inductor"] = json!({
            "v_e": 3e-6, "a_e": 5e-5, "turns": 10,
            "core": { "type": "library", "material": "example-ferrite" },
            "winding": { "r_dc_20": 3e-3 },
            "thermal": { "r_th": 15.0 }
        });
        // Resistive switches have no thermal model: the inductor uses t_ambient's default 25 °C.
        let r = call("periodic_steady_state", &a).unwrap();
        let t = buck_template(
            TemplateDevice::Resistive { r_on: 0.01 },
            TemplateDevice::Resistive { r_on: 0.008 },
        );
        let o = PeriodicOptions::new(PeriodicMode::Shooting, 1e-7);
        let c = simulate_periodic(&t, &JunctionTemperature::Fixed(25.0), &o).unwrap();
        let ind: jouleon_io::Inductor = serde_json::from_value(a["inductor"].clone()).unwrap();
        let params = jouleon_io::inductor_params(&ind).unwrap();
        let fit = jouleon_library::find_magnetic_material("example-ferrite")
            .unwrap()
            .core_fit_range()
            .unwrap();
        let w = c
            .inductor_losses_coupled("L", &params, 15.0, 25.0, Some(&fit))
            .unwrap();
        let i = &r["inductor"];
        assert_eq!(i["p_core_w"], json!(w.losses.losses.p_core));
        assert_eq!(i["p_winding_w"], json!(w.losses.losses.p_winding));
        assert_eq!(i["t_winding_c"], json!(w.t_winding));
        assert_eq!(i["b_peak_t"], json!(w.losses.b_peak));
        assert_eq!(i["b_max_t"], json!(w.losses.b_max));
        // The core's warnings plus the saturation check against B_sat(T) of the library
        // material at the winding temperature.
        let mut want = w.losses.warnings.clone();
        want.extend(
            jouleon_io::inductor_saturation_warnings(&ind, w.losses.b_max, w.t_winding).unwrap(),
        );
        let details: Vec<Value> = want.iter().map(jouleon_io::loss_warning_json).collect();
        let want: Vec<String> = want.iter().map(jouleon_io::loss_warning_message).collect();
        assert_eq!(i["warnings"], json!(want));
        assert_eq!(i["warning_details"], json!(details));
        // Bad inductor data fails before the simulation; not for the B6 template.
        a["inductor"]["thermal"]["reference"] = json!("heatsink");
        let e = call("periodic_steady_state", &a).unwrap_err();
        assert!(e.contains("ambient"), "{e}");
        a["inductor"] = json!({ "v_e": 1.0 });
        assert!(call("periodic_steady_state", &a)
            .unwrap_err()
            .contains("inductor"));
    }

    #[test]
    fn periodic_buck_passes_core_values_through() {
        let r = call("periodic_steady_state", &buck_args()).unwrap();
        let st = &r["solver_stats"];
        assert!(st["factorizations"].as_u64().unwrap() >= 1);
        assert!(st["linear_solves"].as_u64().unwrap() >= 1);
        assert!(st["matrix_dim"].as_u64().unwrap() > 0);
        let t = buck_template(
            TemplateDevice::Resistive { r_on: 0.01 },
            TemplateDevice::Resistive { r_on: 0.008 },
        );
        let o = PeriodicOptions::new(PeriodicMode::Shooting, 1e-7);
        let c = simulate_periodic(&t, &JunctionTemperature::Fixed(25.0), &o).unwrap();
        let il = c.current_stats("L").unwrap();
        assert_eq!(r["signals"]["i_l"]["avg"], json!(il.avg));
        assert_eq!(r["signals"]["i_l"]["pp"], json!(il.pp()));
        assert_eq!(
            r["signals"]["v_out"]["rms"],
            json!(c.voltage_stats("out").unwrap().rms)
        );
        let ls = c.current_stats("LS").unwrap();
        assert_eq!(r["signals"]["i_ls"]["avg"], json!(-ls.avg));
        assert_eq!(r["signals"]["i_ls"]["max"], json!(-ls.min));
        assert_eq!(r["power"]["p_in_w"], json!(-c.power("V_in").unwrap()));
        assert_eq!(r["power"]["p_out_w"], json!(c.power("R_load").unwrap()));
        assert_eq!(r["losses"]["inductor_w"], json!(c.power("R_L").unwrap()));
        assert_eq!(r["losses"]["esr_w"], json!(c.power("ESR").unwrap()));
        let hs = c.losses.devices[0].losses;
        assert_eq!(
            r["losses"]["high_side"]["conduction_w"],
            json!(hs.conduction)
        );
        assert!(r["losses"]["high_side"]["t_j_c"].is_null());
        assert_eq!(r["period_s"], json!(1e-5));
        assert_eq!(
            r["iterations"]["newton"],
            json!(c.solution.newton_iterations)
        );
        assert_eq!(
            r["circuit_balance"]["residual_w"],
            json!(c.losses.power.residual)
        );
        assert!(r["power"]["energy_residual_w"].as_f64().unwrap().abs() < 1e-3);
        // Per-element loss split of the core (P4-CORE-05), unchanged.
        let el = r["element_losses"].as_array().unwrap();
        assert_eq!(el.len(), c.element_losses.len());
        for (j, e) in el.iter().zip(&c.element_losses) {
            assert_eq!(j["element"], json!(e.element));
            assert_eq!(j["device"], json!(e.device));
            assert_eq!(j["conduction_w"], json!(e.conduction));
            assert_eq!(j["switching_w"], json!(e.switching));
            assert_eq!(j["reverse_recovery_w"], json!(e.reverse_recovery));
        }
    }

    #[test]
    fn periodic_library_parts_couple_t_j_like_the_core() {
        let mut a = buck_args();
        a["high_side"] = json!("example-si-100v");
        a["low_side"] = json!("example-si-100v");
        a["t_ambient"] = json!(40.0);
        a["r_th_case_ambient"] = json!(2.0);
        let r = call("periodic_steady_state", &a).unwrap();
        let s = jouleon_library::find("example-si-100v").unwrap();
        let dev = |p: &MosfetParams| TemplateDevice::Mosfet {
            params: p.clone(),
            body_diode: None,
        };
        let t = buck_template(dev(&s.electrical), dev(&s.electrical));
        let jt = JunctionTemperature::Coupled(TemplateThermal {
            t_ambient: 40.0,
            r_th_ja: vec![s.z_th_jc.r_th() + 2.0; 2],
            options: FixedPointOptions::default(),
        });
        let o = PeriodicOptions::new(PeriodicMode::Shooting, 1e-7);
        let c = simulate_periodic(&t, &jt, &o).unwrap();
        assert_eq!(r["losses"]["high_side"]["t_j_c"], json!(c.t_j[0]));
        assert_eq!(r["losses"]["low_side"]["t_j_c"], json!(c.t_j[1]));
        assert_eq!(
            r["losses"]["high_side"]["switching_w"],
            json!(c.losses.devices[0].losses.switching)
        );
        assert_eq!(r["iterations"]["thermal"], json!(c.thermal_iterations));
        // Fixed T_j instead of the coupling.
        a.as_object_mut().unwrap().remove("r_th_case_ambient");
        a["t_j"] = json!(80.0);
        let r = call("periodic_steady_state", &a).unwrap();
        assert_eq!(r["losses"]["low_side"]["t_j_c"], json!(80.0));
    }

    #[test]
    fn periodic_half_bridge_and_b6_pass_core_values_through() {
        let a = json!({
            "template": "half_bridge", "v_dc": 400.0, "duty": 0.525, "f_sw": 50e3,
            "load": { "to": "midpoint", "r": 0.5, "l": 498.75e-6 },
            "high_side": { "r_on": 0.0 }, "low_side": { "r_on": 0.0 }, "dt_max": 2e-7
        });
        let r = call("periodic_steady_state", &a).unwrap();
        let t = PeriodicTemplate::HalfBridge(HalfBridgeTemplate {
            v_dc: 400.0,
            duty: 0.525,
            f_sw: 50e3,
            t_dead: 0.0,
            r: 0.5,
            l: 498.75e-6,
            v_emf: 0.0,
            high_side: TemplateDevice::Resistive { r_on: 0.0 },
            low_side: TemplateDevice::Resistive { r_on: 0.0 },
        });
        let o = PeriodicOptions::new(PeriodicMode::Shooting, 2e-7);
        let c = simulate_periodic(&t, &JunctionTemperature::Fixed(25.0), &o).unwrap();
        assert_eq!(
            r["signals"]["i_hs"]["rms"],
            json!(c.current_stats("HS").unwrap().rms)
        );
        assert_eq!(
            r["signals"]["i_ls"]["avg"],
            json!(-c.current_stats("LS").unwrap().avg)
        );
        assert_eq!(r["power"]["p_out_w"], json!(c.power("R").unwrap()));
        assert!(r["signals"].get("v_out").is_none());

        let a = json!({
            "template": "b6", "v_dc": 600.0, "m": 0.8, "f_out": 50.0, "f_sw": 1000.0,
            "load": { "r": 2.0, "l": 5e-3 }, "device_id": "example-igbt-1200v",
            "t_ambient": 40.0, "r_th_case_ambient": 0.5, "dt_max": 1e-5
        });
        let r = call("periodic_steady_state", &a).unwrap();
        let rec = jouleon_library::find_igbt("example-igbt-1200v").unwrap();
        let t = PeriodicTemplate::B6(B6Template {
            v_dc: 600.0,
            m: 0.8,
            f_out: 50.0,
            f_sw: 1000.0,
            t_dead: 0.0,
            r: 2.0,
            l: 5e-3,
            angle: 0.0,
            igbt: rec.igbt_params().unwrap(),
            diode: rec.diode_params().unwrap(),
        });
        let mut r_th_ja = vec![rec.igbt.z_th_jc.r_th() + 0.5; 6];
        r_th_ja.extend([rec.diode.z_th_jc.r_th() + 0.5; 6]);
        let jt = JunctionTemperature::Coupled(TemplateThermal {
            t_ambient: 40.0,
            r_th_ja,
            options: FixedPointOptions::default(),
        });
        let o = PeriodicOptions::new(PeriodicMode::Shooting, 1e-5);
        let c = simulate_periodic(&t, &jt, &o).unwrap();
        assert_eq!(r["losses"]["total_w"], json!(c.losses.total()));
        for k in [0, 6] {
            let d = &r["losses"]["devices"][k];
            assert_eq!(d["id"], json!(B6_DEVICE_NAMES[k]));
            assert_eq!(d["t_j_c"], json!(c.t_j[k]));
            assert_eq!(
                d["conduction_w"],
                json!(c.losses.devices[k].losses.conduction)
            );
        }
        assert_eq!(
            r["losses"]["devices"][6]["reverse_recovery_w"],
            json!(c.losses.devices[6].losses.switching)
        );
        assert_eq!(
            r["signals"]["i_a"]["rms"],
            json!(c.current_stats("L_a").unwrap().rms)
        );
    }

    #[test]
    fn periodic_steady_state_rejects_bad_input() {
        let with = |f: &dyn Fn(&mut Value)| {
            let mut a = buck_args();
            f(&mut a);
            call("periodic_steady_state", &a).unwrap_err()
        };
        let cases: Vec<(Mutation, &str)> = vec![
            (
                Box::new(|a| a["template"] = json!("buckboost")),
                "unknown template",
            ),
            (
                Box::new(|a| a["high_side"] = json!("example-si-100v")),
                "both be library parts",
            ),
            (
                Box::new(|a| a["high_side"] = json!("no-such-part")),
                "unknown library MOSFET",
            ),
            (
                Box::new(|a| a["low_side"] = json!(3)),
                "low_side must be a string",
            ),
            (
                Box::new(|a| a["r_th_case_ambient"] = json!(2.0)),
                "need library parts",
            ),
            (
                Box::new(|a| a["load"] = json!({ "r": 1.0, "i": 2.0 })),
                "either r",
            ),
            (Box::new(|a| a["mode"] = json!("magic")), "mode must be"),
            (Box::new(|a| a["duty"] = json!(1.5)), "duty = 1.5"),
            (Box::new(|a| a["dt_max"] = json!(-1.0)), "periodic options"),
            (
                Box::new(|a| {
                    a.as_object_mut().unwrap().remove("c_out");
                }),
                "missing number: c_out",
            ),
            (
                Box::new(|a| {
                    a["high_side"] = json!("example-si-100v");
                    a["low_side"] = json!("example-si-100v");
                }),
                "r_th_case_ambient",
            ),
            (Box::new(|a| a["max_newton"] = json!(-2)), "max_newton"),
        ];
        for (f, want) in cases {
            let e = with(&*f);
            assert!(e.contains(want), "{want:?} not in {e:?}");
        }
        let e = call(
            "periodic_steady_state",
            &json!({ "template": "b6", "v_dc": 600.0, "m": 0.8, "f_out": 50.0, "f_sw": 1000.0,
                     "load": { "r": 2.0, "l": 5e-3 }, "device": { "u_ce0": 1.0 },
                     "r_th_case_ambient": 0.5, "dt_max": 1e-5 }),
        )
        .unwrap_err();
        assert!(e.contains("device"), "{e}");
    }
}
