//! `double_pulse_test` and `switching_edge`: real switching edges (channel, capacitances, body
//! diode, gate resistance, stray inductance) with the detailed transient of `jouleon-core`.
//!
//! Only mapping: [`jouleon_io::detail`] builds the test or the window, the core calculates it.

use jouleon_core::circuit::detailed::{
    DetailedResult, DeviceTrace, DoublePulseResult, EdgeFigures, GateDrive,
};
use jouleon_core::circuit::Control;
use jouleon_io::detail::{
    gate_edges, look_closer, nearest_edge, DetailSettings, DeviceChoice, DoublePulseSetup, GateEdge,
};
use jouleon_io::schematic::Schematic;
use jouleon_io::{simulate_schematic, CircuitAnalysis, CircuitController};
use jouleon_library::{builtin_detailed_mosfets, find_detailed_mosfet, DetailedMosfet};
use serde::Deserialize;
use serde_json::{json, Value};

pub(super) const DOUBLE_PULSE_DESCRIPTION: &str =
    "Double-pulse test of a MOSFET in a half bridge, calculated with a real device model: turn-on \
     and turn-off energy e_on and e_off (J, between the limits of a datasheet measurement), \
     recovery energy e_rec of the other device (J), loop_loss of the ringing after each edge (J), \
     slopes dv_dt (V/s) and di_dt (A/s), peaks v_ds_peak (V) and i_d_peak (A). `loss` is the \
     loss of a period with hard switching (J); use it instead of a sum, because e_off and \
     loop_loss overlap. With zero-voltage switching the turn-off loss is heat + loop_loss of \
     turn_off, not e_off. freewheel.v_gs_peak (V) above the threshold voltage means a parasitic \
     turn-on. The model has no avalanche and no limit of the gate voltage. Pass the notes on. \
     `device` is the id of a \
     built-in part or an object with datasheet values: two points of the transfer \
     characteristic, capacitances, internal gate resistance, R_DS(on), body diode, package. For a \
     real part that is not built in, ask the user for the values or take them from its datasheet \
     with page; never invent them. The result is only as good as l_loop, which comes from the layout. `currents` adds the \
     energies over the load current. `points` adds the waveforms. Units: V, A, Ω, F, H, C, s, °C.";

pub(super) const EDGE_DESCRIPTION: &str =
    "Look closer at one switching edge of a schematic: runs the schematic with ideal switches \
     like schematic_simulate, then a short window around the edge again with real MOSFETs from the \
     currents and voltages of that run. Without t_edge it returns only the last edges of the run; \
     choose one and call again. Result: heat in each chip over the window (J), peak voltage, \
     current and gate voltage, and notes, which you should pass on. `device` as in \
     double_pulse_test; it stands for every MOSFET that `devices` does not name. A bridge drawn \
     without dead time needs t_dead. Drawn diodes stay as drawn, without capacitance \
     and reverse recovery. IGBTs and transformers are not supported here (conducted_emission takes both). `points` adds the \
     waveforms. Units: V, A, Ω, F, H, C, s, °C.";

/// Most points of a waveform in the result (count).
const MAX_POINTS: usize = 200;

/// Most currents of a double-pulse table (count).
const MAX_CURRENTS: usize = 12;

/// Edges listed without `t_edge` (count).
const MAX_EDGES: usize = 20;

const NO_EDGE: &str = "the run has no edge of a MOSFET (with this name)";

pub(super) fn device_schema(what: &str) -> Value {
    let num = |d: &str| json!({ "type": "number", "description": d });
    let ids: Vec<_> = builtin_detailed_mosfets()
        .into_iter()
        .map(|d| d.id)
        .collect();
    json!({
        "description": format!("{what}: id of a built-in part ({}) or an object with datasheet values", ids.join(", ")),
        "anyOf": [
            { "type": "string", "description": "Id of a built-in part" },
            {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Name of the part; example-* only for invented values" },
                    "description": { "type": "string", "description": "Short description" },
                    "v_ds_max": num("Voltage rating in V"),
                    "transfer": {
                        "type": "array", "minItems": 2, "maxItems": 2,
                        "description": "Two points of the transfer characteristic at 25 °C around the load current, both values rising",
                        "items": { "type": "object", "properties": { "v_gs": num("Gate voltage in V"), "i_d": num("Drain current in A") }, "required": ["v_gs", "i_d"] }
                    },
                    "alpha": num("Exponent of the transfer characteristic [1], 1 to 2, default 2"),
                    "v_th_tc": num("Temperature coefficient of the threshold voltage in V/K, default 0"),
                    "mobility_exp": num("Exponent of the fall of the transfer coefficient with temperature [1], default 0"),
                    "lambda": num("Channel-length modulation in 1/V (V^-1), default 0; leave it 0 unless the transfer points were measured at a small V_DS"),
                    "dibl": num("Fall of the threshold voltage per volt of V_DS in V/V, default 0; not in datasheets"),
                    "v_gs_on": num("Gate voltage of R_DS(on) in V"),
                    "r_ds_on_25": num("R_DS(on) at 25 °C in Ω"),
                    "r_ds_on_tc": num("Relative temperature coefficient of R_DS(on) in 1/K (K^-1)"),
                    "capacitances": {
                        "type": "array", "minItems": 1,
                        "description": "Rows of the capacitance figure, V_DS rising; most rows below 50 V, where the curves are steep",
                        "items": { "type": "object", "properties": { "v_ds": num("Voltage in V"), "c_iss": num("Input capacitance in F"), "c_oss": num("Output capacitance in F"), "c_rss": num("Reverse transfer capacitance in F") }, "required": ["v_ds", "c_iss", "c_oss", "c_rss"] }
                    },
                    "r_g_int": num("Internal gate resistance in Ω"),
                    "body": {
                        "type": "object",
                        "description": "Body diode; omit for a GaN HEMT",
                        "properties": {
                            "v_f0": num("Threshold voltage at 25 °C in V"),
                            "v_f0_tc": num("Its temperature coefficient in V/K, default 0"),
                            "r_f": num("Slope resistance at 25 °C in Ω"),
                            "r_f_tc": num("Its relative temperature coefficient in 1/K (K^-1), default 0"),
                            "recovery": {
                                "type": "object",
                                "description": "Recovery test point without the charge of the output capacitance; omit for none",
                                "properties": { "i_f": num("Forward current in A"), "di_dt": num("Slope of the falling current in A/s"), "q_rr": num("Recovery charge in C"), "i_rm": num("Peak recovery current in A") },
                                "required": ["i_f", "di_dt", "q_rr", "i_rm"]
                            }
                        },
                        "required": ["v_f0", "r_f"]
                    },
                    "package": {
                        "type": "object",
                        "description": "Stray inductances of the package; default none",
                        "properties": { "l_d": num("Drain in H"), "l_s": num("Source in H"), "l_g": num("Gate loop in H"), "kelvin_source": { "type": "boolean", "description": "The gate driver has a source terminal of its own" } },
                        "required": ["l_d", "l_s", "l_g", "kelvin_source"]
                    },
                    "source": {
                        "type": "object",
                        "description": "Where the values come from. datasheet needs title, manufacturer, revision, page and extracted_by",
                        "properties": {
                            "kind": { "type": "string", "enum": ["datasheet", "example"], "description": "example only for invented values" },
                            "note": { "type": "string", "description": "example: how the values were chosen" },
                            "title": { "type": "string", "description": "Title of the datasheet" },
                            "manufacturer": { "type": "string", "description": "Manufacturer" },
                            "document_number": { "type": "string", "description": "Document number, if it has one" },
                            "revision": { "type": "string", "description": "Revision or date as printed" },
                            "page": { "type": "string", "description": "Pages, figures or tables of the values" },
                            "url": { "type": "string", "description": "Where the datasheet comes from" },
                            "extracted_by": {
                                "type": "object",
                                "description": "Who read the values: a person (manual, by) or an AI model whose values a person has checked (ai_import, reviewer)",
                                "properties": {
                                    "method": { "type": "string", "enum": ["manual", "ai_import"], "description": "How the values were read" },
                                    "by": { "type": "string", "description": "manual: name of the person" },
                                    "reviewer": { "type": "string", "description": "ai_import: name of the person who checked the values; ask the user, never invent it" }
                                },
                                "required": ["method"]
                            }
                        },
                        "required": ["kind"]
                    }
                },
                "required": ["id", "description", "v_ds_max", "transfer", "v_gs_on", "r_ds_on_25", "r_ds_on_tc", "capacitances", "r_g_int", "source"]
            }
        ]
    })
}

pub(super) fn drive_schema() -> Value {
    json!({
        "type": "object",
        "description": "Gate drive of every MOSFET",
        "properties": {
            "v_on": { "type": "number", "description": "Driver voltage of the on state in V" },
            "v_off": { "type": "number", "description": "Driver voltage of the off state in V, e.g. -4" },
            "r_g_on": { "type": "number", "minimum": 0, "description": "Turn-on gate resistance outside the device in Ω, driver included" },
            "r_g_off": { "type": "number", "minimum": 0, "description": "Turn-off gate resistance outside the device in Ω, driver included" },
            "t_edge": { "type": "number", "exclusiveMinimum": 0, "description": "Rise and fall time of the driver voltage in s", "default": 5e-9 }
        },
        "required": ["v_on", "v_off", "r_g_on", "r_g_off"]
    })
}

fn points_schema() -> Value {
    json!({ "type": "integer", "minimum": 0, "maximum": MAX_POINTS, "default": 0, "description": "Points per waveform v_ds (V), i_d (A) and v_gs (V), equally spaced in time [1]; peaks can lie between them" })
}

pub(super) fn double_pulse_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "device": device_schema("Tested MOSFET"),
            "freewheel": { "type": ["string", "object"], "description": "MOSFET that carries the current meanwhile, id or object as device; default the same as device" },
            "v_bus": { "type": "number", "exclusiveMinimum": 0, "description": "Bus voltage in V" },
            "i_load": { "type": "number", "exclusiveMinimum": 0, "description": "Load current in A" },
            "t_j": { "type": "number", "description": "Junction temperature of both devices in °C", "default": 25 },
            "drive": drive_schema(),
            "l_loop": { "type": "number", "exclusiveMinimum": 0, "description": "Stray inductance of the commutation loop without the packages in H" },
            "r_loop": { "type": "number", "minimum": 0, "description": "Resistance of the commutation loop in Ω", "default": 0 },
            "c_load": { "type": "number", "minimum": 0, "description": "Parallel capacitance of the load inductor in F", "default": 0 },
            "currents": { "type": "array", "maxItems": MAX_CURRENTS, "items": { "type": "number", "exclusiveMinimum": 0, "description": "Load current in A" }, "description": "Load currents in A for a table of the energies; omit for none" },
            "points": points_schema()
        },
        "required": ["device", "v_bus", "i_load", "drive", "l_loop"]
    })
}

pub(super) fn edge_schema(simulate: &Value) -> Value {
    let p = |k: &str| simulate["properties"][k].clone();
    json!({
        "type": "object",
        "properties": {
            "schematic": p("schematic"),
            "t_stop": p("t_stop"),
            "dt_max": p("dt_max"),
            "controller": p("controller"),
            "t_edge": { "type": "number", "description": "Time of the edge in s; the closest edge is taken. Omit to list the last edges" },
            "element": { "type": "string", "description": "Name of the MOSFET whose edge is meant; default any" },
            "t_before": { "type": "number", "exclusiveMinimum": 0, "description": "Window before the edge in s", "default": 150e-9 },
            "t_after": { "type": "number", "exclusiveMinimum": 0, "description": "Window after the edge and t_dead in s", "default": 400e-9 },
            "t_dead": { "type": "number", "minimum": 0, "description": "Extra delay of every turn-on in s, for a bridge drawn without dead time", "default": 0 },
            "t_j": { "type": "number", "description": "Junction temperature of all devices in °C", "default": 25 },
            "l_stray": { "type": "number", "minimum": 0, "description": "Stray inductance in the drain lead of every MOSFET in H: half of the commutation loop of a half bridge, all of it for a MOSFET with a drawn diode", "default": 0 },
            "drive": drive_schema(),
            "device": device_schema("Every MOSFET that devices does not name"),
            "devices": {
                "type": "array",
                "description": "MOSFETs with values of their own",
                "items": { "type": "object", "properties": { "element": { "type": "string", "description": "Name in the schematic" }, "device": { "type": ["string", "object"], "description": "Id or object as device" } }, "required": ["element", "device"] }
            },
            "points": points_schema()
        },
        "required": ["schematic", "t_stop", "dt_max"]
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Drive {
    v_on: f64,
    v_off: f64,
    r_g_on: f64,
    r_g_off: f64,
    #[serde(default = "five_ns")]
    t_edge: f64,
}

fn five_ns() -> f64 {
    5e-9
}

impl From<Drive> for GateDrive {
    fn from(d: Drive) -> Self {
        Self {
            v_on: d.v_on,
            v_off: d.v_off,
            r_g_on: d.r_g_on,
            r_g_off: d.r_g_off,
            t_edge: d.t_edge,
        }
    }
}

/// Error for a key of `v` that `schema` does not have.
pub(super) fn known_keys(path: &str, v: &Value, schema: &Value) -> Result<(), String> {
    match v {
        Value::Object(o) => {
            let known = &schema["properties"];
            for (k, v) in o {
                let s = known.get(k).ok_or_else(|| {
                    let names: Vec<_> = known
                        .as_object()
                        .into_iter()
                        .flatten()
                        .map(|(k, _)| k.as_str())
                        .collect();
                    format!("{path}: unknown key \"{k}\"; known: {}", names.join(", "))
                })?;
                known_keys(&format!("{path}.{k}"), v, s)?;
            }
            Ok(())
        }
        Value::Array(a) => a
            .iter()
            .try_for_each(|v| known_keys(path, v, &schema["items"])),
        _ => Ok(()),
    }
}

/// A device argument: the id of a built-in part or the record itself.
pub(super) fn device(name: &str, v: &Value) -> Result<DetailedMosfet, String> {
    match v {
        Value::String(id) => find_detailed_mosfet(id).ok_or_else(|| {
            format!("{name}: no built-in detailed MOSFET \"{id}\"; give its datasheet values")
        }),
        Value::Object(_) => {
            // A misspelt key would silently give a device without, e.g., a body diode.
            known_keys(name, v, &device_schema("")["anyOf"][1])?;
            DetailedMosfet::deserialize(v).map_err(|e| format!("{name}: {e}"))
        }
        _ => Err(format!("{name} must be an id or an object")),
    }
}

fn points_of(n: Option<usize>) -> Result<usize, String> {
    match n.unwrap_or(0) {
        1 => Err("points must be 0 or at least 2".into()),
        n if n > MAX_POINTS => Err(format!("points must be at most {MAX_POINTS}")),
        n => Ok(n),
    }
}

/// `n` equally spaced points of the waveforms of `devices`; `None` for 0.
fn waveforms(r: &DetailedResult, n: usize) -> Option<Value> {
    let (a, b) = (*r.times.first()?, *r.times.last()?);
    if n == 0 {
        return None;
    }
    let t: Vec<f64> = (0..n)
        .map(|k| a + (b - a) * k as f64 / (n - 1) as f64)
        .collect();
    let at = |y: &[f64]| t.iter().map(|&t| r.value_at(y, t)).collect::<Vec<_>>();
    let one =
        |d: &DeviceTrace| json!({ "v_ds": at(&d.v_ds), "i_d": at(&d.i_d), "v_gs": at(&d.v_gs) });
    let devices: serde_json::Map<_, _> =
        r.devices.iter().map(|d| (d.name.clone(), one(d))).collect();
    Some(json!({ "t": t, "devices": devices }))
}

fn figures(f: &EdgeFigures) -> Value {
    json!({
        "energy": f.energy,
        "loop_loss": f.loop_loss,
        "heat": f.heat,
        "dv_dt": f.dv_dt,
        "di_dt": f.di_dt,
        "v_ds_peak": f.v_ds_peak,
        "i_d_peak": f.i_d_peak,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PulseArgs {
    device: Value,
    freewheel: Option<Value>,
    v_bus: f64,
    i_load: f64,
    #[serde(default = "room")]
    t_j: f64,
    drive: Drive,
    l_loop: f64,
    #[serde(default)]
    r_loop: f64,
    #[serde(default)]
    c_load: f64,
    #[serde(default)]
    currents: Vec<f64>,
    points: Option<usize>,
}

/// What a reader must know about the devices among `used`: invented values of an example, the
/// description of a real built-in part, which says where its record does not hold, and that a
/// device of the caller with the name of a built-in part has other values.
pub(super) fn device_notes<'a>(used: impl Iterator<Item = &'a DetailedMosfet>) -> Vec<String> {
    let mut notes = vec![];
    for d in used {
        let note = if d.source.is_example() {
            format!(
                "{}: generic example with invented values, not a real part",
                d.id
            )
        } else {
            match find_detailed_mosfet(&d.id) {
                Some(builtin) if builtin == *d => format!("{}: {}", d.id, d.description),
                Some(_) => format!(
                    "{}: values given here, not those of the built-in part",
                    d.id
                ),
                None => continue,
            }
        };
        if !notes.contains(&note) {
            notes.push(note);
        }
    }
    notes
}

pub(super) fn room() -> f64 {
    25.0
}

/// `double_pulse_test`: `{turn_on, turn_off, e_rec, loss, freewheel, table, notes, waveforms, units}`.
pub(super) fn double_pulse_test(args: &Value) -> Result<Value, String> {
    let a = PulseArgs::deserialize(args).map_err(|e| e.to_string())?;
    let points = points_of(a.points)?;
    if a.currents.len() > MAX_CURRENTS {
        return Err(format!("currents: at most {MAX_CURRENTS} values"));
    }
    let setup = DoublePulseSetup {
        v_bus: a.v_bus,
        i_load: a.i_load,
        t_j: a.t_j,
        device: device("device", &a.device)?,
        freewheel: a
            .freewheel
            .as_ref()
            .filter(|v| !v.is_null())
            .map(|v| device("freewheel", v))
            .transpose()?,
        drive: a.drive.into(),
        l_loop: a.l_loop,
        r_loop: a.r_loop,
        c_load: a.c_load,
    };
    let run = |i_load: f64| -> Result<DoublePulseResult, String> {
        let s = DoublePulseSetup {
            i_load,
            ..setup.clone()
        };
        s.run().map_err(|e| e.to_string())
    };
    let r = run(setup.i_load)?;
    let mut table = Vec::with_capacity(a.currents.len());
    for &i in &a.currents {
        let r = run(i).map_err(|e| format!("{e} (at {i} A)"))?;
        table.push(json!({
            "i": i, "e_on": r.on.energy, "e_off": r.off.energy, "e_rec": r.e_rec,
            "loop_loss": r.on.loop_loss + r.off.loop_loss, "loss": r.loss(),
        }));
    }
    let mut notes = vec![
        "calculated from the datasheet values and stray inductances given, not measured".to_owned(),
    ];
    notes.extend(device_notes(
        [&setup.device].into_iter().chain(&setup.freewheel),
    ));
    notes.extend(setup.notes(&r).map_err(|e| e.to_string())?);
    let mut out = json!({
        "device": setup.device.id,
        "turn_on": figures(&r.on),
        "turn_off": figures(&r.off),
        "e_rec": r.e_rec,
        "loss": r.loss(),
        "freewheel": { "v_ds_peak": r.freewheel_v_peak, "v_gs_peak": r.freewheel_v_gs_peak },
        "notes": notes,
        "units": {
            "energy, loop_loss, heat, e_on, e_off, e_rec, loss": "J", "dv_dt": "V/s", "di_dt": "A/s",
            "v_ds_peak, v_gs_peak, v_ds, v_gs": "V", "i_d_peak, i_d, i": "A", "t": "s, 0 = gate command",
        },
    });
    if !table.is_empty() {
        out["table"] = json!(table);
    }
    if points > 0 {
        out["waveforms"] = json!({
            "turn_on": waveforms(&r.turn_on, points),
            "turn_off": waveforms(&r.turn_off, points),
        });
    }
    Ok(out)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Choice {
    element: String,
    device: Value,
}

impl Choice {
    /// The device of one MOSFET.
    pub(super) fn device(&self) -> Result<DeviceChoice, String> {
        Ok(DeviceChoice {
            element: self.element.clone(),
            device: device("devices", &self.device)?,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EdgeArgs {
    schematic: Value,
    t_stop: f64,
    dt_max: f64,
    controller: Option<CircuitController>,
    t_edge: Option<f64>,
    element: Option<String>,
    t_before: Option<f64>,
    t_after: Option<f64>,
    #[serde(default)]
    t_dead: f64,
    #[serde(default = "room")]
    t_j: f64,
    #[serde(default)]
    l_stray: f64,
    drive: Option<Drive>,
    device: Option<Value>,
    #[serde(default)]
    devices: Vec<Choice>,
    points: Option<usize>,
}

fn edge_json(e: &GateEdge) -> Value {
    json!({ "t": e.t, "element": e.element, "on": e.on, "current": e.current })
}

/// `switching_edge`: the last edges of the run, or `{edge, devices, notes, waveforms, units}` of
/// the edge closest to `t_edge`.
pub(super) fn switching_edge(args: &Value) -> Result<Value, String> {
    let a = EdgeArgs::deserialize(args).map_err(|e| e.to_string())?;
    let points = points_of(a.points)?;
    let schematic = Schematic::from_json(&a.schematic.to_string()).map_err(|e| e.to_string())?;
    let analysis = CircuitAnalysis {
        t_stop: a.t_stop,
        h_max: a.dt_max,
        controller: a.controller,
        ..CircuitAnalysis::default()
    };
    let run = simulate_schematic(&schematic, &analysis, &mut |_| Control::Continue)
        .map_err(|e| e.to_string())?;
    let (circuit, ideal) = (&run.netlist.circuit, &run.waveforms);
    let edges = gate_edges(circuit, ideal);
    let Some(t) = a.t_edge else {
        let of = |e: &&GateEdge| a.element.as_ref().is_none_or(|n| e.element == *n);
        let mine: Vec<_> = edges.iter().filter(of).collect();
        if mine.is_empty() {
            return Err(NO_EDGE.into());
        }
        let last = &mine[mine.len().saturating_sub(MAX_EDGES)..];
        return Ok(json!({
            "edges": last.iter().map(|e| edge_json(e)).collect::<Vec<_>>(),
            "edges_in_run": mine.len(),
            "notes": ["choose an edge and call again with t_edge, drive and device"],
            "units": { "t": "s", "current": "A" },
        }));
    };
    let edge = nearest_edge(&edges, t, a.element.as_deref()).ok_or(NO_EDGE)?;
    let d = DetailSettings {
        t_edge: edge.t,
        t_before: a.t_before.unwrap_or(150e-9),
        t_after: a.t_after.unwrap_or(400e-9),
        t_dead: a.t_dead,
        t_j: a.t_j,
        l_stray: a.l_stray,
        drive: a.drive.ok_or("missing object: drive")?.into(),
        device: device("device", a.device.as_ref().ok_or("missing: device")?)?,
        devices: a
            .devices
            .iter()
            .map(Choice::device)
            .collect::<Result<_, String>>()?,
    };
    let v =
        look_closer(circuit, ideal, &d, &mut |_| Control::Continue).map_err(|e| e.to_string())?;
    let mut notes = v.notes;
    notes.extend(device_notes(
        [&d.device]
            .into_iter()
            .chain(d.devices.iter().map(|c| &c.device)),
    ));
    let mut out = json!({
        "edge": edge_json(edge),
        "window": { "t_start": v.window.t_start, "t_stop": v.window.t_stop },
        "devices": v.devices,
        "notes": notes,
        "units": {
            "heat": "J over the window", "v_ds_peak, v_gs_peak, v_ds_max, v_ds, v_gs": "V",
            "current, i_d_peak, i_d": "A", "t, t_start, t_stop": "s",
        },
    });
    if let Some(w) = waveforms(&v.result, points) {
        out["waveforms"] = w;
    }
    Ok(out)
}
