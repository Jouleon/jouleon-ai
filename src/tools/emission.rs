//! `conducted_emission`: disturbance voltage of a drawn circuit at an artificial network (LISN),
//! compared with limits. The arguments of the case are also those of the filter tools
//! ([`super::emc_filter`]).
//!
//! Only mapping: [`jouleon_io::emc`] builds the circuit, the core calculates the spectrum.

use std::collections::BTreeMap;

use jouleon_core::emc::{ArtificialNetwork, DetectorKind, LimitLine, LimitPoint, Trace};
use jouleon_io::emc::{
    analyse_emission, has_network, insert_network, EmcSettings, EmissionAnalysis, EmissionContext,
    EmissionEdges, EmissionNote, IgbtChoice,
};
use jouleon_io::schematic::{set_parasitic_parameter, Schematic};
use jouleon_io::{PassivePart, ProjectDocument, Study, ThermalSetup};
use jouleon_library::{
    builtin_detailed_igbts, builtin_emission_limits, find_detailed_igbt, DetailedIgbt,
    EmissionLimit,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::cancel;
use super::edge::{
    device, device_notes, device_schema, drive_schema, known_keys, room, Choice, Drive,
};

pub(super) const DESCRIPTION: &str =
    "Conducted emission (EMC): disturbance voltage of a drawn converter at an artificial network \
     (LISN) from 150 kHz to 30 MHz in dBµV, with common and differential mode, and the distance to \
     limit lines. Give schematic, or project (an own circuit with its EMC settings). If the \
     schematic has no artificial network, `network` puts one between the supply (DC, or the mains) and the rest; \
     its reference is the net PE. `parasitics` gives what decides the result above 1 MHz: ESR and \
     ESL of the capacitors, winding capacitance of the inductors, capacitance of the \
     semiconductors to the heat sink and between the windings of a transformer (main paths of the \
     common mode). Ask the user for these values \
     or estimate them openly; never present invented values as data of a part. Without `drive` and \
     `device` (MOSFETs) or `igbt` the switches are ideal and ESL does not act: from some MHz on the levels can be far too \
     high or far too low, so use real edges for a filter or a margin there. The result \
     lists the smallest margins (limit - level, negative = above the limit), the highest lines of \
     the spectrum, with real edges the losses of the devices, and notes on what is missing; pass the \
     notes on. Above a limit: emc_filter_design designs a filter, emc_trade_off compares gate \
     resistances and switching frequencies. It is a calculation of one \
     periodic operating point, not a measurement: never say that a limit is met or a test passed. \
     Circuits with sine PWM or at the mains (inverter, PFC) and switching below 20 kHz are read with a \
     model of the CISPR 16 receiver: the lines are then peak readings and also have quasi_peak and average, and margins use the reading of the detector of the limit. Such a run covers a whole period \
     of the lowest frequency: seconds with ideal switches, many minutes with real edges, so start with \
     ideal ones. Units: V, A, Ω, F, H, s, Hz, °C, dBµV.";

/// Most lines of the spectrum in the result (count).
const MAX_LINES: usize = 100;

/// Most limits in one call (count).
const MAX_LIMITS: usize = 8;

fn default_lines() -> usize {
    20
}

/// Schema of an IGBT argument.
fn igbt_schema(what: &str) -> Value {
    let num = |d: &str| json!({ "type": "number", "description": d });
    let ids: Vec<_> = builtin_detailed_igbts().into_iter().map(|d| d.id).collect();
    // Diode, package and source are those of a MOSFET.
    let mos = &device_schema("")["anyOf"][1]["properties"];
    json!({
        "description": format!("{what}: id of a built-in part ({}) or an object with datasheet values", ids.join(", ")),
        "anyOf": [
            { "type": "string", "description": "Id of a built-in part" },
            {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Name of the part; example-* only for invented values" },
                    "description": { "type": "string", "description": "Short description" },
                    "v_ces": num("Voltage rating in V"),
                    "transfer": {
                        "type": "array", "minItems": 2, "maxItems": 2,
                        "description": "Two points of the transfer characteristic at 25 °C around the load current, both values rising",
                        "items": { "type": "object", "properties": { "v_gs": num("Gate-emitter voltage in V"), "i_d": num("Collector current in A") }, "required": ["v_gs", "i_d"] }
                    },
                    "alpha": num("Exponent of the transfer characteristic [1], 1 to 2, default 2"),
                    "v_th_tc": num("Temperature coefficient of the threshold voltage in V/K, default 0"),
                    "mobility_exp": num("Exponent of the fall of the transfer coefficient with temperature [1], default 0"),
                    "v_ge_on": num("Gate voltage of the output characteristic in V"),
                    "v_ce0": num("Threshold voltage of the output characteristic at 25 °C in V"),
                    "v_ce0_tc": num("Its temperature coefficient in V/K, default 0"),
                    "r_ce_25": num("Slope resistance of the output characteristic at 25 °C in Ω"),
                    "r_ce_tc": num("Its relative temperature coefficient in 1/K (K^-1), default 0"),
                    "capacitances": {
                        "type": "array", "minItems": 1,
                        "description": "Rows of the capacitance figure (C_ies, C_oes, C_res), V_CE rising",
                        "items": { "type": "object", "properties": { "v_ds": num("Collector voltage in V"), "c_iss": num("C_ies in F"), "c_oss": num("C_oes in F"), "c_rss": num("C_res in F") }, "required": ["v_ds", "c_iss", "c_oss", "c_rss"] }
                    },
                    "r_g_int": num("Internal gate resistance in Ω"),
                    "tail_fraction": num("Part of the current that flows on as tail current [1], 0 to below 1, from the turn-off waveform"),
                    "tail_tau": num("Time constant of the tail current in s"),
                    "diode": mos["body"],
                    "package": mos["package"],
                    "source": mos["source"]
                },
                "required": ["id", "description", "v_ces", "transfer", "v_ge_on", "v_ce0", "r_ce_25", "capacitances", "r_g_int", "tail_fraction", "tail_tau", "source"]
            }
        ]
    })
}

/// An IGBT argument: the id of a built-in part or the record itself.
fn igbt(name: &str, v: &Value) -> Result<DetailedIgbt, String> {
    match v {
        Value::String(id) => find_detailed_igbt(id).ok_or_else(|| {
            format!("{name}: no built-in detailed IGBT \"{id}\"; give its datasheet values")
        }),
        Value::Object(_) => {
            known_keys(name, v, &igbt_schema("")["anyOf"][1])?;
            DetailedIgbt::deserialize(v).map_err(|e| format!("{name}: {e}"))
        }
        _ => Err(format!("{name} must be an id or an object")),
    }
}

/// The properties `more` of a tool and those of its case: circuit, network, parasitics, limits,
/// edges.
pub(super) fn case_schema(schematic: &Value, project: Value, more: Value) -> Value {
    let num = |d: &str| json!({ "type": "number", "exclusiveMinimum": 0, "description": d });
    let line = |d: &str| {
        json!({
            "type": "array", "minItems": 2, "description": d,
            "items": { "type": "object", "properties": {
                "f": num("Frequency in Hz"),
                "level": { "type": "number", "description": "Limit in dBµV" }
            }, "required": ["f", "level"] }
        })
    };
    let ids: Vec<_> = builtin_emission_limits()
        .into_iter()
        .map(|l| l.id)
        .collect();
    let mut schema = json!({
        "type": "object",
        "properties": {
            "schematic": schematic,
            "project": project,
            "network": {
                "type": "object",
                "description": "Artificial network to insert if the schematic has none; {} for 50 µH",
                "properties": {
                    "source": { "type": "string", "description": "Name of the DC or sine voltage source that is the supply; default the only one" },
                    "l": num("Inductance per line in H: 5e-5 (mains, industry) or 5e-6 (vehicle); default 5e-5"),
                    "c_supply": num("Capacitor at the supply side in F, default 1e-6"),
                    "c_couple": num("Coupling capacitor to the receiver in F, default 1e-7"),
                    "r_measure": num("Input resistance of the receiver in Ω, default 50"),
                    "r_bleed": num("Discharge resistor in Ω, default 1e6")
                }
            },
            "parasitics": {
                "type": "object",
                "description": "Parasitics by part name, e.g. {\"C1\": {\"esr\": 0.005, \"esl\": 2e-8}, \"L1\": {\"c_par\": 2e-11}, \"Q2\": {\"c_case\": 1e-10}}; they are added to those of the schematic",
                "additionalProperties": {
                    "type": "object",
                    "description": "Parasitics of the part; 0 removes one",
                    "properties": {
                        "esr": { "type": "number", "minimum": 0, "description": "Capacitor: series resistance in Ω" },
                        "esl": { "type": "number", "minimum": 0, "description": "Capacitor: series inductance in H" },
                        "c_par": { "type": "number", "minimum": 0, "description": "Inductor, common-mode choke: winding capacitance in F" },
                        "r_par": { "type": "number", "minimum": 0, "description": "Inductor: parallel loss resistance in Ω; it damps the resonance with c_par" },
                        "c_winding": { "type": "number", "minimum": 0, "description": "Transformer: capacitance from winding 1 to every other winding in F" },
                        "c_case": { "type": "number", "minimum": 0, "description": "Switch, diode, MOSFET, IGBT: capacitance from drain, collector or cathode to the heat sink in F; the heat sink is taken as connected to the reference" }
                    }
                }
            },
            "limits": {
                "type": "array", "maxItems": MAX_LIMITS,
                "items": { "type": "string", "enum": ids, "description": "Id of a built-in limit" },
                "description": "Built-in limits to compare with; which one applies is a question for the user"
            },
            "own_limits": {
                "type": "array", "maxItems": MAX_LIMITS,
                "description": "Limits given by the user, e.g. of a vehicle standard; never from memory",
                "items": { "type": "object", "properties": {
                    "name": { "type": "string", "description": "Name of the limit" },
                    "quasi_peak": line("Quasi-peak limit; straight lines over log f, two points at one frequency are a step"),
                    "average": line("Average limit")
                }, "required": ["name"] }
            },
            "passives": {
                "type": "array",
                "description": "Losses of passive parts, one entry per part; default those of the project",
                "items": { "type": "object", "properties": {
                    "symbol": { "type": "string", "description": "Name in the schematic" },
                    "type": { "type": "string", "enum": ["choke", "capacitor", "inductor"], "description": "Kind of the part; inductor needs v_e, a_e, turns, core, winding and thermal, as study.inductor of the project file" },
                    "r_th": { "type": "number", "minimum": 0, "description": "choke, capacitor: thermal resistance to the ambient in K/W" },
                    "esr": { "type": "number", "minimum": 0, "description": "capacitor: series resistance in Ω at the ripple frequency" },
                    "winding": { "type": "object", "description": "choke: resistance of each winding, default that of the symbol; inductor: its winding. {r_dc_20 in Ω, alpha_t in 1/K, ac_factor {type: none | table {frequencies in Hz, factors} | dowell {layers, thickness in m, porosity, rho_20 in Ω·m}}}" },
                    "v_e": { "type": "number", "minimum": 0, "description": "inductor: core volume in m³" },
                    "a_e": { "type": "number", "exclusiveMinimum": 0, "description": "inductor: core cross-section in m²" },
                    "turns": { "type": "integer", "minimum": 1, "description": "inductor: number of turns (count)" },
                    "core": { "type": "object", "description": "inductor: {type: steinmetz, k in W/m³, alpha, beta} or {type: library, material}" },
                    "thermal": { "type": "object", "description": "inductor: {r_th to the ambient in K/W}" }
                }, "required": ["symbol", "type"] }
            },
            "drive": drive_schema(),
            "device": device_schema("Every MOSFET that devices does not name; with drive: real switching edges"),
            "devices": {
                "type": "array",
                "description": "MOSFETs with values of their own",
                "items": { "type": "object", "properties": { "element": { "type": "string", "description": "Name in the schematic" }, "device": { "type": ["string", "object"], "description": "Id or object as device" } }, "required": ["element", "device"] }
            },
            "igbt": igbt_schema("Every IGBT that igbts does not name; with drive: real switching edges"),
            "igbts": {
                "type": "array",
                "description": "IGBTs with values of their own",
                "items": { "type": "object", "properties": { "element": { "type": "string", "description": "Name in the schematic" }, "device": { "type": ["string", "object"], "description": "Id or object as igbt" } }, "required": ["element", "device"] }
            },
            "r_th": { "type": "number", "minimum": 0, "description": "Thermal resistance from the junction of each device to the ambient in K/W; with real edges t_j then follows from the losses" },
            "t_ambient": { "type": "number", "description": "Ambient temperature in °C; default that of the project, else 25" },
            "t_dead": { "type": "number", "minimum": 0, "description": "Extra delay of every turn-on in s, for a bridge drawn without dead time; with real edges", "default": 0 },
            "t_j": { "type": "number", "description": "Junction temperature of all devices in °C; with real edges", "default": 25 },
            "l_stray": { "type": "number", "minimum": 0, "description": "Stray inductance in the drain lead of every MOSFET in H, half of the commutation loop of a half bridge; with real edges", "default": 0 },
            "settle_periods": { "type": "integer", "minimum": 1, "maximum": EmcSettings::MAX_SETTLE_PERIODS, "description": "Periods calculated before the evaluated one (count)", "default": 2 },
        }
    });
    if let (Some(p), Value::Object(more)) = (schema["properties"].as_object_mut(), more) {
        p.extend(more);
    }
    schema
}

pub(super) fn input_schema(schematic: &Value, project: Value) -> Value {
    case_schema(
        schematic,
        project,
        json!({
            "max_lines": { "type": "integer", "minimum": 0, "maximum": MAX_LINES, "description": "Lines of the spectrum in the result (count): the highest one of equal parts of the logarithmic frequency axis", "default": default_lines() },
            "with_schematic": { "type": "boolean", "description": "Return the schematic with network and parasitics, to save it or pass it on", "default": false }
        }),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NetworkArgs {
    source: Option<String>,
    l: Option<f64>,
    c_supply: Option<f64>,
    c_couple: Option<f64>,
    r_measure: Option<f64>,
    r_bleed: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LimitArgs {
    name: String,
    quasi_peak: Option<Vec<LimitPoint>>,
    average: Option<Vec<LimitPoint>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IgbtArgs {
    element: String,
    device: Value,
}

/// The arguments of [`case_schema`] without those of the tool itself.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseArgs {
    schematic: Option<Value>,
    project: Option<Value>,
    network: Option<NetworkArgs>,
    #[serde(default)]
    parasitics: BTreeMap<String, BTreeMap<String, f64>>,
    limits: Option<Vec<String>>,
    #[serde(default)]
    own_limits: Vec<LimitArgs>,
    passives: Option<Vec<PassivePart>>,
    drive: Option<Drive>,
    device: Option<Value>,
    #[serde(default)]
    devices: Vec<Choice>,
    igbt: Option<Value>,
    #[serde(default)]
    igbts: Vec<IgbtArgs>,
    r_th: Option<f64>,
    t_ambient: Option<f64>,
    t_dead: Option<f64>,
    t_j: Option<f64>,
    l_stray: Option<f64>,
    settle_periods: Option<usize>,
}

/// The arguments of `conducted_emission` itself.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    #[serde(default = "default_lines")]
    max_lines: usize,
    #[serde(default)]
    with_schematic: bool,
}

/// Splits `args` into those with the names `own`, read as `T`, and the others. A null argument is a
/// missing one.
pub(super) fn split<T: serde::de::DeserializeOwned>(
    args: &Value,
    own: &[&str],
) -> Result<(T, Value), String> {
    let (mine, rest): (serde_json::Map<_, _>, serde_json::Map<_, _>) = args
        .as_object()
        .ok_or("the arguments must be an object")?
        .iter()
        .filter(|(_, v)| !v.is_null())
        .map(|(k, v)| (k.clone(), v.clone()))
        .partition(|(k, _)| own.contains(&k.as_str()));
    let mine = serde_json::from_value(Value::Object(mine)).map_err(|e| e.to_string())?;
    Ok((mine, Value::Object(rest)))
}

/// The highest line of each of `n` equal parts of the logarithmic frequency axis; with the readings of
/// a receiver the peak levels, and the higher quasi-peak and average reading of the two lines.
fn highest_lines(r: &EmissionAnalysis, n: usize) -> Vec<Value> {
    let receiver = r.receiver.as_ref();
    let d = &receiver.map_or_else(
        || r.disturbance.clone(),
        |r| r.disturbance(DetectorKind::Peak),
    );
    let detectors = receiver.map(|r| {
        [DetectorKind::QuasiPeak, DetectorKind::Average].map(|kind| {
            let d = r.disturbance(kind);
            let (a, b) = (d.levels(Trace::Line1), d.levels(Trace::Line2));
            a.iter()
                .zip(b)
                .map(|(a, b)| a.max(*b))
                .collect::<Vec<f64>>()
        })
    });
    let (Some(&first), Some(&last)) = (d.f.first(), d.f.last()) else {
        return vec![];
    };
    let levels = [
        Trace::Line1,
        Trace::Line2,
        Trace::Common,
        Trace::Differential,
    ]
    .map(|t| d.levels(t));
    let line = |k: usize| levels[0][k].max(levels[1][k]);
    let part = |f: f64| {
        let x = (f / first).ln() / (last / first).ln().max(f64::MIN_POSITIVE);
        ((x * n as f64) as usize).min(n.saturating_sub(1))
    };
    let mut best: Vec<Option<usize>> = vec![None; n];
    if n > 0 {
        for k in 0..d.f.len() {
            let b = &mut best[part(d.f[k])];
            if b.is_none_or(|j| line(k) > line(j)) {
                *b = Some(k);
            }
        }
    }
    best.into_iter()
        .flatten()
        .map(|k| {
            let mut line = json!({
                "f": d.f[k], "line_1": levels[0][k], "line_2": levels[1][k],
                "common": levels[2][k], "differential": levels[3][k],
            });
            if let Some([quasi_peak, average]) = &detectors {
                line["quasi_peak"] = json!(quasi_peak[k]);
                line["average"] = json!(average[k]);
            }
            line
        })
        .collect()
}

/// Note on a call with both `schematic` and `project`.
pub(super) const PROJECT_IGNORED: &str = "project was ignored, because schematic was given";

/// What the EMC tools calculate.
pub(super) struct Case {
    pub schematic: Schematic,
    pub emc: EmcSettings,
    passives: Vec<PassivePart>,
    t_ambient: f64,
    /// Notes on the case; [`Case::notes_on`] adds those of a result.
    notes: Vec<String>,
}

impl Case {
    /// The circuit of the schematic or the project in `a`, without changes.
    fn circuit(a: &CaseArgs) -> Result<Self, String> {
        let mut case = Self {
            schematic: Schematic::default(),
            emc: EmcSettings::default(),
            passives: vec![],
            t_ambient: room(),
            notes: vec![
                "calculated for one periodic operating point, not measured; it does not show that \
                 a limit is met"
                    .to_owned(),
            ],
        };
        if let Some(s) = &a.schematic {
            if a.project.is_some() {
                case.notes.push(PROJECT_IGNORED.into());
            }
            case.schematic = Schematic::from_json(&s.to_string()).map_err(|e| e.to_string())?;
            return Ok(case);
        }
        let p = a.project.as_ref().ok_or("give schematic or project")?;
        let p = ProjectDocument::from_json(&p.to_string())
            .map_err(|e| e.to_string())?
            .project;
        let (ThermalSetup::PerDevice { t_ambient, .. }
        | ThermalSetup::SharedHeatsink { t_ambient, .. }) = p.thermal;
        let Study::Circuit {
            schematic,
            analysis,
            ..
        } = p.study
        else {
            return Err("the project has no own circuit: give a schematic".into());
        };
        case.t_ambient = t_ambient;
        case.schematic = schematic;
        case.emc = analysis.emc.unwrap_or_default();
        case.passives = analysis.passives;
        if analysis.controller.is_some_and(|c| c.enabled) {
            case.notes.push(EmissionNote::ControllerIgnored.to_string());
        }
        Ok(case)
    }

    /// The case of the arguments `args` of [`case_schema`].
    pub(super) fn new(args: Value) -> Result<Self, String> {
        let a = CaseArgs::deserialize(args).map_err(|e| e.to_string())?;
        if a.own_limits.len() > MAX_LIMITS
            || a.limits.as_ref().is_some_and(|l| l.len() > MAX_LIMITS)
        {
            return Err(format!("at most {MAX_LIMITS} limits"));
        }
        let mut case = Self::circuit(&a)?;
        if let Some(n) = &a.network {
            case.insert(n)?;
        }
        for (part, values) in &a.parasitics {
            let s = case
                .schematic
                .symbols
                .iter_mut()
                .find(|s| s.name == *part)
                .ok_or_else(|| format!("parasitics: the schematic has no part \"{part}\""))?;
            for (key, x) in values {
                set_parasitic_parameter(s, key, *x).map_err(|e| format!("parasitics: {e}"))?;
            }
        }
        if let Some(p) = a.passives {
            case.passives = p;
        }
        case.t_ambient = a.t_ambient.unwrap_or(case.t_ambient);
        let emc = &mut case.emc;
        if let Some(l) = a.limits {
            emc.limits = l;
        }
        for (k, l) in a.own_limits.into_iter().enumerate() {
            let line = |p: Option<Vec<LimitPoint>>| p.map(|points| LimitLine { points });
            emc.own_limits.push(EmissionLimit {
                id: format!("own-{}", k + 1),
                name: l.name,
                quasi_peak: line(l.quasi_peak),
                average: line(l.average),
                network_l: None,
                note: String::new(),
                source: None,
            });
        }
        if let Some(n) = a.settle_periods {
            emc.settle_periods = n;
        }
        let named = !(a.devices.is_empty() && a.igbts.is_empty());
        match (a.drive, a.device.is_some() || a.igbt.is_some()) {
            (Some(drive), true) => {
                emc.edges = Some(EmissionEdges {
                    t_dead: 0.0,
                    t_j: room(),
                    l_stray: 0.0,
                    drive: drive.into(),
                    device: a.device.map(|d| device("device", &d)).transpose()?,
                    devices: a
                        .devices
                        .iter()
                        .map(Choice::device)
                        .collect::<Result<_, String>>()?,
                    igbt: a.igbt.map(|d| igbt("igbt", &d)).transpose()?,
                    igbts: a
                        .igbts
                        .into_iter()
                        .map(|c| {
                            Ok(IgbtChoice {
                                device: igbt("igbts", &c.device)?,
                                element: c.element,
                            })
                        })
                        .collect::<Result<_, String>>()?,
                    r_th: None,
                });
            }
            (None, false) if !named => {}
            _ => return Err("real switching edges need drive and device or igbt".into()),
        }
        match &mut emc.edges {
            Some(e) => {
                e.t_dead = a.t_dead.unwrap_or(e.t_dead);
                e.t_j = a.t_j.unwrap_or(e.t_j);
                e.l_stray = a.l_stray.unwrap_or(e.l_stray);
                e.r_th = a.r_th.or(e.r_th);
            }
            None if a.t_dead.or(a.t_j).or(a.l_stray).or(a.r_th).is_some() => {
                return Err(
                    "t_dead, t_j, l_stray and r_th act with real edges: give drive and device or \
                     igbt"
                        .into(),
                )
            }
            None => {}
        }
        Ok(case)
    }

    /// Puts the artificial network `n` at the supply.
    fn insert(&mut self, n: &NetworkArgs) -> Result<(), String> {
        if has_network(&self.schematic) {
            return Err(
                "the schematic already has an artificial network: leave out network, or change \
                 the values of the symbol"
                    .into(),
            );
        }
        let d = ArtificialNetwork::LINE_50_UH;
        let an = ArtificialNetwork {
            l: n.l.unwrap_or(d.l),
            c_supply: n.c_supply.unwrap_or(d.c_supply),
            c_couple: n.c_couple.unwrap_or(d.c_couple),
            r_measure: n.r_measure.unwrap_or(d.r_measure),
            r_bleed: n.r_bleed.unwrap_or(d.r_bleed),
        };
        let name = insert_network(&mut self.schematic, n.source.as_deref(), an)?;
        self.notes.push(format!(
            "{name} was inserted at the supply; connect capacitors to protective earth with the \
             net label PE"
        ));
        Ok(())
    }

    /// The passive parts and the ambient temperature.
    pub(super) fn context(&self) -> EmissionContext<'_> {
        EmissionContext {
            passives: &self.passives,
            t_ambient: self.t_ambient,
        }
    }

    /// The notes on the case, on `r` and on the devices.
    pub(super) fn notes_on(&self, r: Option<&EmissionAnalysis>) -> Vec<String> {
        let mut notes = self.notes.clone();
        notes.extend(r.iter().flat_map(|r| &r.notes).map(ToString::to_string));
        if let Some(e) = &self.emc.edges {
            notes.extend(device_notes(
                e.device.iter().chain(e.devices.iter().map(|c| &c.device)),
            ));
            for d in e.igbt.iter().chain(e.igbts.iter().map(|c| &c.device)) {
                let note = if d.source.is_example() {
                    format!(
                        "{}: generic example with invented values, not a real part",
                        d.id
                    )
                } else {
                    format!("{}: {}", d.id, d.description)
                };
                if !notes.contains(&note) {
                    notes.push(note);
                }
            }
        }
        notes
    }
}

/// The losses of `r`: devices, passive parts and supply, as far as they are calculated.
pub(super) fn losses(r: &EmissionAnalysis) -> Value {
    json!({
        "devices": r.devices,
        "devices_total": r.device_loss(),
        "passives": r.passives.iter().map(|p| json!({
            "symbol": p.symbol, "p": p.total(), "winding": p.winding, "core": p.core, "esr": p.esr,
            "i_rms": p.i_rms, "t": p.t, "b_max": p.b_max, "b_sat": p.b_sat,
        })).collect::<Vec<_>>(),
        "total": r.total_loss(),
        "supply": r.supply,
        "input_power": r.input_power(),
        "loss_share": r.loss_share(),
    })
}

/// `schematic` as a JSON value.
pub(super) fn schematic_json(schematic: &Schematic) -> Result<Value, String> {
    serde_json::from_str(&schematic.to_json()).map_err(|e| e.to_string())
}

/// `conducted_emission`: `{f_0, lines_in_range, margins, lines, limits, losses,
/// change_from_the_period_before, notes, units}`, with `schematic` if asked for.
pub(super) fn conducted_emission(args: &Value) -> Result<Value, String> {
    let (a, case): (Args, _) = split(args, &["max_lines", "with_schematic"])?;
    if a.max_lines > MAX_LINES {
        return Err(format!("max_lines must be at most {MAX_LINES}"));
    }
    let case = Case::new(case)?;
    let r = analyse_emission(
        &case.schematic,
        &case.emc,
        &case.context(),
        &mut cancel::observer(),
    )
    .map_err(|e| e.to_string())?;
    let mut out = json!({
        "f_0": r.disturbance.f_0,
        "receiver_model": r.receiver.is_some(),
        "lines_in_range": r.disturbance.f.len(),
        "margins": r.margins,
        "lines": highest_lines(&r, a.max_lines),
        "limits": r.limits.iter().map(|l| json!({
            "id": l.id, "name": l.name, "note": l.note, "source": l.source,
        })).collect::<Vec<_>>(),
        "change_from_the_period_before": r.repeat_change,
        "notes": case.notes_on(Some(&r)),
        "units": {
            "f, f_0": "Hz",
            "line_1, line_2, common, differential, quasi_peak, average, level, limit": "dBµV (RMS)",
            "margin, change_from_the_period_before": "dB",
        },
    });
    if !r.devices.is_empty() || !r.passives.is_empty() {
        out["losses"] = losses(&r);
        out["units"]["p, devices_total, total, input_power, winding, core, esr"] = json!("W");
        out["units"]["loss_share"] = json!("1");
        out["units"]["t, t_j"] = json!("°C");
        out["units"]["i_rms"] = json!("A");
        out["units"]["b_max, b_sat"] = json!("T");
        out["units"]["v"] = json!("V");
    }
    if a.with_schematic {
        out["schematic"] = schematic_json(&case.schematic)?;
    }
    Ok(out)
}
