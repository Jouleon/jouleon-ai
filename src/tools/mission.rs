//! `load_profile_simulate`: simulation mode 4 of a project (V20-AI-01), JSON ↔
//! `jouleon_io::evaluate_mission`.
//!
//! Only mapping: the project (and an optional replacement load profile, inline or as CSV) is
//! read by `jouleon-io`, the mission runs in `jouleon-core` (`mission::simulate_mission`), and
//! its result is returned with the time series min/max-decimated for display
//! (`jouleon_core::circuit::waveform::decimate_min_max`) and the rainflow cycles sorted by
//! range. The cycle count per device is the sum of the core's cycle weights (bookkeeping).

use jouleon_core::circuit::waveform::decimate_min_max;
use jouleon_core::mission::{
    rainflow, simulate_mission, Ambient, Interpolation, LoadProfile, MissionOptions, RainflowCycle,
};
use jouleon_core::thermal::{ThermalScheme, ThermalTransient};
use serde_json::{json, Value};

use super::{
    array, cauer_arg, cauer_schema, core_error, foster_arg, foster_schema, num, project_arg,
    project_schema,
};

/// Default number of returned points per time series (count).
const DEFAULT_MAX_POINTS: usize = 400;
/// Largest `max_points` (count).
const MAX_POINTS: usize = 100_000;
/// Default number of returned rainflow cycles per device (count).
const DEFAULT_MAX_CYCLES: usize = 20;
/// Largest `max_cycles` (count).
const MAX_CYCLES: usize = 10_000;

/// Description of `load_profile_simulate`.
pub(super) const DESCRIPTION: &str = "Simulation mode 4 of a Jouleon project (format version \
     8): the junction temperatures over a load profile (drive cycle, mission profile). The \
     profile is the project's load_profile section, or load_profile / load_profile_csv given \
     here (they replace it for this call; the project is not changed). Every channel is a \
     project parameter (load_current A, switching_frequency Hz, input_voltage V, \
     output_voltage V, ripple_current A, modulation_index 1, power_factor 1, \
     ambient_temperature °C, inductance H, sink_resistance K/W, turns 1, air_gap m). Each step \
     evaluates the mode-1 losses at the current junction temperatures and advances a transient \
     thermal network of the project's thermal setup (Foster Z_th,jc as Cauer ladder; shared \
     heat sink with c_sink in J/K). Returns per device (study order) t_j_max_c, t_j_min_c, \
     energy_j (loss energy), cycles_total (rainflow cycle count, half cycles count 0.5), \
     delta_t_j_max_k (largest rainflow range) and the largest cycles {range_k, mean_c, count}; \
     the channels, steps, duration_s and the time series {time_s, t_j_c[device][k], \
     losses_w[device][k], t_ambient_c[k]} min/max-decimated to about max_points points \
     (points_total gives the full count). The buck inductor is not part of mode 4. Units: s, \
     °C, K, W, J.";

/// Input schema of `load_profile_simulate`.
pub(super) fn input_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "project": project_schema(),
            "load_profile": {
                "type": "object",
                "description": "Load profile replacing the project's load_profile for this call (layout of the file section)",
                "properties": {
                    "channels": { "type": "array", "description": "Project parameter per value column, each at most once", "items": { "type": "string", "enum": ["load_current", "switching_frequency", "input_voltage", "output_voltage", "ripple_current", "modulation_index", "power_factor", "ambient_temperature", "inductance", "sink_resistance", "turns", "air_gap"], "description": "Parameter name (unit: see the tool description)" } },
                    "time": { "type": "array", "description": "Sample times in s, strictly increasing, at least 2", "items": { "type": "number", "description": "Time in s" } },
                    "values": { "type": "array", "description": "One row per sample time with one value per channel in the channel's SI unit", "items": { "type": "array", "items": { "type": "number", "description": "Channel value in A, Hz, V, 1, °C, H, K/W or m (the channel's SI unit)" } } },
                    "interpolation": { "type": "string", "enum": ["step", "linear"], "description": "Between rows: step (row i holds until the next time) or linear", "default": "step" },
                    "repeat": { "type": "integer", "description": "Repetitions of the profile (count), >= 1", "default": 1, "minimum": 1 },
                    "h_max": { "type": "number", "description": "Largest time step in s, > 0 (default 0.1 s)" },
                    "c_sink": { "type": "number", "description": "Heat capacity of the shared heat sink in J/K, >= 0 (default 0)" },
                    "record_every": { "type": "integer", "description": "Record every n-th step (count), >= 1", "minimum": 1 }
                },
                "required": ["channels", "time", "values"]
            },
            "load_profile_csv": { "type": "string", "description": "Load profile as CSV text instead of load_profile: header `time [s];load_current [A];…` (`;`-separated, SI unit in brackets), one row per sample time; step interpolation, repeat 1" },
            "max_points": { "type": "integer", "description": "Points per returned time series (count), min/max-decimated; 0 = no time series, else >= 4", "default": DEFAULT_MAX_POINTS, "minimum": 0, "maximum": MAX_POINTS },
            "max_cycles": { "type": "integer", "description": "Largest rainflow cycles returned per device (count)", "default": DEFAULT_MAX_CYCLES, "minimum": 0, "maximum": MAX_CYCLES }
        },
        "required": ["project"]
    })
}

/// Optional count argument `key` in 0..=`max`.
pub(super) fn count(args: &Value, key: &str, default: usize, max: usize) -> Result<usize, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .filter(|&n| n <= max as u64)
            .map(|n| n as usize)
            .ok_or_else(|| format!("{key} must be an integer 0 to {max} (count), got {v}")),
    }
}

/// Union of the min/max-decimated indices of every series in `ys` over `t`, ascending; each
/// series gets an equal share of `max_points` (at least 4).
pub(super) fn decimated_indices(t: &[f64], ys: &[&[f64]], max_points: usize) -> Vec<usize> {
    if max_points == 0 {
        return Vec::new();
    }
    if t.len() <= max_points {
        return (0..t.len()).collect();
    }
    let share = (max_points / ys.len().max(1)).max(4);
    let mut keep: Vec<usize> = ys
        .iter()
        .flat_map(|y| decimate_min_max(t, y, share))
        .collect();
    keep.sort_unstable();
    keep.dedup();
    keep
}

fn cycles_json(cycles: &[RainflowCycle], max_cycles: usize) -> Value {
    let mut sorted: Vec<&RainflowCycle> = cycles.iter().collect();
    sorted.sort_by(|a, b| b.range.total_cmp(&a.range));
    let list: Vec<Value> = sorted
        .iter()
        .take(max_cycles)
        .map(|c| json!({ "range_k": c.range, "mean_c": c.mean, "count": c.count }))
        .collect();
    json!({
        "cycles_total": cycles.iter().map(|c| c.count).sum::<f64>(),
        "delta_t_j_max_k": sorted.first().map(|c| c.range),
        "cycles": list,
    })
}

/// `load_profile_simulate`.
pub(super) fn load_profile_simulate(args: &Value) -> Result<Value, String> {
    let max_points = count(args, "max_points", DEFAULT_MAX_POINTS, MAX_POINTS)?;
    if (1..4).contains(&max_points) {
        return Err(format!(
            "max_points must be 0 (no time series) or >= 4 (count), got {max_points}"
        ));
    }
    let max_cycles = count(args, "max_cycles", DEFAULT_MAX_CYCLES, MAX_CYCLES)?;
    let mut doc = project_arg(args)?;
    match (args.get("load_profile"), args.get("load_profile_csv")) {
        (Some(_), Some(_)) => {
            return Err("give either load_profile or load_profile_csv, not both".into())
        }
        (Some(lp), None) => {
            let lp: jouleon_io::ProjectLoadProfile =
                serde_json::from_value(lp.clone()).map_err(|e| format!("load_profile: {e}"))?;
            lp.validate().map_err(|e| e.to_string())?;
            doc.project.load_profile = Some(lp);
        }
        (None, Some(csv)) => {
            let csv = csv
                .as_str()
                .ok_or("load_profile_csv must be a string (CSV text)")?;
            let lp = jouleon_io::parse_load_profile_csv(csv).map_err(|e| e.to_string())?;
            doc.project.load_profile = Some(lp);
        }
        (None, None) => {}
    }
    let m = jouleon_io::evaluate_mission(&doc).map_err(|e| e.to_string())?;
    let r = &m.result;
    let devices: Vec<Value> = m
        .devices
        .iter()
        .enumerate()
        .map(|(k, part)| {
            let mut d = cycles_json(r.cycles.get(k).map_or(&[], Vec::as_slice), max_cycles);
            d["part"] = json!(part);
            d["t_j_max_c"] = json!(r.t_j_max.get(k));
            d["t_j_min_c"] = json!(r.t_j_min.get(k));
            d["energy_j"] = json!(r.energy.get(k));
            d
        })
        .collect();
    let mut out = json!({
        "devices": devices,
        "channels": r.names,
        "steps": r.steps,
        "duration_s": r.time.last(),
        "points_total": r.time.len(),
    });
    if max_points > 0 {
        let series: Vec<&[f64]> = r.t_j.iter().map(Vec::as_slice).collect();
        let keep = decimated_indices(&r.time, &series, max_points);
        let pick = |y: &[f64]| {
            keep.iter()
                .filter_map(|&i| y.get(i).copied())
                .collect::<Vec<f64>>()
        };
        out["series"] = json!({
            "time_s": pick(&r.time),
            "t_j_c": r.t_j.iter().map(|y| pick(y)).collect::<Vec<_>>(),
            "losses_w": r.losses.iter().map(|y| pick(y)).collect::<Vec<_>>(),
            "t_ambient_c": pick(&r.t_ambient),
        });
    }
    Ok(out)
}

/// Largest number of recorded samples of `simulate_mission` (count); bounds the result size.
const MAX_MISSION_SAMPLES: usize = 200_000;
/// Largest number of time steps of `simulate_mission` (count); bounds the run time.
const MAX_MISSION_STEPS: usize = 10_000_000;
/// Largest number of samples of a `rainflow` series (count).
const MAX_RAINFLOW_SAMPLES: usize = 1_000_000;

/// Description of `simulate_mission`.
pub(super) const SIMULATE_MISSION_DESCRIPTION: &str = "Thermal mission (simulation mode 4) of \
     one heat source with a PRESCRIBED loss profile (no device or loss model; for a Jouleon \
     project use load_profile_simulate). The thermal path is a Foster chain (foster, exact \
     update) or a Cauer ladder (cauer, scheme exponential (exact) | trapezoidal | \
     backward_euler) from junction to ambient; the loss in W is read from the profile channel \
     loss_channel, the ambient from t_ambient (°C) or the channel t_ambient_channel. Every \
     profile segment is split into ceil(dt/h_max) equal steps; losses are held over a step at \
     the value at its midpoint (step profiles exactly). Returns the core result unchanged: \
     names, time (s, sample 0 = initial state at ambient), t_j [source][sample] (°C), losses \
     [source][sample] (W), t_ambient [sample] (°C), node_temperatures [node][sample] (°C, \
     with record_nodes and a Cauer ladder; node 0 = junction), t_j_max, t_j_min (°C), energy \
     (J, ∫P dt), cycles [source][k] {range (K), mean (°C), count (1 or 0.5)} of the rainflow \
     count (ASTM E1049-85) of T_j in counting order, steps; plus units. At most 200000 \
     recorded samples (raise record_every for long missions). Units: s, °C, K, W, J, K/W, J/K.";

/// Input schema of `simulate_mission`.
pub(super) fn simulate_mission_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "foster": foster_schema(),
            "cauer": cauer_schema(),
            "scheme": { "type": "string", "enum": ["exponential", "trapezoidal", "backward_euler"], "description": "cauer: time integration (exponential = exact for piecewise-constant loss)", "default": "exponential" },
            "profile": {
                "type": "object",
                "description": "Loss (and optional ambient) profile",
                "properties": {
                    "channels": { "type": "array", "description": "Channel names, one per value column (e.g. p_w for the loss in W, t_amb_c for an ambient in °C)", "items": { "type": "string", "description": "Channel name" } },
                    "time": { "type": "array", "description": "Sample times in s, finite, strictly increasing, at least 2", "items": { "type": "number", "description": "Time in s" } },
                    "values": { "type": "array", "description": "One row per sample time with one value per channel (loss in W, ambient in °C)", "items": { "type": "array", "items": { "type": "number", "description": "Channel value in W or °C" } } },
                    "interpolation": { "type": "string", "enum": ["step", "linear"], "description": "Between rows: step (row i holds until the next time) or linear", "default": "step" },
                    "repeat": { "type": "integer", "description": "Repetitions of the profile (count), >= 1", "default": 1, "minimum": 1 }
                },
                "required": ["channels", "time", "values"]
            },
            "loss_channel": { "type": "string", "description": "Profile channel with the loss of the heat source in W (default: the first channel)" },
            "t_ambient": { "type": "number", "description": "Constant ambient temperature in °C", "default": 25.0 },
            "t_ambient_channel": { "type": "string", "description": "Profile channel with the ambient temperature in °C (instead of t_ambient)" },
            "h_max": { "type": "number", "description": "Largest time step in s, > 0", "default": 0.1 },
            "record_every": { "type": "integer", "description": "Record every n-th step (count), >= 1; the initial state and the last step are always recorded", "default": 1, "minimum": 1 },
            "record_nodes": { "type": "boolean", "description": "Also record every node temperature of a Cauer ladder", "default": false }
        },
        "required": ["profile"]
    })
}

/// Description of `rainflow`.
pub(super) const RAINFLOW_DESCRIPTION: &str = "Rainflow cycle counting (ASTM E1049-85, \
     §5.4.4, history not repetitive) of a sampled series, e.g. a junction temperature in °C: \
     the reversals are extracted, then every range is counted as a full (count 1) or half \
     (count 0.5) cycle. Returns cycles [{range, mean, count}] in counting order (range in the \
     unit of the series, K for a temperature; mean in the unit of the series, °C), \
     cycles_total (sum of the counts) and reversals (count).";

/// Input schema of `rainflow`.
pub(super) fn rainflow_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "series": { "type": "array", "description": "Samples in time order (finite), e.g. a junction temperature in °C; at most 1000000", "items": { "type": "number", "description": "Sample value in °C for a temperature series (any unit works; ranges and means are in the same unit)" } }
        },
        "required": ["series"]
    })
}

/// `simulate_mission`.
pub(super) fn simulate_mission_tool(args: &Value) -> Result<Value, String> {
    let mut thermal = match (args.get("foster"), args.get("cauer")) {
        (Some(_), Some(_)) => return Err("give either foster or cauer, not both".into()),
        (Some(_), None) => {
            if args.get("scheme").is_some() {
                return Err(
                    "scheme applies to cauer only (a Foster chain is updated exactly)".into(),
                );
            }
            ThermalTransient::foster(&foster_arg(args, "foster")?)
        }
        (None, Some(_)) => {
            let scheme = match args.get("scheme").and_then(Value::as_str) {
                None | Some("exponential") => ThermalScheme::Exponential,
                Some("trapezoidal") => ThermalScheme::Trapezoidal,
                Some("backward_euler") => ThermalScheme::BackwardEuler,
                Some(other) => {
                    return Err(format!(
                        "scheme must be exponential, trapezoidal or backward_euler, got {other:?}"
                    ))
                }
            };
            ThermalTransient::cauer(&cauer_arg(args, "cauer")?, scheme)
        }
        (None, None) => return Err("give the thermal path: foster or cauer".into()),
    }
    .map_err(|e| core_error(e, &[]))?;
    let p = args.get("profile").ok_or("missing object: profile")?;
    let names: Vec<String> = array(p, "channels")
        .map_err(|e| format!("profile: {e}"))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or("profile.channels: every entry must be a string")
        })
        .collect::<Result<_, _>>()?;
    let time: Vec<f64> = serde_json::from_value(p.get("time").cloned().unwrap_or(Value::Null))
        .map_err(|e| format!("profile.time: {e}"))?;
    let values: Vec<Vec<f64>> =
        serde_json::from_value(p.get("values").cloned().unwrap_or(Value::Null))
            .map_err(|e| format!("profile.values: {e}"))?;
    let interpolation = match p.get("interpolation").and_then(Value::as_str) {
        None | Some("step") => Interpolation::Step,
        Some("linear") => Interpolation::Linear,
        Some(other) => {
            return Err(format!(
                "profile.interpolation must be step or linear, got {other:?}"
            ))
        }
    };
    let repeat = count(p, "repeat", 1, usize::MAX).map_err(|e| format!("profile: {e}"))?;
    let profile = LoadProfile::new(names, time, values, interpolation, repeat)
        .map_err(|e| format!("profile: {}", core_error(e, &[])))?;
    let channel = |key: &str| -> Result<Option<usize>, String> {
        match args.get(key) {
            None => Ok(None),
            Some(v) => {
                let name = v
                    .as_str()
                    .ok_or_else(|| format!("{key} must be a channel name"))?;
                profile.channel(name).map(Some).ok_or_else(|| {
                    format!(
                        "{key}: no profile channel \"{name}\" (channels: {})",
                        profile.names.join(", ")
                    )
                })
            }
        }
    };
    let loss = channel("loss_channel")?.unwrap_or(0);
    let t_ambient = match (channel("t_ambient_channel")?, args.get("t_ambient")) {
        (Some(_), Some(_)) => {
            return Err("give either t_ambient or t_ambient_channel, not both".into())
        }
        (Some(c), None) => Ambient::Channel(c),
        (None, _) => Ambient::Constant(num(args, "t_ambient", Some(25.0))?),
    };
    let record_every = count(args, "record_every", 1, MAX_MISSION_STEPS)?.max(1);
    let options = MissionOptions {
        h_max: num(args, "h_max", Some(MissionOptions::default().h_max))?,
        t_ambient,
        record_every,
        record_nodes: args
            .get("record_nodes")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        max_steps: MAX_MISSION_SAMPLES
            .saturating_mul(record_every)
            .min(MAX_MISSION_STEPS),
        ..MissionOptions::default()
    };
    // The loss is passed through from the profile: no loss model here.
    let r = simulate_mission(
        &profile,
        &mut thermal,
        |_, op, _| Ok(vec![op[loss]]),
        &options,
    )
    .map_err(|e| core_error(e, &[]))?;
    let mut out = serde_json::to_value(&r).map_err(|e| format!("result: {e}"))?;
    out["units"] = json!({
        "time": "s", "t_j": "°C", "losses": "W", "t_ambient": "°C", "node_temperatures": "°C",
        "t_j_max": "°C", "t_j_min": "°C", "energy": "J", "range": "K", "mean": "°C",
        "count": "1", "steps": "1"
    });
    Ok(out)
}

/// `rainflow`.
pub(super) fn rainflow_tool(args: &Value) -> Result<Value, String> {
    let series = array(args, "series")?;
    if series.len() > MAX_RAINFLOW_SAMPLES {
        return Err(format!(
            "series: at most {MAX_RAINFLOW_SAMPLES} samples, got {}",
            series.len()
        ));
    }
    let x: Vec<f64> = series
        .iter()
        .map(|v| v.as_f64().ok_or("series: every entry must be a number"))
        .collect::<Result<_, _>>()?;
    let cycles = rainflow(&x).map_err(|e| core_error(e, &[]))?;
    Ok(json!({
        "cycles": cycles,
        "cycles_total": cycles.iter().map(|c| c.count).sum::<f64>(),
        "reversals": jouleon_core::mission::reversals(&x).len(),
    }))
}

#[cfg(test)]
pub(super) mod tests {
    use crate::tools::call;
    use serde_json::{json, Value};

    pub(crate) fn example(name: &str) -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/projects")
            .join(name);
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn step_profile() -> Value {
        json!({ "channels": ["p_w", "t_amb"], "time": [0.0, 1.0, 2.0],
                "values": [[10.0, 30.0], [0.0, 35.0], [0.0, 35.0]] })
    }

    #[test]
    fn simulate_mission_passes_the_core_result_through() {
        use jouleon_core::mission::{simulate_mission, Ambient, LoadProfile, MissionOptions};
        use jouleon_core::thermal::{Cauer, CauerElement, ThermalScheme, ThermalTransient};
        let r = call(
            "simulate_mission",
            &json!({ "cauer": [{ "r_th": 0.5, "c_th": 2.0 }, { "r_th": 1.0, "c_th": 20.0 }],
                     "scheme": "trapezoidal", "profile": step_profile(), "loss_channel": "p_w",
                     "t_ambient_channel": "t_amb", "h_max": 0.1, "record_every": 2,
                     "record_nodes": true }),
        )
        .unwrap();
        let profile: LoadProfile = LoadProfile::new(
            vec!["p_w".into(), "t_amb".into()],
            vec![0.0, 1.0, 2.0],
            vec![vec![10.0, 30.0], vec![0.0, 35.0], vec![0.0, 35.0]],
            jouleon_core::mission::Interpolation::Step,
            1,
        )
        .unwrap();
        let cauer = Cauer::new(vec![
            CauerElement { r: 0.5, c: 2.0 },
            CauerElement { r: 1.0, c: 20.0 },
        ])
        .unwrap();
        let mut th = ThermalTransient::cauer(&cauer, ThermalScheme::Trapezoidal).unwrap();
        let want = simulate_mission(
            &profile,
            &mut th,
            |_, op, _| Ok(vec![op[0]]),
            &MissionOptions {
                h_max: 0.1,
                t_ambient: Ambient::Channel(1),
                record_every: 2,
                record_nodes: true,
                ..MissionOptions::default()
            },
        )
        .unwrap();
        let mut want = serde_json::to_value(&want).unwrap();
        want["units"] = r["units"].clone();
        assert_eq!(r, want);
        assert_eq!(r["node_temperatures"].as_array().unwrap().len(), 2);
        assert_eq!(r["units"]["energy"], json!("J"));
    }

    #[test]
    fn simulate_mission_rejects_bad_input() {
        let err = |a: Value| call("simulate_mission", &a).unwrap_err();
        let foster = json!([{ "r_th": 1.0, "tau": 1.0 }]);
        let e = err(json!({ "profile": step_profile() }));
        assert!(e.contains("foster or cauer"), "{e}");
        let e = err(
            json!({ "foster": foster, "cauer": [{ "r_th": 1.0, "c_th": 1.0 }],
                            "profile": step_profile() }),
        );
        assert!(e.contains("not both"), "{e}");
        let e =
            err(json!({ "foster": foster, "scheme": "trapezoidal", "profile": step_profile() }));
        assert!(e.contains("cauer only"), "{e}");
        let e = err(json!({ "foster": foster }));
        assert!(e.contains("profile"), "{e}");
        let e = err(json!({ "foster": foster, "profile": step_profile(), "loss_channel": "p" }));
        assert!(e.contains("no profile channel"), "{e}");
        let e = err(
            json!({ "foster": foster, "profile": step_profile(), "t_ambient": 25.0,
                            "t_ambient_channel": "t_amb" }),
        );
        assert!(e.contains("not both"), "{e}");
        let mut p = step_profile();
        p["time"] = json!([0.0, 2.0, 1.0]);
        let e = err(json!({ "foster": foster, "profile": p }));
        assert!(e.contains("profile"), "{e}");
        // The recorded samples are bounded: 2 s at 1 µs needs 2e6 steps.
        let e = err(json!({ "foster": foster, "profile": step_profile(), "h_max": 1e-6 }));
        assert!(e.contains("max_steps"), "{e}");
    }

    #[test]
    fn rainflow_passes_the_core_count_through() {
        let x = [0.0, 3.0, 1.0, 4.0, -2.0, 2.0];
        let r = call("rainflow", &json!({ "series": x })).unwrap();
        let want = jouleon_core::mission::rainflow(&x).unwrap();
        assert_eq!(r["cycles"], serde_json::to_value(&want).unwrap());
        assert_eq!(
            r["cycles_total"],
            json!(want.iter().map(|c| c.count).sum::<f64>())
        );
        assert_eq!(
            r["reversals"],
            json!(jouleon_core::mission::reversals(&x).len())
        );
        let e = call("rainflow", &json!({ "series": [1.0, "a"] })).unwrap_err();
        assert!(e.contains("number"), "{e}");
        let e = call("rainflow", &json!({})).unwrap_err();
        assert!(e.contains("series"), "{e}");
    }

    /// A short two-row profile on the drive-cycle project (fast in debug builds).
    fn short_profile() -> Value {
        json!({
            "channels": ["load_current"],
            "time": [0.0, 20.0, 40.0],
            "values": [[10.0], [25.0], [10.0]],
            "h_max": 0.5
        })
    }

    #[test]
    fn mission_passes_the_io_result_through() {
        let project = example("buck-drive-cycle.jouleon");
        let r = call(
            "load_profile_simulate",
            &json!({ "project": project, "load_profile": short_profile(), "max_points": 0 }),
        )
        .unwrap();
        let mut doc = jouleon_io::ProjectDocument::from_json(&project.to_string()).unwrap();
        doc.project.load_profile = Some(serde_json::from_value(short_profile()).unwrap());
        let m = jouleon_io::evaluate_mission(&doc).unwrap();
        assert_eq!(r["devices"][0]["part"], json!(m.devices[0]));
        assert_eq!(r["devices"][0]["t_j_max_c"], json!(m.result.t_j_max[0]));
        assert_eq!(r["devices"][1]["t_j_min_c"], json!(m.result.t_j_min[1]));
        assert_eq!(r["devices"][1]["energy_j"], json!(m.result.energy[1]));
        assert_eq!(r["steps"], json!(m.result.steps));
        assert_eq!(r["points_total"], json!(m.result.time.len()));
        assert_eq!(r["channels"], json!(["load_current"]));
        assert!(r.get("series").is_none());
    }

    #[test]
    fn mission_series_are_decimated_and_keep_the_extremes() {
        let project = example("buck-drive-cycle.jouleon");
        let r = call(
            "load_profile_simulate",
            &json!({ "project": project, "load_profile": short_profile(), "max_points": 20 }),
        )
        .unwrap();
        let s = &r["series"];
        let n = s["time_s"].as_array().unwrap().len();
        assert!((4..=20).contains(&n), "{n}");
        let t_j: Vec<f64> = s["t_j_c"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let max = t_j.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // The min/max decimation keeps the hottest sample.
        assert_eq!(json!(max), r["devices"][0]["t_j_max_c"]);
        assert_eq!(s["losses_w"][1].as_array().unwrap().len(), n);
        assert_eq!(s["t_ambient_c"].as_array().unwrap().len(), n);
    }

    #[test]
    fn mission_reads_a_csv_profile() {
        let project = example("buck-drive-cycle.jouleon");
        let csv = "time [s];load_current [A]\n0;10\n20;25\n40;10\n";
        let a = call(
            "load_profile_simulate",
            &json!({ "project": project, "load_profile_csv": csv, "max_points": 0 }),
        )
        .unwrap();
        let mut p = short_profile();
        p.as_object_mut().unwrap().remove("h_max");
        let b = call(
            "load_profile_simulate",
            &json!({ "project": project, "load_profile": p, "max_points": 0 }),
        )
        .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn mission_rejects_bad_input() {
        let project = example("buck-drive-cycle.jouleon");
        let err = |a: Value| call("load_profile_simulate", &a).unwrap_err();
        let e = err(json!({}));
        assert!(e.contains("project"), "{e}");
        let mut no_profile = project.clone();
        no_profile.as_object_mut().unwrap().remove("load_profile");
        let e = err(json!({ "project": no_profile }));
        assert!(e.contains("load_profile"), "{e}");
        let e = err(
            json!({ "project": project, "load_profile": short_profile(), "load_profile_csv": "x" }),
        );
        assert!(e.contains("not both"), "{e}");
        let e =
            err(json!({ "project": project, "load_profile_csv": "time [s];foo [A]\n0;1\n1;2\n" }));
        assert!(e.contains("foo"), "{e}");
        let mut bad = short_profile();
        bad["channels"] = json!(["modulation_index"]);
        let e = err(json!({ "project": project, "load_profile": bad }));
        assert!(e.contains("modulation_index") || e.contains("B6"), "{e}");
        let e = err(json!({ "project": project, "max_points": 2 }));
        assert!(e.contains("max_points"), "{e}");
    }
}
