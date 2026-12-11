//! `measurement_chain`: a signal through a sensor and a converter (#308 A4). Only mapping:
//! the blocks and every number come from `jouleon_core::measurement`.

use jouleon_core::measurement::{Converter, MeasurementChain, Sensor, UniformSignal};
use serde_json::{json, Value};

use super::{array, num};

/// Most input samples, after resampling.
const MAX_INPUT_SAMPLES: usize = 5_000_000;
/// Most converter samples returned (default 4096).
const MAX_OUTPUT_SAMPLES: usize = 100_000;

/// Description of `measurement_chain`.
pub(super) const DESCRIPTION: &str = "What a controller or data logger sees of a computed \
     signal (e.g. an inductor current from transient_simulate): the signal passes an optional \
     sensor (sensitivity in V per input unit, offset in V, single pole f_bw in Hz, output \
     noise in V rms over its bandwidth, linear input range with clamping, output rails) and a \
     converter (output data rate f_data in Hz, sinc filter of order 0 to 5 with decimation, \
     0 = sample and hold, 3 = the usual delta-sigma sinc3; input range v_min to v_max in V; \
     bits; input-referred noise in V rms). The signal is either uniform (t0, h, x) or given at \
     times t with values x (variable step, linearly resampled to h; default the smallest \
     step, at most 5000000 samples, and with sensor noise at most 1/(8·pi·f_bw)). Noise is \
     drawn from a seeded generator (seed; without seed no noise); with sensor noise the step \
     must be h <= 1/(8·pi·f_bw), else error. A tone at f loses N·(2·pi·f·h)^2/12 of its \
     amplitude in the filter, so keep h << 1/(2·pi·f). Returns the \
     converter samples (times_s, codes 0 to 2^bits - 1, values_v, estimate = (value - \
     offset)/sensitivity in input units; at most max_samples, default 4096, samples_total \
     counts all), the samples are t_start + N·T + k·T (first window inside the signal), and \
     the key figures: lsb_v, lsb_input (LSB in input units), quantization_noise_rms_v \
     (LSB/sqrt 12), noise_rms_v (sensor noise through the sinc plus converter noise), \
     group_delay_s (N·T/2), sensor_noise_bandwidth_hz (pi/2·f_bw), overrange and clipping \
     counts, and for each of frequencies (Hz) the chain response {f_hz, gain (V per input \
     unit), phase_rad, alias_hz (where the tone appears after decimation)}. The sinc is \
     modelled in continuous time; folding at the modulator rate OSR·f_data is not modelled. \
     Units: s, Hz, V, input unit (A for a current).";

/// Input schema of `measurement_chain`.
pub(super) fn input_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "signal": {
                "type": "object",
                "description": "The input signal: uniform (t0 in s, h in s, x) or variable step (t in s strictly increasing, x, optional h in s for the resampling grid)",
                "properties": {
                    "t0": { "type": "number", "description": "Time of the first sample in s (uniform form), default 0" },
                    "h": { "type": "number", "description": "Sample spacing in s (> 0); variable-step form: resampling grid, default the smallest step of t" },
                    "t": { "type": "array", "description": "Sample times in s, strictly increasing (variable-step form)", "items": { "type": "number", "description": "Time in s" } },
                    "x": { "type": "array", "description": "Sample values in the input unit (A for a current, V for a voltage); at least 2", "items": { "type": "number", "description": "Value in A for a current (in V for a voltage; any input unit)" } }
                },
                "required": ["x"]
            },
            "sensor": {
                "type": "object",
                "description": "Sensor; omit when the signal is already the converter input voltage",
                "properties": {
                    "sensitivity": { "type": "number", "description": "Sensitivity S in V per input unit (V/A for a current sensor), non-zero" },
                    "offset": { "type": "number", "description": "Output at zero input in V, default 0" },
                    "f_bw": { "type": "number", "description": "-3 dB bandwidth of the single pole in Hz (> 0)" },
                    "noise_rms": { "type": "number", "description": "Output noise in V rms over the full bandwidth (>= 0), default 0" },
                    "input_range": { "type": "number", "description": "Linear input range in A for a current sensor (in V for a voltage sensor; the unit of x), > 0; |x| beyond is clamped; default unlimited" },
                    "output_rails": { "type": "array", "description": "Output rails [min, max] in V; default unlimited", "items": { "type": "number", "description": "Rail in V" } }
                },
                "required": ["sensitivity", "f_bw"]
            },
            "converter": {
                "type": "object",
                "description": "Analogue-to-digital converter",
                "properties": {
                    "f_data": { "type": "number", "description": "Output data rate in Hz (> 0)" },
                    "sinc_order": { "type": "integer", "minimum": 0, "maximum": 5, "description": "Order N of the sinc filter (count), 0 = sample and hold, default 3" },
                    "v_min": { "type": "number", "description": "Lower end of the input range in V" },
                    "v_max": { "type": "number", "description": "Upper end of the input range in V (> v_min)" },
                    "bits": { "type": "integer", "minimum": 1, "maximum": 32, "description": "Resolution in bits (count)" },
                    "noise_rms": { "type": "number", "description": "Input-referred noise in V rms per sample (>= 0), default 0" }
                },
                "required": ["f_data", "v_min", "v_max", "bits"]
            },
            "seed": { "type": "integer", "minimum": 0, "description": "Seed of the noise generator (count); omit for no noise" },
            "frequencies": { "type": "array", "description": "Frequencies in Hz (>= 0, at most 256) for the chain response table", "items": { "type": "number", "description": "Frequency in Hz" } },
            "max_samples": { "type": "integer", "minimum": 0, "maximum": 100000, "description": "Most converter samples returned (count), default 4096" }
        },
        "required": ["signal", "converter"]
    })
}

fn numbers(args: &Value, key: &str, what: &str) -> Result<Vec<f64>, String> {
    array(args, key)?
        .iter()
        .map(|v| {
            v.as_f64()
                .ok_or_else(|| format!("{key}: every entry must be a number in {what}"))
        })
        .collect()
}

/// The input signal. A variable-step signal is resampled to `h`, by default the smallest
/// step of t, but not finer than the sample limit allows and, with sensor noise, not coarser
/// than the sensor's noise step `noise_step` (s).
fn signal(args: &Value, noise_step: Option<f64>) -> Result<UniformSignal, String> {
    let s = args.get("signal").ok_or("missing object: signal")?;
    let x = numbers(s, "x", "the input unit")?;
    let core = |e: jouleon_core::Error| format!("signal: {e}");
    let out = if s.get("t").is_some() {
        let t = numbers(s, "t", "s")?;
        let h = match s.get("h") {
            Some(_) => num(s, "h", None)?,
            None => {
                let span = match (t.first(), t.last()) {
                    (Some(a), Some(b)) => b - a,
                    _ => 0.0,
                };
                let smallest = t
                    .windows(2)
                    .map(|w| w[1] - w[0])
                    .filter(|d| *d > 0.0)
                    .fold(f64::INFINITY, f64::min);
                let h = smallest.max(span / (MAX_INPUT_SAMPLES - 1) as f64);
                noise_step.map_or(h, |m| h.min(m))
            }
        };
        UniformSignal::resample(&t, &x, h).map_err(core)?
    } else {
        UniformSignal {
            t0: num(s, "t0", Some(0.0))?,
            h: num(s, "h", None).map_err(|e| format!("signal: {e} (or give t)"))?,
            x,
        }
    };
    if out.x.len() > MAX_INPUT_SAMPLES {
        return Err(format!(
            "signal: at most {MAX_INPUT_SAMPLES} samples on the grid h = {} s, got {}; use a \
             larger h or a shorter signal",
            out.h,
            out.x.len()
        ));
    }
    Ok(out)
}

fn sensor(v: &Value) -> Result<Sensor, String> {
    let output_rails = match v.get("output_rails") {
        None => None,
        Some(_) => match numbers(v, "output_rails", "V")?.as_slice() {
            [lo, hi] => Some((*lo, *hi)),
            r => {
                return Err(format!(
                    "sensor.output_rails: [min, max] in V, got {} values",
                    r.len()
                ))
            }
        },
    };
    Ok(Sensor {
        sensitivity: num(v, "sensitivity", None).map_err(|e| format!("sensor: {e}"))?,
        offset: num(v, "offset", Some(0.0))?,
        f_bw: num(v, "f_bw", None).map_err(|e| format!("sensor: {e}"))?,
        noise_rms: num(v, "noise_rms", Some(0.0))?,
        input_range: match v.get("input_range") {
            None => None,
            Some(r) => Some(
                r.as_f64()
                    .ok_or("sensor.input_range: must be a number in input units")?,
            ),
        },
        output_rails,
    })
}

fn count(v: &Value, key: &str, default: Option<u64>) -> Result<u64, String> {
    match v.get(key) {
        None => default.ok_or_else(|| format!("missing integer: {key}")),
        Some(x) => x
            .as_u64()
            .ok_or_else(|| format!("{key}: must be a non-negative integer")),
    }
}

fn converter(v: &Value) -> Result<Converter, String> {
    let small = |key: &str, d: Option<u64>| -> Result<u32, String> {
        let n = count(v, key, d).map_err(|e| format!("converter: {e}"))?;
        u32::try_from(n).map_err(|_| format!("converter.{key}: too large"))
    };
    Ok(Converter {
        f_data: num(v, "f_data", None).map_err(|e| format!("converter: {e}"))?,
        sinc_order: small("sinc_order", Some(3))?,
        v_min: num(v, "v_min", None).map_err(|e| format!("converter: {e}"))?,
        v_max: num(v, "v_max", None).map_err(|e| format!("converter: {e}"))?,
        bits: small("bits", None)?,
        noise_rms: num(v, "noise_rms", Some(0.0))?,
    })
}

/// `measurement_chain`.
pub(super) fn measurement_chain(args: &Value) -> Result<Value, String> {
    let chain = MeasurementChain {
        sensor: args.get("sensor").map(sensor).transpose()?,
        converter: converter(args.get("converter").ok_or("missing object: converter")?)?,
    };
    let seed = args
        .get("seed")
        .map(|_| count(args, "seed", None))
        .transpose()?;
    let noise_step = chain
        .sensor
        .as_ref()
        .filter(|s| seed.is_some() && s.noise_rms > 0.0 && s.f_bw > 0.0)
        .map(Sensor::max_noise_step);
    let input = signal(args, noise_step)?;
    let seed = args
        .get("seed")
        .map(|_| count(args, "seed", None))
        .transpose()?;
    let max_samples = count(args, "max_samples", Some(4096))?;
    if max_samples > MAX_OUTPUT_SAMPLES as u64 {
        return Err(format!(
            "max_samples: at most {MAX_OUTPUT_SAMPLES}, got {max_samples}"
        ));
    }
    let frequencies = match args.get("frequencies") {
        None => Vec::new(),
        Some(_) => numbers(args, "frequencies", "Hz")?,
    };
    if frequencies.len() > 256 {
        return Err(format!(
            "frequencies: at most 256, got {}",
            frequencies.len()
        ));
    }
    if let Some(f) = frequencies.iter().find(|f| !(**f >= 0.0 && f.is_finite())) {
        return Err(format!("frequency {f} Hz: must be finite and >= 0"));
    }
    let r = chain.simulate(&input, seed).map_err(|e| e.to_string())?;
    let c = &r.conversion;
    if c.times.is_empty() {
        return Err(format!(
            "signal: {} s long, shorter than the filter window N·T = {} s; no sample",
            input.t_end() - input.t0,
            chain.converter.sinc_order as f64 / chain.converter.f_data
        ));
    }
    let n = c.times.len().min(max_samples as usize);
    let response: Vec<Value> = frequencies
        .iter()
        .map(|&f| {
            let (re, im) = chain.response(f);
            json!({
                "f_hz": f,
                "gain": re.hypot(im),
                "phase_rad": im.atan2(re),
                "alias_hz": chain.converter.alias(f),
            })
        })
        .collect();
    Ok(json!({
        "samples_total": c.times.len(),
        "times_s": &c.times[..n],
        "codes": &c.codes[..n],
        "values_v": &c.values[..n],
        "estimate": &r.estimate[..n],
        "lsb_v": chain.converter.lsb(),
        "lsb_input": chain.lsb_input(),
        "quantization_noise_rms_v": chain.converter.quantization_noise_rms(),
        "noise_rms_v": chain.noise_rms(),
        "group_delay_s": chain.converter.group_delay(),
        "sensor_noise_bandwidth_hz": chain.sensor.as_ref().map(Sensor::noise_bandwidth),
        "overrange": c.overrange,
        "sensor_input_clipped": r.sensor_input_clipped,
        "sensor_output_clipped": r.sensor_output_clipped,
        "input_samples": input.x.len(),
        "input_h_s": input.h,
        "response": response,
    }))
}

#[cfg(test)]
mod tests {
    use crate::tools::call;
    use serde_json::json;
    use std::f64::consts::{PI, TAU};

    /// The tool passes the core values through: a 1 kHz tone through a 0.1 V/A sensor and a
    /// sinc³ converter, compared with jouleon_core directly.
    #[test]
    fn measurement_chain_passes_core_values_through() {
        let h = 1e-6;
        let x: Vec<f64> = (0..20_001)
            .map(|k| 2.0 * (TAU * 1e3 * k as f64 * h).sin())
            .collect();
        let args = json!({
            "signal": { "h": h, "x": x },
            "sensor": { "sensitivity": 0.1, "f_bw": 20e3, "offset": 0.0 },
            "converter": { "f_data": 10e3, "v_min": -1.2, "v_max": 1.2, "bits": 16 },
            "frequencies": [1e3, 12e3],
            "max_samples": 10
        });
        let r = call("measurement_chain", &args).unwrap();
        let chain = jouleon_core::measurement::MeasurementChain {
            sensor: Some(jouleon_core::measurement::Sensor {
                sensitivity: 0.1,
                offset: 0.0,
                f_bw: 20e3,
                noise_rms: 0.0,
                input_range: None,
                output_rails: None,
            }),
            converter: jouleon_core::measurement::Converter {
                f_data: 10e3,
                sinc_order: 3,
                v_min: -1.2,
                v_max: 1.2,
                bits: 16,
                noise_rms: 0.0,
            },
        };
        let signal = jouleon_core::measurement::UniformSignal { t0: 0.0, h, x };
        let want = chain.simulate(&signal, None).unwrap();
        assert_eq!(r["samples_total"], json!(want.conversion.times.len()));
        assert_eq!(r["codes"], json!(want.conversion.codes[..10]));
        assert_eq!(r["estimate"], json!(want.estimate[..10]));
        assert_eq!(r["lsb_v"], json!(2.4 / 65536.0));
        assert!((r["group_delay_s"].as_f64().unwrap() - 1.5e-4).abs() < 1e-18);
        assert_eq!(r["sensor_noise_bandwidth_hz"], json!(PI / 2.0 * 20e3));
        assert_eq!(r["response"][1]["alias_hz"], json!(2e3));
        let (re, im) = chain.response(1e3);
        assert_eq!(r["response"][0]["gain"], json!(re.hypot(im)));
    }

    /// A variable-step signal is resampled to its smallest step; without a sensor the values
    /// are volts at the converter.
    #[test]
    fn variable_step_signal_is_resampled() {
        let r = call(
            "measurement_chain",
            &json!({
                "signal": { "t": [0.0, 1e-3, 1.5e-3, 4e-3], "x": [0.5, 0.5, 0.5, 0.5] },
                "converter": { "f_data": 1e3, "sinc_order": 0, "v_min": 0.0, "v_max": 1.0, "bits": 10 }
            }),
        )
        .unwrap();
        assert_eq!(r["input_h_s"], json!(5e-4));
        assert_eq!(r["input_samples"], json!(9));
        assert_eq!(r["samples_total"], json!(5));
        assert_eq!(r["codes"][0], json!(512));
        assert!(r["sensor_noise_bandwidth_hz"].is_null());
    }

    /// With sensor noise a variable-step signal is resampled no coarser than 1/(8·pi·f_bw).
    #[test]
    fn noise_limits_the_resampling_step() {
        let r = call(
            "measurement_chain",
            &json!({
                "signal": { "t": [0.0, 1e-3, 4e-3], "x": [0.5, 0.5, 0.5] },
                "sensor": { "sensitivity": 1.0, "f_bw": 1e4, "noise_rms": 1e-3 },
                "converter": { "f_data": 1e3, "sinc_order": 1, "v_min": -1.0, "v_max": 1.0, "bits": 12 },
                "seed": 3
            }),
        )
        .unwrap();
        let h = r["input_h_s"].as_f64().unwrap();
        assert!((h - 1.0 / (8.0 * PI * 1e4)).abs() < 1e-18, "{h}");
    }

    #[test]
    fn measurement_chain_rejects_bad_input() {
        let conv = json!({ "f_data": 1e3, "v_min": 0.0, "v_max": 1.0, "bits": 10 });
        for args in [
            json!({ "converter": conv }),
            json!({ "signal": { "x": [0.0, 1.0] }, "converter": conv }),
            json!({ "signal": { "h": 1e-3, "x": [0.0, 1.0] } }),
            json!({ "signal": { "h": 1e-3, "x": [0.0, 1.0] }, "converter": { "f_data": 1e3, "v_min": 1.0, "v_max": 0.0, "bits": 10 } }),
            json!({ "signal": { "h": 1e-3, "x": [0.0, 1.0] }, "converter": conv, "sensor": { "sensitivity": 0.0, "f_bw": 1e3 } }),
            json!({ "signal": { "h": 1e-3, "x": [0.0, 1.0] }, "converter": conv, "frequencies": [-1.0] }),
            json!({ "signal": { "h": 1e-3, "x": [0.0, 1.0] }, "converter": conv, "max_samples": 200_000 }),
            // Shorter than the sinc³ window 3·T = 3 ms: no sample.
            json!({ "signal": { "h": 1e-3, "x": [0.0, 1.0] }, "converter": conv }),
            json!({ "signal": { "h": 1e-3, "x": [0.0, 1.0] }, "converter": conv, "sensor": { "sensitivity": 1.0, "f_bw": 1e3, "input_range": "big" } }),
            // Sensor noise with h = 1 ms > 1/(8·pi·1 kHz) = 40 µs.
            json!({ "signal": { "h": 1e-3, "x": vec![0.0; 20] }, "converter": conv, "sensor": { "sensitivity": 1.0, "f_bw": 1e3, "noise_rms": 1e-3 }, "seed": 1 }),
        ] {
            assert!(call("measurement_chain", &args).is_err(), "{args}");
        }
    }
}
