//! Engineering-unit display of tool results for small models (#173 item 2).
//!
//! A small model copies long decimals badly (`0.00086207` becomes `0.862` or loses a zero), but
//! quotes `"862.1 µΩ/m"` reliably. [`engineering`] rewrites the numbers of a tool result whose
//! key names one of the units in [`ENGINEERING_UNITS`] ([`guard::key_dimension`]) into a string
//! with an SI prefix, before the result goes into the conversation. It is display formatting
//! only, like the rounding prompt rule 3 allows: no physics, no arithmetic beyond scaling by a
//! power of ten and rounding to four significant digits. The events and
//! [`super::ToolCallRecord`] keep the raw result, and the [`guard`] reads the formatted strings
//! as prose (value and unit), so an answer that quotes them stays traceable both to the
//! formatted and to the raw value.

use serde_json::Value;

use super::guard;

/// Units (as [`guard::key_dimension`] names them) whose values [`engineering`] formats with an
/// SI prefix. Not converted: °C, K, K/W, J/K, m², m³, W/m³, F/m, dimensionless (`"1"`) and keys
/// of unknown dimension. F only reaches the exact keys `c_f` and `c_out_f` (3.2.0), not a `_f`
/// suffix, which would also match `r_f`, a resistance.
pub const ENGINEERING_UNITS: &[&str] = &[
    "W", "V", "A", "Ω", "H", "F", "J", "s", "Hz", "m", "T", "Ω/m", "H/m", "Ω·m", "S/m",
];

/// SI prefixes used by [`format_engineering`]: power of ten and symbol (µ is U+00B5).
const PREFIXES: &[(i32, &str)] = &[
    (-12, "p"),
    (-9, "n"),
    (-6, "µ"),
    (-3, "m"),
    (0, ""),
    (3, "k"),
    (6, "M"),
    (9, "G"),
];

/// Significant digits of a formatted value.
const SIGNIFICANT_DIGITS: i32 = 4;

/// `result` with every number under a key of a unit in [`ENGINEERING_UNITS`] replaced by
/// [`format_engineering`]'s string, when it gives one. Other numbers, strings, keys and the
/// structure are unchanged; a number at the top level has no key and is unchanged.
///
/// An array of numbers under such a key is formatted as a whole, so it never mixes numbers and
/// strings: if [`format_engineering`] formats some element, every non-zero element is
/// formatted (those from 1 to 9 999 without a prefix, four significant digits, e.g. `"50 Hz"`)
/// and zeros stay `0`; otherwise, or if some element cannot be formatted (outside p … G, not
/// finite), the whole array stays raw.
///
/// Example: `{"r_ohm_per_m": 8.6207e-4, "duty": 0.25}` → `{"r_ohm_per_m": "862.1 µΩ/m",
/// "duty": 0.25}`; `{"frequencies": [0, 50, 1e5]}` → `{"frequencies": [0, "50 Hz",
/// "100 kHz"]}`.
pub fn engineering(result: &Value) -> Value {
    convert(result, None)
}

/// `v` converted; `unit` is the unit of the enclosing key, if it is one of
/// [`ENGINEERING_UNITS`].
fn convert(v: &Value, unit: Option<&str>) -> Value {
    match v {
        Value::Number(n) => match (unit, n.as_f64()) {
            (Some(u), Some(x)) => format_engineering(x, u).map_or_else(|| v.clone(), Value::String),
            _ => v.clone(),
        },
        Value::Array(a) => match unit {
            Some(u) if !a.is_empty() && a.iter().all(Value::is_number) => {
                convert_numbers(a, u).unwrap_or_else(|| v.clone())
            }
            _ => Value::Array(a.iter().map(|x| convert(x, unit)).collect()),
        },
        Value::Object(o) => Value::Object(
            o.iter()
                .map(|(k, x)| {
                    let unit = guard::key_dimension(k).filter(|d| ENGINEERING_UNITS.contains(d));
                    (k.clone(), convert(x, unit))
                })
                .collect(),
        ),
        _ => v.clone(),
    }
}

/// An array of numbers in `unit`, formatted as a whole (see [`engineering`]); `None` if it
/// stays raw.
fn convert_numbers(a: &[Value], unit: &str) -> Option<Value> {
    let xs: Vec<f64> = a.iter().map(Value::as_f64).collect::<Option<_>>()?;
    if !xs.iter().any(|&x| format_engineering(x, unit).is_some()) {
        return None;
    }
    xs.iter()
        .zip(a)
        .map(|(&x, raw)| {
            if x == 0.0 {
                Some(raw.clone())
            } else {
                format_engineering(x, unit)
                    .or_else(|| format_plain(x, unit))
                    .map(Value::String)
            }
        })
        .collect::<Option<Vec<_>>>()
        .map(Value::Array)
}

/// `x` with 1 ≤ |x| < 1e4 as `"<x> <unit>"` with four significant digits and no trailing
/// zeros (e.g. 50 → `"50 Hz"`, 1234.56 → `"1235 Hz"`); `None` outside that range.
fn format_plain(x: f64, unit: &str) -> Option<String> {
    let a = x.abs();
    if !(1.0..1e4).contains(&a) {
        return None;
    }
    let int_digits = if a < 10.0 {
        1
    } else if a < 100.0 {
        2
    } else if a < 1000.0 {
        3
    } else {
        4
    };
    let text = format!("{:.*}", (SIGNIFICANT_DIGITS - int_digits) as usize, a);
    let text = if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        text.as_str()
    };
    let sign = if x < 0.0 { "-" } else { "" };
    Some(format!("{sign}{text} {unit}"))
}

/// `x` (in the SI base unit `unit`) as `"<mantissa> <prefix><unit>"`, e.g. 8.6207e-4, `"Ω/m"`
/// → `"862.1 µΩ/m"`, or `None` if it stays a plain number.
///
/// Formatted are finite values with 0 < |x| < 1 or |x| ≥ 1e4 (values from 1 to 9 999 are short
/// already). The mantissa satisfies 1 ≤ |mantissa| < 1000, is rounded to at most four
/// significant digits (round half to even on the binary value) and has no trailing zeros; the
/// prefix is one of p, n, µ, m, k, M, G (no prefix only when rounding carries 0.99996 up to
/// `"1 W"`). Values that would need a prefix outside that range (|x| below about 1e-12 or from
/// about 1e12 on) give `None`. `unit` is not checked; [`engineering`] passes only
/// [`ENGINEERING_UNITS`].
pub fn format_engineering(x: f64, unit: &str) -> Option<String> {
    let a = x.abs();
    if !a.is_finite() || a == 0.0 || (1.0..1e4).contains(&a) {
        return None;
    }
    let start = PREFIXES
        .iter()
        .position(|&(p, _)| (1.0..1000.0).contains(&scale(a, p)))?;
    // Rounding can carry the mantissa to 1000 (999.96 µ → 1000 µ): then the next prefix.
    for &(p, symbol) in &PREFIXES[start..(start + 2).min(PREFIXES.len())] {
        // On a carry m is just below 1 and rounds to 1.000.
        let m = scale(a, p);
        let digits = if m < 10.0 {
            SIGNIFICANT_DIGITS - 1
        } else if m < 100.0 {
            SIGNIFICANT_DIGITS - 2
        } else {
            SIGNIFICANT_DIGITS - 3
        };
        let text = format!("{:.*}", digits.max(0) as usize, m);
        if text.parse::<f64>().is_ok_and(|r| r >= 1000.0) {
            continue;
        }
        let text = if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.')
        } else {
            text.as_str()
        };
        let sign = if x < 0.0 { "-" } else { "" };
        return Some(format!("{sign}{text} {symbol}{unit}"));
    }
    None
}

/// `a / 10^p` with one rounding (10^|p| is exact in f64 for |p| ≤ 22).
fn scale(a: f64, p: i32) -> f64 {
    if p < 0 {
        a * 10f64.powi(-p)
    } else {
        a / 10f64.powi(p)
    }
}

/// Test helper (v2.12.0 review finding 3): disagreements between a tool result's own `units`
/// table (key → unit) and the engineering display. For every key of the table,
/// [`guard::key_dimension`] must give no dimension or the table's unit, and [`engineering`]
/// must format no number under that key (in probe values and anywhere in `result`) with
/// another unit. Empty if all agree.
#[cfg(test)]
pub(crate) fn units_table_disagreements(result: &Value) -> Vec<String> {
    fn formatted_unit_ok(text: &str, unit: &str) -> bool {
        match text.split_once(' ') {
            Some((num, token)) if num.parse::<f64>().is_ok() => PREFIXES
                .iter()
                .any(|(_, p)| token.strip_prefix(p) == Some(unit)),
            // Not a formatted number.
            _ => true,
        }
    }
    fn walk(v: &Value, table: &serde_json::Map<String, Value>, out: &mut Vec<String>) {
        match v {
            Value::Array(a) => a.iter().for_each(|x| walk(x, table, out)),
            Value::Object(o) => {
                for (k, x) in o {
                    let unit = table.get(k).and_then(Value::as_str);
                    let shown: Vec<&str> = match x {
                        Value::String(s) => vec![s.as_str()],
                        Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
                        _ => Vec::new(),
                    };
                    if let Some(unit) = unit {
                        for s in shown.into_iter().filter(|s| !formatted_unit_ok(s, unit)) {
                            out.push(format!("{k}: shown as {s:?}, table unit {unit}"));
                        }
                    }
                    walk(x, table, out);
                }
            }
            _ => {}
        }
    }
    let Some(table) = result["units"].as_object() else {
        return vec!["result has no units table".to_string()];
    };
    let mut out = Vec::new();
    for (key, unit) in table {
        let unit = unit.as_str().unwrap_or_default();
        if let Some(d) = guard::key_dimension(key).filter(|d| *d != unit) {
            out.push(format!("{key}: key_dimension {d}, table unit {unit}"));
        }
        for x in [1.5e-4, -3e-3, 0.5, 2.5e4, 1e7] {
            let one = serde_json::json!({ key.as_str(): x });
            if let Some(s) = engineering(&one)[key.as_str()].as_str() {
                if !formatted_unit_ok(s, unit) {
                    out.push(format!("{key}: {x} shown as {s:?}, table unit {unit}"));
                }
            }
        }
    }
    let mut shown = engineering(result);
    if let Some(o) = shown.as_object_mut() {
        o.remove("units");
    }
    walk(&shown, table, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// Hand-written values of the plan (#173 item 2).
    #[test]
    fn formats_hand_values() {
        let raw = json!({
            "r_ohm_per_m": 8.6207e-4,
            "l_h_per_m": 5.84e-7,
            "r_ds_on_25": 0.05,
            "f_hz": 2e5,
            "core": { "p_core_w": 0.30631 },
            "duty": 0.25,
            "t_j_c": 0.5,
            "t_j": 12345.0,
        });
        let v = engineering(&raw);
        assert_eq!(v["r_ohm_per_m"], "862.1 µΩ/m");
        assert_eq!(v["l_h_per_m"], "584 nH/m");
        assert_eq!(v["r_ds_on_25"], "50 mΩ");
        assert_eq!(v["f_hz"], "200 kHz");
        assert_eq!(v["core"]["p_core_w"], "306.3 mW");
        // Dimensionless and °C stay numbers.
        assert_eq!(v["duty"], json!(0.25));
        assert_eq!(v["t_j_c"], json!(0.5));
        assert_eq!(v["t_j"], json!(12345.0));
    }

    #[test]
    fn arrays_take_the_key_and_other_values_stay() {
        let raw = json!({
            "frequencies": [0, 50, 1e5, 2.5e6],
            "points": [{ "f_hz": 1e6, "r_ohm": 0.0123 }],
            "r_th_k_per_w": 0.35,
            "c_th_j_per_k": 0.002,
            "a_e_m2": 5e-5,
            "v_e_m3": 5e-6,
            "p_w_per_m3": 2e5,
            "alpha_per_k": 0.0039,
            "unknown": 0.001,
            "total_w": 12.5,
            "i_rms_a": 1e4,
            "label": "0.001 W",
        });
        let v = engineering(&raw);
        // An array is formatted as a whole: no mix of numbers and strings (review #7).
        assert_eq!(v["frequencies"], json!([0, "50 Hz", "100 kHz", "2.5 MHz"]));
        assert_eq!(v["points"][0]["f_hz"], "1 MHz");
        assert_eq!(v["points"][0]["r_ohm"], "12.3 mΩ");
        for key in [
            "r_th_k_per_w",
            "c_th_j_per_k",
            "a_e_m2",
            "v_e_m3",
            "p_w_per_m3",
            "alpha_per_k",
            "unknown",
            "total_w",
            "label",
        ] {
            assert_eq!(v[key], raw[key], "{key}");
        }
        assert_eq!(v["i_rms_a"], "10 kA");
        // A bare number has no key.
        assert_eq!(engineering(&json!(0.5)), json!(0.5));
    }

    /// v2.12.0 review finding 7: arrays of numbers are formatted as a whole or stay raw.
    #[test]
    fn number_arrays_are_formatted_as_a_whole() {
        let raw = json!({
            "time_s": [0.0, 5e-4, 1.5, 1234.56, -2.0],
            "f_hz": [0, 50, 100],
            "p_w": [1e-3, 1e13],
            "currents": [0.5, 2.0],
            "i_a": [[0.5, 2.0], [3.0, 4.0]],
            "frequencies": [],
        });
        let v = engineering(&raw);
        assert_eq!(
            v["time_s"],
            json!([0.0, "500 µs", "1.5 s", "1235 s", "-2 s"])
        );
        // Nothing needs a prefix, or one element cannot get one: the array stays raw.
        assert_eq!(v["f_hz"], raw["f_hz"]);
        assert_eq!(v["p_w"], raw["p_w"]);
        // Unknown key: raw.
        assert_eq!(v["currents"], raw["currents"]);
        // Nested arrays are formatted row by row.
        assert_eq!(v["i_a"], json!([["500 mA", "2 A"], [3.0, 4.0]]));
        assert_eq!(v["frequencies"], json!([]));
        assert_eq!(format_plain(9.99996, "V").as_deref(), Some("10 V"));
        assert_eq!(format_plain(-12.345, "V").as_deref(), Some("-12.35 V"));
        assert_eq!(format_plain(0.5, "V"), None);
        // Mixed arrays stay traceable through the guard.
        let src = v.to_string();
        for quote in ["500 µs", "1235 s", "1.5 s", "0.0005 s"] {
            assert!(guard::check(quote, &[&src], &[]).is_empty(), "{quote}");
            assert!(
                guard::check(quote, &[&raw.to_string()], &[]).is_empty(),
                "{quote}"
            );
        }
    }

    #[test]
    fn mantissa_range_rounding_and_limits() {
        let f = |x: f64| format_engineering(x, "W");
        assert_eq!(f(-0.05).as_deref(), Some("-50 mW"));
        assert_eq!(f(0.123456).as_deref(), Some("123.5 mW"));
        assert_eq!(f(1.5e-12).as_deref(), Some("1.5 pW"));
        assert_eq!(f(9.99996e-4).as_deref(), Some("1 mW"));
        assert_eq!(f(0.999996).as_deref(), Some("1 W"));
        assert_eq!(f(12_340.0).as_deref(), Some("12.34 kW"));
        assert_eq!(f(9.99e11).as_deref(), Some("999 GW"));
        // From 1 to 9 999, zero, non-finite and outside p … G: unchanged.
        for x in [
            1.0,
            9999.0,
            0.0,
            f64::NAN,
            f64::INFINITY,
            9e-13,
            1e12,
            9.99996e11,
        ] {
            assert_eq!(f(x), None, "{x}");
        }
    }

    /// Tool-result keys of each unit (`None`: [`guard::key_dimension`] gives the unit to no key;
    /// those units are checked against a prose source).
    const UNIT_KEYS: &[(&str, Option<&str>)] = &[
        ("W", Some("p_core_w")),
        ("V", Some("v_peak_v")),
        ("A", Some("i_rms_a")),
        ("Ω", Some("r_dc_ohm")),
        ("H", Some("l_h")),
        ("F", Some("c_out_f")),
        ("J", Some("e_on_j")),
        ("s", Some("t_on_s")),
        ("Hz", Some("f_hz")),
        ("m", Some("delta_skin_m")),
        ("T", Some("b_peak_t")),
        ("Ω/m", Some("r_ohm_per_m")),
        ("H/m", Some("l_h_per_m")),
        ("Ω·m", Some("rho_ohm_m")),
        ("S/m", Some("sigma_s_per_m")),
    ];

    /// Every unit and prefix: the formatted string has the documented form, and the guard
    /// traces it both to the raw tool value and to the formatted tool message.
    #[test]
    fn guard_traces_formatted_values_to_raw_values() {
        assert_eq!(UNIT_KEYS.len(), ENGINEERING_UNITS.len());
        let mantissas = [
            1.0, 1.23456, 9.99949, 12.3456, 99.9951, 123.456, 999.94, 999.96,
        ];
        let mut prefixes_seen = std::collections::BTreeSet::new();
        for &(unit, key) in UNIT_KEYS {
            assert!(ENGINEERING_UNITS.contains(&unit), "{unit}");
            if let Some(k) = key {
                assert_eq!(guard::key_dimension(k), Some(unit), "{k}");
            }
            for &(p, _) in PREFIXES {
                for m in mantissas {
                    for raw in [m * 10f64.powi(p), -m * 10f64.powi(p)] {
                        let Some(text) = format_engineering(raw, unit) else {
                            continue;
                        };
                        // Form: "<mantissa> <prefix><unit>".
                        let (num, token) = text.split_once(' ').unwrap();
                        let prefix = token.strip_suffix(unit).unwrap();
                        assert!(
                            ["p", "n", "µ", "m", "", "k", "M", "G"].contains(&prefix),
                            "{text}"
                        );
                        prefixes_seen.insert(prefix.to_string());
                        let shown: f64 = num.parse().unwrap();
                        assert!((1.0..1000.0).contains(&shown.abs()), "{text}");
                        let digits = num.trim_start_matches('-').replace('.', "");
                        assert!(digits.trim_start_matches('0').len() <= 4, "{text}");
                        assert!(!(num.contains('.') && num.ends_with('0')), "{text}");
                        // Traceable to the raw value ...
                        let sources: Vec<String> = match key {
                            Some(k) => {
                                let raw_json = json!({ k: raw });
                                assert_eq!(engineering(&raw_json)[k], json!(text));
                                vec![raw_json.to_string(), engineering(&raw_json).to_string()]
                            }
                            None => vec![format!("{raw:e} {unit}")],
                        };
                        for src in &sources {
                            let (tool, user): (Vec<&str>, Vec<&str>) = if key.is_some() {
                                (vec![src.as_str()], vec![])
                            } else {
                                (vec![], vec![src.as_str()])
                            };
                            let flagged = guard::check(&text, &tool, &user);
                            assert!(flagged.is_empty(), "{text} vs {src}: {flagged:?}");
                        }
                    }
                }
            }
        }
        for p in ["p", "n", "µ", "m", "k", "M", "G"] {
            assert!(prefixes_seen.contains(p), "{p}");
        }
    }

    /// A number the model misreads from the formatted value stays flagged.
    #[test]
    fn misread_values_stay_flagged() {
        let raw = json!({ "r_ohm_per_m": 8.6207e-4 });
        let shown = engineering(&raw);
        assert_eq!(shown["r_ohm_per_m"], "862.1 µΩ/m");
        for src in [raw.to_string(), shown.to_string()] {
            let flagged = guard::check("R' = 0.862 Ω/m", &[&src], &[]);
            assert_eq!(flagged.len(), 1, "{src}");
            assert_eq!(flagged[0].text, "0.862 Ω/m");
            // Correct readings pass.
            for ok in ["862.1 µΩ/m", "0.8621 mΩ/m", "862 µΩ/m", "8.62e-4 Ω/m"] {
                assert!(guard::check(ok, &[&src], &[]).is_empty(), "{ok} vs {src}");
            }
        }
    }
}
