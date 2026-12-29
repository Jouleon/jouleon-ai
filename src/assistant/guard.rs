//! Number guard: every number in an assistant answer must be traceable to a tool result or to
//! the user's own messages (strategy §7: "the AI never calculates").
//!
//! The guard does not judge whether an answer is right; it marks numbers that the model may have
//! made up or computed itself, so the UI can show them as unverified.
//!
//! **Best effort.** The marking is a heuristic, not a proof: a made-up number can pass when it
//! happens to lie close to an unrelated source value of the same dimension (or of a key whose
//! dimension is unknown), percentages and small integers are treated leniently (see below), and
//! a correct number can be marked when the model writes it in a form the scanner does not read.
//! Unmarked numbers are therefore not verified, only not suspicious.
//!
//! # Rules
//!
//! **Extraction** (answer and sources use the same scanner):
//! - A number is a digit run with an optional decimal part (`.`, or `,` as the German decimal
//!   comma), optional thousands groups (`1,234,567`, `1 234` with a no-break or thin space), an
//!   optional exponent (`1.2e-3`, `1.2·10^-3`, `1.2×10⁻³`) and an optional unit after at most one
//!   space. A single `,` followed by exactly three digits (`1,200`) is ambiguous; both readings
//!   (1200 and 1.2) are kept and either may match.
//! - The unit may carry an SI prefix: p, n, µ (also μ or u), m, c, k, M, G. The value is
//!   converted to the base unit (`1.2 kW` → 1200, `15 µH` → 1.5e-5, `10 mm²` → 1e-5). Known units:
//!   W, V, A, Ω, Ohm, H, F, J, s, Hz, K, °C, K/W, J/K, S, S/m, m, m², m³, T, Wb, Ω/m, H/m, Ω·m,
//!   W/m³, VA, Wh. `°C` takes no prefix. `%` keeps both the shown value and the value / 100
//!   (`95 %` matches an efficiency of 0.95).
//! - Signs are ignored: values are compared by magnitude (a hyphen is often a range or a
//!   bullet, and "5 K lower" quotes a difference of -5 K).
//! - Digits that belong to an identifier are not numbers: preceded by a letter, digit or `_`
//!   (`T_j1`, `B6`, `r_dc_20`), by a `-` that follows a letter or digit (`example-si-100v`,
//!   dates), or followed directly by letters that are not a known unit (`100v`, `3rd`).
//! - In the answer, text inside Markdown code spans (`` `...` `` and fenced blocks) is skipped:
//!   it holds ids and tool arguments, not claims.
//!
//! **Exemptions** (answer only): integers without unit, decimal part or exponent are not checked
//! when they are 0 to 10 (counts, list items, "step 3") or four-digit years 1900 to 2100.
//!
//! **Dimensions:** every number gets a dimension (or none = unknown):
//! - in the answer and in user messages from its unit (`kW` → W, `°C` → °C, `%` → dimensionless);
//!   a number without unit has none;
//! - in tool results (parsed as JSON) from the key that holds it, see [`key_dimension`]:
//!   unit suffixes (`total_w`, `t_j_c`, `i_rms_a`, `l_h_per_m`, `r_dc_ohm`, `b_peak_t`, ...) and
//!   the established names (`r_th*`/`z_th*` K/W, `t_j*`/`t_ambient` °C, `v_*` V, `i_*` A,
//!   `f_sw` Hz, `e_*` J, `tau` s, `duty`/`efficiency`/`m`/`cos_phi` dimensionless). Array
//!   elements take the key of the array; text inside JSON strings (warnings, errors) is read
//!   like prose. A tool result that is not valid JSON is read as prose.
//! - A key name ending in a reference temperature (`r_ds_on_25`, `r_dc_20`, `rho_20`) adds
//!   that temperature as a °C value, so "R_DS(on) at 25 °C" is traceable (see
//!   `key_reference_temperature`).
//!
//! An answer number with a unit only matches source numbers of the same dimension or of
//! unknown dimension; an answer number without unit matches any dimension. `K` (a temperature
//! difference) does not match `°C` values: the model must not subtract temperatures itself.
//!
//! **Matching:** an answer number shown as `a` with last-digit unit `u` (after prefix
//! conversion) is traceable if some source value `s` of a compatible dimension lies in
//! `a - u/2 <= s < a + u` (the shown value is `s` rounded or truncated), widened by a few
//! ulps against binary rounding; values are compared by magnitude. `12.3 W` matches 12.34 W
//! (rounded) and 12.36 W (truncated) but not 12.2 W or 12.4 W; `1.2 kW` matches 1234 W, but
//! `1200 W` does not match 1234 W (trailing zeros of an integer count as shown digits).
//! Percentages keep both readings (`25 %` = 25 or 0.25) and small integers stay exempt, which
//! is lenient on purpose: see "Best effort" above.

/// A number in an assistant answer that no tool result or user message supports.
#[derive(Debug, Clone, PartialEq)]
pub struct UnverifiedNumber {
    /// The number as it appears in the answer, with its unit if one was recognised
    /// (e.g. `"12.5 W"`).
    pub text: String,
    /// The value converted to the SI base unit (first reading if ambiguous), unit as in `text`
    /// without prefix; `%` values as shown (not divided by 100).
    pub value: f64,
    /// Byte offset of the first character of `text` in the answer (UTF-8).
    pub start: usize,
    /// Byte offset just past the end of `text` in the answer (UTF-8).
    pub end: usize,
}

/// Checks every number in `answer` against the numbers in `tool_results` (JSON text as given to
/// the model, read without comma decimals or comma groups, so `[1,2]` is two numbers) and
/// `user_texts` (prose, read like the answer). Returns the numbers that are not traceable, in
/// order of appearance. See the [module docs](self) for the rules.
pub fn check(answer: &str, tool_results: &[&str], user_texts: &[&str]) -> Vec<UnverifiedNumber> {
    let known = known_values(tool_results, user_texts);
    scan(answer, true, true)
        .into_iter()
        .filter(|n| !n.exempt && !traceable(n, &known))
        .map(|n| UnverifiedNumber {
            text: answer[n.start..n.end].to_string(),
            value: n.readings[0].value,
            start: n.start,
            end: n.end,
        })
        .collect()
}

/// Number of checked (not exempt) numbers in `answer` that match a number in `tool_results`
/// (JSON text). The eval uses it to see that tool results reach the answer.
pub fn cited(answer: &str, tool_results: &[&str]) -> usize {
    let known = known_values(tool_results, &[]);
    scan(answer, true, true)
        .iter()
        .filter(|n| !n.exempt && traceable(n, &known))
        .count()
}

/// A source number: magnitude and dimension (`None` = unknown).
type Known = (f64, Option<Dim>);

/// Source numbers sorted by magnitude: tool results as JSON (dimension from the key), user
/// texts as prose (dimension from the unit).
fn known_values(tool_results: &[&str], user_texts: &[&str]) -> Vec<Known> {
    let mut known: Vec<Known> = Vec::new();
    let prose = |text: &str, commas: bool, known: &mut Vec<Known>| {
        for n in scan(text, false, commas) {
            known.extend(n.readings.iter().map(|r| (r.value.abs(), n.dim)));
        }
    };
    for t in tool_results {
        match serde_json::from_str::<serde_json::Value>(t) {
            Ok(v) => walk_json(&v, None, &mut known, &mut |s, k| prose(s, true, k)),
            Err(_) => prose(t, false, &mut known),
        }
    }
    for u in user_texts {
        prose(u, true, &mut known);
    }
    known.retain(|(v, _)| v.is_finite());
    known.sort_by(|a, b| a.0.total_cmp(&b.0));
    known.dedup();
    known
}

/// Collects the numbers of a JSON value; `dim` is the dimension of the enclosing key.
fn walk_json(
    v: &serde_json::Value,
    dim: Option<Dim>,
    known: &mut Vec<Known>,
    prose: &mut dyn FnMut(&str, &mut Vec<Known>),
) {
    use serde_json::Value;
    match v {
        Value::Number(n) => {
            if let Some(x) = n.as_f64() {
                known.push((x.abs(), dim));
            }
        }
        Value::String(s) => prose(s, known),
        Value::Array(a) => a.iter().for_each(|x| walk_json(x, dim, known, prose)),
        Value::Object(o) => o.iter().for_each(|(k, x)| {
            if let Some(t) = key_reference_temperature(k) {
                known.push((t, Some("°C")));
            }
            walk_json(x, key_dimension(k), known, prose)
        }),
        _ => {}
    }
}

/// The reference temperature in °C that a key name carries in its last `_<digits>` part, as
/// in `r_ds_on_25` (R_DS(on) at 25 °C), `r_dc_20`, `rho_20` and `alpha_20` (at 20 °C);
/// `None` for other keys.
///
/// The library and the tools name reference-temperature values this way, so "R_DS(on) at
/// 25 °C" quotes the key, not a number the model made up (#166 item 4). Only 1 to 3 digits
/// after a name that starts with a letter count (`f_0`-like keys give 0, which is exempt in the
/// answer anyway).
fn key_reference_temperature(key: &str) -> Option<f64> {
    let (name, digits) = key.rsplit_once('_')?;
    if name.is_empty()
        || !name.starts_with(|c: char| c.is_ascii_alphabetic())
        || digits.is_empty()
        || digits.len() > 3
        || !digits.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    digits.parse().ok()
}

/// Dimension of the numbers under a JSON key of a tool result, `None` if unknown.
///
/// Unit suffixes as used in the tool results and `jouleon-io` (`_w`, `_c`, `_k`, `_a`, `_v`,
/// `_hz`, `_ohm`, `_h`, `_j`, `_s`, `_t`, `_m`, compound `_per_` suffixes) and the established
/// parameter names (`r_th*`, `z_th*`, `t_j*`, `v_*`, `i_*`, `e_*`, `f_sw`, `tau`,
/// `duty`, `efficiency`, ...). Unknown compounds (`alpha_per_k`) and unlisted names stay `None`,
/// so they match any answer unit.
pub fn key_dimension(key: &str) -> Option<&'static str> {
    const SUFFIXES: &[(&str, Dim)] = &[
        ("_w_per_m3", "W/m³"),
        ("_k_per_w", "K/W"),
        ("_ohm_per_m", "Ω/m"),
        ("_h_per_m", "H/m"),
        ("_f_per_m", "F/m"),
        ("_s_per_m", "S/m"),
        ("_ohm_m", "Ω·m"),
        ("_ohm", "Ω"),
        ("_hz", "Hz"),
        ("_w", "W"),
        ("_c", "°C"),
        ("_k", "K"),
        ("_a", "A"),
        ("_v", "V"),
        ("_h", "H"),
        ("_j", "J"),
        ("_s", "s"),
        ("_t", "T"),
        ("_m", "m"),
        ("_m2", "m²"),
        ("_m3", "m³"),
    ];
    const NAMES: &[(&str, Dim)] = &[
        ("tau", "s"),
        ("times", "s"),
        ("f_sw", "Hz"),
        ("f", "Hz"),
        ("f_0", "Hz"),
        ("frequencies", "Hz"),
        ("b_peak", "T"),
        ("delta_b", "T"),
        ("v_e", "m³"),
        ("a_e", "m²"),
        ("power_w", "W"),
        ("r_ds_on_25", "Ω"),
        ("r_dc_20", "Ω"),
        ("t_j", "°C"),
        ("t_ambient", "°C"),
        ("t_case", "°C"),
        ("t_sink", "°C"),
        ("t_winding", "°C"),
        ("t_core", "°C"),
        ("duty", "1"),
        ("efficiency", "1"),
        ("efficiency_switches_only", "1"),
        ("m", "1"),
        ("cos_phi", "1"),
        ("k_i", "1"),
        ("f_r", "1"),
        ("factor", "1"),
        ("porosity", "1"),
        ("mu_r", "1"),
        ("eps_r", "1"),
        // Capacitances of lc_from_parameters and converter_filter_design (3.2.0); a general
        // `_f` suffix would also match `r_f`.
        ("c_f", "F"),
        ("c_out_f", "F"),
        ("eps_eff", "1"),
        ("ripple_ratio", "1"),
        // Margins of controller_design (3.7.0).
        ("gain_margin", "1"),
        ("m_s", "1"),
        ("iterations", "1"),
        // Names whose last part only looks like a unit suffix (magnetics and transformer
        // designer, IGBT energy scaling), v2.12.0 review findings 3 and 5.
        ("c_t", "1"),
        ("k_v", "1"),
        ("k_bias", "1"),
        ("delta_t", "K"),
        ("delta_t_max", "K"),
        ("l_m", "H"),
        ("l_leak", "H"),
        ("b_ac", "T"),
        ("b_dc", "T"),
        ("b_sat", "T"),
        ("p_core", "W"),
        ("p_winding", "W"),
        ("p_total", "W"),
        ("r_dc", "Ω"),
        ("l_dc", "H"),
        ("l_secant", "H"),
        ("l_g", "m"),
    ];
    if let Some((_, d)) = NAMES.iter().find(|(n, _)| *n == key) {
        return Some(d);
    }
    // Temperature coefficients (`alpha_t`, `alpha_20`, `v_0_tc`, `r_tc`) are per kelvin
    // whatever their suffix or prefix says; `l_s`, `c_s`, `h_s` (series inductance,
    // capacitance, heat transfer) and angular frequencies (`omega_d_rad_s`) are not seconds.
    if key.starts_with("alpha")
        || key.ends_with("_tc")
        || key.ends_with("_rad_s")
        || matches!(key, "l_s" | "c_s" | "h_s")
    {
        return None;
    }
    // Compound units first; an unknown compound (`alpha_per_k`) is not its last part.
    for (suffix, d) in SUFFIXES {
        if key.len() > suffix.len() && key.ends_with(suffix) {
            if suffix.contains("_per_") || !key.contains("_per_") {
                return Some(d);
            }
            return None;
        }
    }
    if key.contains("_per_") {
        return None;
    }
    let prefixed: &[(&str, Dim)] = &[
        ("r_th", "K/W"),
        ("z_th", "K/W"),
        ("t_j", "°C"),
        ("v_", "V"),
        ("i_", "A"),
        ("e_", "J"),
    ];
    prefixed
        .iter()
        .find(|(p, _)| key.starts_with(p))
        .map(|(_, d)| *d)
}

/// True if some reading of `n` (shown value `a`, last-digit unit `u`) has a source value `s` of
/// a compatible dimension with `a - u/2 <= s < a + u` (rounded or truncated), widened by a
/// few ulps against binary rounding (the upper bound stays open).
fn traceable(n: &Found, known: &[Known]) -> bool {
    n.readings.iter().any(|r| {
        let a = r.value.abs();
        // A few ulps of slack for binary rounding (JSON parsing is not always correctly
        // rounded); the upper bound stays open (u·1e-6 below a + u).
        let slack = 2e-15 * a;
        let (lo, hi) = (a - 0.5 * r.tol - slack, a + r.tol * (1.0 - 1e-6) + slack);
        let start = known.partition_point(|&(k, _)| k < lo);
        known[start..]
            .iter()
            .take_while(|&&(k, _)| k < hi)
            .any(|&(_, d)| match (n.dim, d) {
                (Some(x), Some(y)) => x == y,
                _ => true,
            })
    })
}

/// One way to read a number: SI value and one unit of its last shown digit (in SI).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Reading {
    value: f64,
    tol: f64,
}

/// A physical dimension, named by its SI unit (`"W"`, `"°C"`, `"K/W"`, `"1"` = dimensionless).
type Dim = &'static str;

/// A number found by [`scan`].
#[derive(Debug, Clone, PartialEq)]
struct Found {
    start: usize,
    end: usize,
    readings: Vec<Reading>,
    /// Dimension from the unit; `None` without unit.
    dim: Option<Dim>,
    /// Small integer or year without unit (see the module docs).
    exempt: bool,
}

/// SI prefixes and their factors.
const PREFIXES: &[(char, f64)] = &[
    ('p', 1e-12),
    ('n', 1e-9),
    ('µ', 1e-6),
    ('μ', 1e-6),
    ('u', 1e-6),
    ('m', 1e-3),
    ('c', 1e-2),
    ('k', 1e3),
    ('M', 1e6),
    ('G', 1e9),
];

/// Units the scanner recognises: token, the power the prefix is raised to (`mm²` = (1e-3)² m²)
/// and the dimension.
const UNITS: &[(&str, i32, Dim)] = &[
    ("W", 1, "W"),
    ("V", 1, "V"),
    ("A", 1, "A"),
    ("Ω", 1, "Ω"),
    ("Ohm", 1, "Ω"),
    ("ohm", 1, "Ω"),
    ("H", 1, "H"),
    ("F", 1, "F"),
    ("J", 1, "J"),
    ("s", 1, "s"),
    ("Hz", 1, "Hz"),
    ("K", 1, "K"),
    ("K/W", 1, "K/W"),
    ("J/K", 1, "J/K"),
    ("S", 1, "S"),
    ("S/m", 1, "S/m"),
    ("m", 1, "m"),
    ("m²", 2, "m²"),
    ("m³", 3, "m³"),
    ("T", 1, "T"),
    ("Wb", 1, "Wb"),
    ("Ω/m", 1, "Ω/m"),
    ("H/m", 1, "H/m"),
    ("F/m", 1, "F/m"),
    ("Ω·m", 1, "Ω·m"),
    ("W/m³", 1, "W/m³"),
    ("VA", 1, "VA"),
    ("Wh", 1, "Wh"),
];

/// How a unit token after a number scales its value.
enum Unit {
    /// No unit token, or a word that is not a unit (`10 devices`).
    None,
    /// A known unit; factor to the base unit (prefix included) and dimension.
    Factor(f64, Dim),
    /// `%`: the value as shown and the value / 100.
    Percent,
    /// `°C`: no prefix, factor 1.
    Celsius,
}

/// Parses a unit token (`kW`, `°C`, `mm²`, `%`). `None` if it is not a known unit.
fn parse_unit(token: &str) -> Option<Unit> {
    match token {
        "%" => return Some(Unit::Percent),
        "°C" => return Some(Unit::Celsius),
        _ => {}
    }
    if let Some((_, _, dim)) = UNITS.iter().find(|(u, _, _)| *u == token) {
        return Some(Unit::Factor(1.0, dim));
    }
    let mut chars = token.chars();
    let first = chars.next()?;
    let rest = chars.as_str();
    let (_, factor) = PREFIXES.iter().find(|(p, _)| *p == first)?;
    let (_, power, dim) = UNITS.iter().find(|(u, _, _)| *u == rest)?;
    Some(Unit::Factor(factor.powi(*power), dim))
}

/// Byte ranges of Markdown code spans and fenced blocks.
fn code_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut i = 0;
    let b = text.as_bytes();
    while i < b.len() {
        if b[i] != b'`' {
            i += 1;
            continue;
        }
        let run = b[i..].iter().take_while(|&&c| c == b'`').count();
        let fence = &text[i..i + run];
        match text[i + run..].find(fence) {
            Some(off) => {
                let end = i + run + off + run;
                ranges.push((i, end));
                i = end;
            }
            None => i += run,
        }
    }
    ranges
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\u{00A0}' | '\u{202F}' | '\u{2009}')
}

fn is_group_space(c: char) -> bool {
    matches!(c, '\u{00A0}' | '\u{202F}' | '\u{2009}')
}

fn superscript_digit(c: char) -> Option<u32> {
    match c {
        '⁰' => Some(0),
        '¹' => Some(1),
        '²' => Some(2),
        '³' => Some(3),
        '⁴' => Some(4),
        '⁵' => Some(5),
        '⁶' => Some(6),
        '⁷' => Some(7),
        '⁸' => Some(8),
        '⁹' => Some(9),
        _ => None,
    }
}

/// Finds the numbers in `text`. `answer` enables the answer-only rules (code spans skipped,
/// exemptions marked); `commas` allows the decimal comma and comma thousands groups (prose, not
/// JSON).
fn scan(text: &str, answer: bool, commas: bool) -> Vec<Found> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |k: usize| chars.get(k).map(|&(_, c)| c);
    let byte = |k: usize| chars.get(k).map_or(text.len(), |&(b, _)| b);
    let digit = |k: usize| at(k).is_some_and(|c| c.is_ascii_digit());
    let skip = if answer {
        code_ranges(text)
    } else {
        Vec::new()
    };
    let mut out = Vec::new();
    let mut k = 0;
    while k < n {
        let c = chars[k].1;
        if !c.is_ascii_digit() {
            k += 1;
            continue;
        }
        let start_k = k;
        // Identifier rule: digits glued to a word (`B6`, `r_dc_20`, `si-100v`, `2026-11-30`).
        let prev = if k > 0 { at(k - 1) } else { None };
        let prev2 = if k > 1 { at(k - 2) } else { None };
        let glued = prev.is_some_and(|p| p.is_alphanumeric() || p == '_')
            || (prev == Some('-') && prev2.is_some_and(|p| p.is_alphanumeric()));
        if glued {
            while at(k).is_some_and(|c| c.is_alphanumeric() || c == '_') {
                k += 1;
            }
            continue;
        }
        // Integer part and thousands groups.
        let mut int_digits = String::new();
        while digit(k) {
            int_digits.push(at(k).unwrap_or('0'));
            k += 1;
        }
        let three_digits_follow = |k: usize| (1..=3).all(|j| digit(k + j)) && !digit(k + 4);
        let mut comma_groups = Vec::new();
        let mut space_grouped = false;
        loop {
            match at(k) {
                Some(',') if commas && three_digits_follow(k) => {
                    comma_groups.push(text[byte(k + 1)..byte(k + 4)].to_string());
                    k += 4;
                }
                Some(s) if is_group_space(s) && three_digits_follow(k) => {
                    space_grouped = true;
                    int_digits.push_str(&text[byte(k + 1)..byte(k + 4)]);
                    k += 4;
                }
                _ => break,
            }
        }
        // Decimal part: `.` or, without comma groups, `,`.
        let mut frac = String::new();
        let comma_decimal = commas && at(k) == Some(',') && comma_groups.is_empty();
        if (at(k) == Some('.') || comma_decimal) && digit(k + 1) {
            k += 1;
            while digit(k) {
                frac.push(at(k).unwrap_or('0'));
                k += 1;
            }
        }
        // Mantissa readings: (digits before the point, digits after).
        let mut mantissas: Vec<(String, String)> = Vec::new();
        let joined: String = comma_groups.concat();
        mantissas.push((format!("{int_digits}{joined}"), frac.clone()));
        if comma_groups.len() == 1 && frac.is_empty() && !space_grouped {
            // `1,200`: German decimal comma reading as well.
            mantissas.push((int_digits.clone(), joined.clone()));
        }
        // Exponent: e-notation or `·10^n` / `×10⁻ⁿ`.
        let mut exponent: i32 = 0;
        let mut has_exp = false;
        if matches!(at(k), Some('e' | 'E')) {
            let mut j = k + 1;
            let neg = at(j) == Some('-');
            if matches!(at(j), Some('-' | '+')) {
                j += 1;
            }
            if digit(j) {
                let s = j;
                while digit(j) {
                    j += 1;
                }
                let e: i32 = text[byte(s)..byte(j)].parse().unwrap_or(0);
                exponent = if neg { -e } else { e };
                has_exp = true;
                k = j;
            }
        } else {
            let mut j = k;
            while at(j).is_some_and(is_space) {
                j += 1;
            }
            if matches!(at(j), Some('·' | '×' | 'x' | '*')) {
                j += 1;
                while at(j).is_some_and(is_space) {
                    j += 1;
                }
                if at(j) == Some('1') && at(j + 1) == Some('0') {
                    j += 2;
                    let mut neg = false;
                    let mut e: Option<i32> = None;
                    if at(j) == Some('^') {
                        j += 1;
                        neg = at(j) == Some('-');
                        if matches!(at(j), Some('-' | '+')) {
                            j += 1;
                        }
                        while digit(j) {
                            let d = at(j).and_then(|c| c.to_digit(10)).unwrap_or(0) as i32;
                            e = Some(e.unwrap_or(0) * 10 + d);
                            j += 1;
                        }
                    } else {
                        if matches!(at(j), Some('⁻' | '⁺')) {
                            neg = at(j) == Some('⁻');
                            j += 1;
                        }
                        while let Some(d) = at(j).and_then(superscript_digit) {
                            e = Some(e.unwrap_or(0) * 10 + d as i32);
                            j += 1;
                        }
                    }
                    if let Some(e) = e {
                        exponent = if neg { -e } else { e };
                        has_exp = true;
                        k = j;
                    }
                }
            }
        }
        // Unit: after at most one space, or glued to the number.
        let mut j = k;
        let spaced = at(j).is_some_and(is_space);
        if spaced {
            j += 1;
        }
        let unit_start = j;
        while at(j).is_some_and(|c| c.is_alphabetic() || "°%/·²³".contains(c)) {
            j += 1;
        }
        // Trailing `/` or `·` belongs to the sentence, not the unit.
        while j > unit_start && matches!(at(j - 1), Some('/' | '·')) {
            j -= 1;
        }
        let token = &text[byte(unit_start)..byte(j)];
        let mut end_k = k;
        let unit = if token.is_empty() {
            Unit::None
        } else {
            match parse_unit(token) {
                Some(u) => {
                    end_k = j;
                    u
                }
                None if !spaced && token.starts_with(|c: char| c.is_alphabetic()) => {
                    // `100v`, `3rd`: part of a word, not a number.
                    k = j;
                    continue;
                }
                None => Unit::None,
            }
        };
        k = end_k.max(k);
        let start = byte(start_k);
        let end = byte(end_k);
        if skip.iter().any(|&(a, b)| start >= a && start < b) {
            continue;
        }
        let pow10 = 10f64.powi(exponent);
        let mut readings = Vec::new();
        for (int, frac) in &mantissas {
            let Ok(m) = format!("{int}.{frac}0").parse::<f64>() else {
                continue;
            };
            let unit_digit = 10f64.powi(-(frac.len() as i32));
            let base = (m * pow10, unit_digit * pow10);
            match unit {
                Unit::None | Unit::Celsius => readings.push(base),
                Unit::Factor(f, _) => readings.push((base.0 * f, base.1 * f)),
                Unit::Percent => {
                    readings.push(base);
                    readings.push((base.0 / 100.0, base.1 / 100.0));
                }
            }
        }
        if readings.is_empty() {
            continue;
        }
        let plain_int = matches!(unit, Unit::None)
            && frac.is_empty()
            && comma_groups.is_empty()
            && !space_grouped
            && !has_exp;
        let exempt = answer
            && plain_int
            && int_digits
                .parse::<u32>()
                .is_ok_and(|v| v <= 10 || (int_digits.len() == 4 && (1900..=2100).contains(&v)));
        let dim = match unit {
            Unit::None => None,
            Unit::Factor(_, d) => Some(d),
            Unit::Percent => Some("1"),
            Unit::Celsius => Some("°C"),
        };
        out.push(Found {
            start,
            end,
            dim,
            readings: readings
                .into_iter()
                .map(|(value, tol)| Reading { value, tol })
                .collect(),
            exempt,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flagged numbers of `answer` with `sources` as user texts (prose).
    fn flagged(answer: &str, sources: &[&str]) -> Vec<String> {
        check(answer, &[], sources)
            .into_iter()
            .map(|u| u.text)
            .collect()
    }

    fn values(text: &str) -> Vec<f64> {
        scan(text, false, true)
            .into_iter()
            .map(|f| f.readings[0].value)
            .collect()
    }

    /// Asserts `got` equals `want` element-wise within a relative 1e-12 (prefix powers round).
    fn close(got: Vec<f64>, want: &[f64]) {
        assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-12 * w.abs(), "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn scans_prefixes_exponents_and_units() {
        assert_eq!(values("1.2 kW"), vec![1200.0]);
        close(values("15 µH and 15 μH and 15 uH"), &[15e-6; 3]);
        assert_eq!(values("200 kHz"), vec![200e3]);
        close(values("2.5 mΩ"), &[2.5e-3]);
        close(values("10 mm²"), &[10e-6]);
        close(values("5 cm³"), &[5e-6]);
        assert_eq!(values("58 MS/m"), vec![58e6]);
        close(values("1.5e-3"), &[1.5e-3]);
        close(values("1.5E+3"), &[1.5e3]);
        close(values("1.5·10^-3 H"), &[1.5e-3]);
        close(values("1.5 × 10⁻³ H"), &[1.5e-3]);
        assert_eq!(values("12,5 W"), vec![12.5]);
        assert_eq!(values("1,234,567 J"), vec![1_234_567.0]);
        assert_eq!(values("1\u{202F}200 W"), vec![1200.0]);
        assert_eq!(values("40 °C"), vec![40.0]);
        assert_eq!(values("48V"), vec![48.0]);
        // Sentence end and list punctuation are not part of the number.
        assert_eq!(values("is 12.5. Next"), vec![12.5]);
        assert_eq!(values("(3.3 V, 5 V)"), vec![3.3, 5.0]);
        // `1,200` is ambiguous: both readings are kept.
        let f = &scan("1,200", false, true)[0];
        let r: Vec<f64> = f.readings.iter().map(|r| r.value).collect();
        assert_eq!(r, vec![1200.0, 1.2]);
        // JSON: commas separate numbers.
        let json: Vec<f64> = scan("[1,2,345]", false, false)
            .into_iter()
            .map(|f| f.readings[0].value)
            .collect();
        assert_eq!(json, vec![1.0, 2.0, 345.0]);
    }

    #[test]
    fn identifiers_are_not_numbers() {
        assert!(values("B6 inverter, T_j1, r_dc_20").is_empty());
        assert!(values("example-si-100v").is_empty());
        assert!(values("the 100v part, the 3rd step").is_empty());
        assert_eq!(values("on 2026-11-30"), vec![2026.0]);
    }

    #[test]
    fn traceable_numbers_pass() {
        let tool =
            r#"{"total_w":12.3456,"t_j_c":73.21,"efficiency":0.9534,"l_h":1.5e-5,"p":1234.0}"#;
        // Rounded and truncated to fewer significant digits.
        let ok = |a: &str| assert!(check(a, &[tool], &[]).is_empty(), "{a}");
        ok("Total loss 12.3 W, T_j = 73.2 °C.");
        ok("Total loss 12.35 W (12 W).");
        // Prefix conversion both ways.
        ok("L = 15 µH, P = 1.2 kW, P = 1234 W");
        // Percent of a fraction.
        ok("Efficiency 95.3 % (about 95 %).");
        // German decimal comma.
        ok("Verluste 12,3 W bei 73,2 °C.");
        // Numbers from the user's message; prefix written differently.
        let user = "Buck 48 V to 12 V, 20 A, 200 kHz";
        assert!(flagged("At 200000 Hz and 0.2 MHz, 48 V → 12 V, 20 A", &[user]).is_empty());
        // Sign is ignored.
        assert!(flagged("cos φ = -0.85", &["cos_phi 0.85"]).is_empty());
    }

    /// #166 item 4: a reference temperature that only appears in a key name (`r_ds_on_25`) may
    /// be quoted as a temperature; it is no evidence for other dimensions or other values.
    #[test]
    fn reference_temperatures_in_key_names_are_traceable() {
        let tool = r#"{"kind":"mosfet","component":{"id":"example-sic-1200v",
                       "r_ds_on_25":0.08,"r_dc_20":0.01,"alpha_20":0.0039},
                       "units":{"r_ds_on_25":"Ω"}}"#;
        let flag = |a: &str| -> Vec<String> {
            check(a, &[tool], &[]).into_iter().map(|u| u.text).collect()
        };
        assert!(flag("R_DS(on) at 25 °C is 0.08 Ω (80 mΩ).").is_empty());
        assert!(flag("R_dc at 20 °C: 10 mΩ").is_empty());
        assert!(flag("R_DS(on) bei 25 °C").is_empty());
        // Only as a temperature, and only the value of the key.
        assert_eq!(flag("25 W"), vec!["25 W"]);
        assert_eq!(flag("at 26 °C"), vec!["26 °C"]);
        assert_eq!(flag("at 150 °C"), vec!["150 °C"]);
        assert_eq!(key_reference_temperature("r_ds_on_25"), Some(25.0));
        assert_eq!(key_reference_temperature("rho_20"), Some(20.0));
        for k in ["t_j_c", "_25", "1_25", "r_1234", "r_ds_on", "e_on_1x"] {
            assert_eq!(key_reference_temperature(k), None, "{k}");
        }
    }

    #[test]
    fn untraceable_numbers_are_flagged() {
        let tool = "high side 3.21 W, low side 4.56 W";
        // The sum 7.77 W is computed by the model, not by a tool.
        assert_eq!(
            flagged("Conduction 3.21 W + 4.56 W = 7.77 W.", &[tool]),
            vec!["7.77 W"]
        );
        // More digits than the source supports.
        assert_eq!(flagged("3.2 W or 3.25 W", &[tool]), vec!["3.25 W"]);
        // Trailing zeros of an integer count as shown digits.
        assert_eq!(flagged("about 1200 W", &["1234"]), vec!["1200 W"]);
        // A wrong prefix is a wrong number.
        assert_eq!(flagged("3.21 mW", &[tool]), vec!["3.21 mW"]);
        // Byte offsets point into the answer.
        let a = "T_j = 99.9 °C";
        let u = check(a, &[], &[tool]);
        assert_eq!(&a[u[0].start..u[0].end], "99.9 °C");
        assert_eq!(u[0].value, 99.9);
    }

    /// Physics review probe: the dimension from the JSON key and the asymmetric rounding window
    /// keep wrong-unit quotes and model-computed sums and differences from passing.
    #[test]
    fn units_must_match_the_key_dimension() {
        let tool = r#"{"hs":{"p_cond_w":1.92,"p_sw_w":3.61,"t_j_c":78.4},
                       "ls":{"p_cond_w":2.45,"p_sw_w":0.38,"t_j_c":61.2},
                       "duty":0.25,"i_rms_hs_a":10.1,"i_rms_ls_a":17.4}"#;
        let flag = |a: &str| -> Vec<String> {
            check(a, &[tool], &[]).into_iter().map(|u| u.text).collect()
        };
        for bad in [
            "Junction at 61 W",
            "Loss is 17 W",
            "conduction 2.45 °C",
            "the rise is 17 K",
            "high side total 5.53 W",
            "all switches 8.4 W",
        ] {
            assert_eq!(flag(bad).len(), 1, "{bad}");
        }
        for good in [
            "P_cond = 1.92 W",
            "T_j = 78 °C (78.4 °C)",
            "I_rms = 17.4 A",
            "D = 25 %",
            "61.2 and 0.38 without units",
        ] {
            assert!(flag(good).is_empty(), "{good}: {:?}", flag(good));
        }
    }

    #[test]
    fn rounding_window_is_minus_half_to_plus_one_unit() {
        let flag = |a: &str, s: &str| !check(a, &[s], &[]).is_empty();
        // 12.3 is 12.25 .. 12.4 rounded down or truncated.
        assert!(!flag("12.3 W", r#"{"p_w":12.25}"#));
        assert!(!flag("12.3 W", r#"{"p_w":12.39}"#));
        assert!(flag("12.3 W", r#"{"p_w":12.24}"#));
        assert!(flag("12.3 W", r#"{"p_w":12.4}"#));
        assert!(flag("12.3 W", r#"{"p_w":12.2}"#));
    }

    #[test]
    fn key_dimensions_follow_the_tool_conventions() {
        for (key, dim) in [
            ("total_w", Some("W")),
            ("p_v_w_per_m3", Some("W/m³")),
            ("t_j_c", Some("°C")),
            ("t_j_max_igbt_c", Some("°C")),
            ("t_j", Some("°C")),
            ("t_ambient", Some("°C")),
            ("i_ripple_a", Some("A")),
            ("i_c_nom", Some("A")),
            ("v_ds_max", Some("V")),
            ("v_e", Some("m³")),
            ("f_0_hz", Some("Hz")),
            ("f_sw", Some("Hz")),
            ("r_dc_ohm", Some("Ω")),
            ("r_ac_ohm", Some("Ω")),
            ("r_ohm_per_m", Some("Ω/m")),
            ("l_h", Some("H")),
            ("l_h_per_m", Some("H/m")),
            ("c_f_per_m", Some("F/m")),
            ("sigma_s_per_m", Some("S/m")),
            ("sigma_20_s_per_m", Some("S/m")),
            ("r_th", Some("K/W")),
            ("r_th_jc_diode", Some("K/W")),
            ("z_th", Some("K/W")),
            ("e_on_ref", Some("J")),
            ("e_on_tc", None),
            ("b_peak_t", Some("T")),
            ("delta_skin_m", Some("m")),
            ("tau", Some("s")),
            ("period_s", Some("s")),
            ("duty", Some("1")),
            ("efficiency", Some("1")),
            ("alpha_per_k", None),
            ("alpha_t", None),
            ("energy_j_per_m", None),
            ("charge_c_per_m", None),
            ("k", None),
            ("r", None),
            ("high_side", None),
            // v2.12.0 review findings 3 and 5: suffixes that are not units.
            ("c_t", Some("1")),
            ("k_v", Some("1")),
            ("k_bias", Some("1")),
            ("delta_t", Some("K")),
            ("delta_t_max", Some("K")),
            ("l_m", Some("H")),
            ("l_leak", Some("H")),
            ("v_0_tc", None),
            ("r_tc", None),
            ("r_ds_on_tc", None),
            ("l_s", None),
            ("c_s", None),
            ("h_s", None),
            ("omega_d_rad_s", None),
            ("b_ac", Some("T")),
            ("b_dc", Some("T")),
            ("b_sat", Some("T")),
            ("p_core", Some("W")),
            ("p_winding", Some("W")),
            ("p_total", Some("W")),
            ("r_dc", Some("Ω")),
            ("l_dc", Some("H")),
            ("l_secant", Some("H")),
            ("l_g", Some("m")),
            ("v_0_ref", Some("V")),
            ("t_on_s", Some("s")),
        ] {
            assert_eq!(key_dimension(key), dim, "{key}");
        }
    }

    #[test]
    fn cited_counts_numbers_from_tool_results() {
        let tool = r#"{"total_w":12.3456,"t_j_c":73.21}"#;
        assert_eq!(cited("P = 12.3 W at 73 °C, 5 parts, 48 V", &[tool]), 2);
        assert_eq!(cited("No tool fits this question.", &[tool]), 0);
    }

    #[test]
    fn small_integers_years_and_code_are_exempt() {
        assert!(flagged(
            "1. Call the tool.\n2. Read the 6 devices of the B6 bridge in 3 steps (2026).",
            &[]
        )
        .is_empty());
        // With a unit or a decimal part, small numbers are checked.
        assert_eq!(flagged("5 W and 2.0", &[]), vec!["5 W", "2.0"]);
        // Larger plain integers are checked.
        assert_eq!(flagged("11 devices", &[]), vec!["11"]);
        // Code spans hold arguments and ids, not claims.
        assert!(flagged("Called `buck_losses` with `{\"v_in\": 48}`.", &[]).is_empty());
        assert!(flagged("```json\n{\"f_sw\": 200000}\n```", &[]).is_empty());
    }
}
