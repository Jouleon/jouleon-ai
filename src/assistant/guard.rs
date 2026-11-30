//! Number guard: every number in an assistant answer must be traceable to a tool result or to
//! the user's own messages (strategy §7: "the AI never calculates").
//!
//! The guard does not judge whether an answer is right; it marks numbers that the model may have
//! made up or computed itself, so the UI can show them as unverified.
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
//! **Matching:** an answer number is traceable if some reading of it lies within one unit of its
//! last shown digit of some source number (after prefix conversion), plus a relative 1e-9.
//! `12.3 W` matches 12.34 and 12.36 (rounded or truncated), `1.2 kW` matches 1234 W, but `1200 W`
//! does not match 1234 W (trailing zeros of an integer count as shown digits). Units are not
//! compared, because tool results carry the unit in the key (`"total_w"`) rather than next to
//! the value.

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

/// Sorted, deduplicated magnitudes of all readings of the source numbers.
fn known_values(tool_results: &[&str], user_texts: &[&str]) -> Vec<f64> {
    let mut known: Vec<f64> = tool_results
        .iter()
        .flat_map(|s| scan(s, false, false))
        .chain(user_texts.iter().flat_map(|s| scan(s, false, true)))
        .flat_map(|n| n.readings.into_iter().map(|r| r.value.abs()))
        .filter(|v| v.is_finite())
        .collect();
    known.sort_by(f64::total_cmp);
    known.dedup();
    known
}

/// True if a reading of `n` lies within its tolerance of a value in the sorted `known`.
fn traceable(n: &Found, known: &[f64]) -> bool {
    n.readings.iter().any(|r| {
        let v = r.value.abs();
        let tol = r.tol + 1e-9 * v;
        let lo = known.partition_point(|&k| k < v - tol);
        known.get(lo).is_some_and(|&k| k <= v + tol)
    })
}

/// One way to read a number: SI value and the tolerance of one unit in its last shown digit.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Reading {
    value: f64,
    tol: f64,
}

/// A number found by [`scan`].
#[derive(Debug, Clone, PartialEq)]
struct Found {
    start: usize,
    end: usize,
    readings: Vec<Reading>,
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

/// Units the scanner recognises, with the power the prefix is raised to (`mm²` = (1e-3)² m²).
const UNITS: &[(&str, i32)] = &[
    ("W", 1),
    ("V", 1),
    ("A", 1),
    ("Ω", 1),
    ("Ohm", 1),
    ("ohm", 1),
    ("H", 1),
    ("F", 1),
    ("J", 1),
    ("s", 1),
    ("Hz", 1),
    ("K", 1),
    ("K/W", 1),
    ("J/K", 1),
    ("S", 1),
    ("S/m", 1),
    ("m", 1),
    ("m²", 2),
    ("m³", 3),
    ("T", 1),
    ("Wb", 1),
    ("Ω/m", 1),
    ("H/m", 1),
    ("Ω·m", 1),
    ("W/m³", 1),
    ("VA", 1),
    ("Wh", 1),
];

/// How a unit token after a number scales its value.
enum Unit {
    /// No unit token, or a word that is not a unit (`10 devices`).
    None,
    /// A known unit; factor to the base unit (prefix included).
    Factor(f64),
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
    if UNITS.iter().any(|(u, _)| *u == token) {
        return Some(Unit::Factor(1.0));
    }
    let mut chars = token.chars();
    let first = chars.next()?;
    let rest = chars.as_str();
    let (_, factor) = PREFIXES.iter().find(|(p, _)| *p == first)?;
    let (_, power) = UNITS.iter().find(|(u, _)| *u == rest)?;
    Some(Unit::Factor(factor.powi(*power)))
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
                Unit::Factor(f) => readings.push((base.0 * f, base.1 * f)),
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
        out.push(Found {
            start,
            end,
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
