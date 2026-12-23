//! Typed commands that give the same [`AppAction`]s as the assistant's tool calls
//! (jouleon/jouleon#381), so that everything the assistant can do in the app also works without
//! a language model.
//!
//! | Command | German | Action |
//! |---|---|---|
//! | `/new buck v_in=48 v_out=12` | `/neu` | new project from a template, with values |
//! | `/open buck-inductor`, `/open 1` | `/öffnen` | example by id, or number in the recent list from 1 |
//! | `/calc` | `/rechnen` | calculate |
//! | `/show results` | `/zeige` | open a view |
//! | `/plot v(out), i(L1)` | `/plot` | plot signals or expressions |
//! | `/undo` | `/zurück` | take back the last change |
//! | `/report`, `/help` | `/bericht`, `/hilfe` | open the report or the help view |
//! | `f_sw 400k`, `v_in = 48 V, i_out = 20` | same | change values of the open project |
//!
//! Every command word works in both languages. A text that is neither a command nor a change of
//! a known parameter gives `None`: it is a question for the assistant or a search. Numbers may
//! have an SI prefix, the parameter's unit and a decimal comma (`400k`, `4,7 µH`, `50 %`).

use jouleon_io::{find_parameter, Edit, EditValue, EditableParameter, Project, TemplateTopology};

use crate::app_actions::{template_from_name, AppAction, NewProject, OpenProject, APP_VIEWS};
use crate::assistant::Language;

/// What the parser knows about the app.
#[derive(Debug, Clone, Copy, Default)]
pub struct CommandContext<'a> {
    /// The open project; without one, no parameter is known.
    pub project: Option<&'a Project>,
    /// Further names of parameters, views and templates as the app shows them, as (name, key):
    /// `("Schaltfrequenz", "f_sw")`, `("Ergebnisse", "results")`.
    pub names: &'a [(String, String)],
    /// Ids of the bundled examples, for the completion.
    pub examples: &'a [String],
}

impl CommandContext<'_> {
    /// The key that the app's display name `name` stands for, or `name` itself.
    fn key<'b>(&'b self, name: &'b str) -> &'b str {
        let n = plain(name);
        self.names
            .iter()
            .find(|(shown, _)| plain(shown) == n)
            .map_or(name.trim(), |(_, key)| key)
    }
}

/// Why a command cannot be run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandError {
    /// `/…` with an unknown word.
    UnknownCommand(String),
    /// The command needs something after its word; holds an example of the whole command.
    Incomplete(&'static str),
    /// No such template, with the text given.
    UnknownTemplate(String),
    /// No such view, with the text given.
    UnknownView(String),
    /// Not a number with an optional SI prefix and the unit of the parameter.
    NotANumber {
        /// Parameter key.
        parameter: String,
        /// The value as typed.
        value: String,
        /// SI unit of the parameter, `"1"` for none.
        unit: &'static str,
    },
    /// A message of the project editing or of the action itself (English).
    Other(String),
}

impl CommandError {
    /// The message for the user.
    pub fn message(&self, language: Language) -> String {
        let de = language == Language::German;
        let views = || APP_VIEWS.join(", ");
        let templates = || {
            let all: Vec<&str> = TemplateTopology::ALL.iter().map(|t| t.name()).collect();
            all.join(", ")
        };
        match self {
            Self::UnknownCommand(c) if de => format!(
                "Den Befehl {c} gibt es nicht. Befehle: /neu, /öffnen, /rechnen, /zeige, /plot, \
                 /zurück, /bericht, /hilfe."
            ),
            Self::UnknownCommand(c) => format!(
                "There is no command {c}. Commands: /new, /open, /calc, /show, /plot, /undo, \
                 /report, /help."
            ),
            Self::Incomplete(example) if de => {
                format!("Der Befehl ist unvollständig, Beispiel: {example}")
            }
            Self::Incomplete(example) => format!("The command is incomplete, example: {example}"),
            Self::UnknownTemplate(t) if de => {
                format!(
                    "Die Vorlage „{t}“ gibt es nicht. Vorlagen: {}.",
                    templates()
                )
            }
            Self::UnknownTemplate(t) => {
                format!("There is no template \"{t}\". Templates: {}.", templates())
            }
            Self::UnknownView(v) if de => {
                format!("Die Ansicht „{v}“ gibt es nicht. Ansichten: {}.", views())
            }
            Self::UnknownView(v) => format!("There is no view \"{v}\". Views: {}.", views()),
            Self::NotANumber {
                parameter,
                value,
                unit,
            } => {
                let unit = match (*unit, de) {
                    ("1", true) => "ohne Einheit".to_string(),
                    ("1", false) => "without unit".to_string(),
                    (u, _) => format!("in {u}"),
                };
                let start = value.trim_start_matches(['-', '+']);
                let end = start
                    .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | ',')))
                    .unwrap_or(start.len());
                match (grouped(&start[..end]), de) {
                    (false, true) => {
                        format!("{parameter} braucht eine Zahl {unit}, nicht „{value}“.")
                    }
                    (false, false) => {
                        format!("{parameter} needs a number {unit}, not \"{value}\".")
                    }
                    (true, true) => format!(
                        "{parameter}: „{value}“ ist mehrdeutig. Tausender bitte ohne Trennzeichen \
                         schreiben (200000 oder 200k), drei Nachkommastellen mit einer Null \
                         dahinter (48,1250)."
                    ),
                    (true, false) => format!(
                        "{parameter}: \"{value}\" is ambiguous. Write thousands without a \
                         separator (200000 or 200k) and three decimals with a zero behind them \
                         (48.1250)."
                    ),
                }
            }
            Self::Other(m) => m.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Word {
    New,
    Open,
    Calculate,
    Show,
    Plot,
    Undo,
    Report,
    Help,
}

/// The command words: English (first: the one the completion offers), then German.
const WORDS: [(Word, &[&str], &[&str]); 8] = [
    (Word::New, &["new"], &["neu"]),
    (Word::Open, &["open"], &["öffnen", "oeffnen"]),
    (
        Word::Calculate,
        &["calc", "calculate", "run"],
        &["rechnen", "berechnen"],
    ),
    (
        Word::Show,
        &["show", "view"],
        &["zeige", "zeigen", "ansicht"],
    ),
    (Word::Plot, &["plot"], &["plot"]),
    (
        Word::Undo,
        &["undo"],
        &["zurück", "zurueck", "rückgängig", "rueckgaengig"],
    ),
    (Word::Report, &["report"], &["bericht"]),
    (Word::Help, &["help", "?"], &["hilfe"]),
];

/// Lower case, letters and digits only.
fn plain(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Reads `text` as a command or as a change of parameters; `None` if it is neither.
pub fn parse(text: &str, context: &CommandContext) -> Option<Result<AppAction, CommandError>> {
    let text = text.trim();
    match text.strip_prefix('/') {
        Some(command) => Some(slash(command, context)),
        None => changes(text, context),
    }
}

fn slash(command: &str, context: &CommandContext) -> Result<AppAction, CommandError> {
    let (word, rest) = command
        .split_once(char::is_whitespace)
        .unwrap_or((command, ""));
    let rest = rest.trim();
    let lower = word.to_lowercase();
    let Some((word, ..)) = WORDS
        .iter()
        .find(|(_, en, de)| en.contains(&lower.as_str()) || de.contains(&lower.as_str()))
    else {
        return Err(CommandError::UnknownCommand(format!("/{word}")));
    };
    let view = |v: &str| AppAction::open_view(v).map_err(CommandError::Other);
    match word {
        Word::Calculate => Ok(AppAction::Calculate),
        Word::Undo => Ok(AppAction::Undo),
        Word::Report => view("report"),
        Word::Help => view("help"),
        Word::Show if rest.is_empty() => Err(CommandError::Incomplete("/show results")),
        Word::Show => {
            let key = plain(context.key(rest));
            view(&key).map_err(|_| CommandError::UnknownView(rest.into()))
        }
        Word::Plot if rest.is_empty() => Err(CommandError::Incomplete("/plot v(out), i(L1)")),
        Word::Plot => AppAction::plot(split_top_level(rest)).map_err(CommandError::Other),
        Word::Open if rest.is_empty() => Err(CommandError::Incomplete("/open buck-inductor")),
        Word::Open => Ok(AppAction::OpenProject(match rest.parse::<usize>() {
            Ok(n) if n > 0 => OpenProject::Recent(n - 1),
            _ => OpenProject::Example(context.key(rest).into()),
        })),
        Word::New if rest.is_empty() => Err(CommandError::Incomplete("/new buck v_in=48 v_out=12")),
        Word::New => new(rest, context),
    }
}

/// `half bridge v_dc=400, f_sw 100k`: the longest template name at the start, then values.
fn new(rest: &str, context: &CommandContext) -> Result<AppAction, CommandError> {
    let ends = rest
        .char_indices()
        .filter(|(_, c)| c.is_whitespace())
        .map(|(i, _)| i)
        .chain([rest.len()]);
    let found = ends
        .filter_map(|end| template_from_name(context.key(&rest[..end])).map(|t| (t, end)))
        .next_back();
    let Some((topology, end)) = found else {
        let name = rest.split_whitespace().next().unwrap_or(rest);
        return Err(CommandError::UnknownTemplate(name.into()));
    };
    let values = rest[end..].trim();
    let project = jouleon_io::template_default_project(topology);
    let known = CommandContext {
        project: Some(&project),
        ..*context
    };
    let values = if values.is_empty() {
        Vec::new()
    } else {
        match changes(values, &known) {
            Some(Ok(AppAction::ChangeProject(edits))) => edits,
            Some(Err(e)) => return Err(e),
            _ => return Err(CommandError::Incomplete("/new buck v_in=48 v_out=12")),
        }
    };
    Ok(AppAction::NewProject {
        source: NewProject::Template { topology, values },
        name: None,
    })
}

/// Splits at commas and semicolons outside of parentheses; blank parts are left out.
fn split_top_level(text: &str) -> Vec<String> {
    let mut parts = vec![String::new()];
    let mut depth = 0i32;
    for c in text.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' | ';' if depth <= 0 => {
                parts.push(String::new());
                continue;
            }
            _ => {}
        }
        if let Some(p) = parts.last_mut() {
            p.push(c);
        }
    }
    parts
        .iter()
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect()
}

/// Reads `f_sw 400k, v_in = 48 V`. `None` if some part is not a change, so that a sentence that
/// only starts with a parameter name stays a question.
fn changes(text: &str, context: &CommandContext) -> Option<Result<AppAction, CommandError>> {
    let project = context.project?;
    let mut edits = Vec::new();
    for part in statements(text) {
        match change(&part, project, context)? {
            Ok(mut e) => edits.append(&mut e),
            Err(e) => return Some(Err(e)),
        }
    }
    (!edits.is_empty()).then_some(Ok(AppAction::ChangeProject(edits)))
}

/// `text` split at `;`, line ends and those commas that are not a decimal comma (a digit on
/// both sides: `4,7`).
fn statements(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut parts = vec![String::new()];
    for (i, &c) in chars.iter().enumerate() {
        let decimal = c == ','
            && i > 0
            && chars[i - 1].is_ascii_digit()
            && chars.get(i + 1).is_some_and(char::is_ascii_digit);
        if matches!(c, ';' | '\n') || (c == ',' && !decimal) {
            parts.push(String::new());
        } else if let Some(p) = parts.last_mut() {
            p.push(c);
        }
    }
    parts.retain(|p| !p.trim().is_empty());
    parts
}

/// One statement: `name = value`, `name value`, or several `name=value` separated by spaces.
fn change(
    text: &str,
    project: &Project,
    context: &CommandContext,
) -> Option<Result<Vec<Edit>, CommandError>> {
    let find = |name: &str| find_parameter(project, context.key(name)).ok();
    if text.matches('=').count() > 1 {
        // `v_in=48 v_out=12`: each value ends where the next name starts.
        let mut edits = Vec::new();
        let mut rest = text;
        while !rest.trim().is_empty() {
            let (name, after) = rest.split_once('=')?;
            let p = find(name)?;
            let end = match after.find('=') {
                Some(next) => after[..next].trim_end().rfind(char::is_whitespace)?,
                None => after.len(),
            };
            match value(&p, after[..end].trim(), true)? {
                Ok(v) => edits.push(Edit::new(p.key, v)),
                Err(e) => return Some(Err(e)),
            }
            rest = &after[end..];
        }
        return Some(Ok(edits));
    }
    if let Some((name, v)) = text.split_once('=') {
        let p = find(name)?;
        return Some(value(&p, v.trim(), true)?.map(|v| vec![Edit::new(p.key, v)]));
    }
    // `name value`: the name may have spaces ("Switching frequency 400 kHz"), so try the
    // longest one first.
    let ends: Vec<usize> = text
        .char_indices()
        .filter(|(_, c)| c.is_whitespace())
        .map(|(i, _)| i)
        .collect();
    for end in ends.into_iter().rev() {
        let (name, v) = (&text[..end], text[end..].trim());
        if let Some(p) = find(name) {
            return Some(value(&p, v, false)?.map(|v| vec![Edit::new(p.key, v)]));
        }
    }
    None
}

/// The value of `p`. Without an equals sign (`explicit` false) only a text that looks like a
/// value counts, else `None`: "v_in is too high" is not a change.
fn value(
    p: &EditableParameter,
    text: &str,
    explicit: bool,
) -> Option<Result<EditValue, CommandError>> {
    if p.unit.is_empty() {
        let one_word = !text.contains(char::is_whitespace);
        let ok = if !p.choices.is_empty() {
            if let Some(c) = p.choices.iter().find(|c| plain(c) == plain(text)) {
                return Some(Ok(EditValue::from(*c)));
            }
            explicit
        } else if p.is_part {
            // A library id has a digit or a hyphen.
            explicit || (one_word && text.contains(|c: char| c.is_ascii_digit() || c == '-'))
        } else {
            explicit
        };
        return ok.then(|| Ok(EditValue::from(text)));
    }
    match number(text, p.unit) {
        Some(x) => Some(Ok(EditValue::Number(x))),
        None => {
            let starts_like_a_number = text
                .trim_start_matches(['-', '+', '.'])
                .starts_with(|c: char| c.is_ascii_digit());
            let short = text.split_whitespace().count() <= 2;
            (explicit || (starts_like_a_number && short)).then(|| {
                Err(CommandError::NotANumber {
                    parameter: p.key.clone(),
                    value: text.into(),
                    unit: p.unit,
                })
            })
        }
    }
}

/// True for digits that may be grouped by thousands: `200.000`, `12,500`, `1,000,000`. The same
/// text can mean 200 in one country and 200 000 in another.
fn grouped(digits: &str) -> bool {
    let mut parts = digits.split(['.', ',']);
    let head = parts.next().unwrap_or_default();
    let mut groups = parts.peekable();
    (1..=3).contains(&head.len())
        && !head.starts_with('0')
        && groups.peek().is_some()
        && groups.all(|g| g.len() == 3 && g.bytes().all(|b| b.is_ascii_digit()))
}

/// `text` as a number in `unit`: `400k`, `400 kHz`, `4,7µ`, `0.5`, `50 %` (dimensionless),
/// `1.5 K/W`, `55 °C`, `10mm`. `None` for anything else, also for another unit.
///
/// The SI prefix scales the number by a power of ten and nothing else is computed. A lone `m`
/// is milli, except for a length, where it is metre. Digits that may be grouped by thousands
/// (`200.000`) are refused for a unit that takes SI prefixes, unless a prefix follows (`1.234k`).
pub fn number(text: &str, unit: &str) -> Option<f64> {
    let text = text.trim().replace('\u{2212}', "-");
    // The longest start that reads as a number; an exponent needs a digit (`2e3`).
    let bytes = text.as_bytes();
    let mut end = 0;
    let mut seen_exponent = false;
    while end < bytes.len() {
        let c = bytes[end];
        let next = bytes.get(end + 1).copied().unwrap_or(b' ');
        let after = bytes.get(end + 2).copied().unwrap_or(b' ');
        let sign_ok = end == 0 || matches!(bytes[end - 1], b'e' | b'E');
        let ok = c.is_ascii_digit()
            || (matches!(c, b'.' | b',') && !seen_exponent)
            || (matches!(c, b'+' | b'-') && sign_ok)
            || (matches!(c, b'e' | b'E')
                && !seen_exponent
                && end > 0
                && (next.is_ascii_digit()
                    || (matches!(next, b'+' | b'-') && after.is_ascii_digit())));
        if !ok {
            break;
        }
        seen_exponent |= matches!(c, b'e' | b'E');
        end += 1;
    }
    let digits = text[..end].replace(',', ".");
    let x: f64 = digits.parse().ok()?;
    let suffix = text[end..].trim();
    let suffix = suffix
        .replace(['μ', 'u'], "µ")
        .replace("Ohm", "Ω")
        .replace("ohm", "Ω");
    let suffix = suffix.replace('\u{2126}', "Ω");
    if unit == "1" {
        return match suffix.as_str() {
            "" => Some(x),
            "%" => Some(x / 100.0),
            _ => None,
        };
    }
    if unit == "°C" {
        return matches!(suffix.as_str(), "" | "°C" | "C" | "°").then_some(x);
    }
    if suffix.is_empty() || suffix == unit {
        let ambiguous = !unit.contains('/') && grouped(text[..end].trim_start_matches(['-', '+']));
        return (!ambiguous).then_some(x);
    }
    let prefix = suffix.strip_suffix(unit).unwrap_or(&suffix);
    // Thermal resistances and heat capacities have compound units: no bare prefix.
    if unit.contains('/') && prefix == suffix {
        return None;
    }
    let exponent = match prefix.trim_end() {
        "p" => -12,
        "n" => -9,
        "µ" => -6,
        "m" => -3,
        "k" | "K" => 3,
        "M" => 6,
        "G" => 9,
        _ => return None,
    };
    // Through the decimal text, so that 4.7 µ is the number 4.7e-6 and not a rounded product.
    let (mantissa, e) = match digits.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().ok()?),
        None => (digits.as_str(), 0),
    };
    format!("{mantissa}e{}", e + exponent).parse().ok()
}

/// One entry of the completion list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    /// The whole input after the entry is taken.
    pub text: String,
    /// The part that is new, for the list.
    pub label: String,
    /// What it is: the name in the app, or the current value of a parameter.
    pub detail: String,
}

/// Largest number of entries of [`complete`] (count).
pub const MAX_COMPLETIONS: usize = 8;

/// What `text` can go on with: command words, templates, examples and views after a `/`,
/// parameters of the open project at the start and after a comma. Empty if nothing fits, so for
/// an ordinary sentence.
pub fn complete(text: &str, context: &CommandContext, language: Language) -> Vec<Completion> {
    let text = text.trim_start();
    let mut out = Vec::new();
    let named = |key: &str| {
        context
            .names
            .iter()
            .find(|(_, k)| k == key)
            .map_or_else(String::new, |(name, _)| name.clone())
    };
    let mut push = |head: &str, label: &str, tail: &str, detail: String| {
        if out.len() < MAX_COMPLETIONS {
            out.push(Completion {
                text: format!("{head}{label}{tail}"),
                label: label.into(),
                detail,
            });
        }
    };
    let Some(command) = text.strip_prefix('/') else {
        let start = text.rfind([',', ';', '\n']).map_or(0, |i| i + 1);
        let start = start + (text[start..].len() - text[start..].trim_start().len());
        for p in parameters(&text[start..], context) {
            push(&text[..start], &p.key, " ", detail(&p, &named(&p.key)));
        }
        return out;
    };
    let Some((word, rest)) = command.split_once(char::is_whitespace) else {
        let typed = command.to_lowercase();
        for (_, en, de) in WORDS {
            let (own, other) = match language {
                Language::English => (en, de),
                Language::German => (de, en),
            };
            if own.iter().chain(other).any(|w| w.starts_with(&typed)) {
                push("/", own[0], " ", String::new());
            }
        }
        return out;
    };
    let lower = word.to_lowercase();
    let word = WORDS
        .iter()
        .find(|(_, en, de)| en.contains(&lower.as_str()) || de.contains(&lower.as_str()));
    let rest = rest.trim_start();
    let head = &text[..text.len() - rest.len()];
    let typed = plain(rest);
    let fits = |key: &str| plain(key).starts_with(&typed) || plain(&named(key)).starts_with(&typed);
    match word.map(|(w, ..)| w) {
        Some(Word::New) => {
            for t in TemplateTopology::ALL.iter().filter(|t| fits(t.name())) {
                push(head, t.name(), " ", named(t.name()));
            }
        }
        Some(Word::Open) => {
            for id in context.examples.iter().filter(|id| fits(id)) {
                push(head, id, "", named(id));
            }
        }
        Some(Word::Show) => {
            for v in APP_VIEWS.iter().filter(|v| fits(v)) {
                push(head, v, "", named(v));
            }
        }
        _ => {}
    }
    out
}

/// The parameters whose key, symbol or shown name starts with `typed` (not blank).
fn parameters(typed: &str, context: &CommandContext) -> Vec<EditableParameter> {
    let typed = plain(typed);
    let Some(project) = context.project.filter(|_| !typed.is_empty()) else {
        return Vec::new();
    };
    jouleon_io::editable_parameters(project)
        .into_iter()
        .filter(|p| {
            plain(&p.key).starts_with(&typed)
                || plain(&p.symbol).starts_with(&typed)
                || context
                    .names
                    .iter()
                    .any(|(name, key)| *key == p.key && plain(name).starts_with(&typed))
        })
        .collect()
}

/// `Switching frequency, 200000 Hz`: name in the app and current value.
fn detail(p: &EditableParameter, name: &str) -> String {
    let value = p
        .value
        .as_ref()
        .map_or_else(String::new, |v| v.display(p.unit));
    [name, &value]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(", ")
}
