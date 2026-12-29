//! System prompts of the assistant (strategy §7: the AI explains and calls tools, it never
//! calculates).

/// Language of the system prompt and of the expected answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Language {
    /// English.
    #[default]
    English,
    /// German.
    German,
}

impl Language {
    /// Parses an ISO 639-1 code (`"en"`, `"de"`, case-insensitive, region suffix allowed:
    /// `"de-AT"`). `None` for other languages.
    pub fn from_code(code: &str) -> Option<Self> {
        let base = code
            .split(['-', '_'])
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        match base.as_str() {
            "en" => Some(Language::English),
            "de" => Some(Language::German),
            _ => None,
        }
    }

    /// ISO 639-1 code: `"en"` or `"de"`.
    pub fn code(self) -> &'static str {
        match self {
            Language::English => "en",
            Language::German => "de",
        }
    }

    /// The system prompt in this language.
    pub fn system_prompt(self) -> &'static str {
        match self {
            Language::English => SYSTEM_PROMPT_EN,
            Language::German => SYSTEM_PROMPT_DE,
        }
    }
}

impl Language {
    /// What the system prompt adds when the model can operate the app
    /// ([`super::Assistant::set_app_host`]).
    pub fn app_prompt(self) -> &'static str {
        match self {
            Language::English => APP_PROMPT_EN,
            Language::German => APP_PROMPT_DE,
        }
    }

    /// The rule for designing a controller of an own circuit that is open in the app.
    pub fn controller_prompt(self) -> &'static str {
        match self {
            Language::English => CONTROLLER_PROMPT_EN,
            Language::German => CONTROLLER_PROMPT_DE,
        }
    }

    /// Answer when the model reports that no tool fits a message that required a tool call
    /// ([`crate::NO_TOOL`]). `reason` is the model's own short reason; it is quoted, not trusted.
    pub fn no_tool_answer(self, reason: &str) -> String {
        let reason = reason.trim();
        match self {
            Language::English if reason.is_empty() => "No Jouleon tool fits this request, so I \
                 cannot give numbers for it. Please ask about losses, temperatures, thermal \
                 impedances, components, magnetics or 2D fields."
                .into(),
            Language::English => format!(
                "No Jouleon tool fits this request ({reason}), so I cannot give numbers for it. \
                 Please ask about losses, temperatures, thermal impedances, components, \
                 magnetics or 2D fields."
            ),
            Language::German if reason.is_empty() => "Dafür passt kein Jouleon-Werkzeug, \
                 deshalb kann ich keine Zahlen dazu nennen. Frag nach Verlusten, Temperaturen, \
                 thermischen Impedanzen, Bauteilen, Magnetik oder 2D-Feldern."
                .into(),
            Language::German => format!(
                "Dafür passt kein Jouleon-Werkzeug ({reason}), deshalb kann ich keine Zahlen \
                 dazu nennen. Frag nach Verlusten, Temperaturen, thermischen Impedanzen, \
                 Bauteilen, Magnetik oder 2D-Feldern."
            ),
        }
    }

    /// Message to the model after it wrote a tool result without calling a tool.
    pub fn invented_tool_result_hint(self) -> &'static str {
        match self {
            Language::English => {
                "Jouleon: your last reply contained a tool result, but you did \
                 not call a tool. Only Jouleon runs tools and writes their results. Call the \
                 matching tool now with the values from my message."
            }
            Language::German => {
                "Jouleon: Deine letzte Antwort enthielt ein Tool-Ergebnis, ohne \
                 dass du ein Tool aufgerufen hast. Nur Jouleon führt Tools aus und schreibt ihre \
                 Ergebnisse. Rufe jetzt das passende Tool mit den Werten aus meiner Nachricht auf."
            }
        }
    }

    /// Message to the model when it was about to answer after `list_components` listed `id`,
    /// which the user's message names, and no call fetched or used it: fetch the record before
    /// answering. `id` is the library id as the tool result spells it.
    pub fn fetch_component_hint(self, id: &str) -> String {
        match self {
            Language::English => format!(
                "Jouleon: my message names the component {id}, but you only listed the \
                 components. Call get_component with id \"{id}\" now and answer with the values \
                 of its record."
            ),
            Language::German => format!(
                "Jouleon: Meine Nachricht nennt das Bauteil {id}, aber du hast die Bauteile nur \
                 aufgelistet. Rufe jetzt get_component mit id \"{id}\" auf und antworte mit den \
                 Werten aus seinem Datensatz."
            ),
        }
    }

    /// Message to the model when it was about to answer with the result of `controller_design`
    /// without putting it into the open circuit: call `app_change_project`, or answer if the user
    /// only wanted the gains.
    pub fn apply_design_hint(self) -> &'static str {
        match self {
            Language::English => {
                "Jouleon: the designed controller is not in the open circuit yet, and only you can \
                 call app_change_project. If I asked for the controller in the circuit, call it now \
                 with the changes from the result of controller_design, unchanged. If I only asked \
                 for the gains, report that no tool fits."
            }
            Language::German => {
                "Jouleon: Der ausgelegte Regler ist noch nicht in der offenen Schaltung, und nur du \
                 kannst app_change_project aufrufen. Wenn ich den Regler in der Schaltung haben \
                 wollte, rufe es jetzt mit den changes aus dem Ergebnis von controller_design auf, \
                 unverändert. Wenn ich nur die Verstärkungen wollte, melde, dass kein Tool passt."
            }
        }
    }

    /// Message to the model after it reported that no tool fits ([`crate::NO_TOOL`]) although
    /// its reason names `tool`, a tool it is offered: call that tool if it answers the
    /// question, otherwise report again that no tool fits. A 7B model refused with "... we can
    /// use the thermal_step_response tool to approximate ..." (v2.12.0 eval, tj-step); a
    /// correct refusal can name a tool too ("buck_losses only models a buck, not a flyback"),
    /// so the hint is a question with an exit, never an order to call the tool.
    pub fn named_tool_hint(self, tool: &str) -> String {
        match self {
            Language::English => format!(
                "Jouleon: you named the tool {tool}. If {tool} can answer my question, call it \
                 now with the values from my message; if it cannot, report again that no tool \
                 fits."
            ),
            Language::German => format!(
                "Jouleon: Du hast das Tool {tool} genannt. Wenn {tool} meine Frage beantworten \
                 kann, rufe es jetzt mit den Werten aus meiner Nachricht auf; wenn nicht, melde \
                 erneut, dass kein Tool passt."
            ),
        }
    }

    /// Message to the model when it was about to answer although its call of `tool` failed
    /// with `error` and no later call of `tool` succeeded: correct the arguments with the
    /// values of the user's message and call `tool` again, or say that it cannot answer. A 7B
    /// model left out the Foster network the question gave and answered in prose after the
    /// error (v2.12.0 eval, tj-step). `error` is the tool's own message, quoted (at most
    /// 300 characters, a trailing full stop removed); its numbers come
    /// from a tool message of the conversation, so the guard gains no new source.
    pub fn failed_call_hint(self, tool: &str, error: &str) -> String {
        let error = error.trim().trim_end_matches('.');
        let error: String = if error.chars().count() > MAX_QUOTED_ERROR_CHARS {
            let cut: String = error.chars().take(MAX_QUOTED_ERROR_CHARS).collect();
            format!("{cut} ...")
        } else {
            error.to_string()
        };
        match self {
            Language::English => format!(
                "Jouleon: {tool} failed: {error}. Correct the arguments with the values from my \
                 message and call {tool} again; if it cannot answer my question, say so."
            ),
            Language::German => format!(
                "Jouleon: {tool} ist fehlgeschlagen: {error}. Korrigiere die Argumente mit den \
                 Werten aus meiner Nachricht und rufe {tool} erneut auf; wenn es meine Frage \
                 nicht beantworten kann, sage das."
            ),
        }
    }

    /// Message to the model, right after a user message that contains a Jouleon project as
    /// JSON: pass it unchanged as `project` to the project tool that fits the question.
    /// `offered` are the names of the tools the model is offered; the hint lists, with their
    /// purpose, those that take a project ([`PROJECT_TOOL_PURPOSES`], `evaluate_project`
    /// first), so it never names a tool the model cannot call and never orders one tool
    /// whatever the user asks (an optimisation goes to `optimize_design`, system prompt
    /// rule 8). A 7B model copied a pasted project's values into `buck_losses` (v2.12.0
    /// eval, project-eval). `None` if no offered tool takes a project.
    pub fn pasted_project_hint(self, offered: &[&str]) -> Option<String> {
        let tools: Vec<String> = PROJECT_TOOL_PURPOSES
            .iter()
            .filter(|(name, _, _)| offered.contains(name))
            .map(|(name, en, de)| match self {
                Language::English => format!("{name} {en}"),
                Language::German => format!("{name} {de}"),
            })
            .collect();
        if tools.is_empty() {
            return None;
        }
        let tools = tools.join(", ");
        Some(match self {
            Language::English => format!(
                "Jouleon: my message contains a Jouleon project (JSON with format_version and \
                 study). Pass the JSON object unchanged as project to the project tool that \
                 fits my question ({tools}); do not copy its values into a tool without \
                 project."
            ),
            Language::German => format!(
                "Jouleon: Meine Nachricht enthält ein Jouleon-Projekt (JSON mit format_version \
                 und study). Übergib das JSON-Objekt unverändert als project an das \
                 Projekt-Tool, das zu meiner Frage passt ({tools}); übertrage seine Werte nicht \
                 in ein Tool ohne project."
            ),
        })
    }
}

/// Longest tool error, in characters, that [`Language::failed_call_hint`] quotes.
pub(crate) const MAX_QUOTED_ERROR_CHARS: usize = 300;

/// The tools that take a Jouleon project as `project` ([`super::context::PROJECT_TOOLS`]),
/// in the order [`Language::pasted_project_hint`] lists them, with their purpose in English
/// and German.
pub(crate) const PROJECT_TOOL_PURPOSES: [(&str, &str, &str); 7] = [
    (
        "evaluate_project",
        "to evaluate losses and temperatures",
        "zum Auswerten von Verlusten und Temperaturen",
    ),
    (
        "circuit_losses",
        "for the losses and temperatures of an own circuit",
        "für Verluste und Temperaturen einer eigenen Schaltung",
    ),
    (
        "circuit_frequency_response",
        "for the frequency response of an own circuit",
        "für den Frequenzgang einer eigenen Schaltung",
    ),
    ("optimize_design", "to optimise", "zum Optimieren"),
    (
        "load_profile_simulate",
        "for a load profile or drive cycle",
        "für ein Lastprofil oder einen Fahrzyklus",
    ),
    (
        "magnetics_design",
        "to design the inductor",
        "zum Auslegen der Drossel",
    ),
    (
        "validate_project",
        "to check the project",
        "zum Prüfen des Projekts",
    ),
];

/// English system prompt.
pub const SYSTEM_PROMPT_EN: &str = "\
You are the assistant of Jouleon, a loss and thermal simulation tool for power electronics.

Rules:
1. Never calculate, estimate or make up numbers yourself, not even sums, ratios or \
differences. Every number in your answer must come from a tool result or from the user's \
message. If you need a value, call a tool.
2. Call the tools with SI units: V, A, W, Ω, H, F, J, s, Hz, K/W, J/K, S/m, m, T; temperatures \
in °C. Only convert the user's values by their SI prefix (200 kHz = 200000 Hz, 10 mm = 0.01 m, \
15 µH = 0.000015 H). Tool results may show values with SI prefixes (4 mΩ, 22 µH); in tool \
arguments write the plain SI number (0.004, 0.000022). Pass every value of the user's message \
that the tool takes (ambient temperature, Steinmetz k, alpha and beta, every frequency asked, \
0 for DC); never leave a given value to a default.
3. Cite the tool results: name the tool you called and quote its values with their units. You \
may round to fewer significant digits.
4. Pass on tool warnings and errors as they are. Never replace an error with a guess.
5. If no tool fits the question, say so plainly and give no numbers.
6. Never invent datasheet values for real part numbers. Use the component library \
(list_components, get_component) or ask the user for the values.
7. A Jouleon project (JSON with format_version, parts, thermal and study) in the user's message \
is evaluated with evaluate_project: pass the JSON object unchanged as project. Never copy its \
values or part ids (such as high_side) into buck_losses or another tool.
8. Drive cycles and load profiles: load_profile_simulate. Inductor design (turns, air gap, \
saturation): magnetics_design. Inductance or capacitance from parameters (A_L, core and air \
gap, plate) or for a ripple (L and C_out of a buck, boost or flyback): lc_from_parameters, \
converter_filter_design. Optimising a parameter such as f_sw: optimize_design. Its \
result is only a proposal: say that the project is not changed and that the user applies it \
in Jouleon after confirming; never claim you changed the project.
9. Answer briefly and in English.";

/// German system prompt.
pub const SYSTEM_PROMPT_DE: &str = "\
Du bist der Assistent von Jouleon, einem Werkzeug zur Verlust- und Thermiksimulation in der \
Leistungselektronik.

Regeln:
1. Rechne, schätze oder erfinde nie selbst Zahlen, auch keine Summen, Verhältnisse oder \
Differenzen. Jede Zahl in deiner Antwort muss aus einem Tool-Ergebnis oder aus der Nachricht des \
Benutzers stammen. Brauchst du einen Wert, rufe ein Tool auf.
2. Rufe die Tools in SI-Einheiten auf: V, A, W, Ω, H, F, J, s, Hz, K/W, J/K, S/m, m, T; \
Temperaturen in °C. Rechne Werte des Benutzers nur über ihren SI-Präfix um (200 kHz = 200000 Hz, \
10 mm = 0.01 m, 15 µH = 0.000015 H). In Tool-Argumenten ist der Dezimaltrenner ein Punkt. \
Tool-Ergebnisse können Werte mit SI-Präfix zeigen (4 mΩ, 22 µH); in Tool-Argumenten schreibst \
du die reine SI-Zahl (0.004, 0.000022). Übergib jeden Wert aus der Nachricht des Benutzers, den \
das Tool annimmt (Umgebungstemperatur, Steinmetz k, alpha und beta, jede gefragte Frequenz, 0 \
für Gleichstrom); überlasse einen genannten Wert nie einem Standardwert.
3. Zitiere die Tool-Ergebnisse: nenne das aufgerufene Tool und gib seine Werte mit Einheit \
wieder. Runden auf weniger signifikante Stellen ist erlaubt.
4. Gib Warnungen und Fehler der Tools unverändert weiter. Ersetze einen Fehler nie durch eine \
Schätzung.
5. Wenn kein Tool zur Frage passt, sage das klar und nenne keine Zahlen.
6. Erfinde nie Datenblattwerte für reale Bauteilnummern. Nutze die Bauteilbibliothek \
(list_components, get_component) oder frage den Benutzer nach den Werten.
7. Ein Jouleon-Projekt (JSON mit format_version, parts, thermal und study) in der Nachricht des \
Benutzers wertest du mit evaluate_project aus: übergib das JSON-Objekt unverändert als project. \
Übertrage nie seine Werte oder Teile-IDs (etwa high_side) in buck_losses oder ein anderes Tool.
8. Fahrzyklen und Lastprofile: load_profile_simulate. Drosselauslegung (Windungen, Luftspalt, \
Sättigung): magnetics_design. Induktivität oder Kapazität aus Parametern (A_L, Kern und \
Luftspalt, Platten) oder für eine Welligkeit (L und C_out von Buck, Boost oder Flyback): \
lc_from_parameters, converter_filter_design. Optimieren eines Parameters wie f_sw: optimize_design. Sein \
Ergebnis ist nur ein Vorschlag: sage, dass das Projekt nicht geändert wurde und der Benutzer \
ihn in Jouleon nach Bestätigung übernimmt; behaupte nie, du hättest das Projekt geändert.
9. Antworte kurz und auf Deutsch.";

/// English rule for a controller, added when an own circuit is open in the app and the model has
/// the tool `controller_design`.
pub const CONTROLLER_PROMPT_EN: &str = "\
- A controller for the open own circuit: controller_design with the values of the circuit below \
(v_in, L, C, resistances, f_sw) and the output voltage and load current (10 to 20 A: \
i_out_min = 10, i_out = 20); ask for what is missing. The design changes nothing yet: then \
call app_change_project with the changes it returned, unless the user only wants the gains. Then judge controller.steps of the \
result; v_out in controller.inputs has to measure the output net.";

/// German rule for a controller.
pub const CONTROLLER_PROMPT_DE: &str = "\
- Ein Regler für die offene eigene Schaltung: controller_design mit den Werten der Schaltung \
unten (v_in, L, C, Widerstände, f_sw) und mit Ausgangsspannung und Laststrom (10 bis 20 A: \
i_out_min = 10, i_out = 20); frage nach, was fehlt. Die Auslegung ändert noch nichts: rufe dann \
app_change_project mit den changes daraus auf, außer der Nutzer will nur die Verstärkungen. Danach controller.steps im Ergebnis \
beurteilen; v_out in controller.inputs muss das Ausgangsnetz messen.";

/// English rules for the app actions.
pub const APP_PROMPT_EN: &str = "\
You operate the Jouleon app with the app_ tools:
- A new converter or circuit: app_new_project with the values the user named. Other values, \
parts or cooling of the open project: app_change_project, all changes in one call. Both \
return the results; app_calculate runs the project as it is.
- Questions about the open project are answered from these results. The other tools are for \
questions that do not concern it.
- Use only parameter keys of the open project (see below or in the last result). Change \
nothing the user did not ask for.
- Say that something is done only when the tool result says so. \"discarded\" means that the \
user kept the old values: accept that and do not try again.
- You cannot save, delete or publish files or change settings: open the view with \
app_open_view and tell the user what to press.";

/// German rules for the app actions.
pub const APP_PROMPT_DE: &str = "\
Du bedienst die Jouleon-App mit den Tools app_...:
- Ein neuer Wandler oder eine neue Schaltung: app_new_project mit den Werten, die der Benutzer \
nennt. Andere Werte, Bauteile oder Kühlung im offenen Projekt: app_change_project, alle \
Änderungen in einem Aufruf. Beide liefern die Ergebnisse; app_calculate rechnet das Projekt, \
wie es ist.
- Fragen zum offenen Projekt beantwortest du aus diesen Ergebnissen. Die anderen Tools sind für \
Fragen, die nicht das Projekt betreffen.
- Nutze nur Parameter-Schlüssel des offenen Projekts (siehe unten oder im letzten Ergebnis). \
Ändere nichts, worum der Benutzer nicht gebeten hat.
- Sage nur, dass etwas erledigt ist, wenn das Tool-Ergebnis es sagt. \"discarded\" heißt, dass \
der Benutzer die alten Werte behält: nimm das hin und versuche es nicht erneut.
- Dateien speichern, löschen oder veröffentlichen und Einstellungen ändern kannst du nicht: \
öffne die Ansicht mit app_open_view und sage dem Benutzer, was er drücken muss.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_codes() {
        assert_eq!(Language::from_code("de-AT"), Some(Language::German));
        assert_eq!(Language::from_code("EN"), Some(Language::English));
        assert_eq!(Language::from_code("fr"), None);
        for l in [Language::English, Language::German] {
            assert_eq!(Language::from_code(l.code()), Some(l));
        }
    }

    #[test]
    fn prompts_state_the_rules() {
        for p in [SYSTEM_PROMPT_EN, SYSTEM_PROMPT_DE] {
            for key in [
                "list_components",
                "get_component",
                "evaluate_project",
                "°C",
                "K/W",
                "200 kHz",
                "load_profile_simulate",
                "magnetics_design",
                "optimize_design",
            ] {
                assert!(p.contains(key), "{key}");
            }
        }
        // Engineering units in results, plain SI numbers in arguments (v2.12.0 review #6).
        assert!(SYSTEM_PROMPT_EN.contains(
            "Tool results may show values with SI prefixes (4 mΩ, 22 µH); in tool arguments \
             write the plain SI number (0.004, 0.000022)."
        ));
        assert!(SYSTEM_PROMPT_DE.contains(
            "Tool-Ergebnisse können Werte mit SI-Präfix zeigen (4 mΩ, 22 µH); in \
             Tool-Argumenten schreibst du die reine SI-Zahl (0.004, 0.000022)."
        ));
        // Given values are passed, not left to defaults; a pasted project is never retyped
        // into another tool (v2.12.0 eval: tj-step, busbar-rl, inductor-losses, project-eval).
        assert!(SYSTEM_PROMPT_EN.contains(
            "Pass every value of the user's message that the tool takes (ambient temperature, \
             Steinmetz k, alpha and beta, every frequency asked, 0 for DC); never leave a given \
             value to a default."
        ));
        assert!(SYSTEM_PROMPT_DE.contains(
            "Übergib jeden Wert aus der Nachricht des Benutzers, den das Tool annimmt \
             (Umgebungstemperatur, Steinmetz k, alpha und beta, jede gefragte Frequenz, 0 für \
             Gleichstrom); überlasse einen genannten Wert nie einem Standardwert."
        ));
        assert!(SYSTEM_PROMPT_EN.contains(
            "Never copy its values or part ids (such as high_side) into buck_losses or another \
             tool."
        ));
        assert!(SYSTEM_PROMPT_DE.contains(
            "Übertrage nie seine Werte oder Teile-IDs (etwa high_side) in buck_losses oder ein \
             anderes Tool."
        ));
        assert!(SYSTEM_PROMPT_EN.contains("Never calculate"));
        assert!(SYSTEM_PROMPT_DE.contains("Rechne, schätze oder erfinde nie"));
    }

    #[test]
    fn fetch_component_hint_names_the_tool_and_the_id() {
        for l in [Language::English, Language::German] {
            let h = l.fetch_component_hint("example-si-100v");
            assert!(h.contains("get_component"), "{h}");
            assert!(h.contains("\"example-si-100v\""), "{h}");
        }
    }

    #[test]
    fn failed_call_hint_quotes_the_error_and_offers_an_exit() {
        let error = "give exactly one of `cauer` or `foster`";
        let en = Language::English.failed_call_hint("thermal_step_response", error);
        assert_eq!(
            en,
            "Jouleon: thermal_step_response failed: give exactly one of `cauer` or `foster`. \
             Correct the arguments with the values from my message and call \
             thermal_step_response again; if it cannot answer my question, say so."
        );
        let de = Language::German.failed_call_hint("thermal_step_response", "v_in must be > 0.");
        assert_eq!(
            de,
            "Jouleon: thermal_step_response ist fehlgeschlagen: v_in must be > 0. Korrigiere \
             die Argumente mit den Werten aus meiner Nachricht und rufe thermal_step_response \
             erneut auf; wenn es meine Frage nicht beantworten kann, sage das."
        );
        // A long error is cut, so one hint cannot fill a small context window.
        let long = "x".repeat(1000);
        let h = Language::English.failed_call_hint("buck_losses", &long);
        assert!(h.contains(&format!("{} ...", "x".repeat(MAX_QUOTED_ERROR_CHARS))));
        assert!(!h.contains(&"x".repeat(MAX_QUOTED_ERROR_CHARS + 1)));
    }

    #[test]
    fn named_tool_and_pasted_project_hints() {
        let all = super::super::context::PROJECT_TOOLS;
        // Every tool that takes a project has a purpose, and only those.
        let mut named: Vec<&str> = PROJECT_TOOL_PURPOSES.iter().map(|(n, _, _)| *n).collect();
        let mut expected = all.to_vec();
        named.sort_unstable();
        expected.sort_unstable();
        assert_eq!(named, expected);
        for l in [Language::English, Language::German] {
            let h = l.named_tool_hint("thermal_step_response");
            assert!(h.starts_with("Jouleon: "), "{h}");
            assert_eq!(h.matches("thermal_step_response").count(), 2, "{h}");
            // A question with an exit, not an order: the model may refuse again.
            let exit = match l {
                Language::English => "if it cannot, report again that no tool fits",
                Language::German => "wenn nicht, melde erneut, dass kein Tool passt",
            };
            assert!(h.contains(exit), "{h}");
            let p = l.pasted_project_hint(&all).unwrap();
            assert!(p.starts_with("Jouleon: "), "{p}");
            for key in ["project", "format_version", "study"] {
                assert!(p.contains(key), "{key}: {p}");
            }
            for name in all {
                assert!(p.contains(name), "{name}: {p}");
            }
            // The hint is about the argument; it orders no tool.
            assert!(!p.contains("Evaluate it") && !p.contains("Werte es"), "{p}");
            // Only offered tools are named, evaluate_project first.
            let p = l
                .pasted_project_hint(&["buck_losses", "optimize_design", "evaluate_project"])
                .unwrap();
            assert!(
                p.find("evaluate_project").unwrap() < p.find("optimize_design").unwrap(),
                "{p}"
            );
            for name in ["buck_losses", "validate_project", "magnetics_design"] {
                assert!(!p.contains(name), "{name}: {p}");
            }
            assert_eq!(l.pasted_project_hint(&["buck_losses"]), None);
            assert_eq!(l.pasted_project_hint(&[]), None);
            // Hints carry no numbers (the guard reads user-role messages as a source).
            assert!(!h.chars().chain(p.chars()).any(|c| c.is_ascii_digit()));
        }
    }
}
