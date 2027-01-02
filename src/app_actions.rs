//! Actions that operate the Jouleon app (jouleon/jouleon#380): open a view, calculate, plot,
//! start or open a project, change values, undo.
//!
//! They are defined once here, for the assistant ([`crate::assistant::Assistant::set_app_host`])
//! and for typed commands ([`crate::commands`]), and executed by an [`AppHost`]: the app through
//! its bridge, or [`HeadlessApp`] in tests, evaluation runs and scripts. They are not part of
//! [`crate::tools::specs`], so the MCP server and the Python package do not offer them: those
//! have no app to operate.
//!
//! There is no action for deleting or overwriting files, publishing a version, settings,
//! consent or API keys, on purpose: text in a datasheet or a project name must not be able to
//! trigger anything that is not visible and undoable. A change of the project goes through
//! [`jouleon_io::apply_edits`]; nothing is calculated here.

use std::sync::Mutex;

use jouleon_io::{
    apply_edits, changed_parameters, editable_parameters, new_circuit_project, new_project,
    AppliedEdit, CircuitAnalysis, Edit, EditOutcome, EditValue, ProjectDocument, SimulationMode,
    Study, TemplateTopology, MAX_EDITS,
};
use jouleon_library::Library;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::tools::ToolSpec;

/// Largest number of signals of one [`AppAction::Plot`] (count).
pub const MAX_PLOT_SIGNALS: usize = 8;

/// The views of the app that [`AppAction::OpenView`] can open. The names are stored on devices
/// and are part of the action's schema, so they are never renamed.
pub const APP_VIEWS: [&str; 17] = [
    "project",
    "results",
    "schematic",
    "plot",
    "switching",
    "emc",
    "frequency",
    "field",
    "magnetics",
    "mission",
    "optimizer",
    "measurement",
    "datasheet",
    "versions",
    "report",
    "help",
    "settings",
];

/// What a new project starts from.
#[derive(Debug, Clone, PartialEq)]
pub enum NewProject {
    /// A converter template with some of its values changed.
    Template {
        /// The template.
        topology: TemplateTopology,
        /// Values that differ from the template's defaults.
        values: Vec<Edit>,
    },
    /// An own circuit from a SPICE netlist, placed automatically.
    Netlist(String),
}

/// Which project to open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenProject {
    /// A bundled example, by its file name without extension (e.g. `buck-inductor`).
    Example(String),
    /// A project of the "recent" list, counted from 0 (the last one used).
    Recent(usize),
}

/// One action, checked: made from a tool call ([`AppAction::parse`]) or a typed command
/// ([`crate::commands::parse`]).
#[derive(Debug, Clone, PartialEq)]
pub enum AppAction {
    /// Shows a view ([`APP_VIEWS`]).
    OpenView(String),
    /// Runs the open project in its simulation mode.
    Calculate,
    /// Shows signals or expressions of the last run in the plot view, 1 to
    /// [`MAX_PLOT_SIGNALS`].
    Plot(Vec<String>),
    /// Replaces the open project with a new one.
    NewProject {
        /// Template or netlist.
        source: NewProject,
        /// Project name; `None`: the name of the template or the netlist's title.
        name: Option<String>,
    },
    /// Replaces the open project with a stored one.
    OpenProject(OpenProject),
    /// Changes values of the open project.
    ChangeProject(Vec<Edit>),
    /// Takes back the last change of the assistant or of a command.
    Undo,
}

/// Runs app actions; implemented by the bridge of the app and by [`HeadlessApp`].
pub trait AppHost: Send + Sync {
    /// Runs `action` and returns its result, or an error text for the model. Blocks until the
    /// action has ended, also while the user decides about a change.
    fn run(&self, action: AppAction) -> Result<Value, String>;

    /// The project that is open now, as the JSON object of a `.jouleon` file. The assistant
    /// asks after every action, so that the rest of its turn sees the changed project.
    fn project(&self) -> Option<Value>;
}

/// True for the name of an app action.
pub fn is_app_action(name: &str) -> bool {
    name.starts_with("app_")
}

/// The tool definitions of the app actions.
pub fn app_specs() -> Vec<ToolSpec> {
    let change = |what: &str| {
        json!({
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_EDITS,
            "description": what,
            "items": {
                "type": "object",
                "properties": {
                    "parameter": { "type": "string", "description": "Key, e.g. v_in, f_sw, t_ambient, r_case_ambient, high_side, mode, R1.r" },
                    "value": { "type": ["number", "string"], "description": "Number in SI units (V, A, Hz, H, °C, K/W), or text for a part id or mode" },
                },
                "required": ["parameter", "value"],
                "additionalProperties": false,
            },
        })
    };
    let object = |properties: Value, required: Value| {
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        })
    };
    let templates: Vec<&str> = TemplateTopology::ALL.iter().map(|t| t.name()).collect();
    let keys: Vec<String> = jouleon_io::templates().iter().map(template_keys).collect();
    vec![
        ToolSpec {
            name: "app_open_view",
            description: "Show a view of the app next to the chat.",
            input_schema: object(
                json!({ "view": { "type": "string", "enum": APP_VIEWS } }),
                json!(["view"]),
            ),
        },
        ToolSpec {
            name: "app_calculate",
            description: "Calculate the project open in the app and show the results. Returns \
                          losses (W), efficiency and junction temperatures (°C) per device. With \
                          a controller also controller.steps: overshoot, undershoot and \
                          t_settling_s after the start and each load step.",
            input_schema: object(json!({}), json!([])),
        },
        ToolSpec {
            name: "app_plot",
            description: "Plot signals of the last simulation run in the app, by name or \
                          expression, e.g. v(out), v(a)*i(R1), T(M1), P(M1).",
            input_schema: object(
                json!({ "signals": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_PLOT_SIGNALS,
                    "items": { "type": "string" },
                } }),
                json!(["signals"]),
            ),
        },
        ToolSpec {
            name: "app_new_project",
            description: "Start a new project in the app: give template with the values the \
                          user named, or netlist for an own circuit. Returns its inputs and, in \
                          the analytic mode, the results (W, °C).",
            input_schema: object(
                json!({
                    "template": {
                        "type": "string",
                        "enum": templates,
                        "description": format!("Parameter keys: {}", keys.join("; ")),
                    },
                    "values": change("Only what the user named; the rest keeps the template's value"),
                    "netlist": { "type": "string", "description": "SPICE netlist of an own circuit, title in the first line" },
                    "name": { "type": "string", "description": "Project name" },
                }),
                json!([]),
            ),
        },
        ToolSpec {
            name: "app_open_project",
            description: "Open a bundled example or a recent project in the app. Give exactly \
                          one of example and recent.",
            input_schema: object(
                json!({
                    "example": { "type": "string", "description": "Example id, e.g. buck-inductor" },
                    "recent": { "type": "integer", "minimum": 0, "description": "Place in the recent list, 0 = last" },
                }),
                json!([]),
            ),
        },
        ToolSpec {
            name: "app_change_project",
            description: "Change values, parts or cooling of the project open in the app and \
                          calculate it. The user may have to confirm. Put all changes in one \
                          call. Returns applied or discarded, old and new values, results. \
                          An own circuit can have a digital controller: parameter controller \
                          = pi, pid, on, off or none; then controller.script (Rhai, \
                          fn control(m, p)), controller.inputs, controller.outputs, \
                          controller.t_sample, controller.t_offset and \
                          controller.t_delay in s, controller.<name> for its numbers.",
            input_schema: object(
                json!({ "changes": change("The changes") }),
                json!(["changes"]),
            ),
        },
        ToolSpec {
            name: "app_undo",
            description: "Take back the last change made with app_change_project.",
            input_schema: object(json!({}), json!([])),
        },
    ]
}

/// The parameter keys of a template, e.g. `b6: v_dc i_peak m cos_phi f_sw`. Without them a small
/// model uses the keys of the buck for every template. The keys of the parts are left out: listed,
/// they made the model fill in parts that nobody asked for.
fn template_keys(info: &jouleon_io::TemplateInfo) -> String {
    let keys: Vec<&str> = info.parameters.iter().map(|p| p.key).collect();
    format!("{}: {}", info.key, keys.join(" "))
}

/// The template that `name` means: its key without regard to case and punctuation
/// (`"half bridge"`, `"Half-Bridge"`, `"halfbridge"`).
pub fn template_from_name(name: &str) -> Option<TemplateTopology> {
    let plain = |s: &str| -> String {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect()
    };
    let wanted = plain(name);
    TemplateTopology::ALL
        .into_iter()
        .find(|t| plain(t.name()) == wanted)
}

impl AppAction {
    /// The action of the tool call `name` with the JSON arguments `args`.
    ///
    /// Fails with a text for the model for an unknown action, a missing, unknown or malformed
    /// argument. Whether a parameter exists and its value is in range is checked when the
    /// action runs.
    pub fn parse(name: &str, args: &Value) -> Result<Self, String> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct None {}
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct View {
            view: String,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Plot {
            signals: Vec<String>,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct New {
            template: Option<String>,
            #[serde(default)]
            values: Vec<Edit>,
            netlist: Option<String>,
            name: Option<String>,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Open {
            example: Option<String>,
            recent: Option<usize>,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Change {
            changes: Vec<Edit>,
        }
        fn read<T: serde::de::DeserializeOwned>(name: &str, args: &Value) -> Result<T, String> {
            // Some models send null for "no arguments".
            let args = match args {
                Value::Null => json!({}),
                a => a.clone(),
            };
            serde_json::from_value(args).map_err(|e| format!("{name}: {e}"))
        }
        Ok(match name {
            "app_open_view" => {
                let View { view } = read(name, args)?;
                Self::open_view(&view)?
            }
            "app_calculate" => {
                let None {} = read(name, args)?;
                AppAction::Calculate
            }
            "app_plot" => {
                let Plot { signals } = read(name, args)?;
                Self::plot(signals)?
            }
            "app_new_project" => {
                let n: New = read(name, args)?;
                let source = match (n.template, n.netlist) {
                    (Some(t), Option::None) => NewProject::Template {
                        topology: template_from_name(&t).ok_or_else(|| {
                            let all: Vec<&str> =
                                TemplateTopology::ALL.iter().map(|t| t.name()).collect();
                            format!(
                                "there is no template \"{t}\"; the templates are {}",
                                all.join(", ")
                            )
                        })?,
                        values: n.values,
                    },
                    // A netlist says all of it: a template without values next to it is a slip of
                    // small models.
                    (_, Some(net)) if n.values.is_empty() => {
                        NewProject::Netlist(with_title_line(net))
                    }
                    (Option::None, Some(_)) => {
                        return Err("values belong to a template; put them into the netlist".into())
                    }
                    _ => return Err("give exactly one of template and netlist".into()),
                };
                AppAction::NewProject {
                    source,
                    name: n.name.filter(|n| !n.trim().is_empty()),
                }
            }
            "app_open_project" => {
                let o: Open = read(name, args)?;
                AppAction::OpenProject(match (o.example, o.recent) {
                    (Some(id), Option::None) => OpenProject::Example(id),
                    (Option::None, Some(n)) => OpenProject::Recent(n),
                    _ => return Err("give exactly one of example and recent".into()),
                })
            }
            "app_change_project" => {
                let Change { changes } = read(name, args)?;
                if changes.is_empty() {
                    return Err("changes is empty".into());
                }
                AppAction::ChangeProject(changes)
            }
            "app_undo" => {
                let None {} = read(name, args)?;
                AppAction::Undo
            }
            _ => return Err(format!("there is no app action {name}")),
        })
    }

    /// Opens `view`; fails for a name that is not in [`APP_VIEWS`].
    pub fn open_view(view: &str) -> Result<Self, String> {
        if APP_VIEWS.contains(&view) {
            Ok(AppAction::OpenView(view.into()))
        } else {
            Err(format!(
                "there is no view \"{view}\"; the views are {}",
                APP_VIEWS.join(", ")
            ))
        }
    }

    /// Plots `signals`; fails for none, more than [`MAX_PLOT_SIGNALS`] or a blank one.
    pub fn plot(signals: Vec<String>) -> Result<Self, String> {
        if signals.is_empty() || signals.len() > MAX_PLOT_SIGNALS {
            return Err(format!(
                "give 1 to {MAX_PLOT_SIGNALS} signals, got {}",
                signals.len()
            ));
        }
        if signals.iter().any(|s| s.trim().is_empty()) {
            return Err("a signal is blank".into());
        }
        Ok(AppAction::Plot(signals))
    }
}

/// `netlist` with an empty title line in front if its first line is an element. SPICE takes the
/// first line as the title whatever it says, so a netlist without one would silently lose its first
/// element; models leave the title out now and then. A title is not a valid element line.
fn with_title_line(netlist: String) -> String {
    let first = netlist.lines().next().unwrap_or_default();
    let is_element = !first.trim().is_empty()
        && !first.trim_start().starts_with(['*', '.'])
        && jouleon_io::spice::parse(&format!("\n{first}\n.end")).is_ok();
    if is_element {
        format!("\n{netlist}")
    } else {
        netlist
    }
}

/// The document of a new project, with the values that differ from the template's defaults
/// (none for a netlist). Without a `name` a template with other values than the defaults gets the
/// name of its kind (`"Buck"`). `library` is the user's component library.
pub fn new_document(
    source: &NewProject,
    name: Option<&str>,
    library: &Library,
) -> Result<EditOutcome, String> {
    let mut outcome = match source {
        NewProject::Template { topology, values } if values.is_empty() => EditOutcome {
            document: jouleon_io::template_default_project(*topology).into(),
            changes: Vec::new(),
        },
        NewProject::Template { topology, values } => {
            let empty = jouleon_io::template_default_project(*topology).into();
            new_project(*topology, values, library)
                .map_err(|e| all_errors(&empty, values, library, e.to_string()))?
        }
        NewProject::Netlist(net) => EditOutcome {
            document: new_circuit_project(net, name).map_err(|e| e.to_string())?,
            changes: Vec::new(),
        },
    };
    let named = outcome.changes.iter().any(|c| c.parameter == "name");
    if let Some(n) = name.map(str::trim).filter(|n| !n.is_empty()) {
        outcome.document.project.name = n.into();
    } else if let (NewProject::Template { topology, .. }, false, false) =
        (source, outcome.changes.is_empty(), named)
    {
        // "Buck 48→12 V, 20 A" tells the default values, which are not the project's any more.
        let words = topology.info().default_name.split(' ');
        outcome.document.project.name = words
            .take_while(|w| !w.starts_with(|c: char| c.is_ascii_digit()))
            .collect::<Vec<_>>()
            .join(" ");
    }
    Ok(outcome)
}

/// [`apply_edits`] with an error text that names every change that cannot be made, not only the
/// first one: a small model gets one or two attempts to correct its call.
pub fn change_document(
    document: &ProjectDocument,
    edits: &[Edit],
    library: &Library,
) -> Result<EditOutcome, String> {
    apply_edits(document, edits, library)
        .map_err(|e| all_errors(document, edits, library, e.to_string()))
}

/// The errors of the single `edits` in one text, each once, with the list of the project's
/// parameters only at the end. `first` is the error of all edits together and stays the text when
/// at most one of them fails alone.
fn all_errors(
    document: &ProjectDocument,
    edits: &[Edit],
    library: &Library,
    first: String,
) -> String {
    const LIST: &str = "; it has: ";
    let mut texts: Vec<String> = Vec::new();
    let mut list = None;
    for edit in edits.iter().take(MAX_EDITS) {
        let Err(e) = apply_edits(document, std::slice::from_ref(edit), library) else {
            continue;
        };
        let e = e.to_string();
        let text = match e.split_once(LIST) {
            Some((text, keys)) => {
                list = Some(keys.to_string());
                text.to_string()
            }
            Option::None => e,
        };
        if !texts.contains(&text) {
            texts.push(text);
        }
    }
    if texts.len() < 2 {
        return first;
    }
    let mut out = texts.join("; ").replace("; invalid project: ", "; ");
    if let Some(keys) = list {
        out.push_str(LIST);
        out.push_str(&keys);
    }
    out
}

/// Name and inputs of a project for the model: `{"name", "inputs": {key: value}}` with the
/// keys of [`jouleon_io::editable_parameters`] and values in SI units; values that are not set
/// are left out.
pub fn project_inputs(doc: &ProjectDocument) -> Value {
    let inputs: Map<String, Value> = editable_parameters(&doc.project)
        .into_iter()
        .filter(|p| p.key != "name")
        .filter_map(|p| {
            let v = match p.value? {
                EditValue::Number(x) => json!(x),
                EditValue::Text(s) => json!(s),
            };
            Some((p.key, v))
        })
        .collect();
    json!({ "name": doc.project.name, "inputs": inputs })
}

/// The changes as text for the model, one per value (`"f_sw: 200 kHz → 400 kHz"`).
pub fn changes_text(changes: &[AppliedEdit]) -> Vec<String> {
    changes.iter().map(ToString::to_string).collect()
}

/// True if a project is calculated at once when it is new or changed: the closed-form analytic
/// mode of a template, which takes no noticeable time. Simulations are only started by
/// [`AppAction::Calculate`] or after a confirmed change.
pub fn calculates_at_once(doc: &ProjectDocument) -> bool {
    doc.project.simulation.mode == SimulationMode::Analytic
        && !matches!(doc.project.study, Study::Circuit { .. })
}

/// Runs `doc` and returns the main numbers, the result of `app_calculate`: total loss in W,
/// efficiency, per device the loss in W and the junction temperature in °C, warnings. The
/// values are those of `jouleon-io` and `jouleon-core`.
pub fn run_result(doc: &ProjectDocument) -> Result<Value, String> {
    let device = |part: &str, loss: f64, t_j: f64, t_j_max: Option<f64>| json!({ "part": part, "loss_w": loss, "t_j_c": t_j, "t_j_max_c": t_j_max });
    let warnings = |w: &[jouleon_core::losses::LossWarning]| -> Vec<String> {
        w.iter().map(jouleon_io::loss_warning_message).collect()
    };
    if matches!(doc.project.study, Study::Circuit { .. }) {
        let r = jouleon_io::simulate_circuit_document(doc, &mut |_| {
            jouleon_core::circuit::Control::Continue
        })
        .map_err(|e| e.to_string())?;
        let mut out = json!({
            "source_power_w": r.p_sources,
            "devices": r.devices.iter().map(|d| device(&d.name, d.total(), d.t_j, d.t_j_max)).collect::<Vec<_>>(),
            "warnings": warnings(&r.warnings),
        });
        for (d, row) in r
            .devices
            .iter()
            .zip(out["devices"].as_array_mut().into_iter().flatten())
        {
            if let Some(t) = d.t_j_peak {
                row["t_j_peak_c"] = json!(t);
            }
        }
        if let Some(t) = r.t_sink {
            out["t_sink_c"] = json!(t);
        }
        if !r.resistors.is_empty() {
            out["resistors"] = json!(crate::tools::own_circuit::resistors(&r));
        }
        if !r.thermal_nodes.is_empty() {
            out["thermal_nodes"] = json!(crate::tools::own_circuit::thermal_nodes(&r));
        }
        if let (
            Some(trace),
            Study::Circuit {
                schematic,
                analysis:
                    CircuitAnalysis {
                        controller: Some(controller),
                        ..
                    },
                ..
            },
        ) = (&r.run.controller, &doc.project.study)
        {
            out["controller"] = crate::tools::controller_json(schematic, controller, trace, 0);
        }
        return Ok(out);
    }
    let r = jouleon_io::evaluate_document(doc).map_err(|e| e.to_string())?;
    let mut out = json!({
        "total_loss_w": r.total_loss,
        "efficiency": r.efficiency,
        "devices": r.devices.iter().map(|d| device(&d.part, d.total(), d.t_j, d.t_j_max)).collect::<Vec<_>>(),
        "warnings": warnings(&r.warnings),
    });
    if let Some(l) = &r.inductor {
        out["inductor_loss_w"] = json!(l.total());
        out["t_winding_c"] = json!(l.t_winding);
    }
    if let Some(c) = &r.capacitor {
        out["capacitor_i_rms_a"] = json!(c.i_rms);
        if c.p_esr > 0.0 {
            out["capacitor_loss_w"] = json!(c.p_esr);
        }
    }
    if let Some(t) = r.t_sink {
        out["t_sink_c"] = json!(t);
    }
    Ok(out)
}

/// Adds the results of `doc` to an action's `out` if it [`calculates_at_once`], or the error of
/// the calculation (the change itself has happened).
fn with_result(mut out: Value, doc: &ProjectDocument, always: bool) -> Value {
    if always || calculates_at_once(doc) {
        match run_result(doc) {
            Ok(r) => out["result"] = r,
            Err(e) => out["calculation_error"] = json!(e),
        }
    }
    out
}

/// An [`AppHost`] without an app: it holds one project in memory and does what the app would
/// do, with every change confirmed. Used by the tests, the evaluation prompts and scripts, which
/// then look at [`HeadlessApp::document`].
#[derive(Debug, Default)]
pub struct HeadlessApp {
    state: Mutex<HeadlessState>,
    library: Library,
    examples: Vec<(String, ProjectDocument)>,
}

#[derive(Debug, Default)]
struct HeadlessState {
    document: Option<ProjectDocument>,
    /// States before each change, the last one at the end.
    undo: Vec<ProjectDocument>,
    view: Option<String>,
    plotted: Vec<String>,
}

impl HeadlessApp {
    /// An app with `document` open (`None`: no project yet).
    pub fn new(document: Option<ProjectDocument>) -> Self {
        Self {
            state: Mutex::new(HeadlessState {
                document,
                ..HeadlessState::default()
            }),
            ..Self::default()
        }
    }

    /// With the user's component `library`.
    pub fn with_library(mut self, library: Library) -> Self {
        self.library = library;
        self
    }

    /// With these examples (id, project); the last one opened counts as the most recent.
    pub fn with_examples(mut self, examples: Vec<(String, ProjectDocument)>) -> Self {
        self.examples = examples;
        self
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HeadlessState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The open project.
    pub fn document(&self) -> Option<ProjectDocument> {
        self.lock().document.clone()
    }

    /// The view opened last ([`APP_VIEWS`]).
    pub fn view(&self) -> Option<String> {
        self.lock().view.clone()
    }

    /// The signals plotted last.
    pub fn plotted(&self) -> Vec<String> {
        self.lock().plotted.clone()
    }
}

impl HeadlessState {
    fn open(&self) -> Result<&ProjectDocument, String> {
        self.document
            .as_ref()
            .ok_or_else(|| "no project is open; start one with app_new_project".into())
    }

    fn replace(&mut self, doc: ProjectDocument) -> Value {
        let out = with_result(project_inputs(&doc), &doc, false);
        self.document = Some(doc);
        self.undo.clear();
        self.view = Some("project".into());
        out
    }
}

impl AppHost for HeadlessApp {
    fn run(&self, action: AppAction) -> Result<Value, String> {
        let mut s = self.lock();
        match action {
            AppAction::OpenView(view) => {
                let out = json!({ "opened": view });
                s.view = Some(view);
                Ok(out)
            }
            AppAction::Calculate => {
                let out = run_result(s.open()?)?;
                s.view = Some("results".into());
                Ok(out)
            }
            AppAction::Plot(signals) => {
                s.open()?;
                let out = json!({ "plotted": signals });
                s.plotted = signals;
                s.view = Some("plot".into());
                Ok(out)
            }
            AppAction::NewProject { source, name } => {
                let doc = new_document(&source, name.as_deref(), &self.library)?.document;
                Ok(s.replace(doc))
            }
            AppAction::OpenProject(OpenProject::Example(id)) => {
                let doc = self.examples.iter().find(|(x, _)| *x == id);
                match doc {
                    Some((_, doc)) => Ok(s.replace(doc.clone())),
                    Option::None => {
                        let ids: Vec<&str> =
                            self.examples.iter().map(|(x, _)| x.as_str()).collect();
                        Err(format!(
                            "there is no example \"{id}\"; the examples are {}",
                            ids.join(", ")
                        ))
                    }
                }
            }
            AppAction::OpenProject(OpenProject::Recent(_)) => {
                Err("there is no such recent project".into())
            }
            AppAction::ChangeProject(edits) => {
                let before = s.open()?.clone();
                let o = change_document(&before, &edits, &self.library)?;
                let out = json!({ "status": "applied", "changes": changes_text(&o.changes) });
                let out = with_result(out, &o.document, true);
                if !o.changes.is_empty() {
                    s.undo.push(before);
                }
                s.document = Some(o.document);
                Ok(out)
            }
            AppAction::Undo => {
                let old = s.undo.pop().ok_or("there is no change to take back")?;
                let now = s.open()?;
                let out = json!({
                    "undone": changes_text(&changed_parameters(&now.project, &old.project)),
                });
                s.document = Some(old);
                Ok(out)
            }
        }
    }

    fn project(&self) -> Option<Value> {
        let doc = self.document()?;
        serde_json::from_str(&doc.to_json().ok()?).ok()
    }
}
