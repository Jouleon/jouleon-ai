//! Text protocol for models without native tool calling (feature independent).
//!
//! A local model answers every turn with exactly one JSON object:
//!
//! - a tool call: `{"tool": "<name>", "arguments": {...}}`
//! - an answer for the user: `{"answer": "<text>"}`
//! - only when a tool call is required ([`jouleon_ai::GenerateOptions::require_tool_call`]) and no tool
//!   fits: `{"no_tool": "<reason>"}`, parsed as the pseudo call [`NO_TOOL`]
//!
//! [`grammar`] turns the tool specs into a GBNF grammar for llama.cpp that only admits these two
//! shapes (tool names from the spec list, arguments following each tool's input schema where the
//! schema uses the supported subset), so even small models emit calls that parse.
//! [`parse_turn`] turns the generated JSON into a [`ModelTurn`], [`AnswerStream`] extracts the
//! answer text while it is generated, and [`render_conversation`] flattens the chat history,
//! including tool calls and results, into plain `system`/`user`/`assistant` messages that every
//! chat template understands.

use jouleon_ai::assistant::context::split_project_summary;
use jouleon_ai::tools::ToolSpec;
use jouleon_ai::{ChatMessage, ModelTurn, Role, ToolCall, NO_TOOL};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fmt::Write as _;

/// Instructions appended to the system prompt: the reply format and the list of tools.
///
/// Each tool is listed with its name, description (which states the units) and its input schema
/// as compact JSON, without top-level combinators ([`ToolSpec::client_input_schema`]) and
/// without `allOf` conditions at any depth: the template and kind conditions they hold are
/// long, the descriptions state them and the grammar ([`grammar_for`]) enforces them, so the
/// prompt stays short for an 8k context.
pub fn instructions(tools: &[ToolSpec]) -> String {
    let mut s = String::from(
        "Reply with exactly one JSON object and nothing else.\n\
         To call a tool: {\"tool\": \"<tool name>\", \"arguments\": {<arguments that match the \
         tool's input schema>}}\n\
         To answer the user: {\"answer\": \"<your answer>\"}\n\
         Never compute numbers yourself: call a tool and report its result. \
         Tool results arrive in a user message that starts with \"Tool result\".\n\
         If no tool fits the request: {\"no_tool\": \"<short reason>\"}. \
         Never write a tool result yourself.",
    );
    if tools.is_empty() {
        s.push_str("\nNo tools are available in this conversation; answer directly.");
        return s;
    }
    s.push_str("\n\nAvailable tools:");
    for t in tools {
        let _ = write!(
            s,
            "\n\n## {}\n{}\nInput schema: {}",
            t.name,
            t.description,
            without_all_of(t.client_input_schema())
        );
    }
    s
}

/// `schema` without `allOf` members at any depth (see [`instructions`]).
fn without_all_of(schema: Value) -> Value {
    match schema {
        Value::Object(m) => Value::Object(
            m.into_iter()
                .filter(|(k, _)| k != "allOf")
                .map(|(k, v)| (k, without_all_of(v)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.into_iter().map(without_all_of).collect()),
        other => other,
    }
}

/// One message of a flattened conversation for a chat template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptMessage {
    /// `"system"`, `"user"` or `"assistant"`.
    pub role: &'static str,
    pub content: String,
}

/// Flattens the conversation for chat templates without tool support.
///
/// - The system message (or an empty one) gets [`instructions`] appended, the summary of the
///   open project after them: when the project changes, a backend with a prompt cache does not
///   evaluate the long tool list again.
/// - Assistant tool calls are rendered as the JSON the model is asked to produce, assistant text
///   as `{"answer": ...}`, so the history shows the model its own format.
/// - Tool results become user messages `Tool result for <id> (<tool name>):\n<content>`.
/// - Consecutive messages of the same role are merged (some templates require alternation).
pub fn render_conversation(messages: &[ChatMessage], tools: &[ToolSpec]) -> Vec<PromptMessage> {
    let mut system = String::new();
    let mut names: HashMap<&str, &str> = HashMap::new();
    let mut out: Vec<PromptMessage> = Vec::new();
    for m in messages {
        let (role, content) = match m.role {
            Role::System => {
                if !system.is_empty() {
                    system.push_str("\n\n");
                }
                system.push_str(&m.content);
                continue;
            }
            Role::User => ("user", m.content.clone()),
            Role::Assistant => {
                for c in &m.tool_calls {
                    names.insert(c.id.as_str(), c.name.as_str());
                }
                ("assistant", render_assistant(m))
            }
            Role::Tool => {
                let id = m.tool_call_id.as_deref().unwrap_or("?");
                let name = names.get(id).copied().unwrap_or("unknown tool");
                (
                    "user",
                    format!("Tool result for {id} ({name}):\n{}", m.content),
                )
            }
        };
        match out.last_mut() {
            Some(last) if last.role == role => {
                last.content.push_str("\n\n");
                last.content.push_str(&content);
            }
            _ => out.push(PromptMessage { role, content }),
        }
    }
    let (rules, project) = split_project_summary(&system);
    let instructions = instructions(tools);
    let system = [rules, &instructions, project]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    out.insert(
        0,
        PromptMessage {
            role: "system",
            content: system,
        },
    );
    out
}

fn render_assistant(m: &ChatMessage) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !m.content.is_empty() || m.tool_calls.is_empty() {
        parts.push(json!({ "answer": m.content }).to_string());
    }
    for c in &m.tool_calls {
        parts.push(json!({ "tool": c.name, "arguments": c.arguments }).to_string());
    }
    parts.join("\n")
}

/// Renders flattened messages in the ChatML format, ending with an open assistant turn.
///
/// Fallback for models whose GGUF has no chat template that llama.cpp recognises.
pub fn render_chatml(messages: &[PromptMessage]) -> String {
    let mut s = String::new();
    for m in messages {
        let _ = write!(s, "<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content);
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

/// Parses one generated reply (`{"tool": ...}` or `{"answer": ...}`) into a [`ModelTurn`].
///
/// The tool call gets the id `call_<first_id>`. Text before the first `{` or after the last `}`
/// is ignored (models without grammar sometimes add it). A missing `arguments` member means `{}`.
pub fn parse_turn(text: &str, first_id: usize) -> Result<ModelTurn, String> {
    let trimmed = text.trim();
    let value: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(e) => {
            let start = trimmed.find('{');
            let end = trimmed.rfind('}');
            match (start, end) {
                (Some(s), Some(e2)) if s < e2 => serde_json::from_str(&trimmed[s..=e2])
                    .map_err(|e| format!("model output is not valid JSON ({e}): {trimmed}"))?,
                _ => return Err(format!("model output is not valid JSON ({e}): {trimmed}")),
            }
        }
    };
    let Value::Object(obj) = value else {
        return Err(format!("model output is not a JSON object: {trimmed}"));
    };
    if let Some(name) = obj.get("tool") {
        let Some(name) = name.as_str() else {
            return Err(format!("\"tool\" must be a string: {trimmed}"));
        };
        let arguments = match obj.get("arguments") {
            None | Some(Value::Null) => json!({}),
            Some(a @ Value::Object(_)) => a.clone(),
            Some(_) => return Err(format!("\"arguments\" must be an object: {trimmed}")),
        };
        return Ok(ModelTurn {
            text: String::new(),
            tool_calls: vec![ToolCall {
                id: format!("call_{first_id}"),
                name: name.to_string(),
                arguments,
            }],
            raw: None,
        });
    }
    if let Some(reason) = obj.get("no_tool") {
        let Some(reason) = reason.as_str() else {
            return Err(format!("\"no_tool\" must be a string: {trimmed}"));
        };
        return Ok(ModelTurn {
            text: String::new(),
            tool_calls: vec![ToolCall {
                id: format!("call_{first_id}"),
                name: NO_TOOL.to_string(),
                arguments: json!({ "reason": reason }),
            }],
            raw: None,
        });
    }
    if let Some(answer) = obj.get("answer") {
        let Some(answer) = answer.as_str() else {
            return Err(format!("\"answer\" must be a string: {trimmed}"));
        };
        return Ok(ModelTurn {
            text: answer.to_string(),
            tool_calls: Vec::new(),
            raw: None,
        });
    }
    Err(format!(
        "model output has neither \"tool\" nor \"answer\": {trimmed}"
    ))
}

/// Number of tool calls already in the conversation; local backends number new calls after them.
pub fn tool_calls_so_far(messages: &[ChatMessage]) -> usize {
    messages.iter().map(|m| m.tool_calls.len()).sum()
}

// ---------------------------------------------------------------------------------------------
// Grammar
// ---------------------------------------------------------------------------------------------

/// Shared GBNF rules: generic JSON values, strings, numbers and bounded whitespace.
const JSON_RULES: &str = r#"value ::= object | array | string | number | integer | "true" | "false" | "null"
object ::= "{" ws ( string ws ":" ws value ws ( "," ws string ws ":" ws value ws )* )? "}"
array ::= "[" ws ( value ws ( "," ws value ws )* )? "]"
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} )
integer ::= "-"? ( "0" | [1-9] [0-9]{0,15} )
number ::= integer ( "." [0-9]{1,16} )? ( [eE] [-+]? [0-9]{1,2} )?
boolean ::= "true" | "false"
ws ::= " "?
"#;

/// Generates the GBNF grammar (root rule `root`) that admits exactly one reply object.
///
/// Tool arguments follow the tool's input schema for the supported subset of JSON Schema:
/// `type` (single or list), `enum`, `const`, `properties` + `required` (required members first,
/// optional ones in schema order, no extra members), `items`, and on object schemas:
///
/// - `oneOf` / `anyOf` of overlay branches (e.g. `{"required": ["steinmetz"]}`): one object
///   alternative per branch, the branch merged into the object (its `required` added, its
///   `properties` merged member by member). For `oneOf` a branch also leaves out the members
///   that only other branches require, so `{"oneOf": [{"required": ["a"]}, {"required":
///   ["b"]}]}` admits exactly one of `a` and `b`.
/// - `allOf`: items without `if` are merged into the object; items `{"if": {"properties": {P:
///   {"const": v}}}, "then": {...}, "else": {...}}` on one required discriminator member `P`
///   with an `enum` split the object into one alternative per group of `P` values with the same
///   conditions, each with its `then`/`else` overlays merged (template-dependent `required`).
///   Conditions of another form are ignored (the grammar is then looser than the schema).
///
/// Anything else (or an object without `properties`) falls back to a generic JSON value of that
/// type. Numeric ranges and item counts are not enforced; `jouleon_ai::tools::call` checks them.
pub fn grammar(tools: &[ToolSpec]) -> String {
    grammar_for(tools, false)
}

/// Like [`grammar`]; with `require_tool_call` (and at least one tool) the root admits only the
/// tool calls and `{"no_tool": "<reason>"}`, no answer (see
/// [`jouleon_ai::GenerateOptions::require_tool_call`]).
pub fn grammar_for(tools: &[ToolSpec], require_tool_call: bool) -> String {
    let forced = require_tool_call && !tools.is_empty();
    let mut g = GrammarBuilder::default();
    let mut alts = vec![if forced { "notool" } else { "answer" }.to_string()];
    for (i, t) in tools.iter().enumerate() {
        let args = g.schema(&t.input_schema);
        let rule = format!("call{i}");
        g.rules.push(format!(
            "{rule} ::= \"{{\" ws {} ws \":\" ws {} ws \",\" ws {} ws \":\" ws {args} ws \"}}\"",
            literal("\"tool\""),
            literal(&Value::from(t.name).to_string()),
            literal("\"arguments\""),
        ));
        alts.push(rule);
    }
    let mut out = format!("root ::= ws ( {} ) ws\n", alts.join(" | "));
    let _ = writeln!(
        out,
        "answer ::= \"{{\" ws {} ws \":\" ws string ws \"}}\"",
        literal("\"answer\"")
    );
    let _ = writeln!(
        out,
        "notool ::= \"{{\" ws {} ws \":\" ws string ws \"}}\"",
        literal("\"no_tool\"")
    );
    for r in &g.rules {
        out.push_str(r);
        out.push('\n');
    }
    out.push_str(JSON_RULES);
    out
}

/// A GBNF string literal for `s` (quoted and escaped).
fn literal(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[derive(Default)]
struct GrammarBuilder {
    rules: Vec<String>,
}

impl GrammarBuilder {
    fn new_rule(&mut self, body: String) -> String {
        let name = format!("s{}", self.rules.len());
        self.rules.push(format!("{name} ::= {body}"));
        name
    }

    /// Returns a GBNF expression for values of `schema`.
    fn schema(&mut self, schema: &Value) -> String {
        let Value::Object(s) = schema else {
            return "value".into();
        };
        if let Some(c) = s.get("const") {
            return literal(&c.to_string());
        }
        if let Some(Value::Array(options)) = s.get("enum") {
            if options.is_empty() {
                return "value".into();
            }
            let alts: Vec<String> = options.iter().map(|v| literal(&v.to_string())).collect();
            return format!("( {} )", alts.join(" | "));
        }
        match s.get("type") {
            Some(Value::String(t)) => self.typed(t, s),
            Some(Value::Array(types)) => {
                let alts: Vec<String> = types
                    .iter()
                    .map(|t| match t.as_str() {
                        Some(t) => self.typed(t, s),
                        None => "value".into(),
                    })
                    .collect();
                if alts.is_empty() {
                    "value".into()
                } else {
                    format!("( {} )", alts.join(" | "))
                }
            }
            _ => "value".into(),
        }
    }

    fn typed(&mut self, t: &str, s: &Map) -> String {
        match t {
            "string" => "string".into(),
            "number" => "number".into(),
            "integer" => "integer".into(),
            "boolean" => "boolean".into(),
            "null" => "\"null\"".into(),
            "array" => match s.get("items") {
                Some(items) => {
                    let item = self.schema(items);
                    let min_one = s.get("minItems").and_then(Value::as_u64).unwrap_or(0) >= 1;
                    let body = format!("{item} ws ( \",\" ws {item} ws )*");
                    if min_one {
                        self.new_rule(format!("\"[\" ws {body} \"]\""))
                    } else {
                        self.new_rule(format!("\"[\" ws ( {body} )? \"]\""))
                    }
                }
                None => "array".into(),
            },
            "object" => {
                let variants = object_variants(s);
                let alts: Vec<String> = variants
                    .iter()
                    .map(|v| match v.get("properties") {
                        Some(Value::Object(props)) if !props.is_empty() => {
                            self.object(v, props, variants.len() > 1)
                        }
                        _ => "object".into(),
                    })
                    .collect();
                match alts.as_slice() {
                    [one] => one.clone(),
                    _ => self.new_rule(format!("( {} )", alts.join(" | "))),
                }
            }
            _ => "value".into(),
        }
    }

    /// An object rule. Normally the required members come first (in `required` order), then
    /// the optional ones in schema order. With `interleave` (an alternative of an object with
    /// variants, see [`object_variants`]) only the first required member (the discriminator,
    /// e.g. `template` or `kind`) comes first and all other members follow in schema order,
    /// required ones mandatory: a model then still meets optional members such as
    /// `frequencies` before the object can close.
    fn object(&mut self, s: &Map, props: &Map, interleave: bool) -> String {
        let required: Vec<&str> = s
            .get("required")
            .and_then(Value::as_array)
            .map(|r| r.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if interleave {
            if let Some(first) = required.iter().find(|n| props.contains_key(**n)) {
                let member = |name: &str, p: &Value, g: &mut Self| -> String {
                    let v = g.schema(p);
                    let key = literal(&Value::from(name).to_string());
                    g.new_rule(format!("{key} ws \":\" ws {v} ws"))
                };
                let mut body = member(first, &props[*first], self);
                for (name, p) in props.iter().filter(|(n, _)| n.as_str() != *first) {
                    let r = member(name, p, self);
                    if required.contains(&name.as_str()) {
                        body.push_str(&format!(" \",\" ws {r}"));
                    } else {
                        body.push_str(&format!(" ( \",\" ws {r} )?"));
                    }
                }
                return self.new_rule(format!("\"{{\" ws {body} \"}}\""));
            }
        }
        let mut req = Vec::new();
        let mut opt = Vec::new();
        for name in &required {
            if let Some(p) = props.get(*name) {
                req.push((name.to_string(), p));
            }
        }
        for (name, p) in props {
            if !required.contains(&name.as_str()) {
                opt.push((name.clone(), p));
            }
        }
        let member = |name: &str, p: &Value, g: &mut Self| -> String {
            let v = g.schema(p);
            let key = literal(&Value::from(name).to_string());
            g.new_rule(format!("{key} ws \":\" ws {v} ws"))
        };
        let req_rules: Vec<String> = req.iter().map(|(n, p)| member(n, p, self)).collect();
        let opt_rules: Vec<String> = opt.iter().map(|(n, p)| member(n, p, self)).collect();
        // Optional members keep schema order; each one may be left out.
        let tail = |from: usize| -> String {
            opt_rules[from..]
                .iter()
                .map(|r| format!("( \",\" ws {r} )?"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let body = if !req_rules.is_empty() {
            let mut b = req_rules.join(" \",\" ws ");
            if !opt_rules.is_empty() {
                b.push(' ');
                b.push_str(&tail(0));
            }
            b
        } else {
            // No required member: either empty or starting at any optional member.
            let starts: Vec<String> = (0..opt_rules.len())
                .map(|i| format!("{} {}", opt_rules[i], tail(i + 1)))
                .collect();
            format!("( {} )?", starts.join(" | "))
        };
        self.new_rule(format!("\"{{\" ws {body} \"}}\""))
    }
}

type Map = serde_json::Map<String, Value>;

/// Keywords of an object schema that [`object_variants`] resolves.
const COMBINATORS: [&str; 6] = ["allOf", "oneOf", "anyOf", "if", "then", "else"];

fn required_names(s: &Map) -> Vec<&str> {
    s.get("required")
        .and_then(Value::as_array)
        .map(|r| r.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

/// Merges the overlay schema `over` into `base`: `required` is the union (base order first),
/// `properties` are merged member by member (recursively), every other keyword of `over`
/// replaces the one of `base`.
fn merge_schema(base: &mut Map, over: &Map) {
    for (k, v) in over {
        match k.as_str() {
            "required" => {
                let mut names: Vec<Value> = base
                    .get("required")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                for n in v.as_array().into_iter().flatten() {
                    if !names.contains(n) {
                        names.push(n.clone());
                    }
                }
                base.insert(k.clone(), Value::Array(names));
            }
            "properties" => {
                let Some(over_props) = v.as_object() else {
                    continue;
                };
                let entry = base
                    .entry("properties")
                    .or_insert_with(|| Value::Object(Map::new()));
                let Value::Object(props) = entry else {
                    continue;
                };
                for (name, ov) in over_props {
                    match (props.get_mut(name), ov) {
                        (Some(Value::Object(bp)), Value::Object(op)) => merge_schema(bp, op),
                        _ => {
                            props.insert(name.clone(), ov.clone());
                        }
                    }
                }
            }
            _ => {
                base.insert(k.clone(), v.clone());
            }
        }
    }
}

/// The discriminator of an `if` schema: `{"properties": {P: {"const": v} | {"enum": [..]}}}`
/// → `(P, admitted values)`.
fn if_discriminator(cond: &Value) -> Option<(&str, Vec<&Value>)> {
    let props = cond.get("properties")?.as_object()?;
    if props.len() != 1 {
        return None;
    }
    let (name, p) = props.iter().next()?;
    let values = match (p.get("const"), p.get("enum")) {
        (Some(c), None) => vec![c],
        (None, Some(Value::Array(e))) => e.iter().collect(),
        _ => return None,
    };
    Some((name.as_str(), values))
}

/// Resolves the combinators of an object schema into plain object schemas whose union the
/// grammar admits (see [`grammar`]).
fn object_variants(s: &Map) -> Vec<Map> {
    let mut base: Map = s
        .iter()
        .filter(|(k, _)| !COMBINATORS.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut conditions: Vec<&Value> = Vec::new();
    for item in s
        .get("allOf")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match item {
            Value::Object(o) if o.contains_key("if") => conditions.push(item),
            Value::Object(o) => merge_schema(&mut base, o),
            _ => {}
        }
    }
    let mut variants = split_on_conditions(base, &conditions);
    // oneOf / anyOf branches (also ones that a merged overlay brought in).
    for key in ["oneOf", "anyOf"] {
        let mut out = Vec::new();
        for v in variants {
            let branches: Vec<Map> = s
                .get(key)
                .into_iter()
                .chain(v.get(key))
                .filter_map(Value::as_array)
                .flatten()
                .filter_map(|b| b.as_object().cloned())
                .collect();
            if branches.is_empty() {
                out.push(v);
                continue;
            }
            let mut v = v;
            v.remove(key);
            let base_required: Vec<String> =
                required_names(&v).into_iter().map(String::from).collect();
            for (i, b) in branches.iter().enumerate() {
                let mut alt = v.clone();
                merge_schema(&mut alt, b);
                if key == "oneOf" {
                    let own = required_names(b);
                    // A branch that another pure-`required` branch always accompanies can
                    // never be the only match.
                    let shadowed = branches.iter().enumerate().any(|(j, o)| {
                        let r = required_names(o);
                        j != i
                            && !r.is_empty()
                            && r.iter()
                                .all(|n| own.contains(n) || base_required.iter().any(|x| x == n))
                    });
                    if shadowed {
                        continue;
                    }
                    let others: Vec<String> = branches
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .flat_map(|(_, o)| required_names(o))
                        .filter(|n| !own.contains(n) && !base_required.iter().any(|r| r == n))
                        .map(String::from)
                        .collect();
                    if let Some(Value::Object(props)) = alt.get_mut("properties") {
                        for n in &others {
                            props.remove(n);
                        }
                    }
                }
                out.push(alt);
            }
        }
        variants = out;
    }
    variants
}

/// Splits `base` on `allOf` conditions over one required discriminator member with an `enum`;
/// returns `base` unchanged if the conditions have another form.
fn split_on_conditions(base: Map, conditions: &[&Value]) -> Vec<Map> {
    if conditions.is_empty() {
        return vec![base];
    }
    let parsed: Option<Vec<(&str, Vec<&Value>)>> = conditions
        .iter()
        .map(|c| c.get("if").and_then(if_discriminator))
        .collect();
    let Some(parsed) = parsed else {
        return vec![base];
    };
    let name = parsed[0].0;
    if parsed.iter().any(|(n, _)| *n != name) || !required_names(&base).contains(&name) {
        return vec![base];
    }
    let Some(Value::Array(values)) = base
        .get("properties")
        .and_then(|p| p.get(name))
        .and_then(|p| p.get("enum"))
        .cloned()
    else {
        return vec![base];
    };
    // Group the discriminator values by the set of conditions they satisfy (first-seen order).
    let mut groups: Vec<(Vec<bool>, Vec<Value>)> = Vec::new();
    for v in values {
        let hits: Vec<bool> = parsed.iter().map(|(_, vs)| vs.contains(&&v)).collect();
        match groups.iter_mut().find(|(h, _)| *h == hits) {
            Some((_, vs)) => vs.push(v),
            None => groups.push((hits, vec![v])),
        }
    }
    groups
        .into_iter()
        .map(|(hits, vs)| {
            let mut variant = base.clone();
            if let Some(Value::Object(p)) =
                variant.get_mut("properties").and_then(|p| p.get_mut(name))
            {
                p.insert("enum".into(), Value::Array(vs));
            }
            for (cond, hit) in conditions.iter().zip(hits) {
                let branch = if hit {
                    cond.get("then")
                } else {
                    cond.get("else")
                };
                if let Some(Value::Object(o)) = branch {
                    merge_schema(&mut variant, o);
                }
            }
            variant
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Streaming the answer text
// ---------------------------------------------------------------------------------------------

/// Extracts the `answer` string from a reply while it is being generated.
///
/// Feed the generated text piece by piece to [`AnswerStream::push`]; it returns the newly
/// decoded answer characters (JSON escapes resolved) once the reply is known to be an
/// `{"answer": "...` object. Tool-call replies yield nothing. Works on the compact form that
/// [`grammar`] admits (optional single spaces around tokens) and on any other whitespace.
#[derive(Debug, Default)]
pub struct AnswerStream {
    buf: String,
    /// Byte offset in `buf` of the first unread answer character, once found.
    pos: Option<usize>,
    done: bool,
    rejected: bool,
}

impl AnswerStream {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds generated text and returns the answer text decoded so far but not yet returned.
    pub fn push(&mut self, piece: &str) -> String {
        self.buf.push_str(piece);
        if self.done || self.rejected {
            return String::new();
        }
        if self.pos.is_none() {
            match answer_start(&self.buf) {
                Prefix::Found(p) => self.pos = Some(p),
                Prefix::Pending => return String::new(),
                Prefix::NotAnswer => {
                    self.rejected = true;
                    return String::new();
                }
            }
        }
        let mut pos = self.pos.unwrap_or(0);
        let mut out = String::new();
        let bytes = self.buf.as_bytes();
        while pos < bytes.len() {
            match bytes[pos] {
                b'"' => {
                    self.done = true;
                    pos += 1;
                    break;
                }
                b'\\' => match decode_escape(&self.buf[pos..]) {
                    Escape::Char(c, n) => {
                        out.push(c);
                        pos += n;
                    }
                    Escape::Incomplete => break,
                    Escape::Invalid(n) => pos += n,
                },
                _ => {
                    let ch = self.buf[pos..].chars().next().unwrap_or('\u{FFFD}');
                    out.push(ch);
                    pos += ch.len_utf8();
                }
            }
        }
        self.pos = Some(pos);
        out
    }

    /// Everything pushed so far.
    pub fn text(&self) -> &str {
        &self.buf
    }
}

enum Prefix {
    Found(usize),
    Pending,
    NotAnswer,
}

/// Matches `ws { ws "answer" ws : ws "` at the start of `s`.
fn answer_start(s: &str) -> Prefix {
    const PARTS: [&str; 4] = ["{", "\"answer\"", ":", "\""];
    let mut rest = s;
    let mut consumed = 0;
    for part in PARTS {
        let trimmed = rest.trim_start();
        consumed += rest.len() - trimmed.len();
        rest = trimmed;
        if rest.len() < part.len() {
            return if part.starts_with(rest) {
                Prefix::Pending
            } else {
                Prefix::NotAnswer
            };
        }
        if !rest.starts_with(part) {
            return Prefix::NotAnswer;
        }
        rest = &rest[part.len()..];
        consumed += part.len();
    }
    Prefix::Found(consumed)
}

enum Escape {
    Char(char, usize),
    Incomplete,
    Invalid(usize),
}

/// Decodes one JSON escape at the start of `s` (which starts with a backslash).
fn decode_escape(s: &str) -> Escape {
    let b = s.as_bytes();
    if b.len() < 2 {
        return Escape::Incomplete;
    }
    let simple = match b[1] {
        b'"' => Some('"'),
        b'\\' => Some('\\'),
        b'/' => Some('/'),
        b'b' => Some('\u{8}'),
        b'f' => Some('\u{c}'),
        b'n' => Some('\n'),
        b'r' => Some('\r'),
        b't' => Some('\t'),
        b'u' => None,
        _ => return Escape::Invalid(2),
    };
    if let Some(c) = simple {
        return Escape::Char(c, 2);
    }
    let Some(hi) = hex4(s, 2) else {
        return if b.len() < 6 {
            Escape::Incomplete
        } else {
            Escape::Invalid(2)
        };
    };
    if (0xD800..0xDC00).contains(&hi) {
        // High surrogate: needs the low half `\uXXXX`.
        if b.len() < 12 {
            return Escape::Incomplete;
        }
        if &s[6..8] == "\\u" {
            if let Some(lo) = hex4(s, 8) {
                if (0xDC00..0xE000).contains(&lo) {
                    let c = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                    return Escape::Char(char::from_u32(c).unwrap_or('\u{FFFD}'), 12);
                }
            }
        }
        return Escape::Char('\u{FFFD}', 6);
    }
    Escape::Char(char::from_u32(hi).unwrap_or('\u{FFFD}'), 6)
}

fn hex4(s: &str, at: usize) -> Option<u32> {
    let h = s.get(at..at + 4)?;
    u32::from_str_radix(h, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(name: &'static str, schema: Value) -> ToolSpec {
        ToolSpec {
            name,
            description: "Test tool. Units: V.",
            input_schema: schema,
        }
    }

    #[test]
    fn parse_tool_call_and_answer() {
        let t = parse_turn(r#"{"tool":"buck_losses","arguments":{"v_in":48}}"#, 3).unwrap();
        assert_eq!(t.text, "");
        assert_eq!(t.tool_calls.len(), 1);
        assert_eq!(t.tool_calls[0].id, "call_3");
        assert_eq!(t.tool_calls[0].name, "buck_losses");
        assert_eq!(t.tool_calls[0].arguments, json!({"v_in": 48}));

        let t = parse_turn(" {\"answer\": \"P = 3 W\\n\"} ", 1).unwrap();
        assert_eq!(t.text, "P = 3 W\n");
        assert!(t.tool_calls.is_empty());

        let t = parse_turn("Sure: {\"tool\":\"list_components\"} done", 1).unwrap();
        assert_eq!(t.tool_calls[0].arguments, json!({}));
    }

    #[test]
    fn parse_rejects_bad_output() {
        assert!(parse_turn("hello", 1).is_err());
        assert!(parse_turn("[1,2]", 1).is_err());
        assert!(parse_turn(r#"{"foo":1}"#, 1).is_err());
        assert!(parse_turn(r#"{"tool":1}"#, 1).is_err());
        assert!(parse_turn(r#"{"tool":"x","arguments":[1]}"#, 1).is_err());
        assert!(parse_turn(r#"{"answer":3}"#, 1).is_err());
    }

    #[test]
    fn counts_previous_tool_calls() {
        let mut a = ChatMessage::text(Role::Assistant, "");
        a.tool_calls = vec![
            ToolCall {
                id: "call_1".into(),
                name: "x".into(),
                arguments: json!({}),
            },
            ToolCall {
                id: "call_2".into(),
                name: "y".into(),
                arguments: json!({}),
            },
        ];
        assert_eq!(
            tool_calls_so_far(&[ChatMessage::text(Role::User, "hi"), a]),
            2
        );
    }

    #[test]
    fn instructions_list_tools_with_schema() {
        let tools = [spec(
            "t1",
            json!({"type":"object","properties":{"v":{"type":"number"}}}),
        )];
        let s = instructions(&tools);
        assert!(s.contains("## t1\nTest tool. Units: V."));
        assert!(
            s.contains(r#"Input schema: {"properties":{"v":{"type":"number"}},"type":"object"}"#)
        );
        assert!(s.contains("{\"answer\":"));
        assert!(instructions(&[]).contains("No tools"));
    }

    #[test]
    fn conversation_is_flattened() {
        let mut call = ChatMessage::text(Role::Assistant, "");
        call.tool_calls = vec![ToolCall {
            id: "call_1".into(),
            name: "buck_losses".into(),
            arguments: json!({"v_in": 48}),
        }];
        let mut result = ChatMessage::text(Role::Tool, r#"{"total_w":3.1}"#);
        result.tool_call_id = Some("call_1".into());
        let msgs = vec![
            ChatMessage::text(Role::System, "You are Jouleon."),
            ChatMessage::text(Role::User, "Losses?"),
            call,
            result,
            ChatMessage::text(Role::Assistant, "3.1 W"),
            ChatMessage::text(Role::User, "Thanks"),
        ];
        let out = render_conversation(&msgs, &[]);
        let roles: Vec<&str> = out.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            ["system", "user", "assistant", "user", "assistant", "user"]
        );
        assert!(out[0]
            .content
            .starts_with("You are Jouleon.\n\nReply with exactly one"));
        assert_eq!(
            out[2].content,
            r#"{"arguments":{"v_in":48},"tool":"buck_losses"}"#
        );
        assert_eq!(
            out[3].content,
            "Tool result for call_1 (buck_losses):\n{\"total_w\":3.1}"
        );
        assert_eq!(out[4].content, r#"{"answer":"3.1 W"}"#);
        // The rendered assistant JSON parses back to the same call.
        let t = parse_turn(&out[2].content, 1).unwrap();
        assert_eq!(t.tool_calls[0].arguments, json!({"v_in": 48}));
    }

    #[test]
    fn a_changed_project_keeps_the_prompt_up_to_the_tool_list() {
        let tools = jouleon_ai::tools::specs();
        let system = |f_sw: &str| {
            let msgs = [ChatMessage::text(
                Role::System,
                format!("Rules.\n\nOpen project in Jouleon: \"P\" (f_sw = {f_sw})"),
            )];
            render_conversation(&msgs, &tools).remove(0).content
        };
        let (a, b) = (system("200000.0"), system("400000.0"));
        let same = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
        assert!(a.starts_with("Rules.\n\nReply with exactly one"));
        assert!(a.ends_with("\"P\" (f_sw = 200000.0)"));
        assert!(same > instructions(&tools).len(), "{same}");
    }

    #[test]
    fn consecutive_tool_results_merge_and_system_is_created() {
        let mut call = ChatMessage::text(Role::Assistant, "");
        call.tool_calls = vec![
            ToolCall {
                id: "a".into(),
                name: "x".into(),
                arguments: json!({}),
            },
            ToolCall {
                id: "b".into(),
                name: "y".into(),
                arguments: json!({}),
            },
        ];
        let mut r1 = ChatMessage::text(Role::Tool, "1");
        r1.tool_call_id = Some("a".into());
        let mut r2 = ChatMessage::text(Role::Tool, "2");
        r2.tool_call_id = Some("b".into());
        let out = render_conversation(&[ChatMessage::text(Role::User, "q"), call, r1, r2], &[]);
        assert_eq!(out.len(), 4);
        assert!(out[0].content.starts_with("Reply with exactly one"));
        assert_eq!(
            out[3].content,
            "Tool result for a (x):\n1\n\nTool result for b (y):\n2"
        );
    }

    #[test]
    fn chatml_rendering() {
        let msgs = [
            PromptMessage {
                role: "system",
                content: "S".into(),
            },
            PromptMessage {
                role: "user",
                content: "U".into(),
            },
        ];
        assert_eq!(
            render_chatml(&msgs),
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn forced_grammar_admits_only_tool_calls_and_no_tool() {
        let tools = [spec(
            "list_components",
            json!({"type": "object", "properties": {}}),
        )];
        let g = grammar_for(&tools, true);
        assert!(g.starts_with("root ::= ws ( notool | call0 ) ws\n"), "{g}");
        assert!(g.contains(r#"notool ::= "{" ws "\"no_tool\"" ws ":" ws string ws "}""#));
        // Without tools nothing can be forced.
        assert!(grammar_for(&[], true).starts_with("root ::= ws ( answer ) ws\n"));
        assert_eq!(grammar(&tools), grammar_for(&tools, false));
    }

    #[test]
    fn no_tool_reply_becomes_the_pseudo_call() {
        let t = parse_turn(r#"{"no_tool": "general question"}"#, 3).unwrap();
        assert!(t.text.is_empty());
        assert_eq!(t.tool_calls.len(), 1);
        assert_eq!(t.tool_calls[0].name, NO_TOOL);
        assert_eq!(t.tool_calls[0].id, "call_3");
        assert_eq!(
            t.tool_calls[0].arguments,
            json!({"reason": "general question"})
        );
        assert!(parse_turn(r#"{"no_tool": 1}"#, 1).is_err());
    }

    #[test]
    fn gbnf_literal_escaping() {
        assert_eq!(literal("\"a\\b\"\n"), r#""\"a\\b\"\n""#);
    }

    #[test]
    fn grammar_structure() {
        let tools = [
            spec(
                "buck_losses",
                json!({
                    "type": "object",
                    "properties": {
                        "v_in": {"type": "number"},
                        "mode": {"type": "string", "enum": ["ccm", "dcm"]},
                        "n": {"type": "integer"},
                        "on": {"type": "boolean"},
                        "xs": {"type": "array", "items": {"type": "number"}, "minItems": 1},
                        "side": {"type": ["string", "object"]}
                    },
                    "required": ["v_in"]
                }),
            ),
            spec(
                "list_components",
                json!({"type": "object", "properties": {}}),
            ),
        ];
        let g = grammar(&tools);
        assert!(g.starts_with("root ::= ws ( answer | call0 | call1 ) ws\n"));
        assert!(g.contains(r#""\"tool\"" ws ":" ws "\"buck_losses\"""#));
        assert!(g.contains(r#""\"list_components\"" ws "," ws "\"arguments\"" ws ":" ws object"#));
        assert!(g.contains(r#"( "\"ccm\"" | "\"dcm\"" )"#));
        assert!(g.contains(r#""\"v_in\"" ws ":" ws number ws"#));
        assert!(g.contains(r#"( string | object )"#));
        // Required member first, then optional members, each optional.
        assert!(g.contains("( \",\" ws s"));
        // Every rule referenced is defined.
        let defined: Vec<&str> = g.lines().filter_map(|l| l.split(" ::= ").next()).collect();
        for l in g.lines() {
            let body = l.split(" ::= ").nth(1).unwrap_or("");
            for word in body.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
                let is_rule = word.starts_with('s')
                    && word[1..].chars().all(|c| c.is_ascii_digit())
                    && word.len() > 1
                    || word.starts_with("call")
                        && word.len() > 4
                        && word[4..].chars().all(|c| c.is_ascii_digit());
                if is_rule {
                    assert!(defined.contains(&word), "undefined rule {word} in {l}");
                }
            }
        }
    }

    #[test]
    fn grammar_without_required_members() {
        let tools = [spec(
            "t",
            json!({"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}}}),
        )];
        let g = grammar(&tools);
        // Either empty, or starting at a, or starting at b.
        assert!(
            g.contains(r#""{" ws ( s0 ( "," ws s1 )? | s1  )? "}""#),
            "{g}"
        );
    }

    #[test]
    fn grammar_for_real_tool_specs_is_well_formed() {
        let tools = jouleon_ai::tools::specs();
        let g = grammar(&tools);
        for t in &tools {
            assert!(g.contains(&format!("\"\\\"{}\\\"\"", t.name)), "{}", t.name);
        }
        let mut names = std::collections::HashSet::new();
        for l in g.lines() {
            let (name, body) = l.split_once(" ::= ").expect("rule line");
            assert!(names.insert(name), "rule {name} defined twice");
            assert!(!body.trim().is_empty());
        }
    }

    fn real_spec(name: &str) -> ToolSpec {
        jouleon_ai::tools::specs()
            .into_iter()
            .find(|s| s.name == name)
            .unwrap()
    }

    /// A tool call as the grammar orders it: `tool` first; `args` is written by hand in the
    /// grammar's member order (required members first, then optional ones by name).
    fn call_json(tool: &str, args: &str) -> String {
        format!(r#"{{"tool":"{tool}","arguments":{args}}}"#)
    }

    /// #166 item 1: the grammar for `field2d_extract_rl` rejects a busbar without
    /// `geometry.r_return` and admits it with.
    #[test]
    fn grammar_enforces_template_dependent_required() {
        use crate::gbnf_match::Gbnf;
        let g = Gbnf::parse(&grammar_for(&[real_spec("field2d_extract_rl")], true));
        let ok = |args: &str| g.accepts(&call_json("field2d_extract_rl", args));
        // The discriminator first, then the members in schema order (frequencies before
        // geometry, so the model meets it before it can close the object).
        let busbar =
            |fr: &str, g: &str, m: &str| ok(&format!(r#"{{"template":"busbar"{fr}{g}{m}}}"#));
        let (fr, geo) = (
            r#","frequencies":[0,1e5]"#,
            r#","geometry":{"width":0.02,"thickness":0.002,"r_return":0.05}"#,
        );
        let mat = r#","materials":{"sigma":5.8e7}"#;
        assert!(busbar(fr, geo, mat));
        assert!(busbar("", geo, mat));
        assert!(!ok(&format!(r#"{{"template":"busbar"{geo}{mat}{fr}}}"#)));
        // Without r_return or without materials.
        assert!(!busbar(
            fr,
            r#","geometry":{"width":0.02,"thickness":0.002}"#,
            mat
        ));
        assert!(!busbar(fr, geo, ""));
        // Other templates keep their own fields: two_wire needs radius and distance.
        assert!(ok(
            r#"{"template":"two_wire","geometry":{"radius":0.001,"distance":0.01},"materials":{"sigma":5.8e7}}"#
        ));
        assert!(!ok(
            r#"{"template":"two_wire","geometry":{"radius":0.001},"materials":{"sigma":5.8e7}}"#
        ));
        // ... and may not take another template's required field first.
        assert!(!ok(
            r#"{"template":"two_wire","geometry":{"width":0.02,"thickness":0.002,"r_return":0.05},"materials":{"sigma":5.8e7}}"#
        ));
        // coaxial_coils has no condition: geometry stays optional.
        assert!(ok(
            r#"{"template":"coaxial_coils","coils":[{"r_min":0.01,"r_max":0.02,"z_min":0,"z_max":0.01,"turns":10}],"formulation":"axisymmetric"}"#
        ));
    }

    /// #166 item 2: exactly one of `core.steinmetz` and `core.material`.
    #[test]
    fn grammar_enforces_one_of_steinmetz_and_material() {
        use crate::gbnf_match::Gbnf;
        let g = Gbnf::parse(&grammar_for(&[real_spec("magnetics_losses")], true));
        let flux = r#""flux":{"kind":"sine","b_peak":0.1,"f":1e5}"#;
        let st = r#""steinmetz":{"k":1.5,"alpha":1.4,"beta":2.5}"#;
        let mat = r#""material":"example-ferrite""#;
        let ok = |core: &str| {
            g.accepts(&call_json(
                "magnetics_losses",
                &format!(r#"{{"core":{{"v_e":5e-6,{flux}{core}}}}}"#),
            ))
        };
        assert!(ok(&format!(",{st}")));
        assert!(ok(&format!(",{mat}")));
        assert!(!ok(""));
        assert!(!ok(&format!(",{st},{mat}")));
        assert!(!ok(&format!(",{mat},{st}")));
    }

    /// Kind-dependent fields of a current waveform (V1-AI-01 eval: the model left out `duty`).
    #[test]
    fn grammar_enforces_current_kind_fields() {
        use crate::gbnf_match::Gbnf;
        let g = Gbnf::parse(&grammar_for(&[real_spec("magnetics_losses")], true));
        let ok = |current: &str| {
            g.accepts(&call_json(
                "magnetics_losses",
                &format!(
                    r#"{{"winding":{{"r_dc_20":0.01,"conductor":"copper","t_winding":80,"current":{current}}}}}"#
                ),
            ))
        };
        assert!(ok(
            r#"{"kind":"triangle","delta_i":4,"duty":0.25,"f":2e5,"i_dc":10}"#
        ));
        assert!(!ok(r#"{"kind":"triangle","delta_i":4,"f":2e5,"i_dc":10}"#));
        assert!(ok(r#"{"kind":"dc","i":10}"#));
        assert!(!ok(r#"{"kind":"dc"}"#));
        let i = instructions(&[real_spec("magnetics_losses")]);
        assert!(!i.contains("allOf"), "{i}");
        assert!(i.contains("oneOf"));
    }

    #[test]
    fn object_variants_of_conditions_and_one_of() {
        let s = json!({
            "type": "object",
            "properties": {
                "kind": { "type": "string", "enum": ["a", "b", "c"] },
                "x": { "type": "number" }, "y": { "type": "number" },
                "p": { "type": "string" }, "q": { "type": "string" }
            },
            "required": ["kind"],
            "allOf": [
                { "if": { "properties": { "kind": { "const": "a" } }, "required": ["kind"] },
                  "then": { "required": ["x"] } },
                { "if": { "properties": { "kind": { "enum": ["a", "b"] } } },
                  "then": { "required": ["y"] }, "else": { "required": ["p"] } }
            ],
            "oneOf": [{ "required": ["p"] }, { "required": ["q"] }]
        });
        let v = object_variants(s.as_object().unwrap());
        let summary: Vec<(Value, Vec<&str>, usize)> = v
            .iter()
            .map(|m| {
                (
                    m["properties"]["kind"]["enum"].clone(),
                    required_names(m),
                    m["properties"].as_object().unwrap().len(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                // oneOf: the q branch leaves out p and vice versa.
                (json!(["a"]), vec!["kind", "x", "y", "p"], 4),
                (json!(["a"]), vec!["kind", "x", "y", "q"], 4),
                (json!(["b"]), vec!["kind", "y", "p"], 4),
                (json!(["b"]), vec!["kind", "y", "q"], 4),
                // else requires p: the q branch would always match together with p.
                (json!(["c"]), vec!["kind", "p"], 4),
            ]
        );
        // Without a required discriminator the conditions are ignored (looser grammar).
        let mut loose = s.clone();
        loose["required"] = json!([]);
        loose.as_object_mut().unwrap().remove("oneOf");
        assert_eq!(object_variants(loose.as_object().unwrap()).len(), 1);
    }

    #[test]
    fn answer_stream_extracts_incrementally() {
        let mut s = AnswerStream::new();
        let pieces = [
            "{", "\"ans", "wer\"", ": \"", "Hel", "lo\\", "n\\u00", "b0C \\\"", "x\\\"", "\"}",
        ];
        let out: String = pieces.iter().map(|p| s.push(p)).collect();
        assert_eq!(out, "Hello\n°C \"x\"");
        assert_eq!(s.push(" more"), "");
        assert_eq!(
            s.text(),
            "{\"answer\": \"Hello\\n\\u00b0C \\\"x\\\"\"} more"
        );
    }

    #[test]
    fn answer_stream_surrogates_and_unicode() {
        let mut s = AnswerStream::new();
        let mut out = s.push("{\"answer\":\"Ω \\ud83d");
        out += &s.push("\\ude00!\"}");
        assert_eq!(out, "Ω 😀!");
    }

    #[test]
    fn answer_stream_ignores_tool_calls() {
        let mut s = AnswerStream::new();
        assert_eq!(s.push("{\"to"), "");
        assert_eq!(s.push("ol\":\"x\",\"arguments\":{\"answer\":\"no\"}}"), "");
    }
}
