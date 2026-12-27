//! Tool `workspace_changes_since_tag` (Git support G6, jouleon/jouleon#357): what changed in a
//! Jouleon Git workspace since a released version, as the readable change list of
//! `jouleon-vcs` ("study.operating_point.f_sw: 200 kHz → 250 kHz"). Read only: the workspace is
//! opened, nothing is written, fetched or recalculated.

use serde_json::{json, Value};

pub(super) const DESCRIPTION: &str =
    "List what changed in a Jouleon Git workspace since a released version (Git tag, e.g. \
     project/buck/v1.0.0 or library/v1.2.0): per file the status (added, modified, deleted) and \
     the readable value changes with units, e.g. study.operating_point.f_sw: 200 kHz → 250 kHz, \
     plus the commits since the tag (id, summary, author, time in s since 1970). Compares the \
     tag with the working tree (uncommitted changes included) or with the revision `to`. Read \
     only; nothing is recalculated: run evaluate_project for losses and temperatures. Not \
     available in the web demo.";

pub(super) fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "workspace": {
                "type": "string",
                "description": "Folder of the Git workspace (contains jouleon-workspace.json)."
            },
            "tag": {
                "type": "string",
                "description": "Tag of the released version, e.g. project/buck/v1.0.0."
            },
            "to": {
                "type": "string",
                "description": "Revision to compare with (branch, tag or commit id); omitted: the working tree."
            },
            "path": {
                "type": "string",
                "description": "Only this file of the workspace, e.g. projects/buck.jouleon."
            },
            "max_commits": {
                "type": "integer",
                "minimum": 0,
                "maximum": 1000,
                "description": "Most commits listed (count), default 50."
            }
        },
        "required": ["workspace", "tag"]
    })
}

fn text<'a>(args: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.trim())),
        Some(_) => Err(format!("{key} must be a non-empty string")),
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn changes_since_tag(args: &Value) -> Result<Value, String> {
    use jouleon_vcs::{ChangeStatus, Workspace};
    let root = text(args, "workspace")?.ok_or("workspace is required")?;
    let root = super::local_path::local_path(root, "workspace")?;
    let tag = text(args, "tag")?.ok_or("tag is required")?;
    let to = text(args, "to")?;
    let path = text(args, "path")?;
    let max_commits = match args.get("max_commits") {
        None | Some(Value::Null) => 50,
        Some(v) => v
            .as_u64()
            .filter(|n| *n <= 1000)
            .ok_or("max_commits must be an integer from 0 to 1000")? as usize,
    };
    let w = Workspace::open(root).map_err(|e| e.to_string())?;
    if !w
        .tags()
        .map_err(|e| e.to_string())?
        .iter()
        .any(|t| t.name == tag)
    {
        return Err(format!("the workspace has no tag `{tag}`"));
    }
    let files = w.diff(tag, to, path).map_err(|e| e.to_string())?;
    let files: Vec<Value> = files
        .into_iter()
        .map(|f| {
            json!({
                "path": f.path,
                "status": match f.status {
                    ChangeStatus::Added => "added",
                    ChangeStatus::Modified => "modified",
                    ChangeStatus::Deleted => "deleted",
                },
                "changes": f.changes.iter().map(|c| json!({
                    "path": c.path, "old": c.old, "new": c.new, "text": c.to_string()
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    // Commits reachable from `to` (or HEAD) that the tag does not contain.
    let tag_commits: std::collections::HashSet<String> = w
        .log_rev(tag, path, usize::MAX)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|c| c.id)
        .collect();
    let mut commits = Vec::new();
    let head = match to {
        Some(t) => Some(t.to_string()),
        None => w.status().map_err(|e| e.to_string())?.head,
    };
    if let Some(head) = head {
        for c in w
            .log_rev(&head, path, usize::MAX)
            .map_err(|e| e.to_string())?
        {
            if commits.len() >= max_commits {
                break;
            }
            if !tag_commits.contains(&c.id) {
                commits.push(json!({
                    "id": c.id, "summary": c.summary, "author": c.author, "time_s": c.time
                }));
            }
        }
    }
    Ok(json!({
        "tag": tag,
        "to": to.unwrap_or("working tree"),
        "files": files,
        "commits": commits,
    }))
}

#[cfg(target_arch = "wasm32")]
pub(super) fn changes_since_tag(args: &Value) -> Result<Value, String> {
    let _ = text(args, "workspace")?;
    Err("Git workspaces are not available in the web demo".into())
}
