//! Check of the paths that the tools open: only files and folders of this computer.
//!
//! On Windows, opening a path of another computer contacts it and sends the user's sign-in data
//! (a hash) along. The path of a tool call can come from a text the model has read, so such paths
//! are refused before anything is opened, on every system.

use std::path::Path;

/// `given` as a path if it names something on this computer. `what` is the argument for the
/// message.
///
/// Refused are the forms that Windows takes for a network or device path, with `\` and `/` in
/// any mix: two separators at the start (`\\host\share`, `\\?\UNC\…`, `\\.\…`) and the prefix
/// `\??\`. A mapped drive letter cannot be told from a local drive.
///
/// # Errors
///
/// A message for the caller of the tool.
pub(super) fn local_path<'a>(given: &'a str, what: &str) -> Result<&'a Path, String> {
    let given = given.trim();
    let separator = |c: char| c == '\\' || c == '/';
    let mut chars = given.chars();
    let rooted = chars.next().is_some_and(separator);
    let rest = chars.as_str();
    if rooted && (rest.starts_with(separator) || rest.starts_with("??")) {
        return Err(format!(
            "{what} must be on this computer, not a network path"
        ));
    }
    Ok(Path::new(given))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn network_and_device_paths_are_refused_in_every_spelling() {
        for tail in [
            "host/share/x.xml",
            r"host\share\x.xml",
            r"?\UNC\host\share\x.xml",
            "?/UNC/host/share/x.xml",
            r".\UNC\host\share\x.xml",
            r"?\C:\x.xml",
        ] {
            for start in [r"\\", "//", r"\/", r"/\", r" \\", "\t/\\"] {
                let p = format!("{start}{tail}");
                let e = local_path(&p, "file").unwrap_err();
                assert_eq!(e, "file must be on this computer, not a network path");
            }
        }
        for p in [r"\??\UNC\host\share\x.xml", "/??/UNC/host/share/x.xml"] {
            assert!(local_path(p, "file").is_err(), "{p}");
        }
    }

    #[test]
    fn local_paths_pass() {
        for p in [
            "/home/ada/x.xml",
            "x.xml",
            "../x.xml",
            r"C:\Users\Ada\x.xml",
            "C:/Users/Ada/x.xml",
            r"\Users\Ada\x.xml",
            "/",
            "a//b",
        ] {
            assert_eq!(local_path(p, "file").unwrap(), Path::new(p));
        }
        assert_eq!(local_path(" x.xml ", "file").unwrap(), Path::new("x.xml"));
    }
}
