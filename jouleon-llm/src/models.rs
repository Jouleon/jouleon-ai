//! Recommended GGUF models for the local backend, as data for the app's download dialog.
//!
//! Only openly licensed (Apache-2.0 / MIT) instruction-tuned models are listed. The app must
//! verify the SHA-256 of every downloaded file before using it, and must not offer an entry for
//! download while its `sha256` is `None`. Hashes must never be guessed.
//!
//! Hashes and sizes were checked on 2026-11-30 (task P6-LLM-02) by downloading each file from
//! the URL below and running `sha256sum`; they match the LFS object ids of the Hugging Face
//! repositories at that date. Licences were read from the model cards on the same day. See
//! `docs/assistant/model-eval.md`.
//!
//! Since v2.7.0 (#221) every URL names a fixed commit of its repository instead of the branch
//! `main`, so a later push to the repository cannot change what the app downloads. The commit
//! ids are the repositories' `sha` from the Hugging Face API on 2026-12-07; the LFS object ids
//! of the files at these commits (`/api/models/<repo>/paths-info/<commit>`) equal the hashes
//! below. [`verify_model_file`] checks a catalogue file again when it is loaded, so a file
//! changed on disk after the download is refused as well.

/// One downloadable model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecommendedModel {
    /// Stable identifier used in settings, e.g. `"qwen2.5-1.5b-instruct-q4_k_m"`.
    pub id: &'static str,
    /// Display name.
    pub name: &'static str,
    /// File name on disk (and in the repository).
    pub file_name: &'static str,
    /// Direct download URL.
    pub url: &'static str,
    /// SHA-256 of the file as lower-case hex; `None` = not verified yet (do not offer).
    pub sha256: Option<&'static str>,
    /// File size in bytes; `None` = not verified yet.
    pub size_bytes: Option<u64>,
    /// Further files of a split GGUF (`*-0000N-of-0000M.gguf`), in order. They must be
    /// downloaded into the same directory as `file_name`; llama.cpp then loads them when it opens
    /// the first part. Empty for a single-file model.
    pub extra_parts: &'static [ModelFilePart],
    /// SPDX licence identifier of the model weights.
    pub licence: &'static str,
    /// Recommended minimum system RAM in bytes for CPU inference with the default context
    /// (our estimate: file size + KV cache + application headroom, not a vendor figure).
    pub min_ram_bytes: u64,
}

/// A further file of a split model (see [`RecommendedModel::extra_parts`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFilePart {
    /// File name on disk (and in the repository).
    pub file_name: &'static str,
    /// Direct download URL.
    pub url: &'static str,
    /// SHA-256 of the file as lower-case hex.
    pub sha256: &'static str,
    /// File size in bytes.
    pub size_bytes: u64,
}

impl RecommendedModel {
    /// True if the entry can be offered for download (hash known).
    pub fn is_verified(&self) -> bool {
        self.sha256.is_some()
    }

    /// Total download size of all parts in bytes; `None` if the size of the first file is not
    /// verified yet.
    pub fn total_size_bytes(&self) -> Option<u64> {
        self.size_bytes
            .map(|s| s + self.extra_parts.iter().map(|p| p.size_bytes).sum::<u64>())
    }
}

const GIB: u64 = 1024 * 1024 * 1024;

/// The recommended models, smallest first.
///
/// Note: Qwen2.5-3B-Instruct is deliberately not listed: unlike the 1.5B and 7B variants its
/// weights are under the Qwen Research License, not Apache-2.0.
pub fn recommended_models() -> &'static [RecommendedModel] {
    &[
        RecommendedModel {
            id: "qwen2.5-1.5b-instruct-q4_k_m",
            name: "Qwen2.5 1.5B Instruct (Q4_K_M)",
            file_name: "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            sha256: Some("6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
            size_bytes: Some(1_117_320_736),
            extra_parts: &[],
            licence: "Apache-2.0",
            min_ram_bytes: 4 * GIB,
        },
        RecommendedModel {
            id: "qwen2.5-7b-instruct-q4_k_m",
            name: "Qwen2.5 7B Instruct (Q4_K_M)",
            // The official repository splits this quantisation into two files.
            file_name: "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
            url: "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/bb5d59e06d9551d752d08b292a50eb208b07ab1f/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
            sha256: Some("dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db"),
            size_bytes: Some(3_993_201_344),
            extra_parts: &[ModelFilePart {
                file_name: "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",
                url: "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/bb5d59e06d9551d752d08b292a50eb208b07ab1f/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",
                sha256: "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a",
                size_bytes: 689_872_288,
            }],
            licence: "Apache-2.0",
            min_ram_bytes: 10 * GIB,
        },
        RecommendedModel {
            id: "phi-3-mini-4k-instruct-q4",
            name: "Phi-3 mini 4k Instruct (Q4)",
            file_name: "Phi-3-mini-4k-instruct-q4.gguf",
            url: "https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/a64113399c2f6b8ad3e11c394733a2ddadaa7f33/Phi-3-mini-4k-instruct-q4.gguf",
            sha256: Some("8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef"),
            size_bytes: Some(2_393_231_072),
            extra_parts: &[],
            licence: "MIT",
            min_ram_bytes: 6 * GIB,
        },
    ]
}

/// A file of the catalogue: file name, SHA-256 (lower-case hex) and size in bytes.
struct CatalogueFile {
    file_name: &'static str,
    sha256: &'static str,
    size_bytes: u64,
}

/// Every verified file of [`recommended_models`] (main files and split parts).
fn catalogue_files() -> Vec<CatalogueFile> {
    let mut out = Vec::new();
    for m in recommended_models() {
        if let (Some(sha256), Some(size_bytes)) = (m.sha256, m.size_bytes) {
            out.push(CatalogueFile {
                file_name: m.file_name,
                sha256,
                size_bytes,
            });
        }
        for p in m.extra_parts {
            out.push(CatalogueFile {
                file_name: p.file_name,
                sha256: p.sha256,
                size_bytes: p.size_bytes,
            });
        }
    }
    out
}

/// Outcome of [`verify_model_file`] for a file that may be loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFileCheck {
    /// The file is a catalogue file and its SHA-256 matches (computed now, or remembered from
    /// an earlier check of the same unchanged file).
    Verified,
    /// The file name is not in the catalogue (a model the user picked); no hash is known, so
    /// the file is loaded as the user's own choice.
    NotInCatalogue,
}

/// Suffix of the marker file next to a verified model: `<file>.sha256-verified` holds
/// `"<sha256> <size> <modified unix ns>"` of the last successful check.
pub const VERIFIED_MARKER_SUFFIX: &str = ".sha256-verified";

/// Checks a model file before it is loaded (#221).
///
/// A file whose name is a catalogue file ([`recommended_models`], main file or split part) must
/// have the catalogue size and SHA-256; for the first part of a split model the further parts
/// next to it are checked as well. Hashing a multi-GB file takes seconds, so after a successful
/// check a marker `<file>.sha256-verified` remembers hash, size and modification time; while
/// these are unchanged the file is not hashed again. Any other file name gives
/// [`ModelFileCheck::NotInCatalogue`].
///
/// # Errors
///
/// A message naming the file when it cannot be read, its size differs from the catalogue or
/// its SHA-256 does not match (then the file must be downloaded again).
pub fn verify_model_file(path: &std::path::Path) -> Result<ModelFileCheck, String> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Ok(ModelFileCheck::NotInCatalogue);
    };
    let Some(model) = recommended_models().iter().find(|m| m.file_name == name) else {
        // A split part loaded directly is checked like a main file.
        return match catalogue_files().into_iter().find(|f| f.file_name == name) {
            Some(f) => verify_one(path, &f).map(|()| ModelFileCheck::Verified),
            None => Ok(ModelFileCheck::NotInCatalogue),
        };
    };
    let files = catalogue_files();
    let main = files
        .iter()
        .find(|f| f.file_name == model.file_name)
        .ok_or_else(|| format!("{name}: the catalogue has no verified SHA-256 for this model"))?;
    verify_one(path, main)?;
    for part in model.extra_parts {
        let f = files
            .iter()
            .find(|f| f.file_name == part.file_name)
            .expect("parts are catalogue files");
        verify_one(&path.with_file_name(part.file_name), f)?;
    }
    Ok(ModelFileCheck::Verified)
}

/// Size and modification time (ns since the Unix epoch, 0 if unknown) of `path`.
fn stamp(path: &std::path::Path) -> Result<(u64, u128), String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Ok((meta.len(), modified))
}

fn marker_path(path: &std::path::Path) -> std::path::PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(VERIFIED_MARKER_SUFFIX);
    std::path::PathBuf::from(s)
}

fn verify_one(path: &std::path::Path, f: &CatalogueFile) -> Result<(), String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let (size, modified) = stamp(path)?;
    if size != f.size_bytes {
        return Err(format!(
            "{}: size {size} bytes differs from the catalogue ({} bytes); download the model \
             again",
            path.display(),
            f.size_bytes
        ));
    }
    let marker = marker_path(path);
    let expected_marker = format!("{} {size} {modified}", f.sha256);
    if modified != 0 && std::fs::read_to_string(&marker).is_ok_and(|m| m.trim() == expected_marker)
    {
        return Ok(());
    }
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let hex: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if hex != f.sha256 {
        let _ = std::fs::remove_file(&marker);
        return Err(format!(
            "{}: SHA-256 mismatch (expected {}, got {hex}); the file was changed or damaged, \
             download the model again",
            path.display(),
            f.sha256
        ));
    }
    if modified != 0 {
        // Only a convenience: without the marker the next load hashes again.
        let _ = std::fs::write(&marker, expected_marker);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_are_pinned_to_a_commit() {
        for m in recommended_models() {
            let urls = std::iter::once(m.url).chain(m.extra_parts.iter().map(|p| p.url));
            for url in urls {
                let rev = url
                    .split("/resolve/")
                    .nth(1)
                    .and_then(|r| r.split('/').next())
                    .unwrap();
                assert_eq!(rev.len(), 40, "{url}: not a commit id");
                assert!(rev.bytes().all(|b| b.is_ascii_hexdigit()), "{url}");
            }
        }
    }

    /// Writes `data` under the catalogue name `name` in a fresh temporary directory.
    fn temp_file(tag: &str, name: &str, data: &[u8]) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("jouleon-llm-verify-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, data).unwrap();
        p
    }

    #[test]
    fn unknown_files_are_not_checked() {
        let p = temp_file("unknown", "my-model.gguf", b"GGUF");
        assert_eq!(verify_model_file(&p), Ok(ModelFileCheck::NotInCatalogue));
    }

    #[test]
    fn catalogue_file_with_wrong_size_is_refused() {
        let p = temp_file(
            "size",
            "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            b"GGUF tampered",
        );
        let e = verify_model_file(&p).unwrap_err();
        assert!(e.contains("size 13 bytes differs"), "{e}");
    }

    #[test]
    fn hash_check_of_a_file() {
        // SHA-256("abc") from FIPS 180-2, appendix B.1.
        let f = CatalogueFile {
            file_name: "abc.gguf",
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            size_bytes: 3,
        };
        let p = temp_file("hash", "abc.gguf", b"abc");
        verify_one(&p, &f).unwrap();
        // The marker remembers the check; it is ignored once the file changes.
        assert!(marker_path(&p).exists());
        verify_one(&p, &f).unwrap();
        std::fs::write(&p, b"abd").unwrap();
        // Same size, and on Windows the rewrite can keep the old modification time (seen in CI):
        // move it forward so that the stamp in the marker no longer matches, as a later edit
        // would.
        let later =
            std::fs::metadata(&p).unwrap().modified().unwrap() + std::time::Duration::from_secs(2);
        std::fs::File::options()
            .write(true)
            .open(&p)
            .unwrap()
            .set_modified(later)
            .unwrap();
        let e = verify_one(&p, &f).unwrap_err();
        assert!(e.contains("SHA-256 mismatch"), "{e}");
        assert!(!marker_path(&p).exists());
    }

    #[test]
    fn entries_are_consistent() {
        let models = recommended_models();
        assert!(!models.is_empty());
        let mut ids = std::collections::HashSet::new();
        for m in models {
            assert!(ids.insert(m.id), "duplicate id {}", m.id);
            assert!(m.url.starts_with("https://"));
            assert!(m.url.ends_with(m.file_name), "{}", m.id);
            assert!(m.file_name.ends_with(".gguf"));
            assert!(["Apache-2.0", "MIT"].contains(&m.licence));
            if let Some(h) = m.sha256 {
                assert_eq!(h.len(), 64);
                assert!(h
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
            }
            assert_eq!(m.is_verified(), m.sha256.is_some());
            for p in m.extra_parts {
                assert!(p.url.starts_with("https://"));
                assert!(p.url.ends_with(p.file_name), "{}", m.id);
                assert!(p.file_name.ends_with(".gguf"));
                assert_eq!(p.sha256.len(), 64);
                assert!(p.size_bytes > 0);
            }
        }
    }

    #[test]
    fn all_recommended_models_are_verified() {
        for m in recommended_models() {
            assert!(m.is_verified(), "{} has no sha256", m.id);
            assert!(m.size_bytes.is_some(), "{} has no size", m.id);
        }
    }

    #[test]
    fn split_model_total_size_adds_parts() {
        let m = recommended_models()
            .iter()
            .find(|m| m.id == "qwen2.5-7b-instruct-q4_k_m")
            .unwrap();
        // Sizes of both files as listed by the Hugging Face API on 2026-11-30.
        assert_eq!(m.total_size_bytes(), Some(3_993_201_344 + 689_872_288));
    }
}
