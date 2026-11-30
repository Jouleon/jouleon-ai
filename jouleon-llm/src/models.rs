//! Recommended GGUF models for the local backend, as data for the app's download dialog.
//!
//! Only openly licensed (Apache-2.0 / MIT) instruction-tuned models are listed. The app must
//! verify the SHA-256 of a download before using it. **TODO (P6-LLM-01 follow-up):** the hashes
//! and file sizes below are `None` because huggingface.co was not reachable when this list was
//! written; fill them from the model repositories (`sha256` of the LFS object) and do not offer
//! an entry for download while its `sha256` is `None`. Hashes must never be guessed.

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
    /// SPDX licence identifier of the model weights.
    pub licence: &'static str,
    /// Recommended minimum system RAM in bytes for CPU inference with the default context
    /// (our estimate: file size + KV cache + application headroom, not a vendor figure).
    pub min_ram_bytes: u64,
}

impl RecommendedModel {
    /// True if the entry can be offered for download (hash known).
    pub fn is_verified(&self) -> bool {
        self.sha256.is_some()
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
            url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            sha256: None,
            size_bytes: None,
            licence: "Apache-2.0",
            min_ram_bytes: 4 * GIB,
        },
        RecommendedModel {
            id: "qwen2.5-7b-instruct-q4_k_m",
            name: "Qwen2.5 7B Instruct (Q4_K_M)",
            // TODO: the official repository may split this quantisation into several files;
            // verify the file layout together with the hash.
            file_name: "qwen2.5-7b-instruct-q4_k_m.gguf",
            url: "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf",
            sha256: None,
            size_bytes: None,
            licence: "Apache-2.0",
            min_ram_bytes: 10 * GIB,
        },
        RecommendedModel {
            id: "phi-3-mini-4k-instruct-q4",
            name: "Phi-3 mini 4k Instruct (Q4)",
            file_name: "Phi-3-mini-4k-instruct-q4.gguf",
            url: "https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/main/Phi-3-mini-4k-instruct-q4.gguf",
            sha256: None,
            size_bytes: None,
            licence: "MIT",
            min_ram_bytes: 6 * GIB,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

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
        }
    }
}
