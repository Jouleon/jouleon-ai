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
            url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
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
            url: "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
            sha256: Some("dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db"),
            size_bytes: Some(3_993_201_344),
            extra_parts: &[ModelFilePart {
                file_name: "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",
                url: "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",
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
            url: "https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/main/Phi-3-mini-4k-instruct-q4.gguf",
            sha256: Some("8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef"),
            size_bytes: Some(2_393_231_072),
            extra_parts: &[],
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
