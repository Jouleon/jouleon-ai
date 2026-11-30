//! Apple static-library link fix for the `local` feature.
//!
//! llama-cpp-sys-2 always builds llama.cpp's `common` library (its default feature, which
//! llama-cpp-2 does not switch off), and `common` uses cpp-httplib for model downloads that
//! Jouleon never calls. The sys crate links `libllama-common.a` but not `libcpp-httplib.a`.
//! On Linux and Windows the unused objects are dropped by the linker. The macOS/iOS app links
//! `libjouleon_ffi.a` with `-force_load` (Cargokit), which keeps every object and so needs the
//! httplib symbols. This script finds the `libcpp-httplib.a` that llama-cpp-sys-2 built for the
//! same target and profile and links it, so it is bundled into the static library.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let local = std::env::var_os("CARGO_FEATURE_LOCAL").is_some();
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if !local || !(os == "macos" || os == "ios") {
        return;
    }
    let Some(out_dir) = std::env::var_os("OUT_DIR").map(PathBuf::from) else {
        return;
    };
    // OUT_DIR is <target>/<triple?>/<profile>/build/jouleon-llm-<hash>/out (or
    // .../build/jouleon-llm/<hash>/out); the sys crate's build dirs are siblings.
    let Some(build_dir) = out_dir
        .ancestors()
        .find(|p| p.file_name().is_some_and(|n| n == "build"))
    else {
        return;
    };
    let mut found: Vec<(SystemTime, PathBuf)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(build_dir) {
        for e in entries.flatten() {
            let name = e.file_name();
            if !name.to_string_lossy().starts_with("llama-cpp-sys-2") {
                continue;
            }
            // Old layout: llama-cpp-sys-2-<hash>/out; new layout: llama-cpp-sys-2/<hash>/out.
            let mut roots = vec![e.path()];
            if let Ok(sub) = std::fs::read_dir(e.path()) {
                roots.extend(sub.flatten().map(|s| s.path()));
            }
            for r in roots {
                let lib = r.join("out/build/vendor/cpp-httplib/libcpp-httplib.a");
                if let Some(t) = modified(&lib) {
                    found.push((t, lib));
                }
            }
        }
    }
    // The newest archive belongs to the build that just ran (llama-cpp-sys-2 has `links`, so
    // its build script runs before this one).
    found.sort();
    if let Some((_, lib)) = found.pop() {
        if let Some(dir) = lib.parent() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=static=cpp-httplib");
        }
    } else {
        println!(
            "cargo:warning=libcpp-httplib.a not found below {}; the Apple app link may fail",
            build_dir.display()
        );
    }
}

fn modified(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).ok()?.modified().ok()
}
