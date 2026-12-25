//! Compiles the C++ consumers of parsed values and their entry points in cpp/
//! with the same coverage and address checks as the Rust crates.
use std::path::Path;
use std::process::Command;

const SOURCES: &[&str] = &[
    "src/families/qwen/text/tokenizer.cpp",
    "src/formats/audio_decode/cpp/audio.cpp",
    "src/formats/audio_decode/cpp/resample.cpp",
    "src/formats/base64/cpp/base64.cpp",
    "src/formats/gguf/cpp/gguf_reader.cpp",
    "src/formats/gzip/cpp/gzip.cpp",
    "src/formats/image/image.cpp",
    "src/formats/json/cpp/json.cpp",
    "src/formats/png/cpp/png.cpp",
    "src/formats/safetensors/cpp/safetensors.cpp",
    "src/platform/os/mapped_file.cpp",
    "tools/fuzz/cpp/chat.cpp",
    "tools/fuzz/cpp/files.cpp",
    "tools/fuzz/cpp/media.cpp",
];

const PACKAGES: &[&str] = &["icu-uc", "icu-i18n", "libwebp"];

fn pkg_config(flag: &str, package: &str) -> Vec<String> {
    let output = Command::new("pkg-config").args([flag, package]).output().expect("run pkg-config");
    assert!(output.status.success(), "pkg-config {flag} {package} failed");
    String::from_utf8(output.stdout).unwrap().split_whitespace().map(str::to_owned).collect()
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let mut build = cc::Build::new();
    build.cpp(true).std("c++20").debug(true).opt_level(2).warnings(false).include(&root).include(root.join("include"));
    // cargo-fuzz sets this; without it the build matches a release.
    if std::env::var_os("CARGO_CFG_FUZZING").is_some() {
        build.opt_level(1);
        for flag in [
            "-fno-omit-frame-pointer",
            "-fsanitize=fuzzer-no-link,address,undefined",
            // Rust links its own ASan runtime and no UBSan one: trap instead.
            "-fsanitize-trap=undefined",
        ] {
            build.flag(flag);
        }
    } else {
        build.define("NDEBUG", None);
    }
    for layer in ["formats", "platform", "protocol", "runtime"] {
        for include in find_includes(&root.join("src").join(layer)) {
            build.include(include);
        }
    }
    for package in PACKAGES {
        for flag in pkg_config("--cflags", package) {
            build.flag(flag);
        }
    }
    build.files(SOURCES.iter().map(|source| root.join(source)));
    build.compile("gufo_fuzz_cpp");
    for flag in PACKAGES.iter().flat_map(|name| pkg_config("--libs", name)) {
        if let Some(path) = flag.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={path}");
        } else if let Some(name) = flag.strip_prefix("-l") {
            println!("cargo:rustc-link-lib={name}");
        }
    }
    println!("cargo:rerun-if-changed={}", root.join("tools/fuzz/cpp").display());
    println!("cargo:rerun-if-changed={}", root.join("src").display());
}

/// The `include` directories of the crates below `directory`.
fn find_includes(directory: &Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(directory).unwrap().map(|entry| entry.unwrap().path()) {
        if entry.is_dir() {
            if entry.ends_with("include") {
                found.push(entry);
            } else {
                found.extend(find_includes(&entry));
            }
        }
    }
    found
}
