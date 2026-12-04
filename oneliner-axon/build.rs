//! Builds the vendor Axon glue and links the precompiled driver.
//!
//! The Edge AI Add-on is supplied by the developer through `NRF_EDGE_AI_SDK`, which must
//! point at a clone of <https://github.com/nrfconnect/sdk-edge-ai>. No vendor binary is
//! stored in this repository.

use std::env;
use std::path::{Path, PathBuf};

const DEFAULT_INTERLAYER_BYTES: usize = 131_072;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    println!("cargo:rerun-if-env-changed=NRF_EDGE_AI_SDK");

    let target_platform = env::var_os("CARGO_FEATURE_NRF54LM20B").is_some()
        || env::var_os("CARGO_FEATURE_EMBASSY").is_some();
    let simulator = env::var_os("CARGO_FEATURE_SIMULATOR").is_some();

    if !target_platform && !simulator {
        return;
    }

    let sdk = resolve_sdk();
    let target = env::var("TARGET").unwrap_or_default();

    if target_platform {
        build_nrf54lm20b(&sdk, &target);
    }
    if simulator {
        // The simulator platform owns its global buffers; target models generate their
        // own per-model buffers in codegen.
        build_simulator(&sdk, &target, DEFAULT_INTERLAYER_BYTES, 0);
    }
}

fn build_nrf54lm20b(sdk: &Path, target: &str) {
    if !target.starts_with("thumbv8m") {
        panic!("the `nrf54lm20b`/`embassy` Axon platform requires a thumbv8m target, got {target}");
    }

    let include = sdk.join("include");
    require(&include.join("drivers/axon/nrf_axon_nn_infer.h"));

    let mut build = base_build(sdk);
    // The generated model header is compiled per model with its own buffer symbol and
    // sizes. The vendor glue is compiled once; its unused `validate()` function references
    // the global names, so provide a one-word placeholder for the linker.
    build
        .define("NRF_AXON_INTERLAYER_BUFFER_SIZE", "4")
        .define("NRF_AXON_PSUM_BUFFER_SIZE", "0");

    for file in [
        sdk.join("drivers/axon/nrf_axon_nn_infer.c"),
        sdk.join("drivers/axon/nrf_axon_nn_op_extensions.c"),
        PathBuf::from("c/dummy_buffers.c"),
        PathBuf::from("c/infer.c"),
        PathBuf::from("c/mem.c"),
        PathBuf::from("c/noop.c"),
    ] {
        require(&file);
        build.file(&file);
        println!("cargo:rerun-if-changed={}", file.display());
    }

    build.compile("oneliner_axon_platform");

    let hard_float = target.contains("eabihf");
    let archive_name = if hard_float {
        "nrf-axon-driver-internal-fpu"
    } else {
        "nrf-axon-driver-internal"
    };
    let archive = sdk
        .join("lib/axon/bin/arm")
        .join(format!("lib{archive_name}.a"));
    require(&archive);
    println!(
        "cargo:rustc-link-search=native={}",
        sdk.join("lib/axon/bin/arm").display()
    );
    println!("cargo:rustc-link-lib=static={archive_name}");
    println!("cargo:rerun-if-changed={}", archive.display());
}

fn build_simulator(sdk: &Path, target: &str, interlayer: usize, psum: usize) {
    if target.contains("-none") {
        panic!(
            "the `simulator` feature builds a host executable; refusing to build it for target {target}"
        );
    }

    let include = sdk.join("include");
    require(&include.join("drivers/axon/nrf_axon_nn_infer.h"));

    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let (host_os, simulator_os) = match os.as_str() {
        "linux" => ("Linux", "Linux"),
        "macos" => ("Darwin", "Darwin"),
        "windows" => ("Windows", "Windows"),
        other => panic!(
            "the Axon simulator is not available for target OS '{other}'; use Linux, macOS or Windows"
        ),
    };

    let mut build = base_build(sdk);
    build
        .define(
            "NRF_AXON_INTERLAYER_BUFFER_SIZE",
            Some(interlayer.to_string().as_str()),
        )
        .define("NRF_AXON_PSUM_BUFFER_SIZE", Some(psum.to_string().as_str()))
        .define("NRF_AXON_SIMULATION", "1");

    for file in [
        sdk.join("drivers/axon/nrf_axon_nn_infer.c"),
        sdk.join("drivers/axon/nrf_axon_nn_op_extensions.c"),
        sdk.join("lib/axon/platform/src/nrf_axon_logging.c"),
        sdk.join("lib/axon/platform/src/nrf_axon_vector_compare.c"),
        sdk.join("lib/axon/platform/src/simulator/nrf_axon_platform_simulator.c"),
        PathBuf::from("c/infer.c"),
    ] {
        require(&file);
        build.file(&file);
        println!("cargo:rerun-if-changed={}", file.display());
    }

    let simulator_platform = sdk.join(format!(
        "lib/axon/platform/src/simulator/nrf_axon_platform_simulator_{}.c",
        os
    ));
    if simulator_platform.exists() {
        build.file(&simulator_platform);
        println!("cargo:rerun-if-changed={}", simulator_platform.display());
    }

    build.compile("oneliner_axon_simulator");

    let driver_dir = sdk.join(format!("lib/axon/bin/{host_os}"));
    let simulator_dir = sdk.join(format!("lib/axon/platform/bin/simulator/{simulator_os}"));
    require(&driver_dir.join("libnrf-axon-driver-internal.a"));
    require(&simulator_dir.join("libnrf-axon-simulator-internal.a"));
    println!("cargo:rustc-link-search=native={}", driver_dir.display());
    println!("cargo:rustc-link-search=native={}", simulator_dir.display());
    println!("cargo:rustc-link-lib=static=nrf-axon-driver-internal");
    println!("cargo:rustc-link-lib=static=nrf-axon-simulator-internal");

    if os != "windows" {
        println!("cargo:rustc-link-lib=m");
    }
    if os == "linux" {
        println!("cargo:rustc-link-lib=pthread");
    }
}

fn base_build(sdk: &Path) -> cc::Build {
    let mut build = cc::Build::new();
    build
        .include(sdk.join("include"))
        .include("c")
        .flag("-ffreestanding")
        .flag("-fno-builtin")
        .flag("-fno-tree-loop-distribute-patterns")
        .flag("-fno-common")
        .opt_level(2)
        .warnings(true);

    build
}

fn resolve_sdk() -> PathBuf {
    if let Some(value) = env::var_os("NRF_EDGE_AI_SDK") {
        let sdk = PathBuf::from(value);
        if sdk
            .join("include/drivers/axon/nrf_axon_nn_infer.h")
            .exists()
        {
            return sdk;
        }
        panic!(
            "NRF_EDGE_AI_SDK points at {}, but {}/include/drivers/axon/nrf_axon_nn_infer.h does not exist; \
             point it at a clone of https://github.com/nrfconnect/sdk-edge-ai",
            sdk.display(),
            sdk.display()
        );
    }

    panic!(
        "the Axon backend requires the Nordic Edge AI Add-on; set NRF_EDGE_AI_SDK to a clone of \
         https://github.com/nrfconnect/sdk-edge-ai"
    );
}

fn require(path: &Path) {
    if !path.exists() {
        panic!("required Axon SDK file is missing: {}", path.display());
    }
}
