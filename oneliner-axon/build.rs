//! Links the precompiled Axon driver.
//!
//! The Edge AI Add-on is supplied by the developer through `NRF_EDGE_AI_SDK`, which must
//! point at a clone of <https://github.com/nrfconnect/sdk-edge-ai>. No vendor binary is
//! stored in this repository.

use std::env;
use std::path::{Path, PathBuf};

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
        // The simulator links its own platform implementation.
        build_simulator(&sdk, &target);
    }
}

fn build_nrf54lm20b(sdk: &Path, target: &str) {
    if !target.starts_with("thumbv8m") {
        panic!("the `nrf54lm20b`/`embassy` Axon platform requires a thumbv8m target, got {target}");
    }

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

    build_op_extensions(sdk);
}

fn build_simulator(sdk: &Path, target: &str) {
    if target.contains("-none") {
        panic!(
            "the `simulator` feature builds a host executable; refusing to build it for target {target}"
        );
    }

    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let (host_os, simulator_os) = match os.as_str() {
        "linux" => ("Linux", "Linux"),
        "macos" => ("Darwin", "Darwin"),
        "windows" => ("Windows", "Windows"),
        other => panic!(
            "the Axon simulator is not available for target OS '{other}'; use Linux, macOS or Windows"
        ),
    };

    let driver_dir = sdk.join(format!("lib/axon/bin/{host_os}"));
    let simulator_dir = sdk.join(format!("lib/axon/platform/bin/simulator/{simulator_os}"));
    for (dir, name) in [
        (&driver_dir, "nrf-axon-driver-internal"),
        (&simulator_dir, "nrf-axon-simulator-internal"),
    ] {
        let archive = dir.join(if os == "windows" {
            format!("{name}.lib")
        } else {
            format!("lib{name}.a")
        });
        require(&archive);
        println!("cargo:rerun-if-changed={}", archive.display());
    }

    // The archives contain the driver and hardware model. Register access,
    // IRQ delivery and startup live in the SDK's host platform sources.
    let src = sdk.join("lib/axon/platform/src/simulator");
    let mut platform = cc::Build::new();
    platform
        .include(sdk.join("include"))
        .define("NRF_AXON_SIMULATION", "1")
        // Generated models supply their own buffers. The SDK simulator (nrf_axon_platform_simulator.c) also declares
        // two unused global arrays, which need a nonzero C array length.
        .define("NRF_AXON_INTERLAYER_BUFFER_SIZE", "4")
        .define("NRF_AXON_PSUM_BUFFER_SIZE", "4")
        .warnings(false);
    for suffix in [String::new(), format!("_{os}")] {
        let file = src.join(format!("nrf_axon_platform_simulator{suffix}.c"));
        require(&file);
        println!("cargo:rerun-if-changed={}", file.display());
        platform.file(file);
    }

    // The following nrf_axon_platform_* functions are implemneted in simulator.rs. 
    // Here's to avoid duplicated symbols during linking.
    for hook in [
        "get_clk_hz",
        "get_ticks",
        "disable_interrupts",
        "restore_interrupts",
        "reserve_for_driver",
        "free_reservation_from_driver",
        "reserve_for_user",
        "free_reservation_from_user",
        "generate_user_event",
        "wait_for_user_event",
    ] {
        platform.define(
            &format!("nrf_axon_platform_{hook}"),
            format!("oneliner_sdk_{hook}").as_str(),
        );
    }
    platform.compile("oneliner_axon_simulator_platform");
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

    build_op_extensions(sdk);
}

/// The Axon command buffer references CPU fallback operators such as RESHAPE.
/// The SDK ships those as C, so compile them into the runtime.
fn build_op_extensions(sdk: &Path) {
    let source = sdk.join("drivers/axon/nrf_axon_nn_op_extensions.c");
    require(&source);

    let mut build = cc::Build::new();
    build
        .include(sdk.join("include"))
        .include(sdk.join("drivers/axon"))
        .file(&source)
        .flag("-ffreestanding")
        .flag("-fno-builtin")
        .flag("-fno-tree-loop-distribute-patterns")
        .flag("-fno-common")
        .opt_level(2)
        .warnings(true);
    build.compile("oneliner_axon_op_extensions");
    println!("cargo:rerun-if-changed={}", source.display());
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
