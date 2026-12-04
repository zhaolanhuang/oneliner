//! Places `memory.x` on the linker search path and forwards the target memory map.
//!
//! The Axon backend is configured through environment variables; re-running the build
//! script when they change keeps the example's C objects and Rust runtime in sync.

use std::env;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

fn main() {
    let out = &PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    File::create(out.join("memory.x"))
        .expect("create memory.x")
        .write_all(include_bytes!("memory.x"))
        .expect("write memory.x");
    println!("cargo:rustc-link-search={}", out.display());
    println!("cargo:rerun-if-changed=memory.x");
    println!("cargo:rerun-if-changed=../models/mcunet-10fps_vww.tflite");

    println!("cargo:rerun-if-env-changed=NRF_EDGE_AI_SDK");

    println!("cargo:rustc-link-arg-bins=--nmagic");
    println!("cargo:rustc-link-arg-bins=-Tlink.x");
    println!("cargo:rustc-link-arg-bins=-Tdefmt.x");
}
