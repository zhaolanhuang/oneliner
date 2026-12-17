//! Invoke host tools to compile model and convert low-level dispatch MLIR into Rust code.

use std::path::{Path, PathBuf};
use std::process::Command;

use proc_macro2::Span;

use super::super::llvm_target_info::llvm_target_info_from_rust_triple;
use crate::utils::{run_command, rust_target};

/// Xtensa's default LLVM data layout declares a 4-byte preferred alignment for
/// `i8` and `i16` (`i8:8:32-i16:16:32`). IREE's vector lowering then marks
/// byte loads at dynamic offsets with that preferred alignment, which lets
/// LLVM's AggressiveInstCombine fold workgroup-indexed loads under an invalid
/// alignment assumption. Use an ABI-only data layout for Xtensa targets.
const XTENSA_DATA_LAYOUT: &str = "e-m:e-p:32:32-i64:64-i128:128-n32";

fn alternative_target_data_layout(llvm_triple: &str) -> Option<&'static str> {
    llvm_triple
        .split('-')
        .next()
        .is_some_and(|arch| arch.eq_ignore_ascii_case("xtensa"))
        .then_some(XTENSA_DATA_LAYOUT)
}

pub(super) fn run_iree_compile(
    compile_input: &Path,
    vmfb: &Path,
    object: &Path,
    ir_dump_dir: &Path,
) -> syn::Result<()> {
    let rust_target = rust_target()?;
    let target_info = llvm_target_info_from_rust_triple(&rust_target).map_err(|error| {
        syn::Error::new(
            Span::call_site(),
            format!("failed to get LLVM target info for Rust target {rust_target}: {error}"),
        )
    })?;
    let llvm_triple = target_info.llvm_triple;
    let alternative_data_layout = alternative_target_data_layout(&llvm_triple);
    let target_cpu = target_info.cpu.filter(|value| !value.is_empty());
    let cpu_features = target_info.features.filter(|value| !value.is_empty());

    let mut command = Command::new("iree-compile");
    command
        .arg(compile_input)
        .arg("--iree-hal-target-device=local")
        .arg("--iree-hal-local-target-device-backends=llvm-cpu")
        .arg(format!("--iree-llvmcpu-target-triple={llvm_triple}"));
    if let Some(alternative_data_layout) = alternative_data_layout {
        command.arg(format!(
            "--iree-llvmcpu-target-data-layout={alternative_data_layout}"
        ));
    }
    if let Some(cpu) = target_cpu {
        command.arg(format!("--iree-llvmcpu-target-cpu={cpu}"));
    }
    if let Some(features) = cpu_features {
        command.arg(format!("--iree-llvmcpu-target-cpu-features={features}"));
    }
    command
        .arg("--iree-opt-level=O3")
        .arg("--iree-stream-partitioning-favor=min-peak-memory")
        .arg("--iree-dispatch-creation-enable-aggressive-fusion=true")
        .arg("--iree-dispatch-creation-fuse-multi-use=true")
        .arg("--iree-dispatch-creation-enable-fuse-padding-into-linalg-consumer-ops=false")
        .arg("--iree-llvmcpu-link-embedded=false")
        .arg("--iree-llvmcpu-link-static")
        .arg(format!(
            "--iree-llvmcpu-static-library-output-path={}",
            object.display()
        ))
        .arg(format!(
            "--dump-compilation-phases-to={}",
            ir_dump_dir.display()
        ))
        .arg("-o")
        .arg(vmfb);

    run_command(&mut command, "iree-compile")
}

/// Converts the selected compiler-phase MLIR dump into Rust ops dispatch code and JSON metadata.
pub(super) fn run_converter(
    input: &Path,
    rust_output: &Path,
    json_output: &Path,
) -> syn::Result<()> {
    let mut command = Command::new("python");
    command
        .arg(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("python")
                .join("iree_stream_flow_to_rust.py"),
        )
        .arg(input)
        .arg("--rust-output")
        .arg(rust_output)
        .arg("--json-output")
        .arg(json_output);
    run_command(&mut command, "IREE Stream/Flow converter")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xtensa_targets_use_the_abi_data_layout() {
        assert_eq!(
            alternative_target_data_layout("xtensa-none-elf"),
            Some(XTENSA_DATA_LAYOUT)
        );
        assert_eq!(
            alternative_target_data_layout("xtensa-esp32s3-none-elf"),
            Some(XTENSA_DATA_LAYOUT)
        );
        assert_eq!(
            alternative_target_data_layout("XTENSA-none-elf"),
            Some(XTENSA_DATA_LAYOUT)
        );
    }

    #[test]
    fn other_targets_keep_the_target_default_data_layout() {
        assert_eq!(
            alternative_target_data_layout("x86_64-unknown-linux-gnu"),
            None
        );
        assert_eq!(
            alternative_target_data_layout("thumbv7em-none-eabihf"),
            None
        );
        assert_eq!(
            alternative_target_data_layout("riscv32imac-unknown-none-elf"),
            None
        );
    }
}
