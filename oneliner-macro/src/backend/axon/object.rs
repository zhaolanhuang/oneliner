//! Per-model C object generation.
//!
//! The Axon model header contains a command buffer whose words are link-time addresses
//! of the model interlayer buffer and of the model constants. It therefore has to be
//! compiled for the same target that links it. The macro writes a tiny getter next to
//! the generated header, compiles both with `cc`, and archives the result for Rust to
//! link.

use std::fs;
use std::path::{Path, PathBuf};

use proc_macro2::Span;

use super::toolchain::Toolchain;
use crate::backend::llvm_target_info::llvm_target_info_from_rust_triple;
use crate::utils::{ObjectFootprint, measure_object};

/// Compiles the generated wrapper and archives it for Rust linking.
pub(super) fn compile(
    header_path: &Path,
    model_symbol: &str,
    getter_symbol: &str,
    async_getter_symbol: &str,
    artifact_dir: &Path,
    lib_name: &str,
    toolchain: &Toolchain,
    interlayer_bytes: u32,
    psum_bytes: u32,
    interlayer_symbol: &str,
    psum_symbol: Option<&str>,
    target: &str,
) -> syn::Result<(ObjectFootprint, PathBuf)> {
    let wrapper_path = artifact_dir.join("model.c");
    let wrapper = format!(
        "#include <assert.h>\n#include <stddef.h>\n\
         #include \"axon/nrf_axon_platform.h\"\n#include \"{}\"\n\n\
         static nrf_axon_nn_model_async_inference_wrapper_s {async_getter_symbol}_storage;\n\n\
         const nrf_axon_nn_compiled_model_s *{getter_symbol}(void)\n{{\n    return &{model_symbol};\n}}\n\n\
         void *{async_getter_symbol}(void)\n{{\n    return &{async_getter_symbol}_storage;\n}}\n",
        header_path.to_string_lossy().replace('\\', "/")
    );
    fs::write(&wrapper_path, wrapper).map_err(|failure| {
        syn::Error::new(
            Span::call_site(),
            format!("failed to write {}: {failure}", wrapper_path.display()),
        )
    })?;

    let llvm_target = llvm_target_info_from_rust_triple(target).map_err(|failure| {
        error(format!(
            "failed to resolve LLVM target for {target}: {failure}"
        ))
    })?;

    let interlayer_size = interlayer_bytes.to_string();
    let psum_size = psum_bytes.to_string();
    let host = crate::utils::query_rustc_host().unwrap_or_else(|| target.to_owned());
    let mut build = cc::Build::new();
    build
        .cargo_metadata(false)
        .host(&host)
        .out_dir(artifact_dir)
        .target(&llvm_target.llvm_triple)
        .file(&wrapper_path)
        .opt_level(2)
        .flag("-ffreestanding")
        .flag("-fno-builtin")
        .flag("-fno-tree-loop-distribute-patterns")
        .flag("-fno-common")
        .include(toolchain.sdk_root.join("include"))
        .define("NRF_AXON_INTERLAYER_BUFFER_SIZE", interlayer_size.as_str())
        .define("NRF_AXON_PSUM_BUFFER_SIZE", psum_size.as_str())
        .define("nrf_axon_interlayer_buffer", interlayer_symbol);

    if let Some(psum_symbol) = psum_symbol {
        build.define("nrf_axon_psum_buffer", psum_symbol);
    }

    let objects = build.try_compile_intermediates().map_err(|failure| {
        error(format!(
            "failed to compile the Axon model wrapper for {target}: {failure}"
        ))
    })?;
    let object_path = objects
        .first()
        .ok_or_else(|| error("the C compiler produced no object file"))?;
    let footprint = measure_object(object_path)?;
    let archive_path = build
        .try_create_archive(lib_name, &objects)
        .map_err(|failure| {
            error(format!(
                "failed to archive the Axon model object: {failure}"
            ))
        })?;

    Ok((footprint, archive_path))
}

fn error(message: impl Into<String>) -> syn::Error {
    syn::Error::new(Span::call_site(), message.into())
}
