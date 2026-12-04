//! Main entry of IREE compilation and codegen.

mod artifacts;
mod codegen;
mod parse_c_symbols;
mod metadata;
mod toolchain;

use std::path::PathBuf;

use proc_macro2::TokenStream;
use syn::Ident;

use crate::frontend::{Model, TensorInfo};

#[derive(Debug)]
struct ArtifactPaths {
    model: PathBuf,
    object: PathBuf,
    flow_rs: PathBuf,
}

#[derive(Debug, Clone)]
struct BindingArtifact {
    size: usize,
}

#[derive(Debug)]
struct IreeArtifacts {
    paths: ArtifactPaths,
    query_fn: Ident,
    query_link_name: String,
    execute_fns: Vec<Ident>,
    input: BindingArtifact,
    output: BindingArtifact,
    input_tensor: TensorInfo,
    output_tensor: TensorInfo,
    params_size: usize,
    code_size: usize,
    rodata_size: usize,
    workspace_size: usize,
}

pub fn expand(input_struct: syn::ItemStruct, model: Model) -> syn::Result<TokenStream> {
    let artifacts = artifacts::build(&input_struct.ident, model)?;

    let params_size = artifacts.params_size;
    let code_size = artifacts.code_size;
    let rodata_size = artifacts.rodata_size;
    let total_flash_size = params_size + code_size + rodata_size;
    let workspace_size = artifacts.workspace_size;
    let input_size = artifacts.input.size;
    let output_size = artifacts.output.size;

    eprintln!("[oneliner-profiler] {} memory footprint:", input_struct.ident);
    eprintln!(
        "  Flash Usage: params = {} B ({} KiB), text(code) = {} B ({} KiB), rodata = {} B ({} KiB), total = {} B ({} KiB)",
        params_size,
        params_size / 1024,
        code_size,
        code_size / 1024,
        rodata_size,
        rodata_size / 1024,
        total_flash_size,
        total_flash_size / 1024,
    );
    eprintln!(
        "  RAM Usage: workspace = {} B ({} KiB), input = {} B ({} KiB), output = {} B ({} KiB)",
        workspace_size,
        workspace_size / 1024,
        input_size,
        input_size / 1024,
        output_size,
        output_size / 1024,
    );

    let expanded = codegen::expand(input_struct, artifacts);
    Ok(expanded.into())
}
