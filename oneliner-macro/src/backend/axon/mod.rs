//! Axon backend entry point.

mod codegen;
mod compiler;
mod model_header_parser;
mod object;
mod toolchain;
mod verifier;

use std::path::PathBuf;

use proc_macro2::TokenStream;
use syn::ItemStruct;

use crate::args::ModelArgs;
use crate::frontend;

/// Everything code generation needs after the vendor compiler and C compiler ran.
pub(super) struct AxonArtifacts {
    pub source_path: PathBuf,
    pub archive_path: PathBuf,
    pub getter_symbol: String,
    pub async_getter_symbol: String,
    pub interlayer_symbol: String,
    pub psum_symbol: Option<String>,
    pub model: model_header_parser::ModelHeader,
    pub code_size: usize,
    pub rodata_size: usize,
}

/// Expands `#[model(..., backend = "axon")]` for one struct.
pub(super) fn expand(args: &ModelArgs, input_struct: &ItemStruct) -> syn::Result<TokenStream> {
    let source = frontend::resolve_source(args)?;
    let toolchain = toolchain::Toolchain::discover()?;
    let artifacts = compiler::build(&source, &input_struct.ident, &toolchain)?;
    Ok(codegen::expand(input_struct, &artifacts))
}
