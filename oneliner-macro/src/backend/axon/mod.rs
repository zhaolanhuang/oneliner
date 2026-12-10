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

use crate::args::{ModelArgs, ModelFormat};

/// Everything code generation needs after the vendor compiler and C compiler ran.
pub(super) struct AxonArtifacts {
    pub source_path: PathBuf,
    pub archive_path: PathBuf,
    pub model_symbol: String,
    pub interlayer_symbol: String,
    pub psum_symbol: Option<String>,
    pub model: model_header_parser::ModelHeader,
    pub code_size: usize,
    pub rodata_size: usize,
}

/// Expands `#[model(..., backend = "axon")]` for one struct.
pub(super) fn expand(args: &ModelArgs, input_struct: &ItemStruct) -> syn::Result<TokenStream> {
    let source_path = get_absolute_model_path(args)?;
    let toolchain = toolchain::Toolchain::discover()?;
    verifier::verify(&source_path, &toolchain)?;
    let artifacts = compiler::build(&source_path, &input_struct.ident, &toolchain)?;
    Ok(codegen::expand(input_struct, &artifacts))
}

fn get_absolute_model_path(args: &ModelArgs) -> syn::Result<PathBuf> {
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| {
            syn::Error::new(
                args.model_path.span(),
                "CARGO_MANIFEST_DIR is not set; Cargo must expand #[model] inside a package build",
            )
        })?;

    let path = PathBuf::from(args.model_path.value());
    let path = if path.is_absolute() {
        path
    } else {
        manifest_dir.join(path)
    };

    if args
        .format
        .is_some_and(|format| format != ModelFormat::Tflite)
    {
        return Err(syn::Error::new(
            args.model_path.span(),
            "backend = \"axon\" supports TFLite models only",
        ));
    }

    Ok(path)
}
