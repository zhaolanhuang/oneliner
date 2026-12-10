//! Route model arguments to the selected compilation backend.

pub(crate) mod axon;
mod iree;
mod llvm_target_info;

use syn::ItemStruct;

use crate::args::{BackendArg, ModelArgs};
use crate::frontend;

/// Expands one model according to its backend.
///
/// The IREE path runs the MLIR frontend first; the Axon path consumes the original
/// TFLite file and performs its own validation and compilation.
pub fn expand(args: ModelArgs, input_struct: ItemStruct) -> syn::Result<proc_macro2::TokenStream> {
    match args.backend {
        BackendArg::Iree => {
            let model = frontend::prepare(&args, &input_struct)?;
            iree::expand(input_struct, model)
        }
        BackendArg::Axon => axon::expand(&args, &input_struct),
    }
}
