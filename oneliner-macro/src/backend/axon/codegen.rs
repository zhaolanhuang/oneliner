//! Rust code generation for the Axon backend.
//!
//! The generated model implements [`oneliner::runtime::ModelInference`] exactly like the
//! IREE backend. It passes input and output slices directly to `AxonModel`.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{ItemStruct, LitStr};

use super::AxonArtifacts;
use crate::utils::{path_lit, rust_ident};

/// Expands the annotated struct into a model implementing `ModelInference`.
pub(super) fn expand(input_struct: &ItemStruct, artifacts: &AxonArtifacts) -> TokenStream {
    let struct_ident = &input_struct.ident;
    let struct_vis = &input_struct.vis;
    let struct_attrs = &input_struct.attrs;
    let struct_name = rust_ident(&struct_ident.to_string());
    let model_ident = format_ident!("__ONELINER_AXON_MODEL_{}", struct_name.to_ascii_uppercase());

    let model = &artifacts.model;
    let input = model.input.dims;
    let output = model.output.dims;

    let input_batch = input.batch as usize;
    let input_height = input.height as usize;
    let input_width = input.width as usize;
    let input_channels = input.channels as usize;
    let output_batch = output.batch as usize;
    let output_height = output.height as usize;
    let output_width = output.width as usize;
    let output_channels = output.channels as usize;

    let input_bytes = model.input_bytes();
    let output_bytes = model.output_bytes();
    let interlayer_bytes = model.interlayer_bytes;
    let psum_bytes = model.psum_bytes;

    let input_quant = &model.input.quant;
    let output_quant = &model.output.quant;
    let input_multiplier = input_quant.multiplier;
    let input_round = input_quant.round;
    let input_quant_zero_point = input_quant.zero_point;
    let output_multiplier = output_quant.multiplier;
    let output_round = output_quant.round;
    let output_quant_zero_point = output_quant.zero_point;

    let code_size = artifacts.code_size;
    let rodata_size = artifacts.rodata_size;
    let total_flash_size = code_size + rodata_size;

    let model_path = LitStr::new(
        &artifacts.source_path.to_string_lossy().replace('\\', "/"),
        Span::call_site(),
    );
    let archive_path = path_lit(&artifacts.archive_path);
    let source_path = path_lit(&artifacts.source_path);
    let model_link = LitStr::new(&artifacts.model_symbol, Span::call_site());

    let buffer_type_ident = format_ident!("{}AxonBuffer", struct_ident);
    let interlayer_symbol_ident = format_ident!("{}", artifacts.interlayer_symbol);
    let interlayer_words = interlayer_bytes as usize / 4;
    let psum_buffer = artifacts.psum_symbol.as_ref().map(|symbol| {
        let psum_symbol_ident = format_ident!("{symbol}");
        let psum_words = psum_bytes as usize / 4;
        quote! {
            #[unsafe(no_mangle)]
            #[used]
            #[allow(dead_code)]
            static mut #psum_symbol_ident: #buffer_type_ident<#psum_words> =
                #buffer_type_ident([0; #psum_words]);
        }
    });

    let input_tensor = quote! {
        ::oneliner::runtime::Tensor<i8, #input_batch, #input_channels, #input_height, #input_width>
    };
    let output_tensor = quote! {
        ::oneliner::runtime::Tensor<i8, #output_batch, #output_channels, #output_height, #output_width>
    };

    quote! {
        // Track model changes in Cargo's dep-info without embedding the model twice.
        #[allow(dead_code)]
        const _: usize = include_bytes!(#source_path).len();

        static #model_ident: ::oneliner_axon::AxonModel = {
            unsafe extern "C" {
                #[link_name = #model_link]
                static COMPILED: ::oneliner_axon::CompiledModel;
            }
            // SAFETY: This is the only AxonModel for COMPILED and its dedicated buffers.
            unsafe { ::oneliner_axon::AxonModel::new(&COMPILED) }
        };

        #[allow(improper_ctypes, non_camel_case_types, non_snake_case, non_upper_case_globals)]
        #[link(name = #archive_path, kind = "static", modifiers = "+verbatim")]
        unsafe extern "C" {}

        #[repr(align(16))]
        struct #buffer_type_ident<const N: usize>([u32; N]);

        #[unsafe(no_mangle)]
        #[used]
        #[allow(dead_code)]
        static mut #interlayer_symbol_ident: #buffer_type_ident<#interlayer_words> =
            #buffer_type_ident([0; #interlayer_words]);

        #psum_buffer

        #(#struct_attrs)*
        #struct_vis struct #struct_ident;

        impl #struct_ident {
            /// Creates a zero-sized handle to the static Axon model.
            pub const fn new() -> Self {
                Self
            }

            /// Quantization parameters of the model input, as stored by the vendor compiler.
            pub const INPUT_QUANT: ::oneliner_axon::Quantization =
                ::oneliner_axon::Quantization::new(#input_multiplier, #input_round, #input_quant_zero_point);

            /// Quantization parameters of the model output, as stored by the vendor compiler.
            pub const OUTPUT_QUANT: ::oneliner_axon::Quantization =
                ::oneliner_axon::Quantization::new(#output_multiplier, #output_round, #output_quant_zero_point);

            /// Interlayer buffer bytes required by the model.
            pub const AXON_INTERLAYER_BYTES: u32 = #interlayer_bytes;

            /// Partial-sum buffer bytes required by the model.
            pub const AXON_PSUM_BYTES: u32 = #psum_bytes;

            /// Model backend and original source path on the build host.
            pub const METADATA: ::oneliner::runtime::ModelMetadata = ::oneliner::runtime::ModelMetadata {
                backend: "axon",
                model_path: #model_path,
            };

            /// Tensor byte counts and model footprint estimates.
            pub const RESOURCE_USAGE: ::oneliner::runtime::ResourceUsage = ::oneliner::runtime::ResourceUsage {
                io: ::oneliner::runtime::IOSize {
                    input_size: #input_bytes,
                    output_size: #output_bytes,
                },
                ram: ::oneliner::runtime::RAMUsage {
                    workspace_size: #interlayer_bytes as usize + #psum_bytes as usize,
                },
                flash: ::oneliner::runtime::FlashUsage {
                    params_size: 0usize,
                    code_size: #code_size,
                    rodata_size: #rodata_size,
                    total_flash_size: #total_flash_size,
                },
            };

            /// Runs one asynchronous inference and returns the owned output.
            ///
            /// # Panics
            ///
            /// Panics when the vendor driver reports an error, mirroring the
            /// synchronous [`ModelInference::run`] contract.
            pub async fn run_async(&mut self, input: &<Self as ::oneliner::runtime::ModelInference>::InputTensor) -> <Self as ::oneliner::runtime::ModelInference>::OutputTensor {
                let mut output = <#output_tensor>::new(0);
                #model_ident
                    .async_infer(
                        [input.as_slice()],
                        [output.as_slice_mut()],
                    )
                    .await
                    .expect("Axon asynchronous inference failed");
                output
            }
        }

        impl Default for #struct_ident {
            fn default() -> Self {
                Self::new()
            }
        }

        impl ::oneliner::runtime::ModelInference for #struct_ident {
            type InputTensor = #input_tensor;
            type OutputTensor = #output_tensor;

            fn create_input_tensor() -> Self::InputTensor {
                <#input_tensor>::new(0)
            }

            fn run(&mut self, input: &Self::InputTensor) -> Self::OutputTensor {
                let mut output = <#output_tensor>::new(0);
                #model_ident
                    .infer(
                        [input.as_slice()],
                        [output.as_slice_mut()],
                    )
                    .expect("Axon inference failed");
                output
            }
        }
    }
}
