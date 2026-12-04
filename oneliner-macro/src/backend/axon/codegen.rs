//! Rust code generation for the Axon backend.
//!
//! The generated model implements [`oneliner::runtime::ModelInference`] exactly like the
//! IREE backend. The only platform-specific surface is one inherent `run_async` method;
//! all buffers belong to the generated workspace.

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
    let workspace_ident = format_ident!("{}Workspace", struct_ident);
    let getter_ident = format_ident!("__oneliner_axon_model_{}", struct_name);
    let async_getter_ident = format_ident!("__oneliner_axon_async_{}", struct_name);
    let async_busy_ident = format_ident!("__ONELINER_AXON_ASYNC_BUSY_{}", struct_name);
    let getter_link = LitStr::new(&artifacts.getter_symbol, Span::call_site());
    let async_getter_link = LitStr::new(&artifacts.async_getter_symbol, Span::call_site());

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
    let packed_output_bytes = model.output.packed_size as usize;
    let packed_input_bytes =
        model.input.stride as usize * input_height * input_channels * input_batch;
    let interlayer_bytes = model.interlayer_bytes;
    let psum_bytes = model.psum_bytes;
    let input_stride = model.input.stride as usize;
    let input_zero_point = model.input.quant.zero_point;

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
        ::oneliner::runtime::Tensor<i8, #input_batch, #input_height, #input_width, #input_channels>
    };
    let output_tensor = quote! {
        ::oneliner::runtime::Tensor<i8, #output_batch, #output_height, #output_width, #output_channels>
    };

    let layout = quote! {
        ::oneliner::axon::Layout {
            input_batch: #input_batch,
            input_height: #input_height,
            input_width: #input_width,
            input_channels: #input_channels,
            input_stride: #input_stride,
            input_zero_point: #input_zero_point,
            output_batch: #output_batch,
            output_height: #output_height,
            output_width: #output_width,
            output_channels: #output_channels,
            input_bytes: #input_bytes,
            output_bytes: #output_bytes,
            packed_output_bytes: #packed_output_bytes,
            interlayer_bytes: #interlayer_bytes,
            psum_bytes: #psum_bytes,
        }
    };

    quote! {
        // Track model changes in Cargo's dep-info without embedding the model twice.
        #[allow(dead_code)]
        const _: usize = include_bytes!(#source_path).len();

        unsafe extern "C" {
            #[link_name = #getter_link]
            fn #getter_ident() -> *const ::core::ffi::c_void;
            #[link_name = #async_getter_link]
            fn #async_getter_ident() -> *mut ::core::ffi::c_void;
        }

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

        static #async_busy_ident: ::core::sync::atomic::AtomicBool =
            ::core::sync::atomic::AtomicBool::new(false);

        /// Per-model scratch storage, including the packed CHW input/output staging
        /// buffers and the asynchronous completion slot.
        #struct_vis struct #workspace_ident {
            packed_input: [i8; #packed_input_bytes],
            packed_output: [i8; #packed_output_bytes],
            async_slot: ::oneliner::axon::AsyncSlot,
        }

        impl #workspace_ident {
            /// Creates the zero-initialized per-model workspace.
            #struct_vis const fn new() -> Self {
                Self {
                    packed_input: [0; #packed_input_bytes],
                    packed_output: [0; #packed_output_bytes],
                    async_slot: ::oneliner::axon::AsyncSlot::new(&#async_busy_ident),
                }
            }
        }

        impl Drop for #workspace_ident {
            fn drop(&mut self) {
                // The vendor callback may still hold a pointer to `async_slot` until the
                // asynchronous job completes.
                self.async_slot.wait_idle();
            }
        }

        #(#struct_attrs)*
        #struct_vis struct #struct_ident {
            workspace: #workspace_ident,
        }

        impl #struct_ident {
            /// Creates the model and its inline workspace.
            pub const fn new() -> Self {
                Self {
                    workspace: #workspace_ident::new(),
                }
            }

            /// Quantization parameters of the model input, as stored by the vendor compiler.
            pub const INPUT_QUANT: ::oneliner::axon::Quantization =
                ::oneliner::axon::Quantization::new(#input_multiplier, #input_round, #input_quant_zero_point);

            /// Quantization parameters of the model output, as stored by the vendor compiler.
            pub const OUTPUT_QUANT: ::oneliner::axon::Quantization =
                ::oneliner::axon::Quantization::new(#output_multiplier, #output_round, #output_quant_zero_point);

            /// Interlayer buffer bytes required by the model.
            pub const AXON_INTERLAYER_BYTES: u32 = #interlayer_bytes;

            /// Partial-sum buffer bytes required by the model.
            pub const AXON_PSUM_BYTES: u32 = #psum_bytes;

            /// Physical layout of the compiled model.
            pub const LAYOUT: ::oneliner::axon::Layout = #layout;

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
                    workspace_size: #packed_input_bytes
                        + #packed_output_bytes
                        + ::core::mem::size_of::<::oneliner::axon::AsyncSlot>()
                        + #interlayer_bytes as usize
                        + #psum_bytes as usize,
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
            /// Panics when the layout conversion fails or the vendor driver reports an
            /// error, mirroring the synchronous [`ModelInference::run`] contract.
            pub async fn run_async(&mut self, input: &<Self as ::oneliner::runtime::ModelInference>::InputTensor) -> <Self as ::oneliner::runtime::ModelInference>::OutputTensor {
                let workspace = &mut self.workspace;
                Self::LAYOUT
                    .fill_input(input.as_slice(), &mut workspace.packed_input)
                    .expect("Axon input conversion failed");

                let model = unsafe { #getter_ident() };
                let wrapper = unsafe { #async_getter_ident() };
                ::oneliner::axon::run_async(
                    model,
                    wrapper,
                    &workspace.packed_input,
                    &mut workspace.packed_output,
                    &mut workspace.async_slot,
                )
                .await
                .expect("Axon asynchronous inference failed");

                let mut output = <#output_tensor>::new(0);
                ::oneliner::axon::unpack_output(
                    &workspace.packed_output,
                    output.as_slice_mut(),
                    &Self::LAYOUT,
                )
                .expect("Axon output conversion failed");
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
                let workspace = &mut self.workspace;
                assert!(
                    !workspace.async_slot.is_active(),
                    "Axon asynchronous inference is still running"
                );
                Self::LAYOUT
                    .fill_input(input.as_slice(), &mut workspace.packed_input)
                    .expect("Axon input conversion failed");

                let model = unsafe { #getter_ident() };
                ::oneliner::axon::run_sync(
                    model,
                    &workspace.packed_input,
                    &mut workspace.packed_output,
                )
                .expect("Axon inference failed");

                let mut output = <#output_tensor>::new(0);
                ::oneliner::axon::unpack_output(
                    &workspace.packed_output,
                    output.as_slice_mut(),
                    &Self::LAYOUT,
                )
                .expect("Axon output conversion failed");
                output
            }
        }
    }
}
