//! Oneline eases TinyML model inference on low-power devices with one-line code. Its main focus is `no_std` embedded targets.
//! For the verified host and embedded targets, see [Target support](https://github.com/SimpleTinyML/oneliner/blob/main/docs/target_support.md).
//! 
//! # Getting started
//!
//! Install the [host toolchain](https://github.com/SimpleTinyML/oneliner/blob/main/docs/installation.md)
//! before using Oneliner. The following snippet uses an LeNet5 model file. 
//! See [model zoo](https://github.com/SimpleTinyML/oneliner/tree/main/examples/models).
//!
//! ```ignore (requires the model file and the IREE toolchain)
//! use oneliner::{model, runtime::ModelInference};
//!
//! #[model("models/lenet5_quantized.tflite")]
//! struct MyModel; 
//!
//! let mut model = MyModel::new();
//! let mut input = MyModel::create_input_tensor();
//! input.fill(0); // Use values and preprocessing appropriate for your model.
//! let output = model.run(&input);
//! ```
//!
//! The proc macro [`model`] expands struct `MyModel` and implements [`runtime::ModelInference`] for model inference control.
//! The model `input` and `output` implements [`runtime::Tensor`] for tensor-like operation.
//! 
//! # Accepted Model Formats
//! 
//! The Oneliner's frontend accepts TFLite, ONNX, PyTorch [ExportedProgram `.pt2`](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/export/pt2_archive.html), and TensorFlow SavedModel v2 models. 
//! Onliner automatically recognizes model format by file extension.
//! Model paths are resolved relative to the application's `Cargo.toml`.
//! For more details, please check [model formats](https://github.com/SimpleTinyML/oneliner/blob/main/docs/model_formats.md).
//!
//! # Features
//! 
//! - `ariel-os` : Use Ariel OS's multi-core executor and benchmarking utilities.
//! - `axon` : Enable the Nordic Axon backend runtime (select a platform feature such as
//!   `axon-nrf54lm20b` for a device).
//! - `axon-nrf54lm20b` : Enable the Axon backend and its bare-metal nRF54LM20B platform
//!   using `nrf-pac`.
//! - `axon-embassy` : Enable the Axon backend on the nRF54LM20B using `embassy-nrf`'s PAC
//!   re-export and interrupt type.
//! - `ndarray` : Enable ndarray views for tensors.
//!
//! The crate never allocates: `Model::new()` stores the model's workspace
//! inline in the model value.

#![no_std]

#[doc(inline)]
pub use oneliner_macro::model;

/// Nordic Axon NPU runtime used by `backend = "axon"` models.
#[cfg(feature = "axon")]
pub use oneliner_axon as axon;

/// Tensor, workspace, inference and backend interfaces used by generated models. Re-exported from crate [`oneliner_runtime`].
pub mod runtime {
    #[doc(inline)]
    pub use oneliner_runtime::*;
}
