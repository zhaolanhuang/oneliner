//! AXON neural-network inference and operator extensions for Nordic SoCs.
//!
//! The operator callbacks use the AXON SDK C ABI. Generated models delegate
//! inference to `AxonModel`.

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(not(any(feature = "nrf54lm20b", feature = "simulator")))]
compile_error!("select Axon platform: enable nrf54lm20b or simulator");

#[allow(missing_docs)]
pub mod ffi;
pub mod platform;
pub use platform::AxonPlatform;

#[cfg(feature = "nrf54lm20b")]
pub use platform::nrf54lm20b::on_interrupt;

#[cfg(any(feature = "nrf54lm20b", feature = "simulator"))]
#[allow(missing_docs)]
mod infer;
#[cfg(any(feature = "nrf54lm20b", feature = "simulator"))]
#[doc(hidden)]
pub use infer::{AxonModel, InferError};

mod quant;
pub use quant::Quantization;

pub use ffi::{
    AxonResult, AxonWord, CompiledModel, CompiledModelInput, CompiledModelOutput, LayerDimensions,
    PersistentVar, PersistentVars,
};
