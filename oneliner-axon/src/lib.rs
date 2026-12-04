//! Nordic Axon NPU runtime for Oneliner-generated models.
//!
//! Generated models implement `ModelInference` directly. The runtime
//! provides the synchronous entry point backed by the vendor
//! `nrf_axon_nn_model_infer_sync()` and the asynchronous entry point backed by
//! `nrf_axon_nn_model_infer_async()` and a waker-driven completion callback.
//!
//! Platform selection:
//!
//! - `nrf54lm20b`: bare-metal nRF54LM20B platform using `nrf-pac` directly.
//! - `embassy`: the same platform using `embassy-nrf`'s PAC re-export and interrupt type.
//! - `simulator`: host platform backed by the Nordic Axon simulator.
//!
//! The crate is `no_std` and allocates nothing.
#![no_std]

#[cfg(all(feature = "simulator", feature = "nrf54lm20b"))]
compile_error!(
    "`simulator` builds a host library and cannot be combined with the nRF54LM20B platform"
);

mod error;
mod ffi;
mod layout;
mod quant;
mod runtime;

pub use error::Error;
pub use layout::{Layout, unpack_output};
pub use quant::Quantization;
#[doc(hidden)]
pub use runtime::{AsyncSlot, run_async, run_sync};

#[cfg(feature = "nrf54lm20b")]
mod platform;
#[cfg(feature = "nrf54lm20b")]
pub use platform::nrf54lm20b::on_interrupt;
#[cfg(feature = "simulator")]
mod simulator;
