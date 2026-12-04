//! Errors reported by the Axon runtime.

use core::fmt;

/// Failure to initialize the platform or run inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The platform or driver initialization failed with the contained vendor code.
    PlatformInit(i32),
    /// The vendor driver rejected the operation; the contained value is its result code.
    Driver(i32),
    /// A caller buffer does not match the generated tensor layout.
    BufferCapacity {
        /// Bytes expected by the runtime.
        required: usize,
        /// Bytes available in the caller buffer.
        available: usize,
    },
    /// The compiled model header described an unsupported model.
    InvalidModel(&'static str),
    /// The runtime's generated layout and the compiled model disagree.
    Layout(&'static str),
    /// An asynchronous inference is already running.
    Busy,
    /// No Axon platform feature is enabled.
    NotSupported,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PlatformInit(code) => {
                write!(f, "Axon platform initialization failed with code {code}")
            }
            Self::Driver(code) => {
                write!(
                    f,
                    "Axon driver returned {code} ({})",
                    driver_code_name(*code)
                )
            }
            Self::BufferCapacity {
                required,
                available,
            } => write!(
                f,
                "buffer capacity mismatch: required {required} bytes, available {available} bytes"
            ),
            Self::InvalidModel(reason) => write!(f, "unsupported Axon model: {reason}"),
            Self::Layout(reason) => write!(f, "Axon layout mismatch: {reason}"),
            Self::Busy => f.write_str("an Axon inference is already in progress"),
            Self::NotSupported => {
                f.write_str("no Axon platform feature is enabled (enable `nrf54lm20b`, `embassy` or `simulator`)")
            }
        }
    }
}

impl core::error::Error for Error {}

/// Maps the vendor result codes declared in `drivers/axon/nrf_axon_driver.h`.
pub(crate) const fn driver_code_name(code: i32) -> &'static str {
    match code {
        0 => "success",
        1 => "not finished",
        3 => "event pending",
        -2 => "invalid length",
        -5 => "hardware error",
        -6 => "unsupported hardware",
        -7 => "misaligned buffer",
        -12 => "invalid rounding",
        -13 => "null buffer",
        -14 => "missing null coefficient",
        -17 => "invalid command buffer",
        -18 => "buffer too small",
        -202 => "invalid model",
        -203 => "mutex failed",
        -204 => "too many nested synchronous commands",
        -205 => "driver version too old",
        _ => "unknown driver result",
    }
}
