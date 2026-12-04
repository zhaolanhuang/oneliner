//! Vendor inference ABI.
//!
//! Inference symbols come from the vendor `nrf_axon_nn_infer.c`; the async wrapper
//! initializer comes from our `c/infer.c`.
//! The compiled model pointer and the asynchronous wrapper are opaque: their layout is
//! owned by the vendor headers and is never mirrored in Rust.

use core::ffi::c_void;

/// Vendor completion callback signature.
pub(crate) type CompletionCallback = unsafe extern "C" fn(result: i32, context: *mut c_void);

#[cfg(any(feature = "nrf54lm20b", feature = "simulator"))]
mod imp {
    use super::{CompletionCallback, c_void};

    unsafe extern "C" {
        #[link_name = "nrf_axon_nn_model_init_vars"]
        pub(crate) fn init_vars(model: *const c_void) -> i32;
        #[link_name = "nrf_axon_nn_model_infer_sync"]
        pub(crate) fn infer_sync(model: *const c_void, input: *const i8, output: *mut i8) -> i32;
        #[link_name = "oneliner_axon_async_init"]
        pub(crate) fn async_init(wrapper: *mut c_void, model: *const c_void) -> i32;
        #[link_name = "nrf_axon_nn_model_infer_async"]
        pub(crate) fn infer_async(
            wrapper: *mut c_void,
            input: *const i8,
            output: *mut i8,
            callback: CompletionCallback,
            context: *mut c_void,
        ) -> i32;
    }
}

#[cfg(not(any(feature = "nrf54lm20b", feature = "simulator")))]
#[allow(dead_code)]
mod imp {
    use super::{CompletionCallback, c_void};

    pub(crate) unsafe fn init_vars(_model: *const c_void) -> i32 {
        -1
    }

    pub(crate) unsafe fn infer_sync(
        _model: *const c_void,
        _input: *const i8,
        _output: *mut i8,
    ) -> i32 {
        -1
    }

    pub(crate) unsafe fn async_init(_wrapper: *mut c_void, _model: *const c_void) -> i32 {
        -1
    }

    pub(crate) unsafe fn infer_async(
        _wrapper: *mut c_void,
        _input: *const i8,
        _output: *mut i8,
        _callback: CompletionCallback,
        _context: *mut c_void,
    ) -> i32 {
        -1
    }
}

#[allow(unused_imports)]
pub(crate) use imp::{async_init, infer_async, infer_sync, init_vars};
