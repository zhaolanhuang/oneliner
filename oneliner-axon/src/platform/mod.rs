//! Rust platform contract for Nordic's `include/axon/nrf_axon_platform.h`.
//! The SDK has one platform per linked driver. All hooks are associated functions.
//! The private exports module forwards C hooks to the selected platform. The optional
//! `nrf_axon_interlayer_buffer` and `nrf_axon_psum_buffer` are linked arrays
//! of u32, supplied separately when their configured byte sizes are nonzero.

#[cfg(all(feature = "nrf54lm20b", feature = "simulator"))]
compile_error!("Select either nrf54lm20b or simulator, not both.");

#[cfg(any(feature = "nrf54lm20b", feature = "simulator"))]
mod exports;

#[cfg(all(feature = "nrf54lm20b", not(feature = "simulator")))]
pub mod nrf54lm20b;
#[cfg(all(feature = "nrf54lm20b", not(feature = "simulator")))]
pub use nrf54lm20b::Nrf54lm20b as Platform;

#[cfg(feature = "simulator")]
pub mod simulator;
#[cfg(feature = "simulator")]
pub use simulator::{Simulator as Platform, TestFileCallback};

use crate::ffi::AxonResult;
#[cfg(feature = "simulator")]
use core::ffi::{CStr, c_int};

/// Host hooks used by the AXON driver and its synchronous callers.
///
/// Implementations must handle concurrent or out-of-order calls without
/// violating memory safety. Serialize access across tasks and interrupts,
/// check ownership before releasing hardware, and never unwind into C.
pub trait AxonPlatform {
    /// Run one synchronous driver operation or queue submission.
    ///
    /// Only outer callers enter this scope. SDK callbacks can run inline and
    /// must not acquire the same lock again. Wait for queued work outside it.
    /// Hardware relies on SDK reservations and needs interrupts during EVENT waits.
    fn with_driver<R>(operation: impl FnOnce() -> R) -> R {
        operation()
    }

    /// Frequency in Hz of the counter returned by `get_ticks`.
    fn get_clk_hz() -> u32;

    /// Current wrapping 32-bit profiling counter.
    fn get_ticks() -> u32;

    /// Ensure the driver is ready. Repeated calls share platform-owned state.
    /// Publish success only after startup completes, and reset it on close.
    fn init() -> AxonResult;

    /// Shut down the driver and release platform resources once.
    /// Only tear down resources once commands, callbacks and interrupts are quiescent.
    fn close();

    /// Mask interrupts and return the previous state, including any outer mask.
    fn disable_interrupts() -> u32;

    /// Restore the exact previous mask, without unconditionally enabling IRQs.
    /// Only accept a matching token from this core in reverse nesting order.
    fn restore_interrupts(restore_value: u32);

    /// Try to reserve AXON for the asynchronous queue without blocking.
    /// Return false when a synchronous user holds the hardware.
    /// Only the driver may initiate this reservation, with no outstanding
    /// driver reservation.
    fn reserve_for_driver() -> bool;

    /// Release the asynchronous queue's hardware reservation.
    /// Only release a reservation held by the driver after device use ends.
    fn free_reservation_from_driver();

    /// Block for synchronous use. The current owner may request the same
    /// reservation again before a single release.
    /// Call from a context that can block, after platform initialization.
    fn reserve_for_user() -> bool;

    /// Release synchronous ownership. If `nrf_axon_queue_not_empty()` is true,
    /// arrange for `nrf_axon_start_queue_processing()` to resume pending work.
    /// Only release for the synchronous owner after it finishes accessing RAM.
    fn free_reservation_from_user();

    /// Arrange for `nrf_axon_driver_process_event()` to run, either directly
    /// or in a worker. This hook can be invoked from an interrupt.
    fn generate_driver_event();

    /// Consume one completion signal, blocking if none is pending. A signal
    /// delivered before the wait must still satisfy it.
    fn wait_for_user_event();

    /// Signal synchronous completion. Retain at most one pending signal.
    /// Signal only on behalf of the driver once the user's job is complete.
    fn generate_user_event();

    /// Visit simulator test files, allocating a buffer of `buffer_size` bytes
    /// for the callback. Return the runner's C status code.
    /// The callback borrows the paths and buffer for one invocation.
    #[cfg(feature = "simulator")]
    fn run_test_files(
        input_file_path: &CStr,
        output_file_path: &CStr,
        input_file_ext: &CStr,
        output_file_head_str: &CStr,
        buffer_size: u32,
        callback_function: TestFileCallback,
    ) -> c_int;
}
