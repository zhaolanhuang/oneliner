//! Synchronous and asynchronous execution entry points.
//!
//! The generated model owns a [`AsyncSlot`] in its workspace and passes it here. The slot
//! address is stable for the duration of an asynchronous inference because the generated
//! `run_async` borrows the model mutably; the vendor callback only touches that slot.

use core::cell::Cell;
use core::ffi::c_void;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering};
use core::task::{Context, Poll, Waker};

use critical_section::Mutex as CsMutex;

use crate::Error;
#[cfg(any(feature = "nrf54lm20b", feature = "simulator"))]
use crate::ffi;

const IDLE: u8 = 0;
const ACTIVE: u8 = 1;
const DONE: u8 = 2;

#[allow(dead_code)]
const UNINITIALIZED: u8 = 0;
#[allow(dead_code)]
const INITIALIZING: u8 = 1;
#[allow(dead_code)]
const READY: u8 = 2;
#[allow(dead_code)]
static INIT_STATE: AtomicU8 = AtomicU8::new(UNINITIALIZED);

/// Async completion state stored in a generated model workspace.
///
/// This type is an implementation detail of the generated code; it is public only so the
/// macro can name it in the workspace struct.
#[doc(hidden)]
pub struct AsyncSlot {
    /// Per-compiled-model gate. Two model instances share the vendor asynchronous
    /// wrapper, so only one may submit at a time; the vendor callback clears the gate.
    busy: &'static AtomicBool,
    status: AtomicU8,
    result: AtomicI32,
    waker: CsMutex<Cell<Option<Waker>>>,
}

#[allow(dead_code)]
impl AsyncSlot {
    /// Creates an idle slot. This is a `const fn` so it can live in a const workspace.
    pub const fn new(busy: &'static AtomicBool) -> Self {
        Self {
            busy,
            status: AtomicU8::new(IDLE),
            result: AtomicI32::new(0),
            waker: CsMutex::new(Cell::new(None)),
        }
    }

    /// Returns whether an asynchronous inference is currently running.
    #[doc(hidden)]
    pub fn is_active(&self) -> bool {
        self.status.load(Ordering::Acquire) == ACTIVE
    }

    /// Waits until an in-flight asynchronous inference completes.
    ///
    /// Used by the generated workspace's `Drop` so the vendor callback cannot retain a
    /// pointer into a dropped model.
    #[doc(hidden)]
    pub fn wait_idle(&self) {
        while self.status.load(Ordering::Acquire) == ACTIVE {
            core::hint::spin_loop();
        }
    }

    fn begin(&self) -> Result<(), Error> {
        match self.status.load(Ordering::Acquire) {
            IDLE | DONE => {}
            _ => return Err(Error::Busy),
        }
        if self
            .busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(Error::Busy);
        }
        self.status.store(ACTIVE, Ordering::Release);
        self.result.store(0, Ordering::Release);
        Ok(())
    }

    fn finish(&self) {
        self.status.store(IDLE, Ordering::Release);
        self.busy.store(false, Ordering::Release);
    }

    fn is_done(&self) -> bool {
        self.status.load(Ordering::Acquire) == DONE
    }
}

/// Vendor completion callback. Only touches the slot passed as `context`.
#[allow(dead_code)]
unsafe extern "C" fn completion(result: i32, context: *mut c_void) {
    let state = unsafe { &*(context as *const AsyncSlot) };
    state.result.store(result, Ordering::Release);
    state.status.store(DONE, Ordering::Release);
    state.busy.store(false, Ordering::Release);
    let waker = critical_section::with(|cs| state.waker.borrow(cs).take());
    if let Some(waker) = waker {
        waker.wake();
    }
}

/// Future resolving to the vendor result code.
#[allow(dead_code)]
struct Completion<'a> {
    state: &'a AsyncSlot,
}

impl Future for Completion<'_> {
    type Output = i32;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<i32> {
        if self.state.is_done() {
            return Poll::Ready(self.state.result.load(Ordering::Acquire));
        }

        critical_section::with(|cs| {
            self.state
                .waker
                .borrow(cs)
                .set(Some(context.waker().clone()));
        });

        if self.state.is_done() {
            return Poll::Ready(self.state.result.load(Ordering::Acquire));
        }
        Poll::Pending
    }
}

#[allow(clippy::needless_return)]
fn ensure_initialized() -> Result<(), Error> {
    #[cfg(not(any(feature = "nrf54lm20b", feature = "simulator")))]
    {
        return Err(Error::NotSupported);
    }

    #[cfg(any(feature = "nrf54lm20b", feature = "simulator"))]
    loop {
        match INIT_STATE.load(Ordering::Acquire) {
            READY => return Ok(()),
            UNINITIALIZED => {
                if INIT_STATE
                    .compare_exchange(
                        UNINITIALIZED,
                        INITIALIZING,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    continue;
                }

                #[cfg(feature = "nrf54lm20b")]
                let result = crate::platform::nrf54lm20b::open();
                #[cfg(all(feature = "simulator", not(feature = "nrf54lm20b")))]
                let result = crate::simulator::open();

                INIT_STATE.store(
                    if result.is_ok() { READY } else { UNINITIALIZED },
                    Ordering::Release,
                );
                return result;
            }
            _ => core::hint::spin_loop(),
        }
    }
}

/// Runs one blocking inference against the compiled model.
///
/// This is called by the macro-generated `ModelInference::run`; applications should use the
/// `#[model]` API instead.
#[doc(hidden)]
#[allow(clippy::not_unsafe_ptr_arg_deref, clippy::needless_return)]
pub fn run_sync(model: *const c_void, input: &[i8], output: &mut [i8]) -> Result<(), Error> {
    ensure_initialized()?;
    #[cfg(not(any(feature = "nrf54lm20b", feature = "simulator")))]
    {
        let _ = (model, input, output);
        return Err(Error::NotSupported);
    }

    #[cfg(any(feature = "nrf54lm20b", feature = "simulator"))]
    {
        if model.is_null() {
            return Err(Error::InvalidModel("model pointer is null"));
        }
        let vars = unsafe { ffi::init_vars(model) };
        if vars < 0 {
            return Err(Error::Driver(vars));
        }
        let result = unsafe { ffi::infer_sync(model, input.as_ptr(), output.as_mut_ptr()) };
        if result < 0 {
            Err(Error::Driver(result))
        } else {
            Ok(())
        }
    }
}

/// Runs one asynchronous inference and waits for the vendor callback.
///
/// This is called by the macro-generated `Model::run_async`; applications should use that
/// method instead. `slot` lives in the model's workspace and must outlive the call.
#[doc(hidden)]
#[allow(clippy::not_unsafe_ptr_arg_deref, clippy::needless_return)]
pub async fn run_async(
    model: *const c_void,
    async_wrapper: *mut c_void,
    input: &[i8],
    output: &mut [i8],
    slot: &mut AsyncSlot,
) -> Result<(), Error> {
    ensure_initialized()?;

    #[cfg(not(any(feature = "nrf54lm20b", feature = "simulator")))]
    {
        let _ = (model, async_wrapper, input, output, slot);
        return Err(Error::NotSupported);
    }

    #[cfg(any(feature = "nrf54lm20b", feature = "simulator"))]
    {
        if model.is_null() || async_wrapper.is_null() {
            return Err(Error::InvalidModel(
                "model or async wrapper pointer is null",
            ));
        }

        slot.begin()?;
        let valid = unsafe { ffi::async_init(async_wrapper, model) };
        if valid < 0 {
            slot.finish();
            return Err(Error::Driver(valid));
        }
        let vars = unsafe { ffi::init_vars(model) };
        if vars < 0 {
            slot.finish();
            return Err(Error::Driver(vars));
        }
        let context = slot as *mut AsyncSlot as *mut c_void;
        let result = unsafe {
            ffi::infer_async(
                async_wrapper,
                input.as_ptr(),
                output.as_mut_ptr(),
                completion,
                context,
            )
        };
        if result != 0 {
            slot.finish();
            return if result == 1 {
                Err(Error::Busy)
            } else {
                Err(Error::Driver(result))
            };
        }

        let result = Completion { state: slot }.await;
        slot.finish();
        if result < 0 {
            Err(Error::Driver(result))
        } else {
            Ok(())
        }
    }
}
