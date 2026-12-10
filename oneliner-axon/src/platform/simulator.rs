//! Host platform for Nordic's threadless simulator. Register writes can deliver
//! interrupts inline, including the completion callback of a queued command.

extern crate std;

use core::ffi::{CStr, c_int};
use std::{
    ffi::{CString, OsStr, OsString},
    fs,
    path::Path,
    sync::{Condvar, Mutex, MutexGuard, LazyLock},
    thread::{self, ThreadId},
    vec::Vec,
    time::Instant,
};

use super::AxonPlatform;
use crate::AxonResult;

/// Host simulator platform.
pub struct Simulator;

/// Borrow the file names and scratch buffer for a single simulator call.
pub type TestFileCallback = fn(&CStr, &CStr, &mut [i8]) -> c_int;

unsafe extern "C" {
    fn nrf_axon_simulator_in_threadless_mode_set(enabled: bool);
    fn nrf_axon_platform_init() -> c_int;
    fn nrf_axon_platform_close();
    
    fn nrf_axon_process_driver_event() -> i32;
    fn nrf_axon_platform_generate_driver_event();
    fn nrf_axon_driver_power_on() -> c_int;
    fn nrf_axon_driver_power_off() -> c_int;
    fn nrf_axon_queue_not_empty() -> bool;
    fn nrf_axon_start_queue_processing();
}

// The SDK assumes one application thread. Serialize host entries into the driver,
// never holding this lock across a future suspension.
static DRIVER: Mutex<()> = Mutex::new(());
static USER_EVENT: Mutex<bool> = Mutex::new(false);
static EVENT_READY: Condvar = Condvar::new();

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Owner {
    Offline,
    Idle,
    User(ThreadId),
    Driver(ThreadId),
}

static OWNER: Mutex<Owner> = Mutex::new(Owner::Offline);
static AVAILABLE: Condvar = Condvar::new();

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|err| err.into_inner())
}

impl Simulator {
    fn release(expected: Owner) {
        let mut owner = lock(&OWNER);
        if *owner != expected {
            return;
        }
        if matches!(expected, Owner::User(_)) && unsafe { nrf_axon_queue_not_empty() } {
            // Transfer the existing power vote. The inline IRQ can re-enter us.
            *owner = Owner::Driver(thread::current().id());
            drop(owner);
            unsafe { nrf_axon_start_queue_processing() };
        } else {
            unsafe { nrf_axon_driver_power_off() };
            *owner = Owner::Idle;
            AVAILABLE.notify_one();
        }
    }
}

impl AxonPlatform for Simulator {
    fn with_driver<R>(operation: impl FnOnce() -> R) -> R {
        // The SDK can call the reservation and event hooks on this very
        // thread. They use OWNER and USER_EVENT independently of DRIVER.
        let _driver = lock(&DRIVER);
        operation()
    }

    fn get_clk_hz() -> u32 {
        100_000_000
    }

    fn get_ticks() -> u32 {
        START.elapsed().as_millis() as u32
    }

    fn init() -> AxonResult {
        // Offline is also the initial state after close. Keep the readiness
        // check and SDK startup together so no caller sees a partial init.
        let mut owner = lock(&OWNER);
        if *owner != Owner::Offline {
            return AxonResult::Success;
        }
        // Nordic's threadless mode processes register writes and IRQs on the
        // submitting thread. Select it before start_simulator creates any state.
        let result = unsafe {
            nrf_axon_simulator_in_threadless_mode_set(true);
            nrf_axon_platform_init()
        };
        if result == 0 {
            *owner = Owner::Idle;
        } else {
            unsafe { nrf_axon_platform_close() };
        }
        AxonResult::try_from(result).unwrap_or(AxonResult::Failure)
    }

    fn close() {
        Self::with_driver(|| {
            let mut owner = lock(&OWNER);
            if *owner == Owner::Idle {
                unsafe { nrf_axon_platform_close() };
                *owner = Owner::Offline;
                *lock(&USER_EVENT) = false;
                AVAILABLE.notify_all();
            }
        });
    }

    fn disable_interrupts() -> u32 {
        // The SDK uses no interrupt mask in threadless mode.
        0
    }

    fn restore_interrupts(value: u32) {
        
    }

    fn reserve_for_driver() -> bool {
        let mut owner = lock(&OWNER);
        if *owner != Owner::Idle || unsafe { nrf_axon_driver_power_on() } < 0 {
            return false;
        }
        *owner = Owner::Driver(thread::current().id());
        true
    }

    fn free_reservation_from_driver() {
        Self::release(Owner::Driver(thread::current().id()));
    }

    fn reserve_for_user() -> bool {
        let id = thread::current().id();
        let mut owner = lock(&OWNER);
        loop {
            match *owner {
                Owner::Offline => return false,
                Owner::Idle => {
                    if unsafe { nrf_axon_driver_power_on() } < 0 {
                        return false;
                    }
                    *owner = Owner::User(id);
                    return true;
                }
                // The driver can reserve again for synchronous commands and
                // CPU operators invoked from the simulated interrupt.
                Owner::User(t) | Owner::Driver(t) if t == id => return true,
                _ => owner = AVAILABLE.wait(owner).unwrap_or_else(|err| err.into_inner()),
            }
        }
    }

    fn free_reservation_from_user() {
        Self::release(Owner::User(thread::current().id()));
    }

    fn generate_driver_event() {
        // Only explicit Rust calls come through here. Inline IRQs call the
        // native C hook directly, while the submitter already holds DRIVER.
        Self::with_driver(|| {
            if *lock(&OWNER) != Owner::Offline {
                unsafe { nrf_axon_platform_generate_driver_event() };
            }
        });
    }

    fn wait_for_user_event() {
        let mut pending = EVENT_READY
            .wait_while(lock(&USER_EVENT), |pending| !*pending)
            .unwrap_or_else(|err| err.into_inner());
        *pending = false;
    }

    fn generate_user_event() {
        *lock(&USER_EVENT) = true;
        EVENT_READY.notify_one();
    }

    fn run_test_files(
        input_file_path: &CStr,
        output_file_path: &CStr,
        input_file_ext: &CStr,
        output_file_head_str: &CStr,
        buffer_size: u32,
        callback_function: TestFileCallback,
    ) -> c_int {
        // Mirror the SDK file runner without passing a Rust function pointer
        // through a C callback with no context or using fixed-size path arrays.
        let (Some(input), Some(output), Some(prefix)) = (
            host_path(input_file_path),
            host_path(output_file_path),
            host_path(output_file_head_str),
        ) else {
            return -1;
        };
        let Ok(entries) = fs::read_dir(input) else {
            return -1;
        };
        let mut storage = Vec::<u32>::new();
        let len = buffer_size as usize;
        let words = len.div_ceil(4);
        if storage.try_reserve_exact(words).is_err() {
            return -2;
        }
        storage.resize(words, 0);
        // SAFETY: the initialized allocation covers len bytes and is 32-bit
        // aligned as required by the SDK. It lives until the final callback.
        let scratch =
            unsafe { core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<i8>(), len) };
        let ext = input_file_ext.to_bytes();
        for entry in entries {
            let Ok(entry) = entry else { return -1 };
            let name = entry.file_name();
            if !ext.is_empty()
                && !name
                    .as_encoded_bytes()
                    .windows(ext.len())
                    .any(|part| part == ext)
            {
                continue;
            }
            if !entry.path().is_file() {
                continue;
            }
            if fs::create_dir_all(output).is_err() {
                return -1;
            }
            let mut filename = OsString::from(prefix);
            filename.push(name);
            let out = Path::new(output).join(filename);
            let (Ok(src), Ok(dst)) = (
                CString::new(entry.path().as_os_str().as_encoded_bytes()),
                CString::new(out.as_os_str().as_encoded_bytes()),
            ) else {
                return -1;
            };
            // The SDK visits every match irrespective of the callback status.
            callback_function(&src, &dst, scratch);
        }
        0
    }
}

#[cfg(unix)]
fn host_path(value: &CStr) -> Option<&OsStr> {
    use std::os::unix::ffi::OsStrExt;
    Some(OsStr::from_bytes(value.to_bytes()))
}

#[cfg(not(unix))]
fn host_path(value: &CStr) -> Option<&OsStr> {
    value.to_str().ok().map(OsStr::new)
}