//! nRF54LM20B platform layer for the Axon driver.
//!
//! The register accesses use the chip PAC (directly with `nrf54lm20b`, or through
//! `embassy-nrf`'s PAC re-export with the `embassy` feature). The ownership, power-vote,
//! event and interrupt flow mirrors the vendor Zephyr platform
//! (`lib/axon/platform/src/zephyr/nrf_axon_platform_zephyr.c`), adapted to a bare-metal
//! single-core system.
//!
//! The synchronous vendor API blocks on `nrf_axon_platform_wait_for_user_event()` and is
//! woken by `nrf_axon_platform_generate_user_event()` from the driver event. The
//! asynchronous vendor API queues work; `nrf_axon_platform_generate_driver_event()` calls
//! the driver's event processor directly, which is the documented bare-metal behavior.

use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use cortex_m::peripheral::NVIC;

#[cfg(feature = "embassy")]
use embassy_nrf::{interrupt, pac};
#[cfg(all(feature = "nrf54lm20b", not(feature = "embassy")))]
use nrf_pac as pac;

use super::AxonPlatform;
use crate::ffi::{AxonResult, RawAxonResult};

const OWNER_NONE: u8 = 0;
const OWNER_USER: u8 = 1;
const OWNER_DRIVER: u8 = 2;

static INITIALIZED: AtomicBool = AtomicBool::new(false);
static OWNER: AtomicU8 = AtomicU8::new(OWNER_NONE);
static POWER_VOTES: AtomicU32 = AtomicU32::new(0);
static USER_EVENT: AtomicBool = AtomicBool::new(false);
static IN_DRIVER_EVENT: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn nrf_axon_driver_init(base_address: *mut c_void) -> i32;
    fn nrf_axon_driver_power_on() -> i32;
    fn nrf_axon_driver_power_off() -> i32;
    fn nrf_axon_handle_interrupt() -> i32;
    fn nrf_axon_process_driver_event() -> i32;
    fn nrf_axon_queue_not_empty() -> bool;
    fn nrf_axon_start_queue_processing();
}

/// nRF54LM20B implementation of the Rust-side AXON platform contract.
pub struct Nrf54lm20b;

impl AxonPlatform for Nrf54lm20b {
    fn get_clk_hz() -> u32 {
        128_000_000
    }

    fn get_ticks() -> u32 {
        const DEMCR: *mut u32 = 0xE000_EDFC as *mut u32;
        const DWT_CTRL: *mut u32 = 0xE000_1000 as *mut u32;
        const DWT_CYCCNT: *mut u32 = 0xE000_1004 as *mut u32;
        static ENABLED: AtomicBool = AtomicBool::new(false);

        if !ENABLED.swap(true, Ordering::Relaxed) {
            unsafe {
                DEMCR.write_volatile(DEMCR.read_volatile() | (1 << 24));
                DWT_CTRL.write_volatile(DWT_CTRL.read_volatile() | 1);
            }
        }
        unsafe { DWT_CYCCNT.read_volatile() }
    }

    fn init() -> AxonResult {
        if INITIALIZED.load(Ordering::Acquire) {
            return AxonResult::Success;
        }

        critical_section::with(|_| {
            // An interrupt may have completed startup before we entered.
            if INITIALIZED.load(Ordering::Acquire) {
                return AxonResult::Success;
            }

            enable_axon();
            let raw = unsafe { nrf_axon_driver_init(pac::AXONS_S.as_ptr() as *mut c_void) };
            if raw < 0 {
                disable_axon();
                return driver_result(raw);
            }

            unmask_interrupt();
            disable_axon();
            INITIALIZED.store(true, Ordering::Release);
            AxonResult::Success
        })
    }

    fn close() {
        critical_section::with(|_| {
            if !INITIALIZED.swap(false, Ordering::AcqRel) {
                return;
            }
            mask_interrupt();
            disable_axon();
        });
    }

    fn disable_interrupts() -> u32 {
        let was_masked = cortex_m::register::primask::read().is_inactive();
        cortex_m::interrupt::disable();
        was_masked as u32
    }

    fn restore_interrupts(restore_value: u32) {
        if restore_value == 0 {
            unsafe { cortex_m::interrupt::enable() };
        } else {
            cortex_m::interrupt::disable();
        }
    }

    fn reserve_for_driver() -> bool {
        // A queued job keeps its power vote even when a synchronous user
        // owns the device. The user hands that reservation to the queue.

        vote_for_power();
        OWNER
            .compare_exchange(
                OWNER_NONE,
                OWNER_DRIVER,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()

    }

    fn free_reservation_from_driver() {

        if OWNER
            .compare_exchange(
                OWNER_DRIVER,
                OWNER_NONE,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            vote_against_power();
            cortex_m::asm::sev();
        }
    }

    fn reserve_for_user() -> bool {
        // CPU op extensions execute inside the driver's event processing and re-enter the
        // user reservation for the current inference. They must not change ownership.
        if in_driver_context() {
            return true;
        }
        loop {
            match OWNER.compare_exchange(
                OWNER_NONE,
                OWNER_USER,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    vote_for_power();
                    return true;
                }
                Err(OWNER_USER) => return true,
                Err(_) => cortex_m::asm::wfe(),
            }
        }
    }

    fn free_reservation_from_user() {
        if in_driver_context() || OWNER.load(Ordering::Acquire) != OWNER_USER {
            return;
        }

        // An interrupt may enqueue another model. Keep the queue check and
        // ownership transfer atomic so that no submission misses its kick.
        // But let it align with Nordic's implementation for Zephyr first...So no atomic sofar.
        // let queued = critical_section::with(|_| {
        vote_against_power();
        if unsafe { nrf_axon_queue_not_empty() } {
            // Hand the reservation directly to the driver without releasing it, matching the
            // vendor platform contract.
            OWNER.store(OWNER_DRIVER, Ordering::Release);
            unsafe { nrf_axon_start_queue_processing() };
        } else {
            OWNER.store(OWNER_NONE, Ordering::Release);
            cortex_m::asm::sev();
        }
    }

    fn generate_driver_event() {
        let previous = IN_DRIVER_EVENT.swap(true, Ordering::AcqRel);
        unsafe {
            nrf_axon_process_driver_event();
        }
        IN_DRIVER_EVENT.store(previous, Ordering::Release);
    }

    fn wait_for_user_event() {
        while !USER_EVENT.swap(false, Ordering::Acquire) {
            cortex_m::asm::wfe();
        }
    }

    fn generate_user_event() {
        USER_EVENT.store(true, Ordering::Release);
        cortex_m::asm::sev();
    }
}

/// Platform interrupt entry, called by the application when the `embassy` feature is
/// used (or by the crate-provided `AXONS` handler otherwise).
pub fn on_interrupt() {
    unsafe {
        nrf_axon_handle_interrupt();
    }
}

/// Bare-metal AXONS interrupt handler.
#[cfg(all(feature = "nrf54lm20b", not(feature = "embassy")))]
#[unsafe(no_mangle)]
pub extern "C" fn AXONS() {
    on_interrupt();
}

/// Bare-metal AXONS interrupt handler.
#[cfg(feature = "embassy")]
#[interrupt]
fn AXONS() {
    on_interrupt();
}

fn driver_result(raw: i32) -> AxonResult {
    AxonResult::try_from(raw as RawAxonResult).unwrap_or(AxonResult::Failure)
}

fn enable_axon() {
    pac::AXONS_S
        .enable()
        .modify(|register| register.set_en(true));
}

fn disable_axon() {
    pac::AXONS_S
        .enable()
        .modify(|register| register.set_en(false));
}

#[cfg(feature = "embassy")]
fn unmask_interrupt() {
    unsafe { NVIC::unmask(embassy_nrf::interrupt::AXONS) };
}

#[cfg(feature = "embassy")]
fn mask_interrupt() {
    NVIC::mask(embassy_nrf::interrupt::AXONS);
}

#[cfg(all(feature = "nrf54lm20b", not(feature = "embassy")))]
fn unmask_interrupt() {
    unsafe { NVIC::unmask(pac::Interrupt::AXONS) };
}

#[cfg(all(feature = "nrf54lm20b", not(feature = "embassy")))]
fn mask_interrupt() {
    NVIC::mask(pac::Interrupt::AXONS);
}

fn vote_for_power() {
    if POWER_VOTES.fetch_add(1, Ordering::AcqRel) == 0 {
        enable_axon();
        unsafe {
            nrf_axon_driver_power_on();
        }
    }
}

fn vote_against_power() {
    loop {
        let current = POWER_VOTES.load(Ordering::Acquire);
        if current == 0 {
            return;
        }
        if POWER_VOTES
            .compare_exchange(current, current - 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            if current == 1 {
                unsafe {
                    nrf_axon_driver_power_off();
                }
                disable_axon();
            }
            return;
        }
    }
}

fn in_driver_context() -> bool {
    IN_DRIVER_EVENT.load(Ordering::Acquire)
}