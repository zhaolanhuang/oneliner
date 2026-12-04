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
use embassy_nrf::pac;
#[cfg(all(feature = "nrf54lm20b", not(feature = "embassy")))]
use nrf_pac as pac;

use crate::Error;

const OWNER_NONE: u8 = 0;
const OWNER_USER: u8 = 1;
const OWNER_DRIVER: u8 = 2;

static INITIALIZED: AtomicBool = AtomicBool::new(false);
static OWNER: AtomicU8 = AtomicU8::new(OWNER_NONE);
static USER_DEPTH: AtomicU32 = AtomicU32::new(0);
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

/// Initializes the driver and the interrupt once.
pub(crate) fn open() -> Result<(), Error> {
    if INITIALIZED.swap(true, Ordering::AcqRel) {
        return Ok(());
    }

    enable_axon();
    let result = unsafe { nrf_axon_driver_init(pac::AXONS_S.as_ptr() as *mut c_void) };
    if result < 0 {
        disable_axon();
        INITIALIZED.store(false, Ordering::Release);
        return Err(Error::PlatformInit(result));
    }

    unmask_interrupt();
    disable_axon();

    Ok(())
}

/// Disables the peripheral and masks the interrupt.
pub(crate) fn close() {
    if !INITIALIZED.swap(false, Ordering::AcqRel) {
        return;
    }
    mask_interrupt();
    disable_axon();
}

/// Platform interrupt entry, called by the application when the `embassy` feature is
/// used (or by the crate-provided `AXONS` handler otherwise).
pub fn on_interrupt() {
    unsafe {
        nrf_axon_handle_interrupt();
    }
}

#[cfg(all(feature = "nrf54lm20b", not(feature = "embassy")))]
#[unsafe(no_mangle)]
pub extern "C" fn AXONS() {
    on_interrupt();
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

fn in_interrupt() -> bool {
    let ipsr: u32;
    unsafe {
        core::arch::asm!("mrs {}, IPSR", out(reg) ipsr, options(nomem, nostack, preserves_flags));
    }
    ipsr != 0
}

fn in_driver_context() -> bool {
    in_interrupt() || IN_DRIVER_EVENT.load(Ordering::Acquire)
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_init() -> i32 {
    match open() {
        Ok(()) => 0,
        Err(Error::PlatformInit(code)) => code,
        Err(_) => -1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_close() {
    close();
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_get_clk_hz() -> u32 {
    128_000_000
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_get_ticks() -> u32 {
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

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_disable_interrupts() -> u32 {
    let was_masked = cortex_m::register::primask::read().is_inactive();
    cortex_m::interrupt::disable();
    was_masked as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_restore_interrupts(state: u32) {
    if state == 0 {
        unsafe { cortex_m::interrupt::enable() };
    } else {
        cortex_m::interrupt::disable();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_reserve_for_user() -> bool {
    // CPU op extensions execute inside the driver's event processing and re-enter the
    // user reservation for the current inference. They must not change ownership.
    if in_driver_context() {
        return true;
    }

    loop {
        match OWNER.compare_exchange(OWNER_NONE, OWNER_USER, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                USER_DEPTH.store(1, Ordering::Release);
                vote_for_power();
                return true;
            }
            Err(OWNER_USER) => {
                USER_DEPTH.fetch_add(1, Ordering::AcqRel);
                return true;
            }
            Err(_) => cortex_m::asm::wfe(),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_free_reservation_from_user() {
    if in_driver_context() || OWNER.load(Ordering::Acquire) != OWNER_USER {
        return;
    }

    let depth = USER_DEPTH.fetch_sub(1, Ordering::AcqRel);
    if depth > 1 {
        return;
    }
    USER_DEPTH.store(0, Ordering::Release);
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

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_reserve_for_driver() -> bool {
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

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_free_reservation_from_driver() {
    if OWNER.swap(OWNER_NONE, Ordering::AcqRel) == OWNER_DRIVER {
        vote_against_power();
        cortex_m::asm::sev();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_generate_driver_event() {
    let previous = IN_DRIVER_EVENT.swap(true, Ordering::AcqRel);
    unsafe {
        nrf_axon_process_driver_event();
    }
    IN_DRIVER_EVENT.store(previous, Ordering::Release);
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_wait_for_user_event() {
    while !USER_EVENT.swap(false, Ordering::Acquire) {
        cortex_m::asm::wfe();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_generate_user_event() {
    USER_EVENT.store(true, Ordering::Release);
    cortex_m::asm::sev();
}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_set_profiling_gpio() {}

#[unsafe(no_mangle)]
pub extern "C" fn nrf_axon_platform_clear_profiling_gpio() {}

#[unsafe(no_mangle)]
pub extern "C" fn delay_us(microseconds: u32) {
    cortex_m::asm::delay(microseconds.saturating_mul(128));
}
