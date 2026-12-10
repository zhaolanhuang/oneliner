use super::{AxonPlatform, Platform};
#[cfg(not(feature = "simulator"))]
use crate::AxonResult;

macro_rules! export_platform {
    (
        $(
            fn $name:ident(
                $($arg:ident: $ty:ty),* $(,)?
            ) $(-> $ret:ty)?;
        )*
    ) => {
        $(
            #[unsafe(export_name = concat!(
                "nrf_axon_platform_",
                stringify!($name)
            ))]
            pub extern "C" fn $name(
                $($arg: $ty),*
            ) $(-> $ret)? {
                Platform::$name($($arg),*)
            }
        )*
    };
}

// On hosts the SDK platform sources already export these hooks.
#[cfg(not(feature = "simulator"))]
export_platform! {
    
    fn init() -> AxonResult;
    fn close();
    fn generate_driver_event();

}

export_platform! {

    fn get_clk_hz() -> u32;
    fn get_ticks() -> u32;

    fn disable_interrupts() -> u32;
    fn restore_interrupts(restore_value: u32);

    fn reserve_for_driver() -> bool;
    fn free_reservation_from_driver();

    fn reserve_for_user() -> bool;
    fn free_reservation_from_user();

    fn wait_for_user_event();
    fn generate_user_event();

    
}

#[cfg(not(feature = "simulator"))]
#[unsafe(export_name = "nrf_axon_platform_printf")]
pub unsafe extern "C" fn printf(_fmt: *const core::ffi::c_char, _args: ...) {}
