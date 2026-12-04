//! Host platform backed by the Nordic Axon simulator.

use crate::Error;

unsafe extern "C" {
    fn nrf_axon_platform_init() -> i32;
}

pub(crate) fn open() -> Result<(), Error> {
    let result = unsafe { nrf_axon_platform_init() };
    if result == 0 {
        Ok(())
    } else {
        Err(Error::PlatformInit(result))
    }
}
