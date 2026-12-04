/*
 * No-op console hooks required by the vendor platform ABI.
 *
 * Oneliner does not provide a vendor log implementation. Applications log their own
 * state through defmt/log/RTT as usual.
 */

#include <stdarg.h>

void nrf_axon_platform_printf(const char *format, ...)
{
	(void)format;
}

void nrf_axon_platform_log(char *message)
{
	(void)message;
}
