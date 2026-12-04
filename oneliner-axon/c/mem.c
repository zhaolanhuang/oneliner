/*
 * Minimal freestanding memory primitives used by the vendor Axon sources.
 *
 * The firmware links no C library, and the vendor glue only needs these four routines.
 * They are compiled for the bare-metal platform and are not used by the host simulator.
 */

#include <stddef.h>
#include <stdint.h>

void *memcpy(void *destination, const void *source, size_t count)
{
	uint8_t *to = destination;
	const uint8_t *from = source;
	while (count-- != 0U) {
		*to++ = *from++;
	}
	return destination;
}

void *memmove(void *destination, const void *source, size_t count)
{
	uint8_t *to = destination;
	const uint8_t *from = source;
	if (to < from) {
		while (count-- != 0U) {
			*to++ = *from++;
		}
	} else {
		to += count;
		from += count;
		while (count-- != 0U) {
			*--to = *--from;
		}
	}
	return destination;
}

void *memset(void *destination, int value, size_t count)
{
	uint8_t *to = destination;
	while (count-- != 0U) {
		*to++ = (uint8_t)value;
	}
	return destination;
}

int memcmp(const void *left, const void *right, size_t count)
{
	const uint8_t *a = left;
	const uint8_t *b = right;
	while (count-- != 0U) {
		if (*a != *b) {
			return (int)*a - (int)*b;
		}
		a++;
		b++;
	}
	return 0;
}
