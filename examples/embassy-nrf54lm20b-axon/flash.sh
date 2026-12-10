#!/usr/bin/env sh
# Flash the built Embassy firmware with nrfutil when probe-rs does not know the
# nRF54LM20B target yet.
#
# Usage:
#   DK_SERIAL=<serial> ./flash.sh target/thumbv8m.main-none-eabihf/release/axon-dk
set -eu

elf=${1:?usage: flash.sh <path-to-elf>}
serial=${DK_SERIAL:?set DK_SERIAL to the nRF54LM20DK serial reported by `nrfutil device list`}

hex="$(mktemp "${TMPDIR:-/tmp}/axon-dk.XXXXXX.hex")"
trap 'rm -f "$hex"' EXIT

arm-none-eabi-objcopy -O ihex "$elf" "$hex"
nrfutil device program --firmware "$hex" --serial-number "$serial"
nrfutil device reset --serial-number "$serial"
