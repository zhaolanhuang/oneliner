# Target support

This document tracks the host and embedded targets Oneliner has been verified on, together with the supported feature set for each.

> **Status: Work in progress.** The matrix will be filled in as targets are validated. Sections below are the intended structure.

Host Targets (std) are supported anytime.


## Embedded Targets (no_std)

Oneliner's runtime and executors build on the embedded environments provided by Ariel OS and Embassy. In principle, any target supported by Ariel OS or Embassy can be extended to run Oneliner. Xtensa-based ESP32 targets are supported through an IREE build with the experimental Xtensa backend; stock IREE releases do not include that backend.

Validated targets:

- **nRF52840DK** (Cortex-M4) with Ariel OS
- **Raspberry Pi Pico** (RP2040, Cortex-M0+) with Embassy
- **Seeed Studio XIAO ESP32-S3** (Xtensa LX7) with Ariel OS and an Xtensa-enabled IREE compiler — build and flash-image verified; on-device run requires the board

Most other ARM Cortex-M targets are validated through QEMU simulation, which covers the full compile-to-inference pipeline without physical boards.


## Compatibility Notes

- **Xtensa (ESP32-S3)**: requires IREE `v3.14.0` built with `-DLLVM_EXPERIMENTAL_TARGETS_TO_BUILD=Xtensa`. Only static executable-library output is supported (`--iree-llvmcpu-link-static` with `--iree-llvmcpu-link-embedded=false`); IREE's embedded-ELF loader and dynamic-library path do not support Xtensa, so Oneliner's Rust runtime dispatches the static object directly. IREE 3.14 needs `tosa-converter-for-tflite >= 2026.11.0`, because older converter releases print the pre-properties TOSA text syntax that IREE 3.14 rejects. See the [XIAO ESP32-S3 example](../examples/ariel-os-xiao-esp32s3/README.md) for the complete setup.
