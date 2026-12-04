# Nordic Axon NPU backend

`backend = "axon"` compiles an int8 TFLite model with Nordic's Axon compiler and runs it
on the nRF54LM20B Axon NPU. The runtime is `no_std`, allocates nothing, and is exposed
through the [`oneliner-axon`](../oneliner-axon/) crate.

> **Status: experimental.** The PAC/Embassy platform, synchronous path and asynchronous
> path compile for `thumbv8m.main-none-eabihf`, but this checkout has not been validated on
> an nRF54LM20DK. See [Verification status](#verification-status).

## How it works

```text
#[model("model.tflite", backend = "axon")]
        |
        +-- proc macro: runs the Axon compiler -> nrf_axon_model_<name>_.h
        |                parses dimensions/quantization -> Rust types + Layout
        |                compiles the header + getter + async wrapper for the target
        |
        +-- oneliner-axon: vendor glue + per-model Rust buffers + platform
                           links libnrf-axon-driver-internal[-fpu].a
```

The generated model implements [`ModelInference`](../oneliner-runtime/src/interface.rs)
directly, exactly like the IREE backend:

```rust
let mut model = LeNet::new();                 // const, includes the model workspace
let mut input = LeNet::create_input_tensor();
input.as_slice_mut().copy_from_slice(&pixels_i8);

let output = model.run(&input);               // standard synchronous trait method
let output = model.run_async(&input).await;   // inherent asynchronous method
```

There is no separate session or device handle. The platform is initialized lazily on the
first `run`/`run_async`; `embassy_nrf::init()` must still run first in an Embassy
application.

The vendor compiler emits C headers whose command buffer contains link-time addresses of
the interlayer buffer and the model constants. Compiling that header for the final target
is therefore part of the build; Oneliner does not re-encode the command buffer in Rust.

## Features

`oneliner` exposes:

| Feature | Meaning |
| --- | --- |
| `axon` | Axon backend runtime only; no platform, so inference returns `NotSupported`. |
| `axon-nrf54lm20b` | Axon backend + bare-metal nRF54LM20B platform using `nrf-pac`. |
| `axon-embassy` | Axon backend + nRF54LM20B platform using `embassy-nrf`'s PAC re-export and interrupt type. |

With `axon-embassy`, the application owns the interrupt vector:

```rust
use embassy_nrf::interrupt;

#[interrupt]
fn AXONS() {
    oneliner::axon::on_interrupt();
}
```

With `axon-nrf54lm20b` (no Embassy feature), `oneliner-axon` defines a strong `AXONS`
handler itself; do not define another one in the application.

## Requirements

- A clone of <https://github.com/nrfconnect/sdk-edge-ai> exported as `NRF_EDGE_AI_SDK`.
  The build requires `include/drivers/axon/nrf_axon_nn_infer.h` and
  `lib/axon/bin/arm/libnrf-axon-driver-internal-fpu.a` below that root.
- `python3` with the Edge AI Add-on compiler requirements (Axon 2.0.1 tested).
  The compiler and scanner are discovered at `<sdk>/tools/axon/compiler` (or
  `<sdk>/compiler`).
- An ARM C toolchain. The `cc` crate selects the compiler and archiver for the target;
  the shared vendor glue uses the same automatic discovery.
- For the target: `thumbv8m.main-none-eabihf`, Rust 1.100 (Embassy's toolchain pin), and
  `critical-section`'s single-core implementation (enabled through `cortex-m`).

The driver and compiler are licensed under `LicenseRef-Nordic-5-Clause`; no vendor binary
is committed to this repository. See [Licensing](#licensing).

## Build configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `NRF_EDGE_AI_SDK` | required | Root of a clone of `nrfconnect/sdk-edge-ai`. |

The Axon backend has no other configuration environment variables. The compiler and
scanner are found under the SDK, and `python3` comes from PATH.

Before compiling, the macro runs the vendor scanner
`<compiler>/scripts/axons_tflite_model_scan.py` with `python3` and prints its report
(PASS/FAIL/WARN). A `FAIL`/`ERROR` line or a non-zero scanner exit fails the build.
The scanner is the authority on model support; the macro does not duplicate its checks.

Every build then runs the vendor Python compiler under `OUT_DIR/axon/<model>/`; the
generated header, C object and compiler logs are kept there for inspection. The header
parser only extracts the input/output tensor geometry and the interlayer/psum
requirements; command buffers and constants remain in C.

## Execution model

### Synchronous

`ModelInference::run`:

1. Converts NHWC int8 input into the packed CHW staging buffer in the model workspace.
2. Calls the vendor `nrf_axon_nn_model_infer_sync()`.
3. The vendor driver reserves Axon, runs the command buffer in EVENT mode, waits on
   `nrf_axon_platform_wait_for_user_event()`, and packs the output.
4. The generated code converts the packed CHW output back to NHWC.

Errors panic with a descriptive message, matching the `ModelInference` contract (the trait
has no recoverable-error return).

### Asynchronous

`Model::run_async` uses the vendor `nrf_axon_nn_model_infer_async()` path:

1. The generated method fills the same workspace staging buffers.
2. `oneliner::axon::run_async` submits the job and awaits a `Waker`-driven completion slot
   stored in the workspace.
3. The vendor driver queues the job; the NPU interrupt enters
   `nrf_axon_handle_interrupt()` -> `nrf_axon_platform_generate_driver_event()` -> the
   driver's event processor. The completion callback stores the result and wakes the
   future.
4. The future resolves and the generated method unpacks the output.

Dropping the future does not cancel the hardware job. A later `run` observes
`async_slot.is_active()` and panics; dropping the model waits for the in-flight job before
releasing its workspace.

## Tensors, layout and quantization

- Application-facing tensors are int8 **NHWC**: `[batch][height][width][channels]`.
- Axon stores `[channel][height][width]` and pads output rows to 32-bit boundaries. The
  generated workspace contains the packed input/output staging arrays; the conversion
  fills row tails with the input zero point.
- `INPUT_QUANT` and `OUTPUT_QUANT` expose the vendor multiplier, rounding and zero point.
  For inputs, `q = round(real * multiplier / 2^round) + zero_point`; for outputs,
  `real = (q - zero_point) * multiplier / 2^round`.

## Memory

The generated `Workspace` owns the per-model packed input/output staging buffers and the
asynchronous completion slot. `RESOURCE_USAGE.ram.workspace_size` includes those plus the
model's interlayer and psum requirement.

The macro also emits the model's interlayer and psum storage as Rust `static mut` arrays
with a 16-byte alignment and a model-specific `#[unsafe(no_mangle)]` symbol. The C model
header is compiled with that symbol name and those byte sizes, so its command buffer
points directly at the Rust arrays. Each Axon model therefore has its own buffers; there
is no firmware-wide shared interlayer allocation and no build-script buffer sizing.

The shared vendor glue is compiled once. Its unused `nrf_axon_nn_model_validate()` still
names the global buffer symbols, so a one-word placeholder is linked; Oneliner does not
call that validate path (the vendor scanner and compiler own support checks).

`RESOURCE_USAGE.flash` reports the measured code and rodata bytes from the per-model
object; model constants and command/descriptor data are included in rodata.

## Supported models

The Axon compiler 2.0.x accepts one external input, one output for this backend, batch 1,
int8 boundaries, and tensor dimensions up to 1024 per axis. Fully connected layers are
limited to 2048 inputs/neurons and convolution filters to 16x16. Models with persistent
variables, layer models and multiple inputs/outputs are rejected at macro expansion.
Sigmoid, tanh, softmax, reshape, resize and space-to-batch run on the CPU through the
vendor op-extension code, which `oneliner-axon` compiles into the firmware.

The repository's `examples/models/mcunet-10fps_vww.tflite` has int8 boundaries and is used
by the example. `examples/models/lenet5_quantized.tflite` has float32 external tensors and
is only useful as a negative diagnostic.

## Licensing

The Edge AI Add-on is licensed under `LicenseRef-Nordic-5-Clause`. The precompiled
driver/compiler/simulator binaries must not be redistributed, reverse engineered or
disassembled, and the software is only for use with Nordic integrated circuits. Oneliner
ships only its own adapter code and discovers the vendor installation through environment
variables; no vendor binary is committed to this repository or included in the crates.io
package.

## Verification status

Implemented and testable without hardware:

- PAC-based AXONS enable/disable and the platform ABI compile for
  `thumbv8m.main-none-eabihf` with both `nrf54lm20b` and `embassy` features.
- The generated model's strict `ModelInference` implementation and inherent async method
  compile against the real macro expansion.
- Header parsing, layout conversion and quantization helpers have unit tests in the
  workspace.
- The Embassy example type-checks with the Embassy revision that matches the PAC commit.

Not yet verified in this checkout:

- Bare-metal link against the ARM driver archive and `nrf_axon_nn_op_extensions.c`.
- NPU power-up/power-down behavior and interrupt delivery on the nRF54LM20DK.
- Completion of a real compiled model in sync and async modes.
- Host simulator execution (the vendor compiler and simulator are not installed here).
- `probe-rs` support for the B variant; `flash.sh` uses nrfutil.
