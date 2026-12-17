# Oneliner on the Seeed Studio XIAO ESP32-S3

This example runs the quantized MCUNet visual-wake-word model on a
[Seeed Studio XIAO ESP32-S3](https://ariel-os.github.io/ariel-os/dev/docs/book/boards/seeed-studio-xiao-esp32-s3.html)
with [Ariel OS](https://ariel-os.github.io/ariel-os/) and the Xtensa backend of
IREE.

It is the first Oneliner target that is not ARM: the model is compiled by an
IREE build with `LLVM_EXPERIMENTAL_TARGETS_TO_BUILD=Xtensa`, linked as a static
executable library, and dispatched by Oneliner's small Rust runtime — no IREE
runtime runs on the ESP32-S3.

```rust
#[model("../models/mcunet-10fps_vww.tflite")]
struct Model;
```

## Model

The example reuses `../models/mcunet-10fps_vww.tflite`:

- input: `Tensor<i8, 1, 64, 64, 3>` (12,288 bytes)
- output: `Tensor<i8, 1, 1, 1, 2>` (2 bytes)
- input data: every element is filled with `7`
- expected output: `[4, -4]` — the same values as the host and other embedded
  examples

The 103 KiB inference workspace and the input tensor are placed in static RAM
with `ConstStaticCell`, because they would not fit on a normal MCU thread stack.
The model weights are read-only data in flash.

## Prerequisites

### 1. An IREE compiler with the Xtensa backend

Stock IREE releases do not include the Xtensa backend. Build IREE `v3.14.0`
with:

```sh
cmake -B build-xtensa-v3.14.0 -G Ninja \
  -DLLVM_EXPERIMENTAL_TARGETS_TO_BUILD=Xtensa
# plus the rest of your usual IREE configuration
```

and install the resulting `iree-base-compiler` wheel into a virtual environment.
The Xtensa-enabled build used to validate this example lives in
`/home/zhaolan/iree` on this machine (branch `xtensa-v3.14.0`) and produces
`iree_base_compiler-3.14.0.dev0+59b4d5d1-...-cp312-abi3-linux_x86_64.whl`.

The build-time macro needs both the `iree-compile` binary and the matching
`iree.compiler` Python bindings, so install the wheel rather than pointing at a
bare build tree:

```sh
python3 -m venv .venv-xtensa
.venv-xtensa/bin/pip install /path/to/iree_base_compiler-3.14.0.dev0+*-cp312-abi3-linux_x86_64.whl
.venv-xtensa/bin/iree-compile --iree-llvmcpu-list-targets | grep xtensa
#     xtensa     - Xtensa 32
```

### 2. A TOSA converter that matches IREE 3.14

Use `tosa-converter-for-tflite==2026.11.0` (or newer):

```sh
.venv-xtensa/bin/pip install tosa-converter-for-tflite==2026.11.0
```

IREE 3.14 uses MLIR op properties for the TOSA dialect. The older
`tosa-converter-for-tflite==2026.2.0` prints the pre-properties text syntax
(`tosa.const_shape {values = dense<...>}`), which IREE 3.14 rejects with
`custom op 'tosa.const_shape' expected 'values'`. Version 2026.11.0 prints the
compatible `values(...)` form.

### 3. The Xtensa Rust toolchain and Ariel OS tools

```sh
cargo install espup --locked
espup install
cargo install espflash --locked
cargo install laze --locked
```

Ariel OS is imported from the upstream `main` branch by `laze` through
`laze-project.yml`. `main` contains the Xtensa startup fix needed by the
Rust 1.100 toolchain; switch back to a release tag once one includes the fix.

### 4. `protoc`

`oneliner-macro` depends on `onnx-extractor`, whose build script needs the
Protocol Buffers compiler even for a TFLite-only application. Install
`protobuf-compiler`, or point `PROTOC` at a `protoc` binary:

```sh
export PROTOC=/path/to/protoc
```

## Build

From this directory:

```sh
export PATH="$PWD/.venv-xtensa/bin:$PATH"
export PROTOC=/path/to/protoc

laze build -b seeedstudio-xiao-esp32-s3
```

The build compiles the TFLite model to TOSA text, runs `iree-compile` with:

```text
--iree-llvmcpu-target-triple=xtensa-none-elf
--iree-llvmcpu-target-cpu=esp32s3
--iree-llvmcpu-target-data-layout=e-m:e-p:32:32-i64:64-i128:128-n32
--iree-llvmcpu-link-embedded=false
--iree-llvmcpu-link-static
--iree-llvmcpu-static-library-output-path=<out>/mcunet_10fps_vww.o
```

and links the resulting `ELF32` object (`Tensilica Xtensa Processor`) into the
Rust binary. `--iree-llvmcpu-link-static` is required: the Xtensa backend has no
PIC support and IREE's embedded-ELF/dynamic-library paths do not support Xtensa.

The build prints the model footprint:

```text
[oneliner-profiler] Model memory footprint:
  Flash Usage: params = 416320 B (406 KiB), text(code) = 23466 B (22 KiB), rodata = 20964 B (20 KiB), total = 460750 B (449 KiB)
  RAM Usage: workspace = 106432 B (103 KiB), input = 12288 B (12 KiB), output = 2 B (0 KiB)
```

## Flash and run

Connect the board to the USB-C port used for the user USB / USB CDC-ACM
connection, then:

```sh
laze build -b seeedstudio-xiao-esp32-s3 run
```

`run` builds, flashes with `espflash`, and opens the serial monitor. To flash
without monitoring:

```sh
laze build -b seeedstudio-xiao-esp32-s3 flash
```

Logs are sent over USB CDC-ACM; `espflash` auto-detects the port. If several
serial devices are attached, pass `--port` through `espflash` or use
`espflash flash --monitor <elf>`.

Expected output:

```text
INFO  Oneliner MCUNet example running on seeedstudio-xiao-esp32-s3
INFO  Flash: params=416320 B code=23466 B rodata=20964 B total=460750 B; RAM: workspace=106432 B input=12288 B output=2 B
INFO  MCUNet inference time: <value> us
INFO  MCUNet inference validation passed: [4, -4]
```

The inference time depends on the CPU clock and the revision of the Xtensa
backend; the integer kernels are deterministic, so the output must be exactly
`[4, -4]`.

A merged image can also be produced without a board:

```sh
espflash save-image --chip esp32s3 --flash-size 8mb --merge \
  build/bin/seeedstudio-xiao-esp32-s3/cargo/xtensa-esp32s3-none-elf/release/oneliner-ariel-os-xiao-esp32s3 \
  oneliner-mcunet-xiao-esp32s3.bin
```

## Resource usage on the XIAO ESP32-S3

| Item | Size |
| --- | --- |
| Model parameters (flash `.rodata`) | 416,320 B |
| IREE machine code (flash `.text`) | 23,466 B |
| Other read-only data | 20,964 B |
| Model workspace (static RAM `.bss`) | 106,432 B |
| Input tensor (static RAM) | 12,288 B |
| Application image, before 8 MB padding | 512,944 B (6.2% of the 8 MB flash) |

The final ELF also contains about 158 KiB of Ariel OS stacks (executor, ISR and
the 32 KiB application thread). The XIAO ESP32-S3R8 has 512 KiB of internal
SRAM, so the example fits without using PSRAM.

## How the target is selected

The `#[model]` macro asks rustc for the LLVM target description of the Rust
target that Cargo is building for. For `xtensa-esp32s3-none-elf` rustc reports:

```json
{ "llvm-target": "xtensa-none-elf", "cpu": "esp32s3" }
```

which the macro forwards to `iree-compile` as
`--iree-llvmcpu-target-triple=xtensa-none-elf` and
`--iree-llvmcpu-target-cpu=esp32s3`. Ariel OS selects the
`xtensa-esp32s3-none-elf` target, the `esp` Rust toolchain
(`cargo +esp -Zbuild-std=core,alloc`) and `xtensa-esp32s3-elf-gcc`.

## Limitations

- The Xtensa backend is still experimental in LLVM 24. The generated object
  file, sections, symbols and relocations are valid, but `llvm-objdump` may
  print `<unknown>` for parts of the disassembly.
- Only static executable-library output is supported for Xtensa. Dynamic
  loading, `--iree-llvmcpu-link-embedded`, and IREE's own runtime are not
  available on the ESP32-S3; Oneliner's `no_std` runtime replaces them.
- Fixed shapes only, as with every other Oneliner target.
- Generic QEMU Xtensa machines do not emulate the ESP32-S3, so validating the
  example requires a physical board.

## Verification status

The build and the `espflash` merged image were verified on the host: the ELF is
`ELF32`, `Machine: Tensilica Xtensa Processor`, contains the MCUNet dispatch
symbols, and the image fits in the 8 MB flash. On-device execution requires a
XIAO ESP32-S3 board; the expected serial output is the one shown above.
