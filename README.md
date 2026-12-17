# Oneliner

**TinyML model inference with one-line code. Focus on `no_std` embedded targets.**

For the verified host and embedded targets, see [Target support](https://github.com/SimpleTinyML/oneliner/blob/main/docs/target_support.md).

[![Current Crates.io Version](https://img.shields.io/crates/v/oneliner.svg)](https://crates.io/crates/oneliner)
[![Minimum Supported Rust Version](https://img.shields.io/crates/msrv/oneliner)](https://crates.io/crates/oneliner)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](#license)

## Why Oneliner?

- **One-line model deployment:** Replace conversion scripts, native linking setup, tensor declarations, and dispatch glue with `#[model(...)]`.
- **Embedded-ready:** The runtime supports `no_std` and is demonstrated with Ariel OS and Embassy on ARM Cortex-M targets and with Ariel OS on the Xtensa-based ESP32-S3.

Oneliner turns a model file into a callable Rust type with oneline code:

```rust
#[model("models/model.tflite")]
struct MyModel;
```
## Quick Start

1. [Install the host model compilation toolchain](https://github.com/SimpleTinyML/oneliner/blob/main/docs/installation.md).
2. Add the crate to your `Cargo.toml`:

   ```toml
   [dependencies]
   oneliner = "0.2"
   ```

3. Bind and run a model:

   ```rust
   use oneliner::model;
   use oneliner::runtime::ModelInference;

   #[model("models/model.tflite")]
   struct MyModel;

   let mut model = MyModel::new();
   let mut input = MyModel::create_input_tensor();
   input.as_slice_mut().copy_from_slice(&input_data);

   let output = model.run(&input);
   let values = output.as_slice();
   ```

Oneliner generates the input and output tensor types directly from the model. The application does not need to repeat their data types or dimensions.

## Supported Models

Oneliner accepts:

- TFLite
- ONNX
- PyTorch `ExportedProgram` (`.pt2`)
- TensorFlow SavedModel v2 directories
- MLIR accepted by IREE

See [Model formats](https://github.com/SimpleTinyML/oneliner/blob/main/docs/model_formats.md) for per-format guides and [Memory model](https://github.com/SimpleTinyML/oneliner/blob/main/docs/memory_model.md) for how the model workspace is placed.

## The `#[model]` attribute

The attribute takes the model path as its first positional argument, followed by optional named parameters:

```rust
#[model("models/model.tflite", backend = "iree", format = "tflite")]
struct MyModel;
```

| Parameter | Values | Default | Description |
| --- | --- | --- | --- |
| `"<path>"` (positional, required) | string | — | Model file or directory path, resolved relative to the application's `Cargo.toml`. |
| `backend` | `"iree"`, `"axon"` | `"iree"` | Execution backend. IREE for common CPU backend. For Nordic AXON NPU backend, please check [Axon backend](https://github.com/SimpleTinyML/oneliner/tree/main/docs/axon.md). |
| `format` | `"mlir"`, `"onnx"`, `"pytorch"`/`"pt2"`, `"tensorflow"`/`"tf"`, `"tflite"` | auto-detected from the file extension | Explicit model format override. Required for TensorFlow SavedModel v2 directories (no extension). |

The format is normally inferred from the extension (`.mlir`, `.onnx`, `.pt2`, `.tflite`); pass `format` explicitly to override it, which is mandatory for TensorFlow SavedModel directories. Duplicate or unknown options are rejected at compile time.

## Profiling

Measure inference latency with the optional `oneliner-profiler` crate and get an automatic flash/RAM footprint report on every model build. See [Profiling and footprint reporting](https://github.com/SimpleTinyML/oneliner/blob/main/docs/profiling.md) and the [benchmark numbers](https://github.com/SimpleTinyML/oneliner/blob/main/docs/benchmark.md).

## Examples

Each example is an independent Cargo project. Run its commands from the example directory with the Python environment activated.

| Example | What it demonstrates | Active model |
| --- | --- | --- |
| [Desktop Std](https://github.com/SimpleTinyML/oneliner/tree/main/examples/std-minimal/) | The shortest end-to-end validation path on a standard host | Quantized MCUNet visual wake word |
| [Ariel OS](https://github.com/SimpleTinyML/oneliner/tree/main/examples/ariel-os-minimal/) | `no_std`, Ariel OS as environment | Quantized LeNet5 and MCUNet|
| [Ariel OS on XIAO ESP32-S3](https://github.com/SimpleTinyML/oneliner/tree/main/examples/ariel-os-xiao-esp32s3/) | Xtensa ESP32-S3 with the experimental IREE Xtensa backend | Quantized MCUNet visual wake word |
| [Embassy on Rasperry Pi Pico](https://github.com/SimpleTinyML/oneliner/tree/main/examples/embassy-pico-minimal/) | Bare-metal RP2040, static input storage| Quantized LeNet5 |
| [Ariel OS + Profiler](https://github.com/SimpleTinyML/oneliner/tree/main/examples/ariel-os-profiler/) | `no_std` latency profiling with `Profiler` | Quantized LeNet5 and MCUNet |
| [Embassy on Rasperry Pi Pico + Profiler](https://github.com/SimpleTinyML/oneliner/tree/main/examples/embassy-pico-profiler/) | Bare-metal RP2040 latency profiling | Quantized LeNet5 |
| [Embassy on nRF54LM20B + Axon NPU](https://github.com/SimpleTinyML/oneliner/tree/main/examples/embassy-nrf54lm20b-axon/) | Experimental Axon NPU backend on the nRF54LM20DK | int8 LeNet-5 (`lenet5_quantized.tflite`) |
| [Axon simulator](https://github.com/SimpleTinyML/oneliner/tree/main/examples/axon_simulator/) | Host Axon simulator, sync and async inference | int8 LeNet-5 (`lenet5_quantized.tflite`) |
| [Embassy on nRF54LM20B CPU](https://github.com/SimpleTinyML/oneliner/tree/main/examples/embassy-nrf54lm20b-cpu/) | CPU baseline on the nRF54LM20DK | int8 LeNet-5 (`lenet5_quantized.tflite`) |

Start with the [desktop example](https://github.com/SimpleTinyML/oneliner/tree/main/examples/std-minimal/) to confirm the model toolchain, then move to the operating system or board example that matches your target.

## Project Status

Oneliner is currently at version `0.2.0`. The project focuses on making fixed-shape, single-input, single-output inference straightforward across desktop Rust and memory-constrained `no_std` targets.

An experimental Nordic Axon NPU backend is available by adding `oneliner-axon` directly with an `embassy` or `nrf54lm20b` platform feature. It compiles int8 TFLite models with the Nordic Edge AI Add-on and runs them on the nRF54LM20B. See [Axon backend](https://github.com/SimpleTinyML/oneliner/tree/main/docs/axon.md).

The examples are intentionally small and explicit. They are designed to help you validate the toolchain, understand the memory trade-offs, and replace the bundled model with your own.

### Acknowledgements

Oneliner evolved from [ariel-ml](https://github.com/ariel-os/ariel-ml): it keeps the mature IREE compiler for model compilation and optimization, while dropping the bulky IREE runtime that was difficult to integrate and compile with Rust. The interface design is inspired by [microflow-rs](https://github.com/matteocarnelos/microflow-rs). We thank all involved projects for their work.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/SimpleTinyML/oneliner/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/SimpleTinyML/oneliner/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you shall be dual-licensed as above, without any additional terms or conditions.

**Other languages:** [简体中文](https://github.com/SimpleTinyML/oneliner/blob/main/README-zh-CN.md)