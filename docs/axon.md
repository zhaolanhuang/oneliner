# Nordic Axon NPU backend

`backend = "axon"` compiles an int8 TFLite model with Nordic's Axon compiler and runs it
on the nRF54LM20B Axon NPU. The runtime is `no_std`, allocates nothing, and is exposed
through the [`oneliner-axon`](../oneliner-axon/) crate.

> **Status: experimental.** The nRF54LM20B example and host simulator example build with
> Nordic Axon 2.1.1; hardware operation has not been validated on an nRF54LM20DK. See
> [Verification status](#verification-status).

## How it works

```text
#[model("model.tflite", backend = "axon")]
        |
        +-- proc macro: runs the Axon compiler -> nrf_axon_model_<name>_.h
        |                parses dimensions/quantization -> Rust types
        |                compiles the header as a per-model C object
        |
        +-- oneliner-axon: AxonModel + per-model Rust buffers + platform
                           links driver archive and SDK CPU op extensions
```

The generated model implements [`ModelInference`](../oneliner-runtime/src/interface.rs)
directly, exactly like the IREE backend:

```rust
let mut model = LeNet::new();                 // const handle to a linked model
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

## Dependency

`oneliner` does not depend on `oneliner-axon`. Add the runtime directly to the application
that uses `backend = "axon"`:

```toml
[dependencies]
oneliner = "..."
oneliner-axon = { version = "...", features = ["embassy"] }
# or features = ["nrf54lm20b"] for the bare-metal PAC platform
```

The selected `oneliner-axon` platform feature is required; building `oneliner-axon`
without `nrf54lm20b`, `embassy`, or `simulator` is a compile-time error.

Platform features:

- `nrf54lm20b`: bare-metal nRF54LM20B using `nrf-pac`.
- `embassy`: the same platform using `embassy-nrf`'s PAC re-export and interrupt type.
- `simulator`: host simulator; see [`examples/axon_simulator`](../examples/axon_simulator/).

`oneliner-axon` defines the `AXONS` interrupt handler for both nRF54LM20B features. Do not
define another handler in the application.

The host simulator example runs the same model and input as the nRF54LM20B example; see
[`examples/axon_simulator/README.md`](../examples/axon_simulator/README.md).

## Requirements

- A clone of [Nordic Edge AI SDK](https://github.com/nrfconnect/sdk-edge-ai) (pin to commit `ccf4144461ef2596330b6b1868100e926d1f65c5`) exported as `NRF_EDGE_AI_SDK`. 
- `python3` with the Edge AI Add-on compiler requirements (`$NRF_EDGE_AI_SDK/tools/axon/compiler/scripts/requirements.txt`).
- An ARM C toolchain for MCU targets. The `cc` crate selects the compiler and archiver for the target.
  `oneliner-axon` compiles the SDK's CPU op extensions (and, for `simulator`, the host
  platform sources) during its build.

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

Every build then runs the vendor Python compiler under `OUT_DIR/axon/<target>/<model>/`;
the generated header, C object and compiler logs are kept there for inspection. The header
parser only extracts the input/output tensor geometry and the interlayer/psum
requirements; command buffers and constants remain in C.

## Execution model

### Synchronous

`ModelInference::run`:

1. Passes the input tensor's `[i8]` slice to `AxonModel::infer`.
2. `AxonModel` claims the static model, reserves the device, stages the input and
   submits the command buffer in EVENT mode.
3. `AxonModel` copies the packed output before releasing the device and model guard.
4. Codegen does no layout conversion or staging of its own.

Errors panic with a descriptive message, matching the `ModelInference` contract (the trait
has no recoverable-error return).

### Asynchronous

`Model::run_async` uses the vendor queued-command path:

1. The generated method passes the input `[i8]` slice to `AxonModel::async_infer`.
2. `AxonModel` stages the input, queues the command buffer, and awaits a `Waker`-driven
   completion signal.
3. The future resolves and `AxonModel` copies the packed output into the output tensor.

### Concurrent models

Different generated model types can have commands outstanding at the same time. The
SDK queue schedules them on one NPU. Each model has its own static command node, result
and waker. The callback uses the node's context to wake the corresponding task.

For example, with `embassy-futures` and two separately declared models, poll both
inferences together:

```rust
let (output_a, output_b) = embassy_futures::join::join(
    model_a.run_async(&input_a),
    model_b.run_async(&input_b),
).await;
```

Two handles created with the same model type's `new()` share one static `AxonModel`. Wait
for the first call to finish copying its output before reusing that type. Dropping a future
after submission leaves that model busy until its callback runs. Other models can still
submit work. Overlapping calls on the same type return `InferError::Busy` internally
and panic in the generated `run` and `run_async` methods.

Use `run_async` for concurrent submissions. A synchronous `run` may block waiting for
the SDK queue to release the device. Only one outer synchronous call can be active,
and on nRF54LM20B it must run outside an interrupt handler.

## Tensors, layout and quantization

- AXON NPU accepts `NCHW` as input tensor layout. If the layout in tflite file not match the requirement,
  the AXON compiler will try to convert it to `NCHW` format.
- Generated tensors are passed to `AxonModel` as raw `i8` slices; codegen performs no
  layout conversion, packing, or staging.
- `AxonModel::stage_inputs` / `copy_outputs` handle the interlayer copy and the model's
  row strides; the generated model only supplies the tensor slices.
- `INPUT_QUANT` and `OUTPUT_QUANT` expose the vendor multiplier, rounding and zero point.
  For inputs, `q = round(real * multiplier / 2^round) + zero_point`; for outputs,
  `real = (q - zero_point) * multiplier / 2^round`.



## Supported models

The vendor scanner and compiler decide model support; Oneliner does not duplicate their
constraints. The current Axon compiler accepts LeNet-5 and rejects MCUNet with
`NRF_AXON_COMPILER_RESULT_INVALID_PADDING`, so the examples use
`examples/models/lenet5_quantized.tflite`.

Sigmoid, tanh, softmax, reshape, resize and space-to-batch run on the CPU through the
SDK's op-extension C sources, which `oneliner-axon` compiles and links.

## Licensing

The Edge AI Add-on is licensed under `LicenseRef-Nordic-5-Clause`. Oneliner
ships only its own adapter code and discovers the vendor installation through environment
variables; no vendor binary is committed to this repository or included in the crates.io
package.

