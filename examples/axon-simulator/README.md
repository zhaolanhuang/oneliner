# LeNet-5 on the Axon simulator

Run [quantized LeNet-5](../models/lenet5_quantized.tflite) on a host CPU using
Nordic's Axon simulator. The example uses the same fixed int8 input as the
[nRF54LM20B example](../embassy-nrf54lm20b-axon/src/main.rs) so you can compare
the ten output values with a board running the same model.

## Run

Tested on x86-64 Linux with Rust 1.100, GCC, Python 3.11. Clone the [Nordic Edge AI SDK](https://github.com/nrfconnect/sdk-edge-ai) (pin to commit `ccf4144461ef2596330b6b1868100e926d1f65c5`). Run the following commands.

```sh
export NRF_EDGE_AI_SDK=/absolute/path/to/sdk-edge-ai
python3 -m pip install -r "$NRF_EDGE_AI_SDK/tools/axon/compiler/scripts/requirements.txt"
cargo +1.100 run --locked
```

The `#[model]` macro scans and compiles the model during the build. The
`simulator` feature selects the host platform. No board is required.

## Check the output

The program asserts that `run` and `run_async` return identical bytes. On the
tested setup, the Axon simulator produced the same values for the same compiled model
and input.

```text
LeNet-5 sync output:  [-109, -128, -128, -128, -119, -61, -128, -117, -128, -71]
LeNet-5 async output: [-109, -128, -128, -128, -119, -61, -128, -117, -128, -71]
```

The original TFLite model's reference kernels produced different quantized
outputs in a separate check, including for constant inputs. This example
checks consistency between the two Axon execution paths only.
