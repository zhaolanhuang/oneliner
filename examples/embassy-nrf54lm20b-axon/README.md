# Embassy + Oneliner Axon NPU example

Runs the int8 `lenet5_quantized.tflite` model with `#[model(..., backend = "axon")]` on
the nRF54LM20B Axon NPU from a Cargo-built Embassy `no_std` firmware. The example runs the
standard synchronous `ModelInference::run` and the inherent asynchronous `run_async`.

This example is **experimental** and has not been hardware-verified in this checkout.

## Prerequisites

- Rust 1.100 (the Embassy revision pin) and `thumbv8m.main-none-eabihf`.
- `arm-none-eabi-gcc` (or the NCS `arm-zephyr-eabi-gcc`) for the generated model object.
- A clone of [Nordic Edge AI SDK](https://github.com/nrfconnect/sdk-edge-ai) (pin to commit `ccf4144461ef2596330b6b1868100e926d1f65c5`), and a Python 3.11 environment with the add-on compiler. Python requirements:

```sh
python3 -m pip install \
  -r "$NRF_EDGE_AI_SDK/tools/axon/compiler/scripts/requirements.txt"
```

## Environment

| Variable | Value |
| --- | --- |
| `NRF_EDGE_AI_SDK` | Root of the cloned `sdk-edge-ai` repository. |
| `DK_SERIAL` | Board serial for `flash.sh`. |

## Build

```sh
export NRF_EDGE_AI_SDK=/absolute/path/to/sdk-edge-ai
cd examples/embassy-nrf54lm20b-axon
cargo +1.100 build --release
```

The build first runs the vendor model scanner and prints its PASS/FAIL/WARN report, then
runs the vendor compiler. Both rerun on every build; the header, C object and logs stay
under `target/` for inspection.

## Flash

`probe-rs` (as of the pinned Embassy revision) may only know the nRF54LM20**A** target.
Use nrfutil for the B part:

```sh
DK_SERIAL=<serial> ./flash.sh target/thumbv8m.main-none-eabihf/release/axon-dk
```

`nrfutil device list` prints the serial. RTT output can be read with J-Link RTT Viewer or
any RTT client; the example logs through `defmt-rtt`.

## Expected output

The firmware feeds a fixed int8 pattern, runs one synchronous inference and one
asynchronous inference, and prints the two int8 outputs plus elapsed microseconds. The
outputs must be byte-identical. Compare the values with
[`examples/axon_simulator`](../axon_simulator/README.md), which runs the same model and
input on a host.
