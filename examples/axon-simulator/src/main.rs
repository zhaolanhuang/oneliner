//! Run the same LeNet-5 model and input as the nRF54LM20B example on the host.

use futures_lite::future::block_on;
use oneliner::model;
use oneliner::runtime::ModelInference;

#[model("../models/lenet5_quantized.tflite", backend = "axon")]
struct Lenet5;

fn main() {
    let mut model = Lenet5::new();
    let mut input = Lenet5::create_input_tensor();

    // Keep this pattern in sync with examples/embassy-nrf54lm20b-axon.
    for (index, value) in input.as_slice_mut().iter_mut().enumerate() {
        *value = ((index * 7 + 3) % 251) as i8;
    }

    let sync_output = model.run(&input);

    println!("LeNet-5 sync output:  {:?}", sync_output.as_slice());

    let async_output = block_on(model.run_async(&input));

    println!("LeNet-5 async output: {:?}", async_output.as_slice());
    assert_eq!(sync_output.as_slice(), async_output.as_slice());
}
