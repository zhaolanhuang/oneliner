#![no_std]
#![no_main]

//! Runs an int8 LeNet-5 through Oneliner's Axon backend on the nRF54LM20B application
//! core. The example demonstrates both the standard synchronous `ModelInference::run`
//! path and the inherent asynchronous `run_async` path.

use defmt::info;
use embassy_executor::Spawner;
use oneliner::model;
use oneliner::runtime::ModelInference;
use static_cell::ConstStaticCell;
use {defmt_rtt as _, panic_probe as _};

#[model("../models/lenet5_quantized.tflite", backend = "axon")]
struct Lenet5;

static MODEL: ConstStaticCell<Lenet5> = ConstStaticCell::new(Lenet5::new());
static INPUT: ConstStaticCell<<Lenet5 as ModelInference>::InputTensor> =
    ConstStaticCell::new(<Lenet5 as ModelInference>::InputTensor::new(0));

#[embassy_executor::main]
async fn main(_spawner: Spawner) {
    let _peripherals = embassy_nrf::init(Default::default());

    let model = MODEL.take();
    let input = INPUT.take();
    
    for (index, value) in input.as_slice_mut().iter_mut().enumerate() {
        *value = ((index * 7 + 3) % 251) as i8;
    }

    let started = embassy_time::Instant::now();
    let output = model.run(&input);
    info!(
        "Axon LeNet-5 sync inference: {} us",
        started.elapsed().as_micros()
    );
    for (index, value) in output.as_slice().iter().copied().enumerate() {
        info!("sync output[{}] = {}", index, value);
    }

    let started = embassy_time::Instant::now();
    let output = model.run_async(&input).await;
    info!(
        "Axon LeNet-5 async inference: {} us",
        started.elapsed().as_micros()
    );
    for (index, value) in output.as_slice().iter().copied().enumerate() {
        info!("async output[{}] = {}", index, value);
    }
}
