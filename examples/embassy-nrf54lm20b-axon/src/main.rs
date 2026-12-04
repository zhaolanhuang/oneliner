#![no_std]
#![no_main]

//! Runs an int8 MCUNet through Oneliner's Axon backend on the nRF54LM20B application
//! core. The example demonstrates both the standard synchronous `ModelInference::run`
//! path and the inherent asynchronous `run_async` path.

use defmt::info;
use embassy_executor::Spawner;
use embassy_nrf::interrupt;
use oneliner::model;
use oneliner::runtime::ModelInference;
use static_cell::ConstStaticCell;
use {defmt_rtt as _, panic_probe as _};

#[model("../models/mcunet-10fps_vww.tflite", backend = "axon")]
struct Mcunet;

#[interrupt]
fn AXONS() {
    oneliner::axon::on_interrupt();
}

static MODEL: ConstStaticCell<Mcunet> = ConstStaticCell::new(Mcunet::new());
static INPUT: ConstStaticCell<<Mcunet as ModelInference>::InputTensor> =
    ConstStaticCell::new(<Mcunet as ModelInference>::InputTensor::new(0));

fn fill_fixed_input(input: &mut <Mcunet as ModelInference>::InputTensor) {
    for (index, value) in input.as_slice_mut().iter_mut().enumerate() {
        *value = ((index * 7 + 3) % 251) as i8;
    }
}

#[embassy_executor::main]
async fn main(_spawner: Spawner) {
    let _peripherals = embassy_nrf::init(Default::default());

    let model = MODEL.take();
    let input = INPUT.take();
    fill_fixed_input(input);

    let started = embassy_time::Instant::now();
    let output = model.run(&input);
    info!(
        "Axon MCUNet sync inference: {} us",
        started.elapsed().as_micros()
    );
    for (index, value) in output.as_slice().iter().copied().enumerate() {
        info!("sync output[{}] = {}", index, value);
    }

    let started = embassy_time::Instant::now();
    let output = model.run_async(&input).await;
    info!(
        "Axon MCUNet async inference: {} us",
        started.elapsed().as_micros()
    );
    for (index, value) in output.as_slice().iter().copied().enumerate() {
        info!("async output[{}] = {}", index, value);
    }
}
