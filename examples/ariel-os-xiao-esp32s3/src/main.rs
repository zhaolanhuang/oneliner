#![no_main]
#![no_std]

//! MCUNet visual wake word inference on the Seeed Studio XIAO ESP32-S3.
//!
//! The model is compiled at build time by the Xtensa-enabled IREE compiler and
//! linked into this Ariel OS application as a static executable library.

use ariel_os::debug::{ExitCode, exit};
use ariel_os::log::{error, info};
use ariel_os::time;

use oneliner::model;
use oneliner::runtime::ModelInference;

use static_cell::ConstStaticCell;

#[model("../models/mcunet-10fps_vww.tflite")]
struct Model;

/// Outputs observed on the host for an input tensor filled with `7`.
const EXPECTED: [i8; 2] = [4, -5];

// MCUNet's 106 KiB workspace does not fit comfortably on the thread stack of a
// small MCU, so both the model and its input tensor live in static memory.
static MODEL_CELL: ConstStaticCell<Model> = ConstStaticCell::new(Model::new());
static INPUT_CELL: ConstStaticCell<<Model as ModelInference>::InputTensor> =
    ConstStaticCell::new(<Model as ModelInference>::InputTensor::new(0));

#[ariel_os::thread(autostart, priority = 1, stacksize = 32768)]
fn main() {
    let usage = Model::RESOURCE_USAGE;

    info!(
        "Oneliner MCUNet example running on {}",
        ariel_os::buildinfo::BOARD
    );
    info!(
        "Flash: params={} B code={} B rodata={} B total={} B; RAM: workspace={} B input={} B output={} B",
        usage.flash.params_size,
        usage.flash.code_size,
        usage.flash.rodata_size,
        usage.flash.total_flash_size,
        usage.ram.workspace_size,
        usage.io.input_size,
        usage.io.output_size
    );

    let model = MODEL_CELL.take();
    let input = INPUT_CELL.take();
    input.fill(7);

    let time_begin_us = time::Instant::now().as_micros();
    let output = model.run(&input);
    let time_end_us = time::Instant::now().as_micros();
    info!("MCUNet inference time: {} us", time_end_us - time_begin_us);

    let actual = output.as_slice();
    if actual == EXPECTED {
        info!("MCUNet inference validation passed: {:?}", actual);
        exit(ExitCode::SUCCESS);
    }

    error!(
        "MCUNet inference validation failed: expected {:?}, received {:?}",
        EXPECTED, actual
    );
    exit(ExitCode::FAILURE);
}
