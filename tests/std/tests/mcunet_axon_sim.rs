//! Host simulator acceptance test for the Axon backend.
//!
//! This target is gated behind `host-e2e-axon` because it needs the Nordic Edge AI
//! Add-on, a Python 3.11 compiler environment and the generated `mcunet-10fps_vww.tflite`
//! fixture. Without those, the default workspace test run never expands the model.
//!
//! The first run prints the int8 output; record it in
//! `tests/std/fixtures/mcunet_i8_golden.bin` to turn the comparison into a frozen
//! golden test.

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use oneliner::model;
use oneliner::runtime::ModelInference;

#[model("../../examples/models/mcunet-10fps_vww.tflite", backend = "axon")]
struct Mcunet;

fn deterministic_input() -> Vec<i8> {
    (0..Mcunet::create_input_tensor().len())
        .map(|index| ((index * 7 + 3) % 251) as i8)
        .collect()
}

/// Minimal host executor for the simulator test: poll until the vendor callback completes.
fn block_on<F: Future>(future: F) -> F::Output {
    struct NoopWake;
    impl Wake for NoopWake {
        fn wake(self: Arc<Self>) {}
    }

    let waker = Waker::from(Arc::new(NoopWake));
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
            return output;
        }
        std::thread::yield_now();
    }
}

#[test]
fn mcunet_simulator_matches_sync_and_async_and_recorded_golden() {
    let mut model = Mcunet::new();
    let mut input = Mcunet::create_input_tensor();
    input.as_slice_mut().copy_from_slice(&deterministic_input());

    let output_sync = model.run(&input);
    let output_async = block_on(model.run_async(&input));

    assert_eq!(
        output_sync.as_slice(),
        output_async.as_slice(),
        "synchronous and asynchronous Axon runs must be bit-identical"
    );

    let golden =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/mcunet_i8_golden.bin");
    match std::fs::read(&golden) {
        Ok(expected) => {
            let expected: Vec<i8> = expected.into_iter().map(|byte| byte as i8).collect();
            assert_eq!(
                output_sync.as_slice(),
                expected.as_slice(),
                "model output differs from the frozen simulator golden"
            );
        }
        Err(_) => eprintln!(
            "no golden at {}; simulator output for the frozen input is {:?}",
            golden.display(),
            output_sync.as_slice()
        ),
    }

    let usage = Mcunet::RESOURCE_USAGE;
    assert_eq!(usage.io.input_size, 64 * 64 * 3);
    assert_eq!(usage.io.output_size, 2);
    assert!(usage.ram.workspace_size >= Mcunet::AXON_INTERLAYER_BYTES as usize);
}
