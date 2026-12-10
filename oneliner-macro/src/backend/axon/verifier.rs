//! Runs the vendor TFLite support scanner.

use std::path::Path;
use std::process::Command;

use proc_macro2::Span;

use super::toolchain::Toolchain;

/// Runs `axons_tflite_model_scan.py` and forwards its report to the build log.
///
/// The vendor scanner is the authority on model support; this module does not duplicate
/// its checks. A scanner `FAIL`/`ERROR` line, or a non-zero process exit, fails the build.
pub(super) fn verify(model: &Path, toolchain: &Toolchain) -> syn::Result<()> {
    let output = Command::new("python3")
        .arg(toolchain.scanner_script())
        .arg(model)
        .current_dir(&toolchain.compiler_root)
        .output()
        .map_err(|failure| {
            error(format!(
                "failed to run the Axon model scanner: {failure}; \
                 install the add-on requirements for python3"
            ))
        })?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !stdout.is_empty() {
        eprintln!("{stdout}");
    }
    if !stderr.is_empty() {
        eprintln!("{stderr}");
    }

    if !output.status.success() {
        return Err(error(format!(
            "Axon model scanner failed with status {}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        )));
    }

    if let Some(reason) = stdout
        .lines()
        .map(str::trim_start)
        .find(|line| line.starts_with("FAIL") || line.starts_with("ERROR"))
    {
        return Err(error(format!(
            "Axon model scanner rejected {}: {reason}\nstdout:\n{stdout}",
            model.display()
        )));
    }

    Ok(())
}

fn error(message: impl Into<String>) -> syn::Error {
    syn::Error::new(Span::call_site(), message.into())
}
