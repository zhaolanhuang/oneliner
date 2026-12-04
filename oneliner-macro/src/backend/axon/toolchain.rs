//! Discovery of the developer-installed Nordic Edge AI Add-on and its compiler.

use std::path::{Path, PathBuf};

use proc_macro2::Span;

/// Locations of the vendor toolchain used for one build.
#[derive(Debug, Clone)]
pub(super) struct Toolchain {
    pub sdk_root: PathBuf,
    pub compiler_root: PathBuf,
}

impl Toolchain {
    /// Discovers the add-on root and the compiler/scanner scripts.
    pub(super) fn discover() -> syn::Result<Self> {
        let sdk_root = sdk_root()?;
        require(&sdk_root.join("include/drivers/axon/nrf_axon_nn_infer.h"))?;
        require(&sdk_root.join("include/axon/nrf_axon_platform.h"))?;

        let compiler_root = compiler_root(&sdk_root)?;
        require(
            &compiler_root
                .join("scripts")
                .join("axons_ml_nn_compiler_executor.py"),
        )?;
        require(
            &compiler_root
                .join("scripts")
                .join("axons_tflite_model_scan.py"),
        )?;

        Ok(Self {
            sdk_root,
            compiler_root,
        })
    }

    /// Returns the absolute compiler entry point.
    pub(super) fn compiler_script(&self) -> PathBuf {
        self.compiler_root
            .join("scripts")
            .join("axons_ml_nn_compiler_executor.py")
    }

    /// Returns the vendor model-support scanner.
    pub(super) fn scanner_script(&self) -> PathBuf {
        self.compiler_root
            .join("scripts")
            .join("axons_tflite_model_scan.py")
    }
}

fn sdk_root() -> syn::Result<PathBuf> {
    let Some(value) = std::env::var_os("NRF_EDGE_AI_SDK") else {
        return Err(error(
            "the Axon backend requires the Nordic Edge AI Add-on; set NRF_EDGE_AI_SDK to a clone \
             of https://github.com/nrfconnect/sdk-edge-ai. See docs/axon.md",
        ));
    };

    let path = PathBuf::from(value);
    if path
        .join("include/drivers/axon/nrf_axon_nn_infer.h")
        .exists()
    {
        Ok(path)
    } else {
        Err(error(format!(
            "NRF_EDGE_AI_SDK points at {}, but {}/include/drivers/axon/nrf_axon_nn_infer.h does not exist; \
             point it at a clone of https://github.com/nrfconnect/sdk-edge-ai",
            path.display(),
            path.display()
        )))
    }
}

fn compiler_root(sdk_root: &Path) -> syn::Result<PathBuf> {
    let mut tried = Vec::new();
    for candidate in [
        sdk_root.join("tools/axon/compiler"),
        sdk_root.join("compiler"),
    ] {
        if candidate
            .join("scripts/axons_ml_nn_compiler_executor.py")
            .exists()
        {
            return Ok(candidate);
        }
        tried.push(candidate.display().to_string());
    }

    Err(error(format!(
        "could not find the Axon compiler under the SDK; expected \
         scripts/axons_ml_nn_compiler_executor.py (tried: {})",
        tried.join(", ")
    )))
}

fn require(path: &Path) -> syn::Result<()> {
    if path.exists() {
        Ok(())
    } else {
        Err(error(format!(
            "required Axon SDK file is missing: {}",
            path.display()
        )))
    }
}

fn error(message: impl Into<String>) -> syn::Error {
    syn::Error::new(Span::call_site(), message.into())
}
