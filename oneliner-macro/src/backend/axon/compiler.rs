//! Runs the vendor compiler and compiles the per-model C object.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use proc_macro2::Span;
use syn::Ident;

use super::AxonArtifacts;
use super::model_header_parser;
use super::object;
use super::toolchain::Toolchain;
use crate::utils::{required_path_env, rust_ident};

/// Builds the model header and C object.
pub(super) fn build(
    source: &Path,
    ident: &Ident,
    toolchain: &Toolchain,
) -> syn::Result<AxonArtifacts> {
    let struct_name = rust_ident(&ident.to_string());
    let model_name = format!("oneliner_{struct_name}");
    let model_symbol = format!("model_{model_name}");

    let crate_dir = required_path_env("CARGO_MANIFEST_DIR")?;
    let out_root = std::env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate_dir.join("target").join("oneliner"));
    let target = crate::utils::rust_target()?;
    let target_dir = target.replace(['-', '.'], "_");
    let artifact_dir = out_root.join("axon").join(target_dir).join(&model_name);
    fs::create_dir_all(&artifact_dir).map_err(|failure| {
        syn::Error::new(
            Span::call_site(),
            format!("failed to create {}: {failure}", artifact_dir.display()),
        )
    })?;

    let header_path = artifact_dir
        .join("outputs")
        .join(format!("nrf_axon_model_{model_name}_.h"));
    let yaml_path = artifact_dir.join("config.yaml");
    write_yaml(&yaml_path, source, &model_name)?;
    // The vendor compiler writes into <artifact_dir>/outputs/. Remove the previous
    // header so a failed compiler run cannot leave a stale model behind.
    let _ = fs::remove_file(&header_path);
    run_compiler(toolchain, &yaml_path, &artifact_dir)?;

    let text = read_header(&header_path)?;
    let model = model_header_parser::parse(&text)?;
    let interlayer_symbol = format!("__oneliner_axon_il_{struct_name}");
    let psum_symbol = (model.psum_bytes > 0).then(|| format!("__oneliner_axon_psum_{struct_name}"));
    let lib_name = format!("oneliner_axon_{struct_name}");

    let (footprint, archive_path) = object::compile(
        &header_path,
        &artifact_dir,
        &lib_name,
        toolchain,
        model.interlayer_bytes,
        model.psum_bytes,
        &interlayer_symbol,
        psum_symbol.as_deref(),
        &target,
    )?;

    Ok(AxonArtifacts {
        source_path: source.to_path_buf(),
        archive_path,
        model_symbol,
        interlayer_symbol,
        psum_symbol,
        model,
        code_size: footprint.code_size,
        rodata_size: footprint.rodata_size,
    })
}

fn read_header(path: &Path) -> syn::Result<String> {
    fs::read_to_string(path).map_err(|failure| {
        syn::Error::new(
            Span::call_site(),
            format!(
                "failed to read generated model header {}: {failure}",
                path.display()
            ),
        )
    })
}

fn write_yaml(path: &Path, source: &Path, model_name: &str) -> syn::Result<()> {
    let model = source.to_string_lossy().replace('\\', "/");
    let model = model.replace('"', "\\\"");
    let yaml = format!(
        "oneliner_{model_name}:\n  model_name: {model_name}\n  tflite_model: \"{model}\"\n  \
         log_level: debug\n  classification_labels: \n"
    );
    fs::write(path, yaml).map_err(|failure| {
        syn::Error::new(
            Span::call_site(),
            format!(
                "failed to write compiler configuration {}: {failure}",
                path.display()
            ),
        )
    })
}

fn run_compiler(toolchain: &Toolchain, yaml_path: &Path, artifact_dir: &Path) -> syn::Result<()> {
    let output = Command::new("python3")
        .arg(toolchain.compiler_script())
        .arg(yaml_path)
        .current_dir(&toolchain.compiler_root)
        .output()
        .map_err(|failure| {
            syn::Error::new(
                Span::call_site(),
                format!(
                    "failed to run the Axon compiler: {failure}; \
                     install the add-on requirements for python3"
                ),
            )
        })?;

    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let _ = fs::write(artifact_dir.join("compiler.stdout.log"), &stdout);
    let _ = fs::write(artifact_dir.join("compiler.stderr.log"), &stderr);

    if !output.status.success() {
        return Err(syn::Error::new(
            Span::call_site(),
            format!(
                "Axon compiler failed with status {}\nstdout:\n{}\nstderr:\n{}",
                output.status, stdout, stderr
            ),
        ));
    }

    Ok(())
}
