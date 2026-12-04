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
use super::verifier;
use crate::frontend::SourceModel;
use crate::utils::{required_path_env, rust_ident};

/// Builds the model header and C object.
pub(super) fn build(
    source: &SourceModel,
    ident: &Ident,
    toolchain: &Toolchain,
) -> syn::Result<AxonArtifacts> {
    verifier::verify(&source.path, toolchain)?;

    let struct_name = rust_ident(&ident.to_string());
    let model_name = format!("oneliner_{struct_name}");
    let model_symbol = format!("model_{model_name}");
    let getter_symbol = format!("__oneliner_axon_model_{struct_name}");
    let async_getter_symbol = format!("__oneliner_axon_async_{struct_name}");

    let crate_dir = required_path_env("CARGO_MANIFEST_DIR")?;
    let out_root = std::env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate_dir.join("target").join("oneliner"));
    let target = crate::utils::rust_target()?;
    let target_dir = target.replace(['-', '.'], "_");
    let artifact_dir = out_root.join("axon").join(target_dir).join(&model_name);
    fs::create_dir_all(&artifact_dir).map_err(|failure| {
        error(format!(
            "failed to create {}: {failure}",
            artifact_dir.display()
        ))
    })?;

    let header_path = artifact_dir.join(format!("nrf_axon_model_{model_name}_.h"));

    let yaml_path = artifact_dir.join("config.yaml");
    write_yaml(&yaml_path, source, &model_name)?;
    // Every build reruns the compiler; drop the previous header so `find_header` cannot
    // pick a stale copy over the fresh output.
    let _ = fs::remove_file(&header_path);
    run_compiler(toolchain, &yaml_path, &artifact_dir)?;

    let compiled_header = find_header(&artifact_dir, &model_name)?;
    if compiled_header != header_path {
        fs::copy(&compiled_header, &header_path).map_err(|failure| {
            error(format!(
                "failed to copy {} to {}: {failure}",
                compiled_header.display(),
                header_path.display()
            ))
        })?;
    }

    let text = read_header(&header_path)?;
    let model = model_header_parser::parse(&text)?;
    let interlayer_symbol = format!("__oneliner_axon_il_{struct_name}");
    let psum_symbol = (model.psum_bytes > 0).then(|| format!("__oneliner_axon_psum_{struct_name}"));
    let lib_name = format!("oneliner_axon_{struct_name}");

    let (footprint, archive_path) = object::compile(
        &header_path,
        &model_symbol,
        &getter_symbol,
        &async_getter_symbol,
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
        source_path: source.path.clone(),
        archive_path,
        getter_symbol,
        async_getter_symbol,
        interlayer_symbol,
        psum_symbol,
        model,
        code_size: footprint.code_size,
        rodata_size: footprint.rodata_size,
    })
}

fn read_header(path: &Path) -> syn::Result<String> {
    fs::read_to_string(path).map_err(|failure| {
        error(format!(
            "failed to read generated model header {}: {failure}",
            path.display()
        ))
    })
}

fn write_yaml(path: &Path, source: &SourceModel, model_name: &str) -> syn::Result<()> {
    let model = source.path.to_string_lossy().replace('\\', "/");
    let model = model.replace('"', "\\\"");
    let yaml = format!(
        "oneliner_{model_name}:\n  model_name: {model_name}\n  tflite_model: \"{model}\"\n  \
         log_level: info\n"
    );
    fs::write(path, yaml).map_err(|failure| {
        error(format!(
            "failed to write compiler configuration {}: {failure}",
            path.display()
        ))
    })
}

fn run_compiler(toolchain: &Toolchain, yaml_path: &Path, artifact_dir: &Path) -> syn::Result<()> {
    let output = Command::new("python3")
        .arg(toolchain.compiler_script())
        .arg(yaml_path)
        .current_dir(&toolchain.compiler_root)
        .output()
        .map_err(|failure| {
            error(format!(
                "failed to run the Axon compiler: {failure}; \
                 install the add-on requirements for python3"
            ))
        })?;

    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let _ = fs::write(artifact_dir.join("compiler.stdout.log"), &stdout);
    let _ = fs::write(artifact_dir.join("compiler.stderr.log"), &stderr);

    if !output.status.success() {
        return Err(error(format!(
            "Axon compiler failed with status {}\nlogs: {}\nstdout (tail):\n{}\nstderr (tail):\n{}",
            output.status,
            artifact_dir.join("logs").display(),
            tail(&stdout, 4000),
            tail(&stderr, 4000)
        )));
    }

    Ok(())
}

fn find_header(artifact_dir: &Path, model_name: &str) -> syn::Result<PathBuf> {
    let mut headers = Vec::new();
    collect_headers(artifact_dir, 3, &mut headers);

    let expected = format!("nrf_axon_model_{model_name}_.h");
    if let Some(path) = headers
        .iter()
        .find(|path| path.file_name().and_then(|name| name.to_str()) == Some(expected.as_str()))
    {
        return Ok(path.clone());
    }

    match headers.len() {
        1 => Ok(headers.remove(0)),
        0 => Err(error(format!(
            "the Axon compiler did not produce nrf_axon_model_{model_name}_.h under {}",
            artifact_dir.display()
        ))),
        _ => Err(error(format!(
            "the Axon compiler produced multiple model headers under {}: {}",
            artifact_dir.display(),
            headers
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

fn collect_headers(directory: &Path, depth: usize, headers: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_headers(&path, depth - 1, headers);
            continue;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if name.starts_with("nrf_axon_model_")
            && name.ends_with(".h")
            && !name.contains("_test_vectors")
            && !name.contains("_layers")
            && !name.contains("_binfile")
        {
            headers.push(path);
        }
    }
}

fn tail(text: &str, limit: usize) -> &str {
    if text.len() <= limit {
        text
    } else {
        let mut start = text.len() - limit;
        while !text.is_char_boundary(start) {
            start -= 1;
        }
        &text[start..]
    }
}

fn error(message: impl Into<String>) -> syn::Error {
    syn::Error::new(Span::call_site(), message.into())
}
