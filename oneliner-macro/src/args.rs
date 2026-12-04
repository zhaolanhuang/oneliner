//! Parse the `model` attribute.

use syn::spanned::Spanned;
use syn::{AttributeArgs, Lit, LitStr, Meta, NestedMeta};

pub struct ModelArgs {
    pub model_path: LitStr,
    pub backend: BackendArg,
    pub format: Option<ModelFormat>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendArg {
    Iree,
    Axon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFormat {
    Mlir,
    Onnx,
    Pytorch,
    Tensorflow,
    Tflite,
}

impl ModelArgs {
    /// Parses `#[model("path", backend = "...", ...)]` arguments.
    ///
    /// Input: `syn::AttributeArgs` from the procedural macro entry point.
    /// Output: model path literal, backend selector, and backend options.
    pub fn parse(args: AttributeArgs) -> syn::Result<Self> {
        let mut args = args.into_iter();
        let model_path = match args.next() {
            Some(NestedMeta::Lit(Lit::Str(path))) => path,
            Some(arg) => return Err(syn::Error::new(arg.span(), "expected model path string")),
            None => {
                return Err(syn::Error::new(
                    proc_macro2::Span::call_site(),
                    "missing model path",
                ));
            }
        };

        let mut backend = None;
        let mut format = None;
        for arg in args {
            match arg {
                NestedMeta::Meta(Meta::NameValue(meta)) if meta.path.is_ident("backend") => {
                    if backend.is_some() {
                        return Err(syn::Error::new(meta.span(), "duplicate backend option"));
                    }
                    backend = Some(parse_backend(meta.lit)?);
                }
                NestedMeta::Meta(Meta::NameValue(meta)) if meta.path.is_ident("format") => {
                    if format.is_some() {
                        return Err(syn::Error::new(meta.span(), "duplicate format option"));
                    }
                    format = Some(parse_format(meta.lit)?);
                }
                other => {
                    return Err(syn::Error::new(
                        other.span(),
                        "unknown #[model] option; expected backend or format",
                    ));
                }
            }
        }

        Ok(Self {
            model_path,
            backend: backend.unwrap_or(BackendArg::Iree),
            format,
        })
    }
}

fn parse_format(lit: Lit) -> syn::Result<ModelFormat> {
    let Lit::Str(value) = lit else {
        return Err(syn::Error::new(
            lit.span(),
            "format must be a string literal, for example format = \"tensorflow\"",
        ));
    };
    match value.value().trim().to_ascii_lowercase().as_str() {
        "mlir" => Ok(ModelFormat::Mlir),
        "onnx" => Ok(ModelFormat::Onnx),
        "pytorch" | "pt2" => Ok(ModelFormat::Pytorch),
        "tensorflow" | "tf" => Ok(ModelFormat::Tensorflow),
        "tflite" => Ok(ModelFormat::Tflite),
        other => Err(syn::Error::new(
            value.span(),
            format!(
                "unknown model format '{other}', expected 'mlir', 'onnx', 'pytorch', 'tensorflow', or 'tflite'"
            ),
        )),
    }
}

/// Parses a backend string literal into a known backend selector.
///
/// Input: `backend = "..."` literal.
/// Returns the IREE selector or a diagnostic for an unsupported name.
fn parse_backend(lit: Lit) -> syn::Result<BackendArg> {
    let value = match lit {
        Lit::Str(value) => value,
        other => {
            return Err(syn::Error::new(
                other.span(),
                "backend must be a string literal, for example backend = \"iree\"",
            ));
        }
    };

    match value.value().trim().to_ascii_lowercase().as_str() {
        "iree" => Ok(BackendArg::Iree),
        "axon" => Ok(BackendArg::Axon),
        other => Err(syn::Error::new(
            value.span(),
            format!("unknown backend '{other}', expected 'iree' or 'axon'"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_duplicate_backend_options() {
        let args: AttributeArgs = vec![
            syn::parse_quote!("model.tflite"),
            syn::parse_quote!(backend = "iree"),
            syn::parse_quote!(backend = "iree"),
        ];

        assert!(ModelArgs::parse(args).is_err());
    }

    #[test]
    fn defaults_to_iree() {
        let args: AttributeArgs = vec![syn::parse_quote!("model.tflite")];

        let args = ModelArgs::parse(args).unwrap();
        assert_eq!(args.backend, BackendArg::Iree);
        assert_eq!(args.format, None);
    }

    #[test]
    fn parses_axon_backend() {
        let args: AttributeArgs = vec![
            syn::parse_quote!("model.tflite"),
            syn::parse_quote!(backend = "axon"),
        ];

        let args = ModelArgs::parse(args).unwrap();
        assert_eq!(args.backend, BackendArg::Axon);
    }

    #[test]
    fn parses_tensorflow_format() {
        let args: AttributeArgs = vec![
            syn::parse_quote!("saved_model"),
            syn::parse_quote!(format = "tensorflow"),
        ];

        let args = ModelArgs::parse(args).unwrap();
        assert_eq!(args.format, Some(ModelFormat::Tensorflow));
    }
}
