//! Parses tensor geometry and interlayer/psum requirements from the vendor model header.
//!
//! The vendor scanner owns model-support checks. This module only extracts the input/output
//! tensor descriptors and the two buffer requirements needed to generate Rust types and
//! the layout conversion; command buffers and constant payloads stay in C.

use std::collections::BTreeMap;

use proc_macro2::Span;

/// One quantization descriptor as stored in the vendor model header.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Quant {
    pub multiplier: u32,
    pub round: u8,
    pub zero_point: i8,
}

/// Tensor dimensions from `nrf_axon_nn_model_layer_dimensions_s`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Dims {
    pub height: u32,
    pub width: u32,
    pub channels: u32,
    pub batch: u32,
}

impl Dims {
    fn element_count(self) -> Option<u32> {
        self.height
            .checked_mul(self.width)?
            .checked_mul(self.channels)?
            .checked_mul(self.batch)
    }
}

/// One input or output descriptor.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TensorIo {
    pub dims: Dims,
    pub quant: Quant,
    pub stride: u32,
    pub packed_size: u32,
}

/// Metadata extracted from one generated model header.
#[derive(Debug, Clone)]
pub(crate) struct ModelHeader {
    pub input: TensorIo,
    pub output: TensorIo,
    pub interlayer_bytes: u32,
    pub psum_bytes: u32,
}

impl ModelHeader {
    /// Logical NHWC input bytes for int8 tensors.
    pub fn input_bytes(&self) -> usize {
        self.input.dims.element_count().unwrap_or(0) as usize
    }

    /// Logical NHWC output bytes for int8 tensors.
    pub fn output_bytes(&self) -> usize {
        self.output.dims.element_count().unwrap_or(0) as usize
    }
}

/// Parses the input/output tensors and the two buffer requirements.
pub(super) fn parse(text: &str) -> syn::Result<ModelHeader> {
    let text = strip_comments(text);
    let defines = parse_defines(&text);

    let input_body = find_array_body(&text, "_inputs[]")?;
    let output_body = find_array_body(&text, "_outputs[]")?;
    let model_body = find_model_body(&text)?;

    let input = parse_tensor(input_body, &defines, true)?;
    let output = parse_tensor(output_body, &defines, false)?;
    let interlayer_bytes = field_i64(model_body, "interlayer_buffer_needed", &defines)
        .ok_or_else(|| error("model header is missing interlayer_buffer_needed"))?
        as u32;
    let psum_bytes = field_i64(model_body, "psum_buffer_needed", &defines)
        .ok_or_else(|| error("model header is missing psum_buffer_needed"))?
        as u32;

    Ok(ModelHeader {
        input,
        output,
        interlayer_bytes,
        psum_bytes,
    })
}

fn parse_tensor(body: &str, defines: &BTreeMap<String, u64>, input: bool) -> syn::Result<TensorIo> {
    let entry = first_braced(body).ok_or_else(|| error("tensor descriptor array has no entry"))?;
    let dimensions = field(entry, "dimensions")
        .ok_or_else(|| error("tensor descriptor is missing dimensions"))?;
    let dims = parse_dims(dimensions, defines)?;

    let (multiplier, round, zero_point) = if input {
        (
            field_i64(entry, "quant_mult", defines),
            field_i64(entry, "quant_round", defines),
            field_i64(entry, "quant_zp", defines),
        )
    } else {
        (
            field_i64(entry, "dequant_mult", defines),
            field_i64(entry, "dequant_round", defines),
            field_i64(entry, "dequant_zp", defines),
        )
    };
    let multiplier =
        multiplier.ok_or_else(|| error("tensor descriptor is missing its multiplier"))?;
    let round = round.ok_or_else(|| error("tensor descriptor is missing its rounding"))?;
    let zero_point =
        zero_point.ok_or_else(|| error("tensor descriptor is missing its zero point"))?;

    let stride = field_i64(entry, "stride", defines)
        .ok_or_else(|| error("tensor descriptor is missing stride"))? as u32;
    let packed_size = field_i64(entry, "packed_size", defines).unwrap_or(0) as u32;

    Ok(TensorIo {
        dims,
        quant: Quant {
            multiplier: multiplier as u32,
            round: round as u8,
            zero_point: zero_point as i8,
        },
        stride,
        packed_size,
    })
}

fn parse_dims(body: &str, defines: &BTreeMap<String, u64>) -> syn::Result<Dims> {
    let field_value = |name: &str| {
        field_i64(body, name, defines)
            .ok_or_else(|| error(format!("tensor dimensions are missing {name}")))
            .map(|value| value as u32)
    };
    Ok(Dims {
        height: field_value("height")?,
        width: field_value("width")?,
        channels: field_value("channel_cnt")?,
        batch: field_value("batch_cnt")?,
    })
}

fn find_array_body<'a>(text: &'a str, suffix: &str) -> syn::Result<&'a str> {
    let indices: Vec<usize> = text.match_indices(suffix).map(|(index, _)| index).collect();
    // The model also references the array in `.inputs = ...`; the declaration is the last
    // occurrence that is followed by an initializer.
    for index in indices.into_iter().rev() {
        let after = index + suffix.len();
        let rest = &text[after..];
        if let Some(equals) = rest.find('=') {
            let candidate = &rest[equals + 1..];
            if let Some(open) = candidate.find('{') {
                let body_start = after + equals + 1 + open;
                if let Some(close) = find_matching_brace(text, body_start) {
                    return Ok(&text[body_start + 1..close]);
                }
            }
        }
    }
    Err(error(format!("model header has no `{suffix}` initializer")))
}

fn find_model_body(text: &str) -> syn::Result<&str> {
    let marker = "nrf_axon_nn_compiled_model_s";
    for (index, _) in text.match_indices(marker) {
        let after_marker = index + marker.len();
        let rest = &text[after_marker..];
        let Some(equals) = rest.find('=') else {
            continue;
        };
        let Some(open) = rest[equals + 1..].find('{') else {
            continue;
        };
        let body_start = after_marker + equals + 1 + open;
        if let Some(close) = find_matching_brace(text, body_start) {
            return Ok(&text[body_start + 1..close]);
        }
    }
    Err(error(
        "model header has no nrf_axon_nn_compiled_model_s definition",
    ))
}

fn field<'a>(body: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!(".{name}");
    let mut search = 0;
    while let Some(relative) = body[search..].find(&needle) {
        let start = search + relative;
        let after = start + needle.len();
        let next = body[after..].chars().next();
        if next.is_some_and(|character| character.is_alphanumeric() || character == '_') {
            search = after;
            continue;
        }
        let rest = &body[after..];
        let equals = rest.find('=')?;
        let value_start = after + equals + 1;
        let value = &body[value_start..];
        let trimmed = value.trim_start();
        if trimmed.is_empty() {
            return None;
        }
        let leading = value.len() - trimmed.len();
        let begin = value_start + leading;
        if trimmed.starts_with('{') {
            let close = find_matching_brace(body, begin)?;
            return Some(&body[begin..=close]);
        }
        let mut depth = 0i32;
        for (offset, character) in body[begin..].char_indices() {
            match character {
                '{' | '(' | '[' => depth += 1,
                '}' | ')' | ']' => {
                    if depth == 0 {
                        return Some(body[begin..begin + offset].trim());
                    }
                    depth -= 1;
                }
                ',' if depth == 0 => {
                    return Some(body[begin..begin + offset].trim());
                }
                _ => {}
            }
        }
        return Some(body[begin..].trim());
    }
    None
}

fn field_i64(body: &str, name: &str, defines: &BTreeMap<String, u64>) -> Option<i64> {
    field(body, name).and_then(|value| parse_i64(value, defines))
}

fn parse_i64(token: &str, defines: &BTreeMap<String, u64>) -> Option<i64> {
    let token = token.trim();
    let token = token.trim_end_matches(['u', 'U', 'l', 'L']);
    let (negative, rest) = match token.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, token.strip_prefix('+').unwrap_or(token)),
    };
    let rest = rest.trim();
    let value = if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()?
    } else if let Ok(value) = rest.parse::<u64>() {
        value
    } else {
        *defines.get(rest)?
    };
    Some(if negative {
        -(value as i64)
    } else {
        value as i64
    })
}

fn parse_defines(text: &str) -> BTreeMap<String, u64> {
    let mut defines = BTreeMap::new();
    for _ in 0..2 {
        for line in text.lines() {
            let line = line.trim_start();
            let Some(rest) = line.strip_prefix("#define ") else {
                continue;
            };
            let mut parts = rest.split_whitespace();
            let Some(name) = parts.next() else {
                continue;
            };
            let Some(value) = parts.next() else {
                continue;
            };
            if let Some(parsed) = parse_i64(value, &defines) {
                defines.insert(name.to_owned(), parsed as u64);
            }
        }
    }
    defines
}

fn first_braced(text: &str) -> Option<&str> {
    let open = text.find('{')?;
    let close = find_matching_brace(text, open)?;
    Some(&text[open + 1..close])
}

fn find_matching_brace(text: &str, open: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0i32;
    let mut index = open;
    let mut quote: Option<u8> = None;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(active) = quote {
            if byte == b'\\' {
                index += 2;
                continue;
            }
            if byte == active {
                quote = None;
            }
        } else {
            match byte {
                b'"' | b'\'' => quote = Some(byte),
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(index);
                    }
                }
                _ => {}
            }
        }
        index += 1;
    }
    None
}

fn strip_comments(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut output = String::with_capacity(text.len());
    let mut index = 0;
    let mut quote: Option<u8> = None;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(active) = quote {
            output.push(byte as char);
            if byte == b'\\' && index + 1 < bytes.len() {
                output.push(bytes[index + 1] as char);
                index += 2;
                continue;
            }
            if byte == active {
                quote = None;
            }
            index += 1;
            continue;
        }
        if byte == b'"' || byte == b'\'' {
            quote = Some(byte);
            output.push(byte as char);
            index += 1;
            continue;
        }
        if byte == b'/' && index + 1 < bytes.len() {
            if bytes[index + 1] == b'/' {
                while index < bytes.len() && bytes[index] != b'\n' {
                    index += 1;
                }
                continue;
            }
            if bytes[index + 1] == b'*' {
                index += 2;
                while index + 1 < bytes.len() && !(bytes[index] == b'*' && bytes[index + 1] == b'/')
                {
                    if bytes[index] == b'\n' {
                        output.push('\n');
                    }
                    index += 1;
                }
                index = (index + 2).min(bytes.len());
                output.push(' ');
                continue;
            }
        }
        output.push(byte as char);
        index += 1;
    }
    output
}

fn error(message: impl Into<String>) -> syn::Error {
    syn::Error::new(Span::call_site(), message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> String {
        r#"
#define NRF_AXON_MODEL_DEMO_MAX_IL_BUFFER_USED 1024
#define NRF_AXON_MODEL_DEMO_MAX_PSUM_BUFFER_USED 64

const nrf_axon_nn_compiled_model_input_s demo_inputs[] = {
  {
    .ptr = (int8_t*)nrf_axon_interlayer_buffer,
    .dimensions = {
      .height = 3,
      .width = 5,
      .channel_cnt = 3,
      .batch_cnt = 1,
      .byte_width = 1,
    },
    .quant_mult = 1234567,
    .stride = 5,
    .quant_round = 20,
    .quant_zp = -8,
  },
};

const nrf_axon_compiled_model_output_s demo_outputs[] = {
  {
    .ptr = (int8_t*)nrf_axon_interlayer_buffer,
    .packed_buffer_offset = 0,
    .packed_size = 48,
    .dimensions = {
      .height = 3,
      .width = 5,
      .channel_cnt = 3,
      .batch_cnt = 1,
      .byte_width = 1,
    },
    .dequant_mult = 7654321,
    .dequant_round = 18,
    .dequant_zp = 4,
    .stride = 5,
  },
};

const nrf_axon_nn_compiled_model_s model_demo = {
    .model_name = "demo",
    .inputs = demo_inputs,
    .input_cnt = 1,
    .interlayer_buffer_needed = NRF_AXON_MODEL_DEMO_MAX_IL_BUFFER_USED,
    .psum_buffer_needed = NRF_AXON_MODEL_DEMO_MAX_PSUM_BUFFER_USED,
    .output_cnt = 1,
    .outputs = demo_outputs,
};
"#
        .to_owned()
    }

    #[test]
    fn parses_tensor_geometry_and_buffer_requirements() {
        let header = parse(&header()).unwrap();
        assert_eq!(header.input.dims.width, 5);
        assert_eq!(header.input.dims.channels, 3);
        assert_eq!(header.input.stride, 5);
        assert_eq!(header.input.quant.zero_point, -8);
        assert_eq!(header.output.dims.height, 3);
        assert_eq!(header.output.packed_size, 48);
        assert_eq!(header.interlayer_bytes, 1024);
        assert_eq!(header.psum_bytes, 64);
    }

    #[test]
    fn parses_negative_zero_points() {
        let text = header().replace(".dequant_zp = 4,", ".dequant_zp = -4,");
        let header = parse(&text).unwrap();
        assert_eq!(header.output.quant.zero_point, -4);
    }
}
