//! TFLite-style affine quantization parameters for one tensor.

/// Affine int8 quantization parameters, exactly as stored in the vendor descriptors.
///
/// Input descriptors use the *quantization* multiplier:
/// `q = round(real * multiplier / 2^round) + zero_point`.
/// Output descriptors use the *dequantization* multiplier:
/// `real = (q - zero_point) * multiplier / 2^round`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quantization {
    /// Fixed-point multiplier.
    pub multiplier: u32,
    /// Right shift applied after the multiply.
    pub round: u8,
    /// Zero point added to the quantized value.
    pub zero_point: i8,
}

impl Quantization {
    /// Creates quantization parameters from the values in a compiled model header.
    pub const fn new(multiplier: u32, round: u8, zero_point: i8) -> Self {
        Self {
            multiplier,
            round,
            zero_point,
        }
    }
}
