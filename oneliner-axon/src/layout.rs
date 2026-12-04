//! Tensor layout conversion between the application's NHWC view and the Axon physical layout.

use crate::Error;

/// Physical and logical tensor geometry for one compiled model.
///
/// The application-facing tensors are int8 NHWC. Axon stores tensors as
/// `[channel][height][width]`, and every output row starts on a 32-bit boundary. The
/// runtime converts at the model boundary using this layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Batch count; the first runtime version accepts one.
    pub input_batch: usize,
    /// Input height.
    pub input_height: usize,
    /// Input width.
    pub input_width: usize,
    /// Input channel count.
    pub input_channels: usize,
    /// Distance in bytes between the start of consecutive physical input rows.
    pub input_stride: usize,
    /// Quantization zero point used to pad input row tails.
    pub input_zero_point: i8,
    /// Output batch count.
    pub output_batch: usize,
    /// Output height.
    pub output_height: usize,
    /// Output width.
    pub output_width: usize,
    /// Output channel count.
    pub output_channels: usize,
    /// Logical NHWC input bytes.
    pub input_bytes: usize,
    /// Logical NHWC output bytes.
    pub output_bytes: usize,
    /// Bytes produced by the driver's packed-output buffer.
    pub packed_output_bytes: usize,
    /// Interlayer buffer bytes required by the model.
    pub interlayer_bytes: u32,
    /// Partial-sum buffer bytes required by the model.
    pub psum_bytes: u32,
}

impl Layout {
    /// Number of bytes the driver copies from the physical input region.
    pub fn physical_input_bytes(&self) -> Result<usize, Error> {
        self.input_stride
            .checked_mul(self.input_height)
            .and_then(|value| value.checked_mul(self.input_channels))
            .and_then(|value| value.checked_mul(self.input_batch))
            .ok_or(Error::Layout("physical input size overflows usize"))
    }

    /// Converts a packed NHWC input tensor into the driver's padded CHW region.
    pub fn fill_input(&self, source: &[i8], destination: &mut [i8]) -> Result<(), Error> {
        if source.len() != self.input_bytes {
            return Err(Error::BufferCapacity {
                required: self.input_bytes,
                available: source.len(),
            });
        }
        let physical = self.physical_input_bytes()?;
        if destination.len() != physical {
            return Err(Error::BufferCapacity {
                required: physical,
                available: destination.len(),
            });
        }

        let channels = self.input_channels;
        let width = self.input_width;
        let height = self.input_height;
        let stride = self.input_stride;
        for batch in 0..self.input_batch {
            for channel in 0..channels {
                for row in 0..height {
                    let destination_row = ((batch * channels + channel) * height + row) * stride;
                    let destination_row =
                        &mut destination[destination_row..destination_row + stride];
                    let source_row = (batch * height + row) * width * channels;
                    for column in 0..width {
                        destination_row[column] = source[source_row + column * channels + channel];
                    }
                    for padding in &mut destination_row[width..] {
                        *padding = self.input_zero_point;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Converts the driver's packed CHW output into the application's NHWC tensor.
///
/// `packed` is the buffer filled by `nrf_axon_nn_copy_output_to_packed_buffer`: rows are
/// tightly packed, and the order is `[channel][height][width]`.
pub fn unpack_output(packed: &[i8], output: &mut [i8], layout: &Layout) -> Result<(), Error> {
    if packed.len() != layout.packed_output_bytes {
        return Err(Error::BufferCapacity {
            required: layout.packed_output_bytes,
            available: packed.len(),
        });
    }
    if output.len() != layout.output_bytes {
        return Err(Error::BufferCapacity {
            required: layout.output_bytes,
            available: output.len(),
        });
    }

    let channels = layout.output_channels;
    let width = layout.output_width;
    let height = layout.output_height;
    for batch in 0..layout.output_batch {
        for channel in 0..channels {
            for row in 0..height {
                for column in 0..width {
                    let packed_index =
                        ((batch * channels + channel) * height + row) * width + column;
                    let output_index =
                        ((batch * height + row) * width + column) * channels + channel;
                    output[output_index] = packed[packed_index];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv_layout() -> Layout {
        Layout {
            input_batch: 1,
            input_height: 2,
            input_width: 3,
            input_channels: 2,
            input_stride: 5,
            input_zero_point: -7,
            output_batch: 1,
            output_height: 2,
            output_width: 2,
            output_channels: 2,
            input_bytes: 12,
            output_bytes: 8,
            packed_output_bytes: 8,
            interlayer_bytes: 64,
            psum_bytes: 0,
        }
    }

    #[test]
    fn fills_padded_chw_input() {
        let layout = conv_layout();
        let source: [i8; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut destination = [0i8; 20];
        layout.fill_input(&source, &mut destination).unwrap();

        // Channel 0: rows [1, 4] and [7, 10], padded to stride 5 with the zero point.
        assert_eq!(&destination[0..10], &[1, 3, 5, -7, -7, 7, 9, 11, -7, -7]);
        // Channel 1: rows [2, 4, 6] and [8, 10, 12].
        assert_eq!(&destination[10..20], &[2, 4, 6, -7, -7, 8, 10, 12, -7, -7]);
    }

    #[test]
    fn unpacks_chw_output_to_nhwc() {
        let layout = conv_layout();
        // Channel 0 rows: [1, 2], [3, 4]; channel 1 rows: [5, 6], [7, 8].
        let packed: [i8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut output = [0i8; 8];
        unpack_output(&packed, &mut output, &layout).unwrap();
        assert_eq!(output, [1, 5, 2, 6, 3, 7, 4, 8]);
    }

    #[test]
    fn rejects_wrong_buffer_sizes() {
        let layout = conv_layout();
        let mut destination = [0i8; 20];
        assert!(matches!(
            layout.fill_input(&[0; 11], &mut destination),
            Err(Error::BufferCapacity { .. })
        ));
        let mut output = [0i8; 8];
        assert!(matches!(
            unpack_output(&[0; 7], &mut output, &layout),
            Err(Error::BufferCapacity { .. })
        ));
    }
}
