//! C ABI shared with the Nordic driver, platform layer, and generated model.

use core::ffi::{c_char, c_void};

#[cfg(all(target_pointer_width = "64", not(feature = "force-32-bit-addr")))]
pub type AxonWord = u64;
#[cfg(not(all(target_pointer_width = "64", not(feature = "force-32-bit-addr"))))]
pub type AxonWord = u32;

pub const NRF_AXON_VERSION: u32 = 0x0002_0101;

// Nordic's Cortex-M archives use the AAPCS small-enum ABI. Keep incoming
// values as integers until checked, including values supplied by callbacks.
#[cfg(all(target_arch = "arm", target_os = "none"))]
pub type RawAxonResult = i16;
#[cfg(not(all(target_arch = "arm", target_os = "none")))]
pub type RawAxonResult = core::ffi::c_int;

/// SDK 2.1.1 driver status (nrf_axon_result_e).
#[cfg_attr(all(target_arch = "arm", target_os = "none"), repr(i16))]
#[cfg_attr(not(all(target_arch = "arm", target_os = "none")), repr(i32))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxonResult {
    DriverVersionTooOld = -205,
    TooManyNestedSyncCommands = -204,
    MutexFailed = -203,
    InvalidModel = -202,
    BufferTooSmall = -18,
    InvalidCommandBuffer = -17,
    MissingNullCoefficient = -14,
    NullBuffer = -13,
    InvalidRounding = -12,
    MisalignedBuffer = -7,
    UnsupportedHardware = -6,
    HardwareError = -5,
    InvalidLength = -2,
    Failure = -1,
    Success = 0,
    NotFinished = 1,
    EventPending = 3,
}

impl TryFrom<RawAxonResult> for AxonResult {
    type Error = RawAxonResult;

    fn try_from(raw: RawAxonResult) -> Result<Self, Self::Error> {
        match raw {
            -205 => Ok(Self::DriverVersionTooOld),
            -204 => Ok(Self::TooManyNestedSyncCommands),
            -203 => Ok(Self::MutexFailed),
            -202 => Ok(Self::InvalidModel),
            -18 => Ok(Self::BufferTooSmall),
            -17 => Ok(Self::InvalidCommandBuffer),
            -14 => Ok(Self::MissingNullCoefficient),
            -13 => Ok(Self::NullBuffer),
            -12 => Ok(Self::InvalidRounding),
            -7 => Ok(Self::MisalignedBuffer),
            -6 => Ok(Self::UnsupportedHardware),
            -5 => Ok(Self::HardwareError),
            -2 => Ok(Self::InvalidLength),
            -1 => Ok(Self::Failure),
            0 => Ok(Self::Success),
            1 => Ok(Self::NotFinished),
            3 => Ok(Self::EventPending),
            other => Err(other),
        }
    }
}

/// Supported nrf_axon_syncmode_blocking_e values. The SDK reserves 0 and 4
/// and explicitly disallows the untested deferred mode (3).
#[cfg_attr(all(target_arch = "arm", target_os = "none"), repr(u8))]
#[cfg_attr(not(all(target_arch = "arm", target_os = "none")), repr(u32))]
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SyncMode {
    Polling = 1,
    Event = 2,
}

type CompletionCallback = unsafe extern "C" fn(RawAxonResult, *mut c_void);
type BufferCallback = unsafe extern "C" fn(*mut c_void);

/// C type `nrf_axon_nn_model_layer_dimensions_s`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LayerDimensions {
    pub height: u16,
    pub width: u16,
    pub channel_cnt: u16,
    pub batch_cnt: i16,
    pub byte_width: u8,
}

/// Input tensor address, layout and quantization (C `nrf_axon_nn_compiled_model_input_s`).
#[repr(C)]
pub struct CompiledModelInput {
    pub ptr: *mut i8,
    pub dimensions: LayerDimensions,
    pub quant_mult: u32,
    pub node_id: i16,
    pub stride: u16,
    pub quant_round: u8,
    pub quant_zp: i8,
}

/// Output tensor address, layout and packed offset (C `nrf_axon_compiled_model_output_s`).
#[repr(C)]
pub struct CompiledModelOutput {
    pub ptr: *mut i8,
    pub packed_buffer_offset: u32,
    pub packed_size: u32,
    pub dimensions: LayerDimensions,
    pub dequant_mult: u32,
    pub node_id: i16,
    pub dequant_round: u8,
    pub dequant_zp: i8,
    pub stride: u16,
}

/// C type `nrf_axon_nn_model_persistent_var_s`.
#[repr(C)]
pub struct PersistentVar {
    pub buf_ptr: *mut i8,
    pub buf_size: u32,
    pub initial_value: i32,
    pub byte_width: u8,
}

/// Persistent state buffers and their initialization values in `CompiledModel`.
#[repr(C)]
pub struct PersistentVars {
    pub buf_ptr: *mut i8,
    pub buf_size: u32,
    pub vars: *const PersistentVar,
    pub count: u16,
}

/// C type `nrf_axon_nn_compiled_model_s`.
#[repr(C)]
pub struct CompiledModel {
    pub compiler_version: u32,
    pub model_name: *const c_char,
    pub labels: *const *const c_char,
    pub inputs: *const CompiledModelInput,
    pub input_vector_list: *mut *const i8,
    pub input_cnt: i16,
    pub interlayer_buffer_needed: u32,
    pub psum_buffer_needed: u32,
    pub cmd_buffer_ptr: *const AxonWord,
    pub model_const_ptr: *const c_void,
    pub model_const_size: u32,
    pub cmd_buffer_len: u32,
    pub persistent_vars: PersistentVars,
    pub output_cnt: u16,
    pub outputs: *const CompiledModelOutput,
    pub packed_output_buf: *mut i8,
    pub min_driver_version_required: u32,
    pub is_layer_model: bool,
}

// SAFETY: the linked model tables and command words are immutable after link time.
unsafe impl Sync for CompiledModel {}

#[repr(C)]
#[allow(dead_code)]
pub(crate) struct CommandBufferInfo {
    pub(crate) length: u32,
    pub(crate) cmd_buf_ptr: *const AxonWord,
    pub(crate) cur_segment_offset: u32,
}

#[repr(C)]
#[allow(dead_code)]
pub(crate) struct QueuedCommand {
    pub(crate) cmd_buf_info: *mut CommandBufferInfo,
    pub(crate) callback_context: *mut c_void,
    pub(crate) callback_function: Option<CompletionCallback>,
    pub(crate) copy_input_function: Option<BufferCallback>,
    pub(crate) copy_result_function: Option<BufferCallback>,
    pub(crate) next: *mut QueuedCommand,
}

#[allow(dead_code)]
unsafe extern "C" {
    pub(crate) fn nrf_axon_init_command_buffer_info(
        info: *mut CommandBufferInfo,
        command_buffer: *const AxonWord,
        command_words: u32,
    ) -> RawAxonResult;

    pub(crate) fn nrf_axon_run_cmd_buf_sync(
        info: *mut CommandBufferInfo,
        block_mode: SyncMode,
        keep_reservation: bool,
    ) -> RawAxonResult;

    pub(crate) fn nrf_axon_queue_cmd_buf(command: *mut QueuedCommand) -> RawAxonResult;

    pub(crate) fn nrf_axon_exp_11p12(
        input: *const i32,
        output: *mut i32,
        len: u16,
        block_mode: SyncMode,
        keep_reservation: bool,
    ) -> RawAxonResult;

    pub(crate) fn nrf_axon_axpb_2d_8_16(
        input: *const i8,
        multiplier: i32,
        bias: i32,
        output: *mut i16,
        height: u16,
        width: u16,
        input_is_packed: bool,
        rounding: u8,
        block_mode: SyncMode,
        keep_reservation: bool,
    ) -> RawAxonResult;

    pub(crate) fn nrf_axon_axpb_2d_16_16(
        input: *const i16,
        multiplier: i32,
        bias: i32,
        output: *mut i16,
        height: u16,
        width: u16,
        input_is_packed: bool,
        rounding: u8,
        block_mode: SyncMode,
        keep_reservation: bool,
    ) -> RawAxonResult;
}
