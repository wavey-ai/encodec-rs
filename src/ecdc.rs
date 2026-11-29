use std::io::Cursor;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::{s, Array2, Array3, Array4, ArrayView3};

use crate::arithmetic::{ArithmeticDecoder, ArithmeticEncoder, CdfScratch};
use crate::binary::{
    read_chunk_payload, read_ecdc_header, read_exactly, write_chunk, write_ecdc_header,
};
use crate::ecdc_presets::fixed_context_samples;
use crate::entropy::{
    probability_columns_from_flat_logits, ProbabilityParameters, ProbabilityScratch,
};
use crate::format::{
    ecdc_chunk_layout_for_chunk_count, ecdc_chunk_layout_from_ms, ecdc_lm_frame_length,
    ensure_supported_bitstream_version, entropy_parameters, segment_frame_length, segment_starts,
    validate_metadata, EcdcChunkLayout,
};
pub use crate::format::{
    EcdcMetadata, EntropyParameters, SourceAudioMetadata, ARITHMETIC_TOTAL_RANGE_BITS,
    DEFAULT_FP_SCALE, DEFAULT_MIN_RANGE, FINE_GRID_LM_BITSTREAM_VERSION,
    QUANTIZED_LM_BITSTREAM_VERSION,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::frame_coding::{decode_frame_step, encode_frame_step};
use crate::frame_coding::{
    finish_chunk_payload, pull_conditioned_frame, push_conditioned_frame, FrameCodingScratch,
    SameFrameModel,
};
use crate::metadata::FrameBundleMetadata;

pub trait FrameCodec {
    fn metadata(&self) -> &FrameBundleMetadata;

    fn encode_frame(&mut self, audio: &Array3<f32>) -> Result<(Array3<i64>, Array2<f32>)>;

    fn decode_frame(&mut self, codes: &Array3<i64>, scale: &Array2<f32>) -> Result<Array3<f32>>;
}

pub trait LmCodec {
    fn metadata(&self) -> &FrameBundleMetadata;

    /// The entropy version this runtime writes when it encodes.
    fn bitstream_version(&self) -> u8 {
        QUANTIZED_LM_BITSTREAM_VERSION
    }

    /// Whether this runtime can decode a payload written as `bitstream_version`.
    ///
    /// Decoding follows the payload header, so a runtime that writes one
    /// version can still read every version its LM weights serve.
    fn supports_bitstream_version(&self, bitstream_version: u8) -> bool {
        bitstream_version == self.bitstream_version()
    }

    fn bitstream_lm_hash(&self) -> Option<&str> {
        None
    }

    /// Makes the entropy model of `bitstream_version` the one that
    /// `forward_logits`, `same_frame_term` and `prepared_lm_hash` use.
    ///
    /// Encoders call this with the version they write and decoders with the
    /// version in the payload header, before the first LM step of a chunk.
    fn prepare_bitstream_version(&mut self, bitstream_version: u8) -> Result<()> {
        if bitstream_version != self.bitstream_version() {
            bail!(
                "this LM runtime only provides acv={}, not acv={bitstream_version}",
                self.bitstream_version(),
            );
        }
        Ok(())
    }

    /// Hash of the weights of the prepared entropy model.
    fn prepared_lm_hash(&self) -> Option<&str> {
        self.bitstream_lm_hash()
    }

    /// Returns a shared handle to the prepared quantized LM weights when this
    /// runtime supports chunk-parallel entropy coding across CPU threads.
    #[cfg(not(target_arch = "wasm32"))]
    fn prepared_weights_arc(
        &self,
    ) -> Option<std::sync::Arc<crate::quantized_lm::QuantizedLmWeights>> {
        None
    }

    /// Whether the prepared entropy model conditions each codebook on the
    /// lower codebooks of the same frame.
    fn has_same_frame_term(&self) -> bool {
        false
    }

    /// The values to add to the logits of `codebook`, given the symbols of
    /// the lower codebooks of the frame. Only called when
    /// [`LmCodec::has_same_frame_term`] is true.
    fn same_frame_term(&mut self, codebook: usize, lower_symbols: &[usize]) -> Result<&[f32]> {
        let _ = (codebook, lower_symbols);
        bail!("this LM runtime has no same-frame term")
    }

    fn lm_window_frame_length(&self) -> usize {
        self.metadata().frame_length
    }

    fn initial_states(&self, batch: usize) -> Result<Vec<Array3<f32>>>;

    fn forward_logits(
        &mut self,
        indices: &Array3<i64>,
        offset: i64,
        states: &[Array3<f32>],
    ) -> Result<(Array4<f32>, i64, Vec<Array3<f32>>)>;

    /// Returns cardinality-major logits without requiring an ndarray owner.
    ///
    /// Portable runtimes can return a view of reusable internal storage. The
    /// default implementation copies an owned tensor into caller scratch.
    fn forward_logits_flat<'a>(
        &'a mut self,
        indices: &Array3<i64>,
        offset: i64,
        states: &[Array3<f32>],
        scratch: &'a mut Vec<f32>,
    ) -> Result<(&'a [f32], i64, Vec<Array3<f32>>)> {
        let (logits, next_offset, next_states) = self.forward_logits(indices, offset, states)?;
        let values = logits
            .as_slice_memory_order()
            .ok_or_else(|| anyhow::anyhow!("LM logits are not contiguous"))?;
        scratch.clear();
        scratch.extend_from_slice(values);
        Ok((scratch, next_offset, next_states))
    }
}

/// Two exact entropy-model trajectories backed by one shared weight set.
///
/// The derived symbols are a strict prefix of the primary symbols, but each
/// trajectory retains independent nonlinear state and therefore independent
/// logits and arithmetic output.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) trait PairedLmCodec {
    fn primary_metadata(&self) -> &FrameBundleMetadata;

    fn derived_metadata(&self) -> &FrameBundleMetadata;

    fn primary_lm_hash(&self) -> &str;

    fn derived_lm_hash(&self) -> &str;

    fn bitstream_version(&self) -> u8 {
        QUANTIZED_LM_BITSTREAM_VERSION
    }

    fn lm_window_frame_length(&self) -> usize;

    /// See [`LmCodec::has_same_frame_term`]. The term is the same for both
    /// trajectories, because it depends only on the lower symbols.
    fn has_same_frame_term(&self) -> bool {
        false
    }

    fn same_frame_term(&mut self, codebook: usize, lower_symbols: &[usize]) -> Result<&[f32]> {
        let _ = (codebook, lower_symbols);
        bail!("this paired LM runtime has no same-frame term")
    }

    fn forward_logits_pair<'a>(
        &'a mut self,
        primary_symbols: &[usize],
        derived_symbols: &[usize],
        offset: usize,
    ) -> Result<(&'a [f32], &'a [f32])>;
}

struct LmCodecSameFrame<'a>(&'a mut dyn LmCodec);

impl SameFrameModel for LmCodecSameFrame<'_> {
    fn same_frame_term(&mut self, codebook: usize, lower_symbols: &[usize]) -> Result<&[f32]> {
        self.0.same_frame_term(codebook, lower_symbols)
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct PairedLmCodecSameFrame<'a>(&'a mut dyn PairedLmCodec);

#[cfg(not(target_arch = "wasm32"))]
impl SameFrameModel for PairedLmCodecSameFrame<'_> {
    fn same_frame_term(&mut self, codebook: usize, lower_symbols: &[usize]) -> Result<&[f32]> {
        self.0.same_frame_term(codebook, lower_symbols)
    }
}

impl EcdcMetadata {
    pub fn from_codec(
        codec: &dyn FrameCodec,
        audio_length: usize,
        source: Option<&SourceAudioMetadata>,
        lm_hash: Option<String>,
    ) -> Self {
        Self::from_bundle(codec.metadata(), audio_length, source, lm_hash)
    }
}

#[derive(Debug, Clone)]
pub struct DecodedEcdcAudio {
    pub metadata: EcdcMetadata,
    pub audio: Array3<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcdcDecodeProgressStage {
    Entropy,
    Model,
}

/// Describes the complete decoded model windows in one ECDC payload.
#[derive(Debug, Clone)]
pub struct DecodedEcdcWindowInfo {
    pub metadata: EcdcMetadata,
    pub chunk_layout: EcdcChunkLayout,
    pub context_samples: Option<usize>,
    pub window_count: usize,
}

#[derive(Debug, Clone)]
pub struct EncodedFrameEvidence {
    pub offset_samples: usize,
    pub owned_samples: usize,
    pub model_input: Array3<f32>,
    pub codes: Array3<i64>,
    pub scale: Array2<f32>,
}

#[derive(Debug, Clone)]
pub struct LmChunkEvidence {
    pub payload: Vec<u8>,
    pub entropy: Vec<u8>,
    pub recovered_codes: Array3<i64>,
    pub recovered_scale: Array2<f32>,
}

#[derive(Debug, Clone)]
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct DualEcdcEncodeResult {
    pub primary: Vec<u8>,
    pub derived: Vec<u8>,
}

#[derive(Default)]
struct LmEntropyScratch {
    logits: Vec<f32>,
    probability: ProbabilityScratch,
    cdf: CdfScratch,
    symbols: Vec<usize>,
    frame: FrameCodingScratch,
}

impl LmEntropyScratch {
    fn prepare_symbols(&mut self, codebooks: usize) {
        self.symbols.resize(codebooks, 0);
    }
}

/// Encodes each neural model input and retains the tensors needed for qualification.
///
/// Fixed-context bundles always use their complete model window. A non-fixed
/// bundle can use its actual final input length when `true_variable_tail` is
/// enabled. Variable-length batches contain only inputs with the same length.
pub fn encode_audio_frame_evidence(
    codec: &mut dyn FrameCodec,
    audio: &Array3<f32>,
    frame_batch_size: usize,
    true_variable_tail: bool,
) -> Result<Vec<EncodedFrameEvidence>> {
    let meta = codec.metadata().clone();
    let shape = audio.shape();
    if shape.len() != 3 || shape[0] != 1 || shape[1] != meta.channels {
        bail!(
            "audio must have shape [1, {}, samples], got {:?}",
            meta.channels,
            shape,
        );
    }
    let total_samples = shape[2];
    if total_samples == 0 {
        bail!("audio must contain at least one sample");
    }

    let context = fixed_context_samples(meta.segment_samples, meta.segment_stride)?;
    if true_variable_tail && context.is_some() {
        bail!("true variable tails are not valid for a fixed-context bundle");
    }

    #[derive(Clone, Copy)]
    struct SegmentPlan {
        offset: usize,
        owned_samples: usize,
        model_samples: usize,
    }

    let plans: Vec<_> = segment_starts(total_samples, meta.segment_stride)
        .into_iter()
        .map(|offset| SegmentPlan {
            offset,
            owned_samples: (total_samples - offset).min(meta.segment_stride),
            model_samples: if true_variable_tail {
                (total_samples - offset).min(meta.segment_samples)
            } else {
                meta.segment_samples
            },
        })
        .collect();

    let batch_limit = frame_batch_size.max(1);
    let mut evidence = Vec::with_capacity(plans.len());
    let mut plan_index = 0;
    while plan_index < plans.len() {
        let model_samples = plans[plan_index].model_samples;
        let mut batch_end = plan_index + 1;
        while batch_end < plans.len()
            && batch_end - plan_index < batch_limit
            && plans[batch_end].model_samples == model_samples
        {
            batch_end += 1;
        }
        let batch_plans = &plans[plan_index..batch_end];
        let mut batch = Array3::<f32>::zeros((batch_plans.len(), meta.channels, model_samples));
        let context = context.unwrap_or(0);
        for (batch_index, plan) in batch_plans.iter().enumerate() {
            for channel in 0..meta.channels {
                for model_index in 0..model_samples {
                    let source_index =
                        plan.offset as isize - context as isize + model_index as isize;
                    if source_index >= 0 && (source_index as usize) < total_samples {
                        batch[[batch_index, channel, model_index]] =
                            audio[[0, channel, source_index as usize]];
                    }
                }
            }
        }

        let (batch_codes, batch_scales) = codec.encode_frame(&batch)?;
        let code_shape = batch_codes.shape();
        if code_shape.len() != 3
            || code_shape[0] != batch_plans.len()
            || code_shape[1] != meta.num_codebooks
        {
            bail!(
                "encoded code shape mismatch, expected [{}, {}, frames], got {:?}",
                batch_plans.len(),
                meta.num_codebooks,
                code_shape,
            );
        }
        let expected_frame_length = if true_variable_tail {
            segment_frame_length(model_samples, meta.segment_samples, meta.frame_length)
        } else {
            meta.frame_length
        };
        if code_shape[2] != expected_frame_length {
            bail!(
                "encoded frame length {} does not match expected length {} for {} model samples",
                code_shape[2],
                expected_frame_length,
                model_samples,
            );
        }
        if batch_scales.shape() != [batch_plans.len(), 1] {
            bail!(
                "encoded scale shape mismatch, expected [{}, 1], got {:?}",
                batch_plans.len(),
                batch_scales.shape(),
            );
        }

        for (batch_index, plan) in batch_plans.iter().enumerate() {
            let mut model_input = Array3::<f32>::zeros((1, meta.channels, model_samples));
            let mut codes = Array3::<i64>::zeros((1, meta.num_codebooks, expected_frame_length));
            let mut scale = Array2::<f32>::zeros((1, 1));
            for channel in 0..meta.channels {
                for sample in 0..model_samples {
                    model_input[[0, channel, sample]] = batch[[batch_index, channel, sample]];
                }
            }
            for codebook in 0..meta.num_codebooks {
                for frame in 0..expected_frame_length {
                    codes[[0, codebook, frame]] = batch_codes[[batch_index, codebook, frame]];
                }
            }
            scale[[0, 0]] = batch_scales[[batch_index, 0]];
            evidence.push(EncodedFrameEvidence {
                offset_samples: plan.offset,
                owned_samples: plan.owned_samples,
                model_input,
                codes,
                scale,
            });
        }
        plan_index = batch_end;
    }

    Ok(evidence)
}

pub fn encode_audio_to_ecdc(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    audio: &Array3<f32>,
    source: Option<&SourceAudioMetadata>,
) -> Result<Vec<u8>> {
    collect_ecdc_bytes(|emit| {
        encode_audio_to_ecdc_impl(
            codec,
            lm_codec,
            audio.view(),
            source,
            frame_encode_batch_size(),
            true,
            None,
            emit,
        )
    })
}

pub fn encode_audio_to_ecdc_with_batch_size(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    audio: &Array3<f32>,
    source: Option<&SourceAudioMetadata>,
    frame_batch_size: usize,
) -> Result<Vec<u8>> {
    collect_ecdc_bytes(|emit| {
        encode_audio_to_ecdc_impl(
            codec,
            lm_codec,
            audio.view(),
            source,
            frame_batch_size.max(1),
            true,
            None,
            emit,
        )
    })
}

pub fn encode_audio_to_ecdc_with_options(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    audio: &Array3<f32>,
    source: Option<&SourceAudioMetadata>,
    frame_batch_size: usize,
    chunk_crc: bool,
    chunk_ms: Option<f64>,
) -> Result<Vec<u8>> {
    if !chunk_crc {
        bail!("q8 ECDC always writes CRC-wrapped chunks");
    }
    collect_ecdc_bytes(|emit| {
        encode_audio_to_ecdc_impl(
            codec,
            lm_codec,
            audio.view(),
            source,
            frame_batch_size.max(1),
            chunk_crc,
            chunk_ms,
            emit,
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn encode_audio_to_ecdc_stream_with_options<F>(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    audio: &Array3<f32>,
    source: Option<&SourceAudioMetadata>,
    frame_batch_size: usize,
    chunk_crc: bool,
    chunk_ms: Option<f64>,
    mut on_bytes: F,
) -> Result<()>
where
    F: FnMut(&[u8]) -> Result<()>,
{
    if !chunk_crc {
        bail!("q8 ECDC always writes CRC-wrapped chunks");
    }
    encode_audio_to_ecdc_impl(
        codec,
        lm_codec,
        audio.view(),
        source,
        frame_batch_size.max(1),
        chunk_crc,
        chunk_ms,
        &mut on_bytes,
    )
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn encode_audio_view_to_ecdc_with_options(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    audio: ArrayView3<'_, f32>,
    source: Option<&SourceAudioMetadata>,
    frame_batch_size: usize,
    chunk_crc: bool,
    chunk_ms: Option<f64>,
) -> Result<Vec<u8>> {
    if !chunk_crc {
        bail!("q8 ECDC always writes CRC-wrapped chunks");
    }
    collect_ecdc_bytes(|emit| {
        encode_audio_to_ecdc_impl(
            codec,
            lm_codec,
            audio,
            source,
            frame_batch_size.max(1),
            chunk_crc,
            chunk_ms,
            emit,
        )
    })
}

/// Encodes one neural representation into a primary ECDC stream and a
/// lower-codebook prefix stream. The frame encoder and LM weights are shared;
/// each stream retains an independent LM state and arithmetic coder.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_audio_view_to_dual_ecdc_with_options(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn PairedLmCodec,
    audio: ArrayView3<'_, f32>,
    source: Option<&SourceAudioMetadata>,
    frame_batch_size: usize,
    chunk_crc: bool,
    chunk_ms: Option<f64>,
) -> Result<DualEcdcEncodeResult> {
    if !chunk_crc {
        bail!("q8 ECDC always writes CRC-wrapped chunks");
    }
    let mut primary = Vec::new();
    let mut derived = Vec::new();
    encode_audio_to_dual_ecdc_impl(
        codec,
        lm_codec,
        audio,
        source,
        frame_batch_size.max(1),
        chunk_crc,
        chunk_ms,
        &mut |bytes| {
            primary.extend_from_slice(bytes);
            Ok(())
        },
        &mut |bytes| {
            derived.extend_from_slice(bytes);
            Ok(())
        },
    )?;
    Ok(DualEcdcEncodeResult { primary, derived })
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn encode_audio_view_to_ecdc_stream_with_options<F>(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    audio: ArrayView3<'_, f32>,
    source: Option<&SourceAudioMetadata>,
    frame_batch_size: usize,
    chunk_crc: bool,
    chunk_ms: Option<f64>,
    mut on_bytes: F,
) -> Result<()>
where
    F: FnMut(&[u8]) -> Result<()>,
{
    if !chunk_crc {
        bail!("q8 ECDC always writes CRC-wrapped chunks");
    }
    encode_audio_to_ecdc_impl(
        codec,
        lm_codec,
        audio,
        source,
        frame_batch_size.max(1),
        chunk_crc,
        chunk_ms,
        &mut on_bytes,
    )
}

/// Writes an `acv=2` header. The chunks that follow must come from an LM
/// runtime that writes the same version; use
/// [`encode_ecdc_header_with_bitstream_version`] with
/// `lm_codec.bitstream_version()` when the runtime may write another one.
pub fn encode_ecdc_header_with_options(
    codec: &dyn FrameCodec,
    audio_length: usize,
    source: Option<&SourceAudioMetadata>,
    lm_hash: Option<String>,
    chunk_layout: Option<EcdcChunkLayout>,
) -> Result<Vec<u8>> {
    encode_ecdc_header_with_bitstream_version(
        codec,
        audio_length,
        source,
        lm_hash,
        chunk_layout,
        QUANTIZED_LM_BITSTREAM_VERSION,
    )
}

pub fn encode_ecdc_header_with_bitstream_version(
    codec: &dyn FrameCodec,
    audio_length: usize,
    source: Option<&SourceAudioMetadata>,
    lm_hash: Option<String>,
    chunk_layout: Option<EcdcChunkLayout>,
    bitstream_version: u8,
) -> Result<Vec<u8>> {
    encode_ecdc_header_from_bundle_with_options(
        codec.metadata(),
        audio_length,
        source,
        lm_hash,
        chunk_layout,
        bitstream_version,
    )
}

pub(crate) fn encode_ecdc_header_from_bundle_with_options(
    bundle_meta: &FrameBundleMetadata,
    audio_length: usize,
    source: Option<&SourceAudioMetadata>,
    lm_hash: Option<String>,
    chunk_layout: Option<EcdcChunkLayout>,
    bitstream_version: u8,
) -> Result<Vec<u8>> {
    let mut metadata = EcdcMetadata::from_bundle_with_bitstream_version(
        bundle_meta,
        audio_length,
        source,
        lm_hash,
        bitstream_version,
    )?;
    if let Some(chunk_layout) = chunk_layout {
        metadata.lm_frame_length = Some(segment_frame_length(
            chunk_layout.samples,
            bundle_meta.segment_samples,
            bundle_meta.frame_length,
        ));
    } else if fixed_context_samples(bundle_meta.segment_samples, bundle_meta.segment_stride)?
        .is_some()
    {
        // The fixed model/code window always covers the full bundle
        // frame_length, regardless of how much logical owned audio a
        // chunk carries; segment_frame_length()'s al/segment_samples
        // proportion would otherwise undercount it (e.g. 200 vs 203).
        metadata.lm_frame_length = Some(bundle_meta.frame_length);
    }
    let mut header = Vec::new();
    write_ecdc_header(&mut header, &metadata)?;
    Ok(header)
}

pub fn encode_ecdc_segment_batch_with_options<F>(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    batch: &Array3<f32>,
    frame_lengths: &[usize],
    mut on_bytes: F,
) -> Result<()>
where
    F: FnMut(&[u8]) -> Result<()>,
{
    let mut entropy_scratch = LmEntropyScratch::default();
    encode_ecdc_segment_batch_impl(
        codec,
        lm_codec,
        batch,
        frame_lengths,
        true,
        &mut entropy_scratch,
        &mut on_bytes,
    )
}

pub fn decode_ecdc(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    payload: &[u8],
) -> Result<DecodedEcdcAudio> {
    let mut ignore_progress = |_, _, _| Ok(());
    decode_ecdc_impl(codec, lm_codec, payload, 1, &mut ignore_progress)
}

/// Decodes an ECDC payload and batches compatible neural decoder frames.
///
/// Entropy decoding remains ordered and deterministic. Only model frames with
/// the same encoded length are grouped for `FrameCodec::decode_frame`.
pub fn decode_ecdc_with_batch_size(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    payload: &[u8],
    frame_batch_size: usize,
) -> Result<DecodedEcdcAudio> {
    let mut ignore_progress = |_, _, _| Ok(());
    decode_ecdc_impl(
        codec,
        lm_codec,
        payload,
        frame_batch_size.max(1),
        &mut ignore_progress,
    )
}

pub fn decode_ecdc_with_batch_size_and_progress<F>(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    payload: &[u8],
    frame_batch_size: usize,
    mut on_progress: F,
) -> Result<DecodedEcdcAudio>
where
    F: FnMut(EcdcDecodeProgressStage, usize, usize) -> Result<()>,
{
    decode_ecdc_impl(
        codec,
        lm_codec,
        payload,
        frame_batch_size.max(1),
        &mut on_progress,
    )
}

/// Decodes complete model windows without cropping their context samples.
///
/// The callback receives the window index, logical owned offset, owned sample
/// count, and decoded `[1, channel, sample]` window.
pub fn decode_ecdc_model_windows<F>(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    payload: &[u8],
    on_window: F,
) -> Result<DecodedEcdcWindowInfo>
where
    F: FnMut(&DecodedEcdcWindowInfo, usize, usize, usize, Array3<f32>) -> Result<()>,
{
    let mut ignore_progress = |_, _, _| Ok(());
    let mut on_window = on_window;
    decode_ecdc_model_window_views_impl(
        codec,
        lm_codec,
        payload,
        1,
        |info, window_index, offset, owned_samples, window| {
            on_window(info, window_index, offset, owned_samples, window.to_owned())
        },
        &mut ignore_progress,
    )
}

/// Decodes complete model windows and batches compatible neural frames.
pub fn decode_ecdc_model_windows_with_batch_size<F>(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    payload: &[u8],
    frame_batch_size: usize,
    on_window: F,
) -> Result<DecodedEcdcWindowInfo>
where
    F: FnMut(&DecodedEcdcWindowInfo, usize, usize, usize, Array3<f32>) -> Result<()>,
{
    let mut ignore_progress = |_, _, _| Ok(());
    let mut on_window = on_window;
    decode_ecdc_model_window_views_impl(
        codec,
        lm_codec,
        payload,
        frame_batch_size.max(1),
        |info, window_index, offset, owned_samples, window| {
            on_window(info, window_index, offset, owned_samples, window.to_owned())
        },
        &mut ignore_progress,
    )
}

/// Decodes borrowed model-window views for allocation-free consumers.
///
/// The callback must consume each view before it returns. The view references
/// the current neural decoder batch and does not outlive the callback.
pub(crate) fn decode_ecdc_model_window_views_with_batch_size_and_progress<F>(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    payload: &[u8],
    frame_batch_size: usize,
    on_window: F,
    mut on_progress: impl FnMut(EcdcDecodeProgressStage, usize, usize) -> Result<()>,
) -> Result<DecodedEcdcWindowInfo>
where
    F: for<'a> FnMut(
        &DecodedEcdcWindowInfo,
        usize,
        usize,
        usize,
        ArrayView3<'a, f32>,
    ) -> Result<()>,
{
    decode_ecdc_model_window_views_impl(
        codec,
        lm_codec,
        payload,
        frame_batch_size.max(1),
        on_window,
        &mut on_progress,
    )
}

fn collect_ecdc_bytes<F>(encode: F) -> Result<Vec<u8>>
where
    F: FnOnce(&mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>,
{
    let mut out = Vec::new();
    let mut emit = |bytes: &[u8]| -> Result<()> {
        out.extend_from_slice(bytes);
        Ok(())
    };
    encode(&mut emit)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn encode_audio_to_ecdc_impl(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    audio: ArrayView3<'_, f32>,
    source: Option<&SourceAudioMetadata>,
    frame_batch_size: usize,
    chunk_crc: bool,
    chunk_ms: Option<f64>,
    emit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let profile_enabled = std::env::var_os("ENCODEC_RS_PROFILE").is_some();
    let shape = audio.shape();
    if shape.len() != 3 || shape[0] != 1 {
        bail!(
            "audio must have shape [1, channels, samples], got {:?}",
            shape
        );
    }

    let model_meta = codec.metadata().clone();
    if shape[1] != model_meta.channels {
        bail!(
            "audio channel mismatch, expected {}, got {}",
            model_meta.channels,
            shape[1]
        );
    }

    let bitstream_version = lm_codec.bitstream_version();
    ensure_supported_bitstream_version(bitstream_version)?;

    let chunk_layout = ecdc_chunk_layout_from_ms(&model_meta, chunk_ms)?;
    let lm_hash = lm_codec
        .bitstream_lm_hash()
        .map(str::to_owned)
        .ok_or_else(|| anyhow::anyhow!("q8 LM runtime does not expose an LM hash"))?;
    let header = encode_ecdc_header_with_bitstream_version(
        codec,
        shape[2],
        source,
        Some(lm_hash),
        chunk_ms.map(|_| chunk_layout),
        bitstream_version,
    )?;
    emit(&header)?;

    let fixed_lm_frame_length = chunk_ms.map(|_| {
        segment_frame_length(
            chunk_layout.samples,
            model_meta.segment_samples,
            model_meta.frame_length,
        )
    });
    let segment_offsets = segment_starts(shape[2], chunk_layout.stride);

    #[cfg(not(target_arch = "wasm32"))]
    if segment_offsets.len() > 1 {
        lm_codec.prepare_bitstream_version(bitstream_version)?;
        if let Some(weights_arc) = lm_codec.prepared_weights_arc() {
            let neural_batch = frame_batch_size.max(1);
            let lm_batch = neural_batch.max(lm_parallel_worker_count(segment_offsets.len()).min(8));
            let lm_meta = lm_codec.metadata().clone();
            let parameters = entropy_parameters(&lm_meta, bitstream_version)?;

            struct PendingLmGroup {
                codes: Array3<i64>,
                scales: Array2<f32>,
                frame_lengths: Vec<usize>,
            }

            let encode_neural_group =
                |codec: &mut dyn FrameCodec, offsets: &[usize]| -> Result<PendingLmGroup> {
                    let group_len = offsets.len();
                    let codebooks = model_meta.num_codebooks;
                    let mut all_frame_lengths = Vec::with_capacity(group_len);
                    let mut encoded_frame_length: Option<usize> = None;
                    let mut codes_flat: Vec<i64> = Vec::new();
                    let mut scales_flat: Vec<f32> = Vec::with_capacity(group_len);

                    for sub_offsets in offsets.chunks(neural_batch) {
                        let (frame_lengths, batch) = encode_segment_batch(
                            &audio,
                            &model_meta,
                            sub_offsets,
                            chunk_layout,
                            fixed_lm_frame_length,
                        )?;
                        let frame_started = profile_enabled.then(Instant::now);
                        let (codes_full, scales) = codec.encode_frame(&batch)?;
                        if let Some(frame_started) = frame_started {
                            eprintln!(
                                "encode_segment_batch segments={} frame_encode_ms={:.3}",
                                frame_lengths.len(),
                                (Instant::now() - frame_started).as_secs_f64() * 1000.0,
                            );
                        }
                        validate_encoded_batch(
                            &model_meta,
                            &batch,
                            &frame_lengths,
                            &codes_full,
                            &scales,
                        )?;
                        let step_len = codes_full.shape()[2];
                        match encoded_frame_length {
                            Some(expected) if expected != step_len => {
                                bail!(
                                    "inconsistent encoded frame length within batch: expected {expected}, got {step_len}"
                                );
                            }
                            None => {
                                encoded_frame_length = Some(step_len);
                                codes_flat.reserve(group_len * codebooks * step_len);
                            }
                            _ => {}
                        }
                        if let Some(slice) = codes_full.as_slice() {
                            codes_flat.extend_from_slice(slice);
                        } else {
                            codes_flat.extend(codes_full.iter().copied());
                        }
                        for row in 0..sub_offsets.len() {
                            scales_flat.push(scales[[row, 0]]);
                        }
                        all_frame_lengths.extend_from_slice(&frame_lengths);
                    }

                    let step_len = encoded_frame_length.unwrap_or(model_meta.frame_length);
                    let codes = Array3::from_shape_vec((group_len, codebooks, step_len), codes_flat)
                        .context("failed to assemble neural code group")?;
                    let scales = Array2::from_shape_vec((group_len, 1), scales_flat)
                        .context("failed to assemble neural scale group")?;
                    Ok(PendingLmGroup {
                        codes,
                        scales,
                        frame_lengths: all_frame_lengths,
                    })
                };

            let mut pending: Option<PendingLmGroup> = None;
            for (batch_index, group_offsets) in segment_offsets.chunks(lm_batch).enumerate() {
                let next_group = if let Some(prev) = pending.take() {
                    let (lm_result, neural_result) = std::thread::scope(|scope| {
                        let weights_ref = &weights_arc;
                        let meta_ref = &lm_meta;
                        let lm_handle = scope.spawn(move || {
                            encode_lm_chunks_parallel(
                                weights_ref,
                                meta_ref,
                                &prev.codes,
                                &prev.scales,
                                &prev.frame_lengths,
                                parameters,
                                1.0,
                            )
                        });
                        let neural = encode_neural_group(codec, group_offsets);
                        let lm = lm_handle
                            .join()
                            .map_err(|_| anyhow::anyhow!("parallel LM encode thread panicked"))
                            .and_then(|res| res);
                        (lm, neural)
                    });
                    for payload in lm_result? {
                        let mut encoded_chunk = Vec::new();
                        write_chunk(&mut encoded_chunk, &payload, chunk_crc)?;
                        emit(&encoded_chunk)?;
                    }
                    neural_result?
                } else {
                    encode_neural_group(codec, group_offsets)?
                };
                if profile_enabled {
                    eprintln!(
                        "encode_segment_batch batch={} segments={}",
                        batch_index,
                        next_group.frame_lengths.len(),
                    );
                }
                pending = Some(next_group);
            }

            if let Some(last) = pending {
                let payloads = encode_lm_chunks_parallel(
                    &weights_arc,
                    &lm_meta,
                    &last.codes,
                    &last.scales,
                    &last.frame_lengths,
                    parameters,
                    1.0,
                )?;
                for payload in payloads {
                    let mut encoded_chunk = Vec::new();
                    write_chunk(&mut encoded_chunk, &payload, chunk_crc)?;
                    emit(&encoded_chunk)?;
                }
            }
            return Ok(());
        }
    }

    let mut entropy_scratch = LmEntropyScratch::default();
    for (batch_index, offsets) in segment_offsets.chunks(frame_batch_size.max(1)).enumerate() {
        let (frame_lengths, batch) = encode_segment_batch(
            &audio,
            &model_meta,
            offsets,
            chunk_layout,
            fixed_lm_frame_length,
        )?;
        encode_ecdc_segment_batch_impl(
            codec,
            lm_codec,
            &batch,
            &frame_lengths,
            chunk_crc,
            &mut entropy_scratch,
            emit,
        )?;
        if profile_enabled {
            eprintln!(
                "encode_segment_batch batch={} segments={}",
                batch_index,
                frame_lengths.len(),
            );
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(target_arch = "wasm32"))]
fn encode_audio_to_dual_ecdc_impl(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn PairedLmCodec,
    audio: ArrayView3<'_, f32>,
    source: Option<&SourceAudioMetadata>,
    frame_batch_size: usize,
    chunk_crc: bool,
    chunk_ms: Option<f64>,
    primary_emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    derived_emit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let shape = audio.shape();
    if shape.len() != 3 || shape[0] != 1 {
        bail!(
            "audio must have shape [1, channels, samples], got {:?}",
            shape
        );
    }

    let primary_meta = codec.metadata().clone();
    let derived_meta = lm_codec.derived_metadata().clone();
    validate_dual_encode_metadata(&primary_meta, lm_codec.primary_metadata(), &derived_meta)?;
    if shape[1] != primary_meta.channels {
        bail!(
            "audio channel mismatch, expected {}, got {}",
            primary_meta.channels,
            shape[1]
        );
    }
    let bitstream_version = lm_codec.bitstream_version();
    ensure_supported_bitstream_version(bitstream_version)?;

    let primary_layout = ecdc_chunk_layout_from_ms(&primary_meta, chunk_ms)?;
    let derived_layout = ecdc_chunk_layout_from_ms(&derived_meta, chunk_ms)?;
    if primary_layout.samples != derived_layout.samples
        || primary_layout.stride != derived_layout.stride
    {
        bail!(
            "derived bundle chunk geometry differs from primary: primary={:?}, derived={:?}",
            primary_layout,
            derived_layout,
        );
    }

    let primary_hash = lm_codec.primary_lm_hash().to_owned();
    let derived_hash = lm_codec.derived_lm_hash().to_owned();
    primary_emit(&encode_ecdc_header_from_bundle_with_options(
        &primary_meta,
        shape[2],
        source,
        Some(primary_hash),
        chunk_ms.map(|_| primary_layout),
        bitstream_version,
    )?)?;
    derived_emit(&encode_ecdc_header_from_bundle_with_options(
        &derived_meta,
        shape[2],
        source,
        Some(derived_hash),
        chunk_ms.map(|_| derived_layout),
        bitstream_version,
    )?)?;

    let fixed_lm_frame_length = chunk_ms.map(|_| {
        segment_frame_length(
            primary_layout.samples,
            primary_meta.segment_samples,
            primary_meta.frame_length,
        )
    });
    let segment_offsets = segment_starts(shape[2], primary_layout.stride);
    let mut primary_scratch = LmEntropyScratch::default();
    let mut derived_scratch = LmEntropyScratch::default();
    for offsets in segment_offsets.chunks(frame_batch_size.max(1)) {
        let (frame_lengths, batch) = encode_segment_batch(
            &audio,
            &primary_meta,
            offsets,
            primary_layout,
            fixed_lm_frame_length,
        )?;
        let (codes, scales) = codec.encode_frame(&batch)?;
        validate_encoded_batch(&primary_meta, &batch, &frame_lengths, &codes, &scales)?;

        encode_paired_codes_segment_batch_impl(
            lm_codec,
            &codes,
            &scales,
            &frame_lengths,
            chunk_crc,
            &mut primary_scratch,
            &mut derived_scratch,
            primary_emit,
            derived_emit,
        )?;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_dual_encode_metadata(
    primary: &FrameBundleMetadata,
    primary_lm: &FrameBundleMetadata,
    derived: &FrameBundleMetadata,
) -> Result<()> {
    if primary.model_name != primary_lm.model_name
        || primary.sample_rate != primary_lm.sample_rate
        || primary.channels != primary_lm.channels
        || primary.segment_samples != primary_lm.segment_samples
        || primary.segment_stride != primary_lm.segment_stride
        || primary.normalize != primary_lm.normalize
        || primary.num_codebooks != primary_lm.num_codebooks
        || primary.frame_length != primary_lm.frame_length
        || primary.bits_per_codebook() != primary_lm.bits_per_codebook()
        || primary.lm_cardinality() != primary_lm.lm_cardinality()
    {
        bail!("primary LM metadata is incompatible with the frame encoder bundle");
    }
    if derived.num_codebooks >= primary.num_codebooks {
        bail!(
            "derived stream must use fewer codebooks than primary ({} >= {})",
            derived.num_codebooks,
            primary.num_codebooks,
        );
    }
    if primary.model_name != derived.model_name
        || primary.sample_rate != derived.sample_rate
        || primary.channels != derived.channels
        || primary.segment_samples != derived.segment_samples
        || primary.segment_stride != derived.segment_stride
        || primary.normalize != derived.normalize
        || primary.frame_length != derived.frame_length
        || primary.bits_per_codebook() != derived.bits_per_codebook()
        || primary.lm_cardinality() != derived.lm_cardinality()
    {
        bail!("derived bundle geometry is incompatible with the primary bundle");
    }
    Ok(())
}

fn encode_ecdc_segment_batch_impl(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    batch: &Array3<f32>,
    frame_lengths: &[usize],
    chunk_crc: bool,
    entropy_scratch: &mut LmEntropyScratch,
    emit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let profile_enabled = std::env::var_os("ENCODEC_RS_PROFILE").is_some();
    let model_meta = codec.metadata().clone();
    let batch_shape = batch.shape();
    if batch_shape.len() != 3 {
        bail!("segment batch must have shape [batch, channels, samples]");
    }
    if batch_shape[1] != model_meta.channels {
        bail!(
            "segment batch channel mismatch, expected {}, got {:?}",
            model_meta.channels,
            batch_shape
        );
    }
    if batch_shape[2] == 0 {
        bail!("segment batch sample length must be non-zero");
    }
    if batch_shape[0] != frame_lengths.len() {
        bail!(
            "segment batch size {} does not match frame_lengths {}",
            batch_shape[0],
            frame_lengths.len()
        );
    }

    let frame_started = profile_enabled.then(Instant::now);
    let (codes_full, scales) = codec.encode_frame(batch)?;
    if let Some(frame_started) = frame_started {
        let frame_done = Instant::now();
        eprintln!(
            "encode_segment_batch segments={} frame_encode_ms={:.3}",
            frame_lengths.len(),
            (frame_done - frame_started).as_secs_f64() * 1000.0,
        );
    }

    let code_shape = codes_full.shape();
    if code_shape.len() != 3
        || code_shape[0] != batch_shape[0]
        || code_shape[1] != model_meta.num_codebooks
    {
        bail!(
            "encoded code shape mismatch, expected [batch, {}, frames], got {:?}",
            model_meta.num_codebooks,
            code_shape
        );
    }
    let encoded_frame_length = code_shape[2];
    let parameters = entropy_parameters(lm_codec.metadata(), lm_codec.bitstream_version())?;

    for frame_length in frame_lengths.iter().copied() {
        if frame_length == 0 || frame_length > encoded_frame_length {
            bail!(
                "segment frame length {} is out of range for encoded frame length {}",
                frame_length,
                encoded_frame_length
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        if frame_lengths.len() > 1 {
            lm_codec.prepare_bitstream_version(lm_codec.bitstream_version())?;
            if let Some(weights_arc) = lm_codec.prepared_weights_arc() {
                let meta = lm_codec.metadata().clone();
                let payloads = encode_lm_chunks_parallel(
                    &weights_arc,
                    &meta,
                    &codes_full,
                    &scales,
                    frame_lengths,
                    parameters,
                    1.0,
                )?;
                for payload in payloads {
                    let mut encoded_chunk = Vec::new();
                    write_chunk(&mut encoded_chunk, &payload, chunk_crc)?;
                    emit(&encoded_chunk)?;
                }
                return Ok(());
            }
        }
    }

    for (segment_index, frame_length) in frame_lengths.iter().copied().enumerate() {
        let mut encoded_chunk = Vec::new();
        let payload = encode_lm_chunk_payload_with_scratch(
            lm_codec,
            &codes_full,
            &scales,
            segment_index,
            frame_length,
            parameters,
            1.0,
            entropy_scratch,
        )?;
        write_chunk(&mut encoded_chunk, &payload, chunk_crc)?;
        emit(&encoded_chunk)?;
    }

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_encoded_batch(
    model_meta: &FrameBundleMetadata,
    batch: &Array3<f32>,
    frame_lengths: &[usize],
    codes: &Array3<i64>,
    scales: &Array2<f32>,
) -> Result<()> {
    let batch_size = batch.shape()[0];
    let code_shape = codes.shape();
    if code_shape.len() != 3
        || code_shape[0] != batch_size
        || code_shape[1] != model_meta.num_codebooks
    {
        bail!(
            "encoded code shape mismatch, expected [batch, {}, frames], got {:?}",
            model_meta.num_codebooks,
            code_shape
        );
    }
    if scales.shape() != [batch_size, 1] {
        bail!(
            "encoded scale shape mismatch, expected [{batch_size}, 1], got {:?}",
            scales.shape(),
        );
    }
    let encoded_frame_length = code_shape[2];
    for frame_length in frame_lengths.iter().copied() {
        if frame_length == 0 || frame_length > encoded_frame_length {
            bail!(
                "segment frame length {} is out of range for encoded frame length {}",
                frame_length,
                encoded_frame_length
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(target_arch = "wasm32"))]
fn encode_paired_codes_segment_batch_impl(
    lm_codec: &mut dyn PairedLmCodec,
    codes: &Array3<i64>,
    scales: &Array2<f32>,
    frame_lengths: &[usize],
    chunk_crc: bool,
    primary_scratch: &mut LmEntropyScratch,
    derived_scratch: &mut LmEntropyScratch,
    primary_emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    derived_emit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    for (segment_index, frame_length) in frame_lengths.iter().copied().enumerate() {
        let (primary_payload, derived_payload) = encode_paired_lm_chunk_payloads_with_scratch(
            lm_codec,
            codes,
            scales,
            segment_index,
            frame_length,
            1.0,
            primary_scratch,
            derived_scratch,
        )?;
        let mut primary_chunk = Vec::new();
        write_chunk(&mut primary_chunk, &primary_payload, chunk_crc)?;
        primary_emit(&primary_chunk)?;
        let mut derived_chunk = Vec::new();
        write_chunk(&mut derived_chunk, &derived_payload, chunk_crc)?;
        derived_emit(&derived_chunk)?;
    }

    Ok(())
}

fn decode_ecdc_impl(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    payload: &[u8],
    frame_batch_size: usize,
    on_progress: &mut dyn FnMut(EcdcDecodeProgressStage, usize, usize) -> Result<()>,
) -> Result<DecodedEcdcAudio> {
    let channels = codec.metadata().channels;
    let mut fixed_audio = None;
    let mut windows = Vec::new();
    let info = decode_ecdc_model_window_views_impl(
        codec,
        lm_codec,
        payload,
        frame_batch_size,
        |info, _window_index, offset, owned_samples, window| {
            if let Some(context) = info.context_samples {
                let output = fixed_audio.get_or_insert_with(|| {
                    Array3::<f32>::zeros((1, channels, info.metadata.audio_length))
                });
                copy_owned_segment_view_into(window, context, owned_samples, output, offset)?;
            } else {
                windows.push(window.to_owned());
            }
            Ok(())
        },
        on_progress,
    )?;

    let audio_length = info.metadata.audio_length;
    let stride = info.chunk_layout.stride;
    let audio = if info.context_samples.is_some() {
        fixed_audio.ok_or_else(|| anyhow::anyhow!("fixed-context payload has no model windows"))?
    } else {
        let reconstructed = if windows.len() <= 1 {
            windows
                .into_iter()
                .next()
                .unwrap_or_else(|| Array3::<f32>::zeros((1, channels, 0)))
        } else {
            linear_overlap_add(&windows, stride)
        };
        trim_audio_to_length(reconstructed, channels, audio_length)?
    };

    Ok(DecodedEcdcAudio {
        metadata: info.metadata,
        audio,
    })
}

fn decode_ecdc_model_window_views_impl<F>(
    codec: &mut dyn FrameCodec,
    lm_codec: &mut dyn LmCodec,
    payload: &[u8],
    frame_batch_size: usize,
    mut on_window: F,
    on_progress: &mut dyn FnMut(EcdcDecodeProgressStage, usize, usize) -> Result<()>,
) -> Result<DecodedEcdcWindowInfo>
where
    F: for<'a> FnMut(
        &DecodedEcdcWindowInfo,
        usize,
        usize,
        usize,
        ArrayView3<'a, f32>,
    ) -> Result<()>,
{
    let mut reader = Cursor::new(payload);
    let metadata: EcdcMetadata = read_ecdc_header(&mut reader)?;
    let bundle_meta = codec.metadata().clone();
    validate_metadata(&bundle_meta, &metadata)?;
    let mut raw_chunks = Vec::new();
    while (reader.position() as usize) < payload.len() {
        raw_chunks.push(read_chunk_payload(&mut reader, true)?);
    }

    let chunk_layout =
        ecdc_chunk_layout_for_chunk_count(&bundle_meta, &metadata, raw_chunks.len())?;
    let context = fixed_context_samples(chunk_layout.samples, chunk_layout.stride)?;

    if !lm_codec.supports_bitstream_version(metadata.bitstream_version) {
        bail!(
            "payload requires LM bitstream acv={}, but bundle/runtime provides acv={}",
            metadata.bitstream_version,
            lm_codec.bitstream_version(),
        );
    }
    // The header selects the entropy rules; `validate_metadata` has already
    // checked that its probability scale and minimum range match them.
    let parameters = entropy_parameters(lm_codec.metadata(), metadata.bitstream_version)?;
    lm_codec.prepare_bitstream_version(metadata.bitstream_version)?;
    let Some(expected_hash) = metadata.lm_hash.as_deref() else {
        bail!("q8 LM payload is missing required LM hash");
    };
    let Some(actual_hash) = lm_codec.prepared_lm_hash() else {
        bail!("q8 LM runtime does not expose an LM hash");
    };
    if actual_hash != expected_hash {
        bail!(
            "payload requires q8 LM hash {}, but bundle/runtime provides {}",
            expected_hash,
            actual_hash,
        );
    }

    let starts = segment_starts(metadata.audio_length, chunk_layout.stride);
    if starts.len() != raw_chunks.len() {
        bail!(
            "LM ECDC payload has {} chunks, but metadata implies {} chunks",
            raw_chunks.len(),
            starts.len()
        );
    }
    let info = DecodedEcdcWindowInfo {
        metadata,
        chunk_layout,
        context_samples: context,
        window_count: raw_chunks.len(),
    };

    struct PendingWindow {
        window_index: usize,
        offset: usize,
        owned_len: usize,
        decode_len: usize,
        frame_length: usize,
        codes: Array3<i64>,
        scale: Array2<f32>,
    }

    struct ChunkPlan {
        window_index: usize,
        offset: usize,
        owned_len: usize,
        decode_len: usize,
        frame_length: usize,
        chunk: Vec<u8>,
    }

    let plans: Vec<ChunkPlan> = starts
        .into_iter()
        .zip(raw_chunks)
        .enumerate()
        .map(|(window_index, (offset, chunk))| {
            let owned_len = (info.metadata.audio_length - offset).min(info.chunk_layout.stride);
            let decode_len = if context.is_some() {
                info.chunk_layout.samples
            } else {
                owned_len
            };
            let frame_length = if context.is_some() {
                info.metadata
                    .lm_frame_length
                    .filter(|value| *value > 0)
                    .unwrap_or(bundle_meta.frame_length)
            } else {
                ecdc_lm_frame_length(
                    &info.metadata,
                    owned_len,
                    bundle_meta.segment_samples,
                    bundle_meta.frame_length,
                )
            };
            ChunkPlan {
                window_index,
                offset,
                owned_len,
                decode_len,
                frame_length,
                chunk,
            }
        })
        .collect();

    let lm_tau = info.metadata.lm_tau.unwrap_or(1.0) as f64;
    let mut pending = Vec::with_capacity(plans.len());

    #[cfg(not(target_arch = "wasm32"))]
    let parallel_weights = if plans.len() > 1 {
        lm_codec.prepared_weights_arc()
    } else {
        None
    };

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(weights_arc) = parallel_weights {
        let jobs: Vec<(&[u8], usize)> = plans
            .iter()
            .map(|p| (p.chunk.as_slice(), p.frame_length))
            .collect();
        let decoded_chunks =
            decode_lm_chunks_parallel(&weights_arc, &bundle_meta, &jobs, parameters, lm_tau)?;
        for (plan, (codes, scale)) in plans.into_iter().zip(decoded_chunks) {
            pending.push(PendingWindow {
                window_index: plan.window_index,
                offset: plan.offset,
                owned_len: plan.owned_len,
                decode_len: plan.decode_len,
                frame_length: plan.frame_length,
                codes,
                scale,
            });
            on_progress(
                EcdcDecodeProgressStage::Entropy,
                plan.window_index + 1,
                info.window_count,
            )?;
        }
    } else {
        let mut entropy_scratch = LmEntropyScratch::default();
        for plan in plans {
            let (codes, scale) = decode_lm_chunk_codes_with_scratch(
                lm_codec,
                &bundle_meta,
                &plan.chunk,
                plan.frame_length,
                parameters,
                lm_tau,
                &mut entropy_scratch,
            )?;
            pending.push(PendingWindow {
                window_index: plan.window_index,
                offset: plan.offset,
                owned_len: plan.owned_len,
                decode_len: plan.decode_len,
                frame_length: plan.frame_length,
                codes,
                scale,
            });
            on_progress(
                EcdcDecodeProgressStage::Entropy,
                plan.window_index + 1,
                info.window_count,
            )?;
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        let mut entropy_scratch = LmEntropyScratch::default();
        for plan in plans {
            let (codes, scale) = decode_lm_chunk_codes_with_scratch(
                lm_codec,
                &bundle_meta,
                &plan.chunk,
                plan.frame_length,
                parameters,
                lm_tau,
                &mut entropy_scratch,
            )?;
            pending.push(PendingWindow {
                window_index: plan.window_index,
                offset: plan.offset,
                owned_len: plan.owned_len,
                decode_len: plan.decode_len,
                frame_length: plan.frame_length,
                codes,
                scale,
            });
            on_progress(
                EcdcDecodeProgressStage::Entropy,
                plan.window_index + 1,
                info.window_count,
            )?;
        }
    }

    let batch_limit = frame_batch_size.max(1);
    let mut batch_start = 0_usize;
    while batch_start < pending.len() {
        let frame_length = pending[batch_start].frame_length;
        let mut batch_end = batch_start + 1;
        while batch_end < pending.len()
            && batch_end - batch_start < batch_limit
            && pending[batch_end].frame_length == frame_length
        {
            batch_end += 1;
        }

        let batch_len = batch_end - batch_start;
        let mut codes = Array3::<i64>::zeros((batch_len, bundle_meta.num_codebooks, frame_length));
        let mut scales = Array2::<f32>::zeros((batch_len, 1));
        for (batch_index, window) in pending[batch_start..batch_end].iter().enumerate() {
            for codebook in 0..bundle_meta.num_codebooks {
                for frame in 0..frame_length {
                    codes[[batch_index, codebook, frame]] = window.codes[[0, codebook, frame]];
                }
            }
            scales[[batch_index, 0]] = window.scale[[0, 0]];
        }

        let decoded = decode_code_batch(codec, &codes, &scales)?;
        let decoded_shape = decoded.shape();
        if decoded_shape.len() != 3 || decoded_shape[0] != batch_len {
            bail!(
                "decoded audio shape mismatch, expected batch {}, got {:?}",
                batch_len,
                decoded_shape,
            );
        }
        let channels = decoded_shape[1];
        for (batch_index, window) in pending[batch_start..batch_end].iter().enumerate() {
            if decoded_shape[2] < window.decode_len {
                bail!(
                    "decoded audio shape {:?} cannot satisfy requested length {}",
                    decoded_shape,
                    window.decode_len,
                );
            }
            let frame = decoded.slice(s![
                batch_index..batch_index + 1,
                ..channels,
                ..window.decode_len
            ]);
            on_window(
                &info,
                window.window_index,
                window.offset,
                window.owned_len,
                frame,
            )?;
            on_progress(
                EcdcDecodeProgressStage::Model,
                window.window_index + 1,
                info.window_count,
            )?;
        }
        batch_start = batch_end;
    }
    Ok(info)
}

#[cfg(not(target_arch = "wasm32"))]
fn lm_parallel_worker_count(jobs: usize) -> usize {
    if jobs <= 1 {
        return 1;
    }
    if let Ok(value) = std::env::var("ENCODEC_RS_LM_THREADS")
        .or_else(|_| std::env::var("ENCODEC_RS_THREADS"))
    {
        if let Ok(parsed) = value.parse::<usize>() {
            return parsed.clamp(1, jobs);
        }
    }
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(jobs)
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn encode_lm_chunks_parallel(
    weights: &std::sync::Arc<crate::quantized_lm::QuantizedLmWeights>,
    meta: &FrameBundleMetadata,
    codes: &Array3<i64>,
    scales: &Array2<f32>,
    frame_lengths: &[usize],
    parameters: EntropyParameters,
    lm_tau: f64,
) -> Result<Vec<Vec<u8>>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    let count = frame_lengths.len();
    let workers = lm_parallel_worker_count(count);
    let next_job = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<Vec<u8>>>>> =
        Mutex::new((0..count).map(|_| None).collect());

    let probability = ProbabilityParameters {
        tau: lm_tau,
        logit_step: parameters.logit_step,
        fp_scale: parameters.fp_scale,
    };
    let cardinality = meta.lm_cardinality();
    let codebooks = meta.num_codebooks;
    let lm_window_frame_length = weights.frame_length.max(1);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut lm = crate::quantized_lm::QuantizedLm::from_arc(std::sync::Arc::clone(
                    weights,
                ));
                let mut state = lm.initial_state();
                let mut probability_scratch = ProbabilityScratch::default();
                let mut cdf_scratch = CdfScratch::default();
                let mut frame_scratch = FrameCodingScratch::default();
                let mut input_symbols = vec![0_usize; codebooks];
                let mut symbols = vec![0_usize; codebooks];

                loop {
                    let index = next_job.fetch_add(1, Ordering::Relaxed);
                    if index >= count {
                        break;
                    }
                    let frame_length = frame_lengths[index];
                    let outcome = (|| -> Result<Vec<u8>> {
                        if frame_length > lm_window_frame_length {
                            bail!(
                                "chunk frame length {frame_length} exceeds LM positional capacity {lm_window_frame_length}"
                            );
                        }
                        lm.reset_state(&mut state);
                        input_symbols.fill(0);
                        let mut payload = Vec::new();
                        if meta.normalize {
                            payload.extend_from_slice(&scales[[index, 0]].to_be_bytes());
                        }
                        let mut encoder = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
                        for t in 0..frame_length {
                            for codebook in 0..codebooks {
                                let value = codes[[index, codebook, t]];
                                if value < 0 {
                                    bail!("code symbol must be non-negative, got {value}");
                                }
                                symbols[codebook] = value as usize;
                            }
                            encode_frame_step(
                                &mut lm,
                                &mut state,
                                &input_symbols,
                                &symbols,
                                cardinality,
                                probability,
                                parameters.min_range,
                                &mut encoder,
                                &mut frame_scratch,
                                &mut probability_scratch,
                                &mut cdf_scratch,
                            )?;
                            for (dst, symbol) in input_symbols.iter_mut().zip(symbols.iter().copied()) {
                                *dst = symbol + 1;
                            }
                        }
                        finish_chunk_payload(&mut encoder, parameters.ending, &mut payload);
                        Ok(payload)
                    })();
                    results.lock().expect("parallel encode lock")[index] = Some(outcome);
                }
            });
        }
    });

    let mut out = Vec::with_capacity(count);
    for slot in results.into_inner().expect("parallel encode lock") {
        out.push(slot.expect("chunk encoded")?);
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_lm_chunks_parallel(
    weights: &std::sync::Arc<crate::quantized_lm::QuantizedLmWeights>,
    meta: &FrameBundleMetadata,
    jobs: &[(&[u8], usize)],
    parameters: EntropyParameters,
    lm_tau: f64,
) -> Result<Vec<(Array3<i64>, Array2<f32>)>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    let count = jobs.len();
    let workers = lm_parallel_worker_count(count);
    let next_job = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<(Array3<i64>, Array2<f32>)>>>> =
        Mutex::new((0..count).map(|_| None).collect());

    let probability = ProbabilityParameters {
        tau: lm_tau,
        logit_step: parameters.logit_step,
        fp_scale: parameters.fp_scale,
    };
    let cardinality = meta.lm_cardinality();
    let codebooks = meta.num_codebooks;
    let lm_window_frame_length = weights.frame_length.max(1);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut lm = crate::quantized_lm::QuantizedLm::from_arc(std::sync::Arc::clone(
                    weights,
                ));
                let mut state = lm.initial_state();
                let mut probability_scratch = ProbabilityScratch::default();
                let mut cdf_scratch = CdfScratch::default();
                let mut frame_scratch = FrameCodingScratch::default();
                let mut input_symbols = vec![0_usize; codebooks];
                let mut symbols = vec![0_usize; codebooks];

                loop {
                    let index = next_job.fetch_add(1, Ordering::Relaxed);
                    if index >= count {
                        break;
                    }
                    let (chunk_payload, frame_length) = jobs[index];
                    let outcome = (|| -> Result<(Array3<i64>, Array2<f32>)> {
                        if frame_length > lm_window_frame_length {
                            bail!(
                                "chunk frame length {frame_length} exceeds LM positional capacity {lm_window_frame_length}"
                            );
                        }
                        lm.reset_state(&mut state);
                        input_symbols.fill(0);
                        let mut cursor = Cursor::new(chunk_payload);
                        let scale_value = if meta.normalize {
                            let bytes = read_exactly(&mut cursor, 4)?;
                            f32::from_be_bytes(bytes.try_into().expect("slice length"))
                        } else {
                            1.0_f32
                        };
                        let remaining = chunk_payload
                            .len()
                            .saturating_sub(cursor.position() as usize);
                        let encoded = read_exactly(&mut cursor, remaining)?;
                        let mut decoder = ArithmeticDecoder::new_with_ending(
                            encoded,
                            ARITHMETIC_TOTAL_RANGE_BITS,
                            parameters.ending,
                        )?;
                        let mut codes = Array3::<i64>::zeros((1, codebooks, frame_length));
                        for t in 0..frame_length {
                            decode_frame_step(
                                &mut lm,
                                &mut state,
                                &input_symbols,
                                cardinality,
                                probability,
                                parameters.min_range,
                                &mut decoder,
                                &mut frame_scratch,
                                &mut probability_scratch,
                                &mut cdf_scratch,
                                &mut symbols,
                            )?;
                            for codebook in 0..codebooks {
                                let symbol = symbols[codebook];
                                codes[[0, codebook, t]] = symbol as i64;
                                input_symbols[codebook] = symbol + 1;
                            }
                        }
                        let mut scale = Array2::<f32>::zeros((1, 1));
                        scale[[0, 0]] = scale_value;
                        Ok((codes, scale))
                    })();
                    results.lock().expect("parallel decode lock")[index] = Some(outcome);
                }
            });
        }
    });

    let mut out = Vec::with_capacity(count);
    for slot in results.into_inner().expect("parallel decode lock") {
        out.push(slot.expect("chunk decoded")?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_chunk_payload(
    lm_codec: &mut dyn LmCodec,
    codes: &Array3<i64>,
    scales: &Array2<f32>,
    batch_index: usize,
    frame_length: usize,
    parameters: EntropyParameters,
    lm_tau: f64,
) -> Result<Vec<u8>> {
    let mut scratch = LmEntropyScratch::default();
    encode_lm_chunk_payload_with_scratch(
        lm_codec,
        codes,
        scales,
        batch_index,
        frame_length,
        parameters,
        lm_tau,
        &mut scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_lm_chunk_payload_with_scratch(
    lm_codec: &mut dyn LmCodec,
    codes: &Array3<i64>,
    scales: &Array2<f32>,
    batch_index: usize,
    frame_length: usize,
    parameters: EntropyParameters,
    lm_tau: f64,
    entropy_scratch: &mut LmEntropyScratch,
) -> Result<Vec<u8>> {
    let profile_enabled = std::env::var_os("ENCODEC_RS_PROFILE").is_some();
    let started = profile_enabled.then(Instant::now);
    let EntropyParameters {
        logit_step,
        fp_scale,
        min_range,
        ending,
    } = parameters;
    // An encoder always writes the runtime's own version; a decode in
    // between may have prepared another one.
    lm_codec.prepare_bitstream_version(lm_codec.bitstream_version())?;
    let meta = lm_codec.metadata().clone();
    let mut payload = Vec::new();
    if meta.normalize {
        payload.extend_from_slice(&scales[[batch_index, 0]].to_be_bytes());
    }
    let mut encoder = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
    let mut states = lm_codec.initial_states(1)?;
    let mut offset = 0_i64;
    let mut input = Array3::<i64>::zeros((1, meta.num_codebooks, 1));
    entropy_scratch.prepare_symbols(meta.num_codebooks);
    let lm_window_frame_length = lm_codec.lm_window_frame_length().max(1);
    if frame_length > lm_window_frame_length {
        bail!(
            "chunk frame length {} exceeds LM positional capacity {}",
            frame_length,
            lm_window_frame_length,
        );
    }
    let mut lm_elapsed = 0.0_f64;
    let mut pdf_elapsed = 0.0_f64;
    let mut arithmetic_elapsed = 0.0_f64;
    let same_frame = lm_codec.has_same_frame_term();
    let probability = ProbabilityParameters {
        tau: lm_tau,
        logit_step,
        fp_scale,
    };

    for t in 0..frame_length {
        let lm_started = profile_enabled.then(Instant::now);
        let (logits, next_offset, next_states) =
            lm_codec.forward_logits_flat(&input, offset, &states, &mut entropy_scratch.logits)?;
        if let Some(lm_started) = lm_started {
            lm_elapsed += lm_started.elapsed().as_secs_f64() * 1000.0;
        }

        if same_frame {
            // Each codebook is priced after the ones below it, so pricing
            // and coding alternate; the time is reported as arithmetic.
            entropy_scratch.frame.hold(logits);
            for codebook in 0..meta.num_codebooks {
                let value = codes[[batch_index, codebook, t]];
                if value < 0 {
                    bail!("code symbol must be non-negative, got {value}");
                }
                entropy_scratch.symbols[codebook] = value as usize;
                input[[0, codebook, 0]] = value + 1;
            }
            let arithmetic_started = profile_enabled.then(Instant::now);
            push_conditioned_frame(
                &mut LmCodecSameFrame(&mut *lm_codec),
                &mut entropy_scratch.frame,
                meta.lm_cardinality(),
                &entropy_scratch.symbols,
                probability,
                min_range,
                &mut encoder,
                &mut entropy_scratch.probability,
                &mut entropy_scratch.cdf,
            )?;
            if let Some(arithmetic_started) = arithmetic_started {
                arithmetic_elapsed += arithmetic_started.elapsed().as_secs_f64() * 1000.0;
            }
            states = next_states;
            offset = next_offset;
            continue;
        }

        let pdf_started = profile_enabled.then(Instant::now);
        let pdf = probability_columns_from_flat_logits(
            logits,
            meta.lm_cardinality(),
            meta.num_codebooks,
            1,
            probability,
            &mut entropy_scratch.probability,
        )?;
        if let Some(pdf_started) = pdf_started {
            pdf_elapsed += pdf_started.elapsed().as_secs_f64() * 1000.0;
        }

        for codebook in 0..meta.num_codebooks {
            let value = codes[[batch_index, codebook, t]];
            if value < 0 {
                bail!("code symbol must be non-negative, got {value}");
            }
            entropy_scratch.symbols[codebook] = value as usize;
            input[[0, codebook, 0]] = value + 1;
        }

        let arithmetic_started = profile_enabled.then(Instant::now);
        encoder.push_valid_pdf_symbols_with_scratch(
            pdf,
            meta.lm_cardinality(),
            meta.num_codebooks,
            &entropy_scratch.symbols,
            fp_scale,
            min_range,
            &mut entropy_scratch.cdf,
        )?;
        if let Some(arithmetic_started) = arithmetic_started {
            arithmetic_elapsed += arithmetic_started.elapsed().as_secs_f64() * 1000.0;
        }

        states = next_states;
        offset = next_offset;
    }

    finish_chunk_payload(&mut encoder, ending, &mut payload);
    if let Some(started) = started {
        let done = Instant::now();
        eprintln!(
            "encode_lm_chunk_payload frame_length={} lm_ms={:.3} pdf_ms={:.3} arithmetic_ms={:.3} total_ms={:.3}",
            frame_length,
            lm_elapsed,
            pdf_elapsed,
            arithmetic_elapsed,
            (done - started).as_secs_f64() * 1000.0,
        );
    }
    Ok(payload)
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(target_arch = "wasm32"))]
fn encode_paired_lm_chunk_payloads_with_scratch(
    lm_codec: &mut dyn PairedLmCodec,
    codes: &Array3<i64>,
    scales: &Array2<f32>,
    batch_index: usize,
    frame_length: usize,
    lm_tau: f64,
    primary_scratch: &mut LmEntropyScratch,
    derived_scratch: &mut LmEntropyScratch,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let primary_meta = lm_codec.primary_metadata().clone();
    let derived_meta = lm_codec.derived_metadata().clone();
    let bitstream_version = lm_codec.bitstream_version();
    let primary_parameters = entropy_parameters(&primary_meta, bitstream_version)?;
    let derived_parameters = entropy_parameters(&derived_meta, bitstream_version)?;
    let mut primary_payload = Vec::new();
    let mut derived_payload = Vec::new();
    if primary_meta.normalize {
        let scale = scales[[batch_index, 0]].to_be_bytes();
        primary_payload.extend_from_slice(&scale);
        derived_payload.extend_from_slice(&scale);
    }
    let mut primary_encoder = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
    let mut derived_encoder = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
    let mut primary_input = vec![0_usize; primary_meta.num_codebooks];
    let mut derived_input = vec![0_usize; derived_meta.num_codebooks];
    primary_scratch.prepare_symbols(primary_meta.num_codebooks);
    derived_scratch.prepare_symbols(derived_meta.num_codebooks);
    let lm_window_frame_length = lm_codec.lm_window_frame_length().max(1);
    if frame_length > lm_window_frame_length {
        bail!(
            "chunk frame length {} exceeds paired LM positional capacity {}",
            frame_length,
            lm_window_frame_length,
        );
    }

    let same_frame = lm_codec.has_same_frame_term();

    for timestep in 0..frame_length {
        let (primary_logits, derived_logits) =
            lm_codec.forward_logits_pair(&primary_input, &derived_input, timestep)?;
        if same_frame {
            primary_scratch.frame.hold(primary_logits);
            derived_scratch.frame.hold(derived_logits);
            for codebook in 0..primary_meta.num_codebooks {
                let value = codes[[batch_index, codebook, timestep]];
                if value < 0 {
                    bail!("code symbol must be non-negative, got {value}");
                }
                primary_scratch.symbols[codebook] = value as usize;
                primary_input[codebook] = value as usize + 1;
                if codebook < derived_meta.num_codebooks {
                    derived_scratch.symbols[codebook] = value as usize;
                    derived_input[codebook] = value as usize + 1;
                }
            }
            for (meta, parameters, scratch, encoder) in [
                (
                    &primary_meta,
                    primary_parameters,
                    &mut *primary_scratch,
                    &mut primary_encoder,
                ),
                (
                    &derived_meta,
                    derived_parameters,
                    &mut *derived_scratch,
                    &mut derived_encoder,
                ),
            ] {
                push_conditioned_frame(
                    &mut PairedLmCodecSameFrame(&mut *lm_codec),
                    &mut scratch.frame,
                    meta.lm_cardinality(),
                    &scratch.symbols,
                    ProbabilityParameters {
                        tau: lm_tau,
                        logit_step: parameters.logit_step,
                        fp_scale: parameters.fp_scale,
                    },
                    parameters.min_range,
                    encoder,
                    &mut scratch.probability,
                    &mut scratch.cdf,
                )?;
            }
            continue;
        }
        let primary_pdf = probability_columns_from_flat_logits(
            primary_logits,
            primary_meta.lm_cardinality(),
            primary_meta.num_codebooks,
            1,
            ProbabilityParameters {
                tau: lm_tau,
                logit_step: primary_parameters.logit_step,
                fp_scale: primary_parameters.fp_scale,
            },
            &mut primary_scratch.probability,
        )?;
        let derived_pdf = probability_columns_from_flat_logits(
            derived_logits,
            derived_meta.lm_cardinality(),
            derived_meta.num_codebooks,
            1,
            ProbabilityParameters {
                tau: lm_tau,
                logit_step: derived_parameters.logit_step,
                fp_scale: derived_parameters.fp_scale,
            },
            &mut derived_scratch.probability,
        )?;

        for codebook in 0..primary_meta.num_codebooks {
            let value = codes[[batch_index, codebook, timestep]];
            if value < 0 {
                bail!("code symbol must be non-negative, got {value}");
            }
            primary_scratch.symbols[codebook] = value as usize;
            primary_input[codebook] = value as usize + 1;
            if codebook < derived_meta.num_codebooks {
                derived_scratch.symbols[codebook] = value as usize;
                derived_input[codebook] = value as usize + 1;
            }
        }

        primary_encoder.push_valid_pdf_symbols_with_scratch(
            primary_pdf,
            primary_meta.lm_cardinality(),
            primary_meta.num_codebooks,
            &primary_scratch.symbols,
            primary_parameters.fp_scale,
            primary_parameters.min_range,
            &mut primary_scratch.cdf,
        )?;
        derived_encoder.push_valid_pdf_symbols_with_scratch(
            derived_pdf,
            derived_meta.lm_cardinality(),
            derived_meta.num_codebooks,
            &derived_scratch.symbols,
            derived_parameters.fp_scale,
            derived_parameters.min_range,
            &mut derived_scratch.cdf,
        )?;
    }

    finish_chunk_payload(
        &mut primary_encoder,
        primary_parameters.ending,
        &mut primary_payload,
    );
    finish_chunk_payload(
        &mut derived_encoder,
        derived_parameters.ending,
        &mut derived_payload,
    );
    Ok((primary_payload, derived_payload))
}

/// Encodes and decodes one LM chunk without container framing.
///
/// This interface exists for qualification. The returned entropy bytes exclude
/// the optional four-byte normalization scale at the start of the payload.
pub fn encode_lm_chunk_evidence(
    lm_codec: &mut dyn LmCodec,
    codes: &Array3<i64>,
    scale: &Array2<f32>,
) -> Result<LmChunkEvidence> {
    let shape = codes.shape();
    if shape.len() != 3 || shape[0] != 1 {
        bail!(
            "qualification codes must have shape [1, codebooks, frames], got {:?}",
            shape,
        );
    }
    let frame_length = shape[2];
    if frame_length == 0 {
        bail!("qualification codes must contain at least one frame");
    }
    let meta = lm_codec.metadata().clone();
    if shape[1] != meta.num_codebooks {
        bail!(
            "qualification codebook count {} does not match LM count {}",
            shape[1],
            meta.num_codebooks,
        );
    }
    if scale.shape() != [1, 1] {
        bail!(
            "qualification scale must have shape [1, 1], got {:?}",
            scale.shape(),
        );
    }

    let parameters = entropy_parameters(&meta, lm_codec.bitstream_version())?;
    let payload =
        encode_lm_chunk_payload(lm_codec, codes, scale, 0, frame_length, parameters, 1.0)?;
    let entropy_offset = if meta.normalize { 4 } else { 0 };
    if payload.len() < entropy_offset {
        bail!("LM payload is shorter than its normalization scale");
    }
    let entropy = payload[entropy_offset..].to_vec();
    let (recovered_codes, recovered_scale) =
        decode_lm_chunk_codes(lm_codec, &meta, &payload, frame_length, parameters, 1.0)?;
    if recovered_codes != *codes {
        bail!("LM qualification round trip changed one or more code symbols");
    }
    if meta.normalize && recovered_scale[[0, 0]].to_bits() != scale[[0, 0]].to_bits() {
        bail!("LM qualification round trip changed the normalization scale bits");
    }

    Ok(LmChunkEvidence {
        payload,
        entropy,
        recovered_codes,
        recovered_scale,
    })
}

fn decode_lm_chunk_codes(
    lm_codec: &mut dyn LmCodec,
    model_meta: &FrameBundleMetadata,
    payload: &[u8],
    frame_length: usize,
    parameters: EntropyParameters,
    lm_tau: f64,
) -> Result<(Array3<i64>, Array2<f32>)> {
    let mut scratch = LmEntropyScratch::default();
    decode_lm_chunk_codes_with_scratch(
        lm_codec,
        model_meta,
        payload,
        frame_length,
        parameters,
        lm_tau,
        &mut scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_lm_chunk_codes_with_scratch(
    lm_codec: &mut dyn LmCodec,
    model_meta: &FrameBundleMetadata,
    payload: &[u8],
    frame_length: usize,
    parameters: EntropyParameters,
    lm_tau: f64,
    entropy_scratch: &mut LmEntropyScratch,
) -> Result<(Array3<i64>, Array2<f32>)> {
    let profile_enabled = std::env::var_os("ENCODEC_RS_PROFILE").is_some();
    let EntropyParameters {
        logit_step: lm_logit_step,
        fp_scale,
        min_range,
        ending,
    } = parameters;
    let mut cursor = Cursor::new(payload);
    let scale = if model_meta.normalize {
        let bytes = read_exactly(&mut cursor, 4)?;
        Array2::from_shape_vec(
            (1, 1),
            vec![f32::from_be_bytes(bytes.try_into().expect("slice length"))],
        )
        .expect("shape")
    } else {
        Array2::from_shape_vec((1, 1), vec![1.0_f32]).expect("shape")
    };
    let remaining = payload.len().saturating_sub(cursor.position() as usize);
    let encoded = read_exactly(&mut cursor, remaining)?;
    let mut decoder =
        ArithmeticDecoder::new_with_ending(encoded, ARITHMETIC_TOTAL_RANGE_BITS, ending)?;
    let mut codes = Array3::<i64>::zeros((1, model_meta.num_codebooks, frame_length));
    let mut states = lm_codec.initial_states(1)?;
    let mut offset = 0_i64;
    let mut input = Array3::<i64>::zeros((1, model_meta.num_codebooks, 1));
    entropy_scratch.prepare_symbols(model_meta.num_codebooks);
    let lm_cardinality = lm_codec.metadata().lm_cardinality();
    let lm_window_frame_length = lm_codec.lm_window_frame_length().max(1);
    if frame_length > lm_window_frame_length {
        bail!(
            "chunk frame length {} exceeds LM positional capacity {}",
            frame_length,
            lm_window_frame_length,
        );
    }
    let mut lm_elapsed = 0.0_f64;
    let mut pdf_elapsed = 0.0_f64;
    let mut arithmetic_elapsed = 0.0_f64;
    let same_frame = lm_codec.has_same_frame_term();
    let probability = ProbabilityParameters {
        tau: lm_tau,
        logit_step: lm_logit_step,
        fp_scale,
    };

    for t in 0..frame_length {
        let lm_started = profile_enabled.then(Instant::now);
        let (logits, next_offset, next_states) =
            lm_codec.forward_logits_flat(&input, offset, &states, &mut entropy_scratch.logits)?;
        if let Some(lm_started) = lm_started {
            lm_elapsed += lm_started.elapsed().as_secs_f64() * 1000.0;
        }

        if same_frame {
            entropy_scratch.frame.hold(logits);
            let arithmetic_started = profile_enabled.then(Instant::now);
            pull_conditioned_frame(
                &mut LmCodecSameFrame(&mut *lm_codec),
                &mut entropy_scratch.frame,
                lm_cardinality,
                probability,
                min_range,
                &mut decoder,
                &mut entropy_scratch.probability,
                &mut entropy_scratch.cdf,
                &mut entropy_scratch.symbols,
            )?;
            if let Some(arithmetic_started) = arithmetic_started {
                arithmetic_elapsed += arithmetic_started.elapsed().as_secs_f64() * 1000.0;
            }
        } else {
            let pdf_started = profile_enabled.then(Instant::now);
            let pdf = probability_columns_from_flat_logits(
                logits,
                lm_cardinality,
                model_meta.num_codebooks,
                1,
                probability,
                &mut entropy_scratch.probability,
            )?;
            if let Some(pdf_started) = pdf_started {
                pdf_elapsed += pdf_started.elapsed().as_secs_f64() * 1000.0;
            }

            let arithmetic_started = profile_enabled.then(Instant::now);
            decoder.pull_valid_pdf_symbols_into_with_scratch(
                pdf,
                lm_cardinality,
                model_meta.num_codebooks,
                fp_scale,
                min_range,
                &mut entropy_scratch.cdf,
                &mut entropy_scratch.symbols,
            )?;
            if let Some(arithmetic_started) = arithmetic_started {
                arithmetic_elapsed += arithmetic_started.elapsed().as_secs_f64() * 1000.0;
            }
        }

        for codebook in 0..model_meta.num_codebooks {
            let value = entropy_scratch.symbols[codebook] as i64;
            codes[[0, codebook, t]] = value;
            input[[0, codebook, 0]] = value + 1;
        }
        states = next_states;
        offset = next_offset;
    }

    if std::env::var_os("ENCODEC_RS_PROFILE").is_some() {
        eprintln!(
            "decode_lm_chunk_codes frame_length={} lm_ms={:.3} pdf_ms={:.3} arithmetic_ms={:.3}",
            frame_length, lm_elapsed, pdf_elapsed, arithmetic_elapsed,
        );
    }
    Ok((codes, scale))
}

fn decode_code_batch(
    codec: &mut dyn FrameCodec,
    codes: &Array3<i64>,
    scale: &Array2<f32>,
) -> Result<Array3<f32>> {
    let profile_enabled = std::env::var_os("ENCODEC_RS_PROFILE").is_some();
    let frame_started = profile_enabled.then(Instant::now);
    let decoded = codec.decode_frame(codes, scale)?;
    if let Some(frame_started) = frame_started {
        eprintln!(
            "decode_code_batch batch={} frame_decode_ms={:.3}",
            codes.shape()[0],
            frame_started.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok(decoded)
}

fn encode_segment_batch(
    audio: &ArrayView3<'_, f32>,
    meta: &FrameBundleMetadata,
    offsets: &[usize],
    chunk_layout: EcdcChunkLayout,
    fixed_lm_frame_length: Option<usize>,
) -> Result<(Vec<usize>, Array3<f32>)> {
    let total_samples = audio.shape()[2];
    let context = fixed_context_samples(chunk_layout.samples, chunk_layout.stride)?;
    let mut frame_lengths = Vec::with_capacity(offsets.len());
    let mut batch = Array3::<f32>::zeros((offsets.len(), meta.channels, chunk_layout.samples));
    for (batch_index, offset) in offsets.iter().copied().enumerate() {
        let owned_len = (total_samples - offset).min(chunk_layout.stride);
        let frame_length = fixed_lm_frame_length.unwrap_or_else(|| {
            if context.is_some() {
                meta.frame_length
            } else {
                segment_frame_length(owned_len, meta.segment_samples, meta.frame_length)
            }
        });
        frame_lengths.push(frame_length);
        let context = context.unwrap_or(0);
        for channel in 0..meta.channels {
            for index in 0..chunk_layout.samples {
                let src_index = offset as isize - context as isize + index as isize;
                let value = if src_index >= 0 && (src_index as usize) < total_samples {
                    audio[[0, channel, src_index as usize]]
                } else {
                    0.0
                };
                batch[[batch_index, channel, index]] = value;
            }
        }
    }
    Ok((frame_lengths, batch))
}

fn frame_encode_batch_size() -> usize {
    std::env::var("ENCODEC_RS_FRAME_BATCH")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(8)
}

fn probability_columns_from_logits<'a>(
    logits: &Array4<f32>,
    lm_tau: f64,
    logit_step: f64,
    fp_scale: i64,
    scratch: &'a mut ProbabilityScratch,
) -> Result<&'a [f64]> {
    let shape = logits.shape();
    if shape.len() != 4 || shape[0] != 1 {
        bail!(
            "LM logits must have shape [1, card, codebooks, steps], got {:?}",
            shape
        );
    }
    let cardinality = shape[1];
    let codebooks = shape[2];
    let steps = shape[3];
    let logits = logits
        .as_slice()
        .ok_or_else(|| anyhow::anyhow!("LM logits must use contiguous storage"))?;
    probability_columns_from_flat_logits(
        logits,
        cardinality,
        codebooks,
        steps,
        ProbabilityParameters {
            tau: lm_tau,
            logit_step,
            fp_scale,
        },
        scratch,
    )
}

pub fn deterministic_pdf_from_logits(
    logits: &Array4<f32>,
    lm_tau: f64,
    logit_step: f64,
    fp_scale: i64,
) -> Result<Vec<f64>> {
    let mut scratch = ProbabilityScratch::default();
    Ok(
        probability_columns_from_logits(logits, lm_tau, logit_step, fp_scale, &mut scratch)?
            .to_vec(),
    )
}

/// Copies one decoded model window into its final owned sample range.
fn copy_owned_segment_view_into(
    frame: ArrayView3<'_, f32>,
    context: usize,
    owned_len: usize,
    output: &mut Array3<f32>,
    output_offset: usize,
) -> Result<()> {
    if frame.shape()[0] != 1 || output.shape()[0] != 1 {
        bail!("decoded audio must contain one batch");
    }
    if frame.shape()[1] != output.shape()[1] {
        bail!(
            "decoded channel count {} does not match output channel count {}",
            frame.shape()[1],
            output.shape()[1],
        );
    }
    let decoded_len = frame.shape()[2];
    let source_end = context
        .checked_add(owned_len)
        .ok_or_else(|| anyhow::anyhow!("decoded sample range overflow"))?;
    if source_end > decoded_len {
        bail!(
            "decoded model output is too short: context={} owned_len={} decoded={}",
            context,
            owned_len,
            decoded_len,
        );
    }
    let output_len = output.shape()[2];
    let output_end = output_offset
        .checked_add(owned_len)
        .ok_or_else(|| anyhow::anyhow!("output sample range overflow"))?;
    if output_end > output_len {
        bail!(
            "decoded owned range exceeds output: offset={} owned_len={} output={}",
            output_offset,
            owned_len,
            output_len,
        );
    }

    let channels = frame.shape()[1];
    let source = frame
        .as_slice()
        .ok_or_else(|| anyhow::anyhow!("decoded model output is not contiguous"))?;
    let destination = output
        .as_slice_mut()
        .ok_or_else(|| anyhow::anyhow!("decoded audio output is not contiguous"))?;
    for channel in 0..channels {
        let source_start = channel * decoded_len + context;
        let destination_start = channel * output_len + output_offset;
        destination[destination_start..destination_start + owned_len]
            .copy_from_slice(&source[source_start..source_start + owned_len]);
    }
    Ok(())
}

fn trim_audio_to_length(
    reconstructed: Array3<f32>,
    channels: usize,
    audio_length: usize,
) -> Result<Array3<f32>> {
    if reconstructed.shape()[0] != 1 || reconstructed.shape()[1] != channels {
        bail!(
            "decoded audio shape {:?} does not match one batch and {} channels",
            reconstructed.shape(),
            channels,
        );
    }
    let reconstructed_len = reconstructed.shape()[2];
    if reconstructed_len < audio_length {
        bail!(
            "decoded audio is too short: expected {} samples, got {}",
            audio_length,
            reconstructed_len,
        );
    }
    if reconstructed_len == audio_length {
        return Ok(reconstructed);
    }

    let source = reconstructed
        .as_slice()
        .ok_or_else(|| anyhow::anyhow!("decoded audio is not contiguous"))?;
    let mut trimmed = Array3::<f32>::zeros((1, channels, audio_length));
    let destination = trimmed
        .as_slice_mut()
        .ok_or_else(|| anyhow::anyhow!("trimmed audio is not contiguous"))?;
    for channel in 0..channels {
        let source_start = channel * reconstructed_len;
        let destination_start = channel * audio_length;
        destination[destination_start..destination_start + audio_length]
            .copy_from_slice(&source[source_start..source_start + audio_length]);
    }
    Ok(trimmed)
}

fn linear_overlap_add(frames: &[Array3<f32>], stride: usize) -> Array3<f32> {
    if frames.is_empty() {
        return Array3::<f32>::zeros((1, 0, 0));
    }

    let channels = frames[0].shape()[1];
    let frame_length = frames[0].shape()[2];
    let total_size = stride * (frames.len() - 1) + frame_length;
    let mut output = Array3::<f32>::zeros((1, channels, total_size));
    let mut sum_weight = vec![0.0_f32; total_size];
    let weight = triangle_weight(frame_length);

    let mut offset = 0usize;
    for frame in frames {
        let frame_len = frame.shape()[2];
        for index in 0..frame_len {
            let w = weight[index];
            sum_weight[offset + index] += w;
            for channel in 0..channels {
                output[[0, channel, offset + index]] += frame[[0, channel, index]] * w;
            }
        }
        offset += stride;
    }

    for index in 0..total_size {
        let denom = sum_weight[index];
        if denom > 0.0 {
            for channel in 0..channels {
                output[[0, channel, index]] /= denom;
            }
        }
    }
    output
}

fn triangle_weight(frame_length: usize) -> Vec<f32> {
    (0..frame_length)
        .map(|index| {
            let t = (index + 1) as f32 / (frame_length + 1) as f32;
            0.5 - (t - 0.5).abs()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TracingLm {
        meta: FrameBundleMetadata,
        capacity: usize,
        calls: Vec<(i64, Vec<i64>)>,
    }

    struct EvidenceFrameCodec {
        meta: FrameBundleMetadata,
    }

    struct BatchFrameCodec {
        meta: FrameBundleMetadata,
        decode_batches: Vec<usize>,
    }

    impl FrameCodec for EvidenceFrameCodec {
        fn metadata(&self) -> &FrameBundleMetadata {
            &self.meta
        }

        fn encode_frame(&mut self, audio: &Array3<f32>) -> Result<(Array3<i64>, Array2<f32>)> {
            let frame_length = segment_frame_length(
                audio.shape()[2],
                self.meta.segment_samples,
                self.meta.frame_length,
            );
            let mut codes =
                Array3::<i64>::zeros((audio.shape()[0], self.meta.num_codebooks, frame_length));
            for batch in 0..audio.shape()[0] {
                for codebook in 0..self.meta.num_codebooks {
                    for frame in 0..frame_length {
                        codes[[batch, codebook, frame]] =
                            (batch * 100 + codebook * 10 + frame) as i64;
                    }
                }
            }
            Ok((codes, Array2::from_elem((audio.shape()[0], 1), 1.0)))
        }

        fn decode_frame(
            &mut self,
            _codes: &Array3<i64>,
            _scale: &Array2<f32>,
        ) -> Result<Array3<f32>> {
            Ok(Array3::zeros((
                1,
                self.meta.channels,
                self.meta.segment_samples,
            )))
        }
    }

    impl FrameCodec for BatchFrameCodec {
        fn metadata(&self) -> &FrameBundleMetadata {
            &self.meta
        }

        fn encode_frame(&mut self, audio: &Array3<f32>) -> Result<(Array3<i64>, Array2<f32>)> {
            let frame_length = segment_frame_length(
                audio.shape()[2],
                self.meta.segment_samples,
                self.meta.frame_length,
            );
            let mut codes =
                Array3::<i64>::zeros((audio.shape()[0], self.meta.num_codebooks, frame_length));
            for batch in 0..audio.shape()[0] {
                let symbol = (batch as i64).clamp(0, 3);
                for codebook in 0..self.meta.num_codebooks {
                    for frame in 0..frame_length {
                        codes[[batch, codebook, frame]] = symbol;
                    }
                }
            }
            Ok((codes, Array2::from_elem((audio.shape()[0], 1), 1.0)))
        }

        fn decode_frame(
            &mut self,
            codes: &Array3<i64>,
            _scale: &Array2<f32>,
        ) -> Result<Array3<f32>> {
            let batch = codes.shape()[0];
            self.decode_batches.push(batch);
            let samples = codes.shape()[2] * self.meta.segment_samples / self.meta.frame_length;
            let mut audio = Array3::<f32>::zeros((batch, self.meta.channels, samples));
            for batch_index in 0..batch {
                let value = codes[[batch_index, 0, 0]] as f32;
                for sample in 0..samples {
                    audio[[batch_index, 0, sample]] = value;
                }
            }
            Ok(audio)
        }
    }

    impl TracingLm {
        fn new(capacity: usize) -> Self {
            Self {
                meta: FrameBundleMetadata {
                    schema_version: 1,
                    model_name: "trace_lm".into(),
                    bandwidth_kbps: 1.0,
                    sample_rate: 48_000,
                    channels: 1,
                    segment_samples: 4,
                    segment_stride: 4,
                    normalize: true,
                    num_codebooks: 2,
                    frame_length: 4,
                    bits_per_codebook: Some(2),
                    codebook_cardinality: Some(4),
                    encode_model: "unused".into(),
                    decode_model: "unused".into(),
                    lm_quant_weight_model: None,
                    lm_extension_weight_model: None,
                    lm_dim: Some(4),
                    lm_num_layers: Some(1),
                    lm_past_context: Some(0),
                    lm_logit_step: Some(1.0),
                    lm_entropy_logit_step: Some(1.0),
                    lm_cardinality: Some(4),
                    opset_version: 17,
                },
                capacity,
                calls: Vec::new(),
            }
        }
    }

    impl LmCodec for TracingLm {
        fn metadata(&self) -> &FrameBundleMetadata {
            &self.meta
        }

        fn lm_window_frame_length(&self) -> usize {
            self.capacity
        }

        fn bitstream_lm_hash(&self) -> Option<&str> {
            Some("test-q8-lm")
        }

        fn initial_states(&self, _batch: usize) -> Result<Vec<Array3<f32>>> {
            Ok(Vec::new())
        }

        fn forward_logits(
            &mut self,
            indices: &Array3<i64>,
            offset: i64,
            _states: &[Array3<f32>],
        ) -> Result<(Array4<f32>, i64, Vec<Array3<f32>>)> {
            self.calls.push((offset, indices.iter().copied().collect()));
            Ok((
                Array4::zeros((1, self.meta.lm_cardinality(), self.meta.num_codebooks, 1)),
                offset + 1,
                Vec::new(),
            ))
        }
    }

    fn fixed_1333ms_meta() -> FrameBundleMetadata {
        FrameBundleMetadata {
            schema_version: 1,
            model_name: "encodec_48khz_test".into(),
            bandwidth_kbps: 12.0,
            sample_rate: 48_000,
            channels: 1,
            segment_samples: 64_960,
            segment_stride: 64_000,
            normalize: true,
            num_codebooks: 8,
            frame_length: 203,
            bits_per_codebook: Some(10),
            codebook_cardinality: Some(1024),
            encode_model: "encode_frame.onnx".into(),
            decode_model: "decode_frame.onnx".into(),
            lm_quant_weight_model: Some("lm_weights_q8.bin".into()),
            lm_extension_weight_model: None,
            lm_dim: Some(128),
            lm_num_layers: Some(1),
            lm_past_context: Some(0),
            lm_logit_step: Some(1.0 / 64.0),
            lm_entropy_logit_step: Some(2.1),
            lm_cardinality: Some(1024),
            opset_version: 17,
        }
    }

    fn variable_tail_meta() -> FrameBundleMetadata {
        let mut meta = fixed_1333ms_meta();
        meta.segment_samples = 10;
        meta.segment_stride = 8;
        meta.frame_length = 5;
        meta.num_codebooks = 2;
        meta.lm_cardinality = Some(4);
        meta.codebook_cardinality = Some(4);
        meta.bits_per_codebook = Some(2);
        meta
    }

    fn batch_decode_meta() -> FrameBundleMetadata {
        let mut meta = TracingLm::new(4).meta;
        meta.segment_samples = 64_960;
        meta.segment_stride = 64_000;
        meta
    }

    /// 2 full owned chunks (64,000 each) plus a final partial chunk of
    /// 2,000 owned samples: 130,000 logical samples total.
    fn indexed_audio(total_samples: usize) -> Array3<f32> {
        let mut audio = Array3::<f32>::zeros((1, 1, total_samples));
        for index in 0..total_samples {
            audio[[0, 0, index]] = index as f32;
        }
        audio
    }

    #[test]
    fn encode_segment_batches_builds_context_window_for_every_chunk() {
        let meta = fixed_1333ms_meta();
        let stride = meta.segment_stride;
        let window = meta.segment_samples;
        let context = 480usize;
        let total_samples = stride * 2 + 2_000;
        let audio = indexed_audio(total_samples);
        let layout = EcdcChunkLayout {
            samples: window,
            stride,
        };

        let offsets = segment_starts(total_samples, stride);
        let (frame_lengths, batch) =
            encode_segment_batch(&audio.view(), &meta, &offsets, layout, None).unwrap();
        assert_eq!(batch.shape(), &[3, 1, window]);
        // Every chunk, including the final partial one, encodes the full
        // bundle frame length -- never a reduced owned-region count.
        assert_eq!(frame_lengths, vec![meta.frame_length; 3]);

        // Chunk 0: start of track, left context zero-filled.
        for index in 0..context {
            assert_eq!(batch[[0, 0, index]], 0.0);
        }
        for index in 0..stride {
            assert_eq!(batch[[0, 0, context + index]], index as f32);
        }
        for index in 0..context {
            assert_eq!(
                batch[[0, 0, context + stride + index]],
                (stride + index) as f32
            );
        }

        // Chunk 1: real source samples on both sides.
        for index in 0..context {
            assert_eq!(batch[[1, 0, index]], (stride - context + index) as f32);
        }
        for index in 0..stride {
            assert_eq!(batch[[1, 0, context + index]], (stride + index) as f32);
        }
        for index in 0..context {
            assert_eq!(
                batch[[1, 0, context + stride + index]],
                (2 * stride + index) as f32
            );
        }

        // Chunk 2: final partial owned region (2,000 real samples), the
        // rest of the owned region and the right context are zero-filled
        // past the end of the track.
        let owned_len = total_samples - 2 * stride;
        for index in 0..context {
            assert_eq!(batch[[2, 0, index]], (2 * stride - context + index) as f32);
        }
        for index in 0..owned_len {
            assert_eq!(batch[[2, 0, context + index]], (2 * stride + index) as f32);
        }
        for index in owned_len..stride {
            assert_eq!(batch[[2, 0, context + index]], 0.0);
        }
        for index in 0..context {
            assert_eq!(batch[[2, 0, context + stride + index]], 0.0);
        }
    }

    #[test]
    fn frame_evidence_preserves_true_variable_tail_input() {
        let mut codec = EvidenceFrameCodec {
            meta: variable_tail_meta(),
        };
        let audio = indexed_audio(18);
        let evidence = encode_audio_frame_evidence(&mut codec, &audio, 8, true).unwrap();

        assert_eq!(evidence.len(), 3);
        assert_eq!(evidence[0].offset_samples, 0);
        assert_eq!(evidence[0].owned_samples, 8);
        assert_eq!(evidence[0].model_input.shape(), &[1, 1, 10]);
        assert_eq!(evidence[0].codes.shape(), &[1, 2, 5]);
        assert_eq!(evidence[1].offset_samples, 8);
        assert_eq!(evidence[1].model_input[[0, 0, 0]], 8.0);
        assert_eq!(evidence[1].model_input[[0, 0, 9]], 17.0);
        assert_eq!(evidence[2].offset_samples, 16);
        assert_eq!(evidence[2].owned_samples, 2);
        assert_eq!(evidence[2].model_input.shape(), &[1, 1, 2]);
        assert_eq!(evidence[2].model_input[[0, 0, 0]], 16.0);
        assert_eq!(evidence[2].model_input[[0, 0, 1]], 17.0);
        assert_eq!(evidence[2].codes.shape(), &[1, 2, 1]);
    }

    #[test]
    fn frame_evidence_pads_tail_when_variable_tail_is_disabled() {
        let mut codec = EvidenceFrameCodec {
            meta: variable_tail_meta(),
        };
        let audio = indexed_audio(18);
        let evidence = encode_audio_frame_evidence(&mut codec, &audio, 8, false).unwrap();

        assert_eq!(evidence[2].model_input.shape(), &[1, 1, 10]);
        assert_eq!(evidence[2].model_input[[0, 0, 0]], 16.0);
        assert_eq!(evidence[2].model_input[[0, 0, 1]], 17.0);
        assert_eq!(evidence[2].model_input[[0, 0, 2]], 0.0);
        assert_eq!(evidence[2].codes.shape(), &[1, 2, 5]);
    }

    #[test]
    fn decode_batches_equal_length_frames_without_changing_assembly() {
        let meta = batch_decode_meta();
        let audio = indexed_audio(128_010);
        let mut encode_codec = BatchFrameCodec {
            meta: meta.clone(),
            decode_batches: Vec::new(),
        };
        let mut encode_lm = TracingLm::new(4);
        let payload = encode_audio_to_ecdc_with_batch_size(
            &mut encode_codec,
            &mut encode_lm,
            &audio,
            None,
            8,
        )
        .unwrap();

        let mut scalar_codec = BatchFrameCodec {
            meta: meta.clone(),
            decode_batches: Vec::new(),
        };
        let mut scalar_lm = TracingLm::new(4);
        let scalar = decode_ecdc(&mut scalar_codec, &mut scalar_lm, &payload).unwrap();

        let mut batched_codec = BatchFrameCodec {
            meta,
            decode_batches: Vec::new(),
        };
        let mut batched_lm = TracingLm::new(4);
        let batched =
            decode_ecdc_with_batch_size(&mut batched_codec, &mut batched_lm, &payload, 8).unwrap();

        assert_eq!(scalar_codec.decode_batches, vec![1, 1, 1]);
        assert_eq!(batched_codec.decode_batches, vec![3]);
        assert_eq!(batched.audio, scalar.audio);
        assert_eq!(batched.audio.shape(), &[1, 1, 128_010]);
        assert_eq!(batched.audio[[0, 0, 0]], 0.0);
        assert_eq!(batched.audio[[0, 0, 64_000]], 1.0);
        assert_eq!(batched.audio[[0, 0, 128_000]], 2.0);
    }

    #[test]
    fn borrowed_decode_windows_reconstruct_exact_fixed_context_audio() {
        let meta = batch_decode_meta();
        let audio = indexed_audio(128_010);
        let mut encode_codec = BatchFrameCodec {
            meta: meta.clone(),
            decode_batches: Vec::new(),
        };
        let mut encode_lm = TracingLm::new(4);
        let payload = encode_audio_to_ecdc_with_batch_size(
            &mut encode_codec,
            &mut encode_lm,
            &audio,
            None,
            8,
        )
        .unwrap();

        let mut expected_codec = BatchFrameCodec {
            meta: meta.clone(),
            decode_batches: Vec::new(),
        };
        let mut expected_lm = TracingLm::new(4);
        let expected =
            decode_ecdc_with_batch_size(&mut expected_codec, &mut expected_lm, &payload, 8)
                .unwrap();

        let mut streamed = Array3::<f32>::zeros((1, meta.channels, audio.shape()[2]));
        let mut streamed_codec = BatchFrameCodec {
            meta,
            decode_batches: Vec::new(),
        };
        let mut streamed_lm = TracingLm::new(4);
        let mut progress = Vec::new();
        let info = decode_ecdc_model_window_views_with_batch_size_and_progress(
            &mut streamed_codec,
            &mut streamed_lm,
            &payload,
            8,
            |info, _window_index, offset, owned_samples, window| {
                let context = info.context_samples.expect("fixed context");
                copy_owned_segment_view_into(window, context, owned_samples, &mut streamed, offset)
            },
            |stage, completed, total| {
                progress.push((stage, completed, total));
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(info.metadata.audio_length, audio.shape()[2]);
        assert_eq!(info.context_samples, Some(480));
        assert_eq!(streamed, expected.audio);
        assert_eq!(streamed_codec.decode_batches, vec![3]);
        assert_eq!(
            progress,
            vec![
                (EcdcDecodeProgressStage::Entropy, 1, 3),
                (EcdcDecodeProgressStage::Entropy, 2, 3),
                (EcdcDecodeProgressStage::Entropy, 3, 3),
                (EcdcDecodeProgressStage::Model, 1, 3),
                (EcdcDecodeProgressStage::Model, 2, 3),
                (EcdcDecodeProgressStage::Model, 3, 3),
            ],
        );
    }

    #[test]
    fn owned_segments_copy_directly_without_overlap() {
        let context = 480usize;
        let stride = 64_000usize;
        let window = 64_960usize;
        let owned_lens = [stride, stride, 2_000usize];

        let frames: Vec<Array3<f32>> = owned_lens
            .iter()
            .enumerate()
            .map(|(frame_index, _)| {
                let mut frame = Array3::<f32>::zeros((1, 1, window));
                for index in 0..window {
                    frame[[0, 0, index]] = (frame_index * 1_000_000 + index) as f32;
                }
                frame
            })
            .collect();

        let audio_length: usize = owned_lens.iter().sum();
        let mut concatenated = Array3::<f32>::zeros((1, 1, audio_length));
        let mut output_offset = 0;
        for (frame, owned_len) in frames.iter().zip(owned_lens) {
            copy_owned_segment_view_into(
                frame.view(),
                context,
                owned_len,
                &mut concatenated,
                output_offset,
            )
            .unwrap();
            output_offset += owned_len;
        }
        assert_eq!(concatenated.shape(), &[1, 1, audio_length]);

        // No overlap-add, no duplicated/missing samples: each owned region
        // lands exactly at its logical stride offset with no blending.
        assert_eq!(concatenated[[0, 0, 0]], context as f32);
        assert_eq!(
            concatenated[[0, 0, stride - 1]],
            (context + stride - 1) as f32
        );
        assert_eq!(concatenated[[0, 0, stride]], (1_000_000 + context) as f32);
        assert_eq!(
            concatenated[[0, 0, 2 * stride]],
            (2_000_000 + context) as f32
        );
        assert_eq!(
            concatenated[[0, 0, audio_length - 1]],
            (2_000_000 + context + 1_999) as f32
        );

        // Decode reconstruction returns the exact cropped chunks. A caller can
        // opt into `encodec_rs::seam` after it receives adjacent chunks.
        assert_eq!(
            concatenated[[0, 0, stride - 1]],
            (context + stride - 1) as f32
        );
        assert_eq!(concatenated[[0, 0, stride]], (1_000_000 + context) as f32);
    }

    #[test]
    fn owned_segment_copy_rejects_short_decoded_output() {
        let frame = Array3::<f32>::zeros((1, 1, 500));
        let mut output = Array3::<f32>::zeros((1, 1, 64_000));
        assert!(copy_owned_segment_view_into(frame.view(), 480, 64_000, &mut output, 0).is_err());
    }

    #[test]
    fn lm_mapping_uses_bos_then_previous_codes_plus_one() {
        let mut lm = TracingLm::new(4);
        let parameters = entropy_parameters(lm.metadata(), QUANTIZED_LM_BITSTREAM_VERSION).unwrap();
        let mut codes = Array3::<i64>::zeros((1, 2, 4));
        codes[[0, 0, 0]] = 0;
        codes[[0, 1, 0]] = 3;
        codes[[0, 0, 1]] = 2;
        codes[[0, 1, 1]] = 1;
        codes[[0, 0, 2]] = 1;
        codes[[0, 1, 2]] = 2;
        codes[[0, 0, 3]] = 3;
        codes[[0, 1, 3]] = 0;
        let scale = f32::from_bits(0x3f12_3456);
        let scales = Array2::from_elem((1, 1), scale);

        let payload =
            encode_lm_chunk_payload(&mut lm, &codes, &scales, 0, 4, parameters, 1.0).unwrap();

        assert_eq!(&payload[..4], &scale.to_be_bytes());
        assert_eq!(
            lm.calls,
            vec![
                (0, vec![0, 0]),
                (1, vec![1, 4]),
                (2, vec![3, 2]),
                (3, vec![2, 3]),
            ]
        );

        encode_lm_chunk_payload(&mut lm, &codes, &scales, 0, 1, parameters, 1.0).unwrap();
        assert_eq!(lm.calls.last(), Some(&(0, vec![0, 0])));
    }

    #[test]
    fn lm_chunk_evidence_recovers_codes_scale_and_entropy() {
        let mut lm = TracingLm::new(4);
        let mut codes = Array3::<i64>::zeros((1, 2, 4));
        codes[[0, 0, 0]] = 0;
        codes[[0, 1, 0]] = 3;
        codes[[0, 0, 1]] = 2;
        codes[[0, 1, 1]] = 1;
        codes[[0, 0, 2]] = 1;
        codes[[0, 1, 2]] = 2;
        codes[[0, 0, 3]] = 3;
        codes[[0, 1, 3]] = 0;
        let scale = Array2::from_elem((1, 1), f32::from_bits(0x3f12_3456));

        let evidence = encode_lm_chunk_evidence(&mut lm, &codes, &scale).unwrap();

        assert_eq!(&evidence.payload[..4], &scale[[0, 0]].to_be_bytes());
        assert_eq!(evidence.entropy, evidence.payload[4..]);
        assert_eq!(evidence.recovered_codes, codes);
        assert_eq!(
            evidence.recovered_scale[[0, 0]].to_bits(),
            scale[[0, 0]].to_bits(),
        );
    }

    /// The paired encoder writes both streams with the LM's version, and each
    /// stays byte-identical to a separate encode of that profile.
    #[cfg(feature = "native-kernel")]
    #[test]
    fn paired_streams_match_separate_encodes_for_every_bitstream_version() {
        use crate::format::FINE_GRID_LM_BITSTREAM_VERSION;
        use crate::native_kernel::NativeFrameCodec;
        use crate::portable_lm::{PortableLmCodec, PortablePairedLmCodec};
        use std::path::Path;

        let bundles = Path::new(env!("CARGO_MANIFEST_DIR")).join("dist/wasm-fixed-bundles/bundles");
        let primary_dir = bundles.join("encodec_48khz_12kbps_1333ms");
        let derived_dir = bundles.join("encodec_48khz_6kbps_1333ms");
        if [&primary_dir, &derived_dir].iter().any(|dir| {
            !dir.join("lm_weights_q8.bin").exists() || !dir.join("encoder/weights.f32le").exists()
        }) {
            eprintln!("skipping paired bitstream test; fixed bundles are unavailable");
            return;
        }

        // Two chunks of a deterministic stereo signal: tones plus noise.
        let samples = 70_000;
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let audio = Array3::from_shape_fn((1, 2, samples), |(_, channel, sample)| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = ((seed >> 40) as f32 / (1_u64 << 24) as f32 - 0.5) * 0.05;
            let phase = sample as f32 * (220.0 + 110.0 * channel as f32) / 48_000.0;
            0.3 * (phase * std::f32::consts::TAU).sin() + noise
        });

        let mut sizes = Vec::new();
        for version in [
            QUANTIZED_LM_BITSTREAM_VERSION,
            FINE_GRID_LM_BITSTREAM_VERSION,
        ] {
            let separate = |dir: &Path| {
                let mut codec = NativeFrameCodec::from_bundle_dir_with_encoder(dir).unwrap();
                let mut lm = PortableLmCodec::from_dir(dir)
                    .unwrap()
                    .with_bitstream_version(version)
                    .unwrap();
                encode_audio_to_ecdc_with_options(&mut codec, &mut lm, &audio, None, 1, true, None)
                    .unwrap()
            };

            let mut codec = NativeFrameCodec::from_bundle_dir_with_encoder(&primary_dir).unwrap();
            let mut lm = PortablePairedLmCodec::from_dirs(&primary_dir, &derived_dir).unwrap();
            lm.set_bitstream_version(version).unwrap();
            let paired = encode_audio_view_to_dual_ecdc_with_options(
                &mut codec,
                &mut lm,
                audio.view(),
                None,
                1,
                true,
                None,
            )
            .unwrap();

            for stream in [&paired.primary, &paired.derived] {
                let header: EcdcMetadata = read_ecdc_header(&mut Cursor::new(stream)).unwrap();
                assert_eq!(header.bitstream_version, version);
            }
            assert!(
                paired.primary == separate(&primary_dir),
                "primary differs at acv={version}"
            );
            assert!(
                paired.derived == separate(&derived_dir),
                "derived differs at acv={version}"
            );
            sizes.push((paired.primary.len(), paired.derived.len()));
        }
        assert!(
            sizes[1].0 < sizes[0].0 && sizes[1].1 < sizes[0].1,
            "{sizes:?}"
        );
    }

    #[test]
    fn lm_chunk_rejects_internal_reset_instead_of_inserting_bos() {
        let mut lm = TracingLm::new(2);
        let parameters = entropy_parameters(lm.metadata(), QUANTIZED_LM_BITSTREAM_VERSION).unwrap();
        let codes = Array3::<i64>::zeros((1, 2, 4));
        let scales = Array2::from_elem((1, 1), 1.0);
        let error =
            encode_lm_chunk_payload(&mut lm, &codes, &scales, 0, 4, parameters, 1.0).unwrap_err();

        assert!(error.to_string().contains("exceeds LM positional capacity"));
        assert!(lm.calls.is_empty());
    }
}
