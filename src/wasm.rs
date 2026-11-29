use crate::arithmetic::{ArithmeticDecoder, ArithmeticEncoder, CdfScratch};
use crate::binary::{
    read_ecdc_header, read_exactly, write_chunk, write_ecdc_header,
};
use crate::ecdc_presets::{
    bandwidth_preset_from_kbps, chunk_preset_from_ms, fixed_bundle_name,
    fixed_bundle_name_with_codebooks, fixed_context_samples,
};
use crate::entropy::{
    probability_columns_from_flat_logits, ProbabilityParameters, ProbabilityScratch,
};
use crate::format::{
    ecdc_chunk_layout_from_metadata, entropy_parameters, segment_frame_length, segment_starts,
    EcdcChunkLayout, EcdcMetadata, EntropyParameters, ARITHMETIC_TOTAL_RANGE_BITS,
    FINE_GRID_LM_BITSTREAM_VERSION, QUANTIZED_LM_BITSTREAM_VERSION,
};
use crate::frame_coding::{
    decode_frame_step, encode_frame_step, finish_chunk_payload, load_lm_weights,
    push_conditioned_frame, FrameCodingScratch,
};
use crate::metadata::FrameBundleMetadata;
use crate::quantized_lm::{QuantizedLm, QuantizedLmState, EXTENSION_MAGIC};
use crate::seam::{triangle_overlap_add_planar_frames, SeamCursor, SeamSegment};
use crate::stable_hash::stable_hash_hex;
use serde::Serialize;
use std::io::Cursor;
use wasm_bindgen::prelude::*;


#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct PairedLmPayloads {
    primary: Vec<u8>,
    derived: Vec<u8>,
}

#[wasm_bindgen(js_name = fixedEcdcBundleName)]
pub fn fixed_ecdc_bundle_name_js(
    bandwidth_kbps: JsValue,
    chunk_ms: JsValue,
) -> Result<String, JsValue> {
    let bandwidth_kbps = optional_f64(&bandwidth_kbps)?;
    let chunk_ms = optional_f64(&chunk_ms)?;
    let bandwidth = bandwidth_preset_from_kbps(bandwidth_kbps).map_err(to_js_error)?;
    let chunk = chunk_preset_from_ms(chunk_ms).map_err(to_js_error)?;
    Ok(fixed_bundle_name(bandwidth, chunk).to_owned())
}

/// Selects an explicitly supported codebook variant without changing the
/// established bitrate-only selector. In particular, `(12, 7, 1333)`
/// resolves the 10.5 kbps raw seven-codebook prefix bundle.
#[wasm_bindgen(js_name = fixedEcdcBundleNameWithCodebooks)]
pub fn fixed_ecdc_bundle_name_with_codebooks_js(
    bandwidth_kbps: JsValue,
    num_codebooks: usize,
    chunk_ms: JsValue,
) -> Result<String, JsValue> {
    let bandwidth_kbps = optional_f64(&bandwidth_kbps)?;
    let chunk_ms = optional_f64(&chunk_ms)?;
    let bandwidth = bandwidth_preset_from_kbps(bandwidth_kbps).map_err(to_js_error)?;
    let chunk = chunk_preset_from_ms(chunk_ms).map_err(to_js_error)?;
    fixed_bundle_name_with_codebooks(bandwidth, num_codebooks, chunk)
        .map(str::to_owned)
        .map_err(to_js_error)
}

fn optional_f64(value: &JsValue) -> Result<Option<f64>, JsValue> {
    if value.is_null() || value.is_undefined() {
        return Ok(None);
    }
    value
        .as_f64()
        .map(Some)
        .ok_or_else(|| to_js_error("expected a number, null, or undefined"))
}

#[wasm_bindgen(js_name = initPanicHook)]
pub fn init_panic_hook() {
    console_error_panic_hook::set_once();
}

#[wasm_bindgen(js_name = bundleMetadata)]
pub fn bundle_metadata(bundle_json: &str) -> Result<JsValue, JsValue> {
    let meta = parse_bundle(bundle_json)?;
    to_js_value(&meta)
}

#[wasm_bindgen(js_name = stableHashHex)]
pub fn stable_hash_hex_js(bytes: &[u8]) -> String {
    stable_hash_hex(bytes)
}

#[wasm_bindgen(js_name = ecdcMetadata)]
pub fn ecdc_metadata(payload: &[u8]) -> Result<JsValue, JsValue> {
    let metadata: EcdcMetadata =
        read_ecdc_header(&mut Cursor::new(payload)).map_err(to_js_error)?;
    to_js_value(&metadata)
}

/// Applies triangle-weighted overlap-add to decoded PCM windows.
///
/// This function is explicit and PCM-only. Fixed-context ECDC decoding never
/// invokes it implicitly.
#[wasm_bindgen(js_name = triangleOverlapAddPlanarFrames)]
pub fn triangle_overlap_add_planar_frames_js(
    decoded_windows: &[f32],
    window_count: usize,
    channels: usize,
    window_samples: usize,
    stride: usize,
) -> Result<Vec<f32>, JsValue> {
    triangle_overlap_add_planar_frames(
        decoded_windows,
        window_count,
        channels,
        window_samples,
        stride,
    )
    .map_err(to_js_error)
}

/// Assembles the encoder's model windows from a stream of decoded PCM.
///
/// The encode-side mirror of `decode_ecdc_model_windows`. It owns the fixed
/// context geometry — how far before an owned span a window starts, how many
/// samples each window owns, and the planar channel layout the bundle kernel
/// reads — so the caller only moves PCM. A window is planar
/// `[channel][sample]`, exactly what `normalize_audio_planar_to_nhwc` expects.
///
/// Handing the kernel interleaved samples is silent: the codes still shape up
/// and the header still carries the right length, the encoder just describes
/// the wrong audio. Keeping the layout here makes that impossible to get wrong
/// on the JavaScript side.
#[wasm_bindgen(js_name = ProgrammeWindowCursor)]
pub struct ProgrammeWindowCursor {
    channels: usize,
    model_samples: usize,
    owned_samples: usize,
    context: usize,
    /// Interleaved PCM from `start` onward, trimmed behind the last window.
    samples: Vec<f32>,
    /// Absolute frame index of `samples[0]`.
    start: usize,
    /// Absolute frames of PCM pushed so far.
    frames: usize,
}

#[wasm_bindgen]
impl ProgrammeWindowCursor {
    #[wasm_bindgen(constructor)]
    pub fn new(
        channels: usize,
        model_samples: usize,
        owned_samples: usize,
    ) -> Result<ProgrammeWindowCursor, JsValue> {
        if channels == 0 || model_samples == 0 || owned_samples == 0 {
            return Err(to_js_error("programme window geometry must be positive"));
        }
        if owned_samples > model_samples {
            return Err(to_js_error(
                "the owned span is larger than its model window",
            ));
        }
        let context = fixed_context_samples(model_samples, owned_samples)
            .map_err(to_js_error)?
            .ok_or_else(|| to_js_error("the bundle is not a fixed-context geometry"))?;
        Ok(Self {
            channels,
            model_samples,
            owned_samples,
            context,
            samples: Vec::new(),
            start: 0,
            frames: 0,
        })
    }

    /// Appends interleaved signed 16-bit PCM, converted and laid down at the
    /// model's channel count. Mono is duplicated rather than refused, the same
    /// rule the rest of the app uses.
    #[wasm_bindgen(js_name = pushS16)]
    pub fn push_s16(&mut self, pcm: &[i16], source_channels: usize) -> Result<(), JsValue> {
        if source_channels == 0 {
            return Err(to_js_error("the source channel count must be positive"));
        }
        if pcm.len() % source_channels != 0 {
            return Err(to_js_error("PCM is not a whole number of frames"));
        }
        let frames = pcm.len() / source_channels;
        self.samples.reserve(frames * self.channels);
        for frame in 0..frames {
            for channel in 0..self.channels {
                let source = frame * source_channels + channel.min(source_channels - 1);
                self.samples.push(crate::pcm::s16_to_f32(pcm[source]));
            }
        }
        self.frames += frames;
        Ok(())
    }

    /// The absolute frame a window's context reaches to. Pump until the source
    /// has this many frames before asking for `index`.
    #[wasm_bindgen(js_name = requiredEndFrame)]
    pub fn required_end_frame(&self, index: usize) -> usize {
        index
            .saturating_mul(self.owned_samples)
            .saturating_add(self.owned_samples)
            .saturating_add(self.context)
    }

    /// Absolute frames of PCM pushed so far.
    #[wasm_bindgen(js_name = frameCount)]
    pub fn frame_count(&self) -> usize {
        self.frames
    }

    /// The planar model window for `index`, or nothing once the programme is
    /// behind it. Drops the PCM the next window no longer needs.
    #[wasm_bindgen(js_name = takeWindow)]
    pub fn take_window(&mut self, index: usize) -> Option<Vec<f32>> {
        let owned = index.saturating_mul(self.owned_samples);
        if owned >= self.frames {
            return None;
        }
        let from = owned as isize - self.context as isize;
        let mut window = vec![0.0f32; self.channels * self.model_samples];
        for channel in 0..self.channels {
            let output = channel * self.model_samples;
            for sample in 0..self.model_samples {
                let absolute = from + sample as isize;
                if absolute < self.start as isize || absolute >= self.frames as isize {
                    continue;
                }
                let at = (absolute as usize - self.start) * self.channels + channel;
                if let Some(value) = self.samples.get(at) {
                    window[output + sample] = *value;
                }
            }
        }
        let keep_from = owned
            .saturating_add(self.owned_samples)
            .saturating_sub(self.context);
        if keep_from > self.start {
            let drop = (keep_from - self.start) * self.channels;
            if drop <= self.samples.len() {
                self.samples.drain(..drop);
                self.start = keep_from;
            }
        }
        Some(window)
    }
}

/// The owned PCM a [`SeamCursor`] just made final, ready for JavaScript.
///
/// Segments are triples `(chunkIndex, startFrame, endFrame)`; the PCM is
/// planar and concatenated per segment, so a segment's channel `c` samples are
/// at `pcm[offset + c * (end - start) ..],` with the offset advanced by
/// `channels * (end - start)` after each segment.
#[wasm_bindgen(js_name = SeamEmit)]
pub struct SeamEmit {
    segments: Vec<SeamSegment>,
    pcm: Vec<i16>,
}

#[wasm_bindgen]
impl SeamEmit {
    #[wasm_bindgen(js_name = takeSegments)]
    pub fn take_segments(&mut self) -> Box<[u32]> {
        let mut out = Vec::with_capacity(self.segments.len() * 3);
        for segment in &self.segments {
            out.push(segment.chunk_index as u32);
            out.push(segment.start_frame as u32);
            out.push(segment.end_frame as u32);
        }
        out.into_boxed_slice()
    }

    #[wasm_bindgen(js_name = takePcm)]
    pub fn take_pcm(&mut self) -> Box<[i16]> {
        std::mem::take(&mut self.pcm).into_boxed_slice()
    }
}

/// Streaming overlap-add and guard crop for record decode.
///
/// The decode-side counterpart of [`ProgrammeWindowCursor`]: the caller pushes
/// decoded model windows, silent gap windows, and cached spans, and takes back
/// only the owned PCM that can no longer change. All seam mathematics lives
/// here, so the player cannot disagree with the encoder about the geometry.
#[wasm_bindgen(js_name = SeamCursor)]
pub struct WasmSeamCursor {
    inner: SeamCursor,
}

#[wasm_bindgen]
impl WasmSeamCursor {
    #[wasm_bindgen(constructor)]
    pub fn new(
        channels: usize,
        model_samples: usize,
        owned_samples: usize,
        audio_length: usize,
        frame_count: usize,
        retain_full: bool,
    ) -> Result<WasmSeamCursor, JsValue> {
        Ok(Self {
            inner: SeamCursor::new(
                channels,
                model_samples,
                owned_samples,
                audio_length,
                frame_count,
                retain_full,
            )
            .map_err(to_js_error)?,
        })
    }

    #[wasm_bindgen(js_name = addDecodedFrame)]
    pub fn add_decoded_frame(
        &mut self,
        frame_index: usize,
        window: &[f32],
    ) -> Result<(), JsValue> {
        self.inner
            .add_decoded_frame(frame_index, window)
            .map_err(to_js_error)
    }

    #[wasm_bindgen(js_name = addSilentFrame)]
    pub fn add_silent_frame(&mut self, frame_index: usize) -> Result<(), JsValue> {
        self.inner.add_silent_frame(frame_index).map_err(to_js_error)
    }

    #[wasm_bindgen(js_name = addCachedRange)]
    pub fn add_cached_range(
        &mut self,
        start_frame: usize,
        end_frame: usize,
        interleaved: &[i16],
    ) -> bool {
        self.inner
            .add_cached_range(start_frame, end_frame, interleaved)
    }

    #[wasm_bindgen(js_name = emitAfterBatch)]
    pub fn emit_after_batch(&mut self, next_frame_index: usize) -> SeamEmit {
        let segments = self.inner.emit_after_batch(next_frame_index);
        self.build_emit(segments)
    }

    #[wasm_bindgen(js_name = flush)]
    pub fn flush(&mut self) -> SeamEmit {
        let segments = self.inner.flush();
        self.build_emit(segments)
    }

    #[wasm_bindgen(js_name = resultPcm)]
    pub fn result_pcm(&self) -> Box<[i16]> {
        self.inner.full_channel_data().to_vec().into_boxed_slice()
    }

    #[wasm_bindgen(js_name = retainsFullPcm)]
    pub fn retains_full_pcm(&self) -> bool {
        self.inner.retains_full_pcm()
    }
}

impl WasmSeamCursor {
    fn build_emit(&self, segments: Vec<SeamSegment>) -> SeamEmit {
        let mut pcm = Vec::new();
        for segment in &segments {
            pcm.extend(self.inner.segment_pcm(segment));
        }
        SeamEmit { segments, pcm }
    }
}

#[wasm_bindgen(js_name = ecdcOverlapAdd)]
pub fn ecdc_overlap_add(
    bundle_json: &str,
    audio_length: usize,
    decoded_frames: &[f32],
) -> Result<Vec<f32>, JsValue> {
    let meta = parse_bundle(bundle_json)?;
    if let Some(context) =
        fixed_context_samples(meta.segment_samples, meta.segment_stride).map_err(to_js_error)?
    {
        return fixed_context_crop_concat(
            &meta,
            audio_length,
            decoded_frames,
            meta.segment_stride,
            context,
        )
        .map_err(to_js_error);
    }
    let layout = EcdcChunkLayout {
        samples: meta.segment_samples,
        stride: meta.segment_stride.max(1),
    };
    overlap_add_decoded_frames(&meta, audio_length, decoded_frames, layout).map_err(to_js_error)
}

#[wasm_bindgen(js_name = ecdcOverlapAddForMetadata)]
pub fn ecdc_overlap_add_for_metadata(
    bundle_json: &str,
    metadata_json: &str,
    decoded_frames: &[f32],
) -> Result<Vec<f32>, JsValue> {
    let meta = parse_bundle(bundle_json)?;
    let metadata: EcdcMetadata = serde_json::from_str(metadata_json).map_err(to_js_error)?;
    // Recognised fixed-context bundles never go through ordinary
    // triangle overlap-add: each decoded model window is
    // segment_samples long and only `decoded[context..context+owned_len]`
    // is logical audio. Legacy (non-fixed-context) bundles keep the
    // existing overlap-add path.
    if let Some(context) =
        fixed_context_samples(meta.segment_samples, meta.segment_stride).map_err(to_js_error)?
    {
        return fixed_context_crop_concat(
            &meta,
            metadata.audio_length,
            decoded_frames,
            meta.segment_stride,
            context,
        )
        .map_err(to_js_error);
    }
    let layout = ecdc_chunk_layout_from_metadata(&meta, &metadata).map_err(to_js_error)?;
    overlap_add_decoded_frames(&meta, metadata.audio_length, decoded_frames, layout)
        .map_err(to_js_error)
}

#[wasm_bindgen(js_name = lmEcdcHeaderForWeights)]
pub fn lm_ecdc_header_for_weights(
    bundle_json: &str,
    audio_length: usize,
    bitstream_version: u8,
    weights: &[u8],
) -> Result<Vec<u8>, JsValue> {
    lm_ecdc_header_for_weights_impl(bundle_json, audio_length, bitstream_version, weights, false)
}

#[wasm_bindgen(js_name = lmEcdcFixedHeaderForWeights)]
pub fn lm_ecdc_fixed_header_for_weights(
    bundle_json: &str,
    audio_length: usize,
    bitstream_version: u8,
    weights: &[u8],
) -> Result<Vec<u8>, JsValue> {
    lm_ecdc_header_for_weights_impl(bundle_json, audio_length, bitstream_version, weights, true)
}

fn lm_ecdc_header_for_weights_impl(
    bundle_json: &str,
    audio_length: usize,
    bitstream_version: u8,
    weights: &[u8],
    fixed_frame_length: bool,
) -> Result<Vec<u8>, JsValue> {
    let meta = parse_bundle(bundle_json)?;
    // The header names the model by the hash of the file that identifies it:
    // the q8 weights for `acv=2`, and the LM extension (which itself names
    // the q8 file) for `acv=5`.
    if (bitstream_version == FINE_GRID_LM_BITSTREAM_VERSION) != weights.starts_with(EXTENSION_MAGIC)
    {
        return Err(to_js_error(format!(
            "an acv={bitstream_version} header must be built from {}",
            if bitstream_version == FINE_GRID_LM_BITSTREAM_VERSION {
                "the bundle's LM extension file, not its q8 weights"
            } else {
                "the bundle's q8 LM weights, not an LM extension file"
            },
        )));
    }
    let mut metadata = EcdcMetadata::from_bundle_with_bitstream_version(
        &meta,
        audio_length,
        None,
        Some(stable_hash_hex(weights)),
        bitstream_version,
    )
    .map_err(to_js_error)?;
    if fixed_frame_length {
        // For recognised fixed-context bundles the model/code window
        // always spans the full bundle frame_length (e.g. 203), never a
        // proportion of the logical audio_length (which would otherwise
        // undercount it, e.g. 200).
        let frame_length = match fixed_context_samples(meta.segment_samples, meta.segment_stride)
            .map_err(to_js_error)?
        {
            Some(_context) => meta.frame_length,
            None => segment_frame_length(audio_length, meta.segment_samples, meta.frame_length),
        };
        metadata.lm_frame_length = Some(frame_length);
    }
    let mut out = Vec::new();
    write_ecdc_header(&mut out, &metadata).map_err(to_js_error)?;
    Ok(out)
}

#[wasm_bindgen(js_name = lmEcdcChunk)]
pub fn lm_ecdc_chunk(payload: &[u8]) -> Result<Vec<u8>, JsValue> {
    let mut out = Vec::new();
    write_chunk(&mut out, payload, true).map_err(to_js_error)?;
    Ok(out)
}

/// Entropy-codes one frame as an `acv=2` chunk.
#[wasm_bindgen(js_name = lmEcdcChunkFromFrame)]
pub fn lm_ecdc_chunk_from_frame(
    bundle_json: &str,
    weights: &[u8],
    scale: f32,
    codes: &[u16],
    frame_length: usize,
) -> Result<Vec<u8>, JsValue> {
    lm_ecdc_chunk_from_frame_with_bitstream_version(
        bundle_json,
        weights,
        scale,
        codes,
        frame_length,
        QUANTIZED_LM_BITSTREAM_VERSION,
        None,
    )
}

/// Entropy-codes one frame as a chunk of the given entropy version, which
/// must be the `acv` of the header the chunk is written under. `acv=5` needs
/// `extension`, the bundle's LM extension file.
#[wasm_bindgen(js_name = lmEcdcChunkFromFrameWithBitstreamVersion)]
pub fn lm_ecdc_chunk_from_frame_with_bitstream_version(
    bundle_json: &str,
    weights: &[u8],
    scale: f32,
    codes: &[u16],
    frame_length: usize,
    bitstream_version: u8,
    extension: Option<Vec<u8>>,
) -> Result<Vec<u8>, JsValue> {
    let meta = parse_bundle(bundle_json)?;
    validate_lm_metadata(&meta).map_err(to_js_error)?;
    let expected_codes = meta
        .num_codebooks
        .checked_mul(meta.frame_length)
        .ok_or_else(|| to_js_error("ECDC frame code shape overflows usize"))?;
    if codes.len() != expected_codes {
        return Err(to_js_error(format!(
            "ECDC frame code length {} does not match {} codebooks * {} frames",
            codes.len(),
            meta.num_codebooks,
            meta.frame_length
        )));
    }

    validate_encoded_frame_length(&meta, frame_length).map_err(to_js_error)?;

    let mut encoder = QuantizedLmChunkEncoder::new(
        bundle_json,
        weights,
        scale,
        Some(bitstream_version),
        extension,
    )?;
    for step in 0..frame_length {
        let mut step_codes = Vec::with_capacity(meta.num_codebooks);
        for codebook in 0..meta.num_codebooks {
            step_codes.push(codes[codebook * meta.frame_length + step]);
        }
        encoder.push(&step_codes)?;
    }
    let payload = encoder.finish();
    lm_ecdc_chunk(&payload)
}

/// Splits a stream into its chunks. Without `versioned`, only `acv=2` streams
/// are accepted, so a caller that builds chunk decoders without a version
/// fails loudly instead of decoding wrong codes. A caller that passes
/// `metadata.acv` to each `QuantizedLmChunkDecoder` sets `versioned` to true.
#[wasm_bindgen(js_name = lmEcdcDecodeChunks)]
pub fn lm_ecdc_decode_chunks(
    bundle_json: &str,
    payload: &[u8],
    versioned: Option<bool>,
) -> Result<JsValue, JsValue> {
    let chunks = if versioned.unwrap_or(false) {
        crate::chunk_decode::lm_ecdc_decode_chunks_versioned(bundle_json, payload)
    } else {
        crate::chunk_decode::lm_ecdc_decode_chunks(bundle_json, payload)
    }
    .map_err(to_js_error)?;
    to_js_value(&chunks)
}

#[wasm_bindgen]
pub struct QuantizedLmChunkEncoder {
    meta: FrameBundleMetadata,
    lm: QuantizedLm,
    state: QuantizedLmState,
    lm_window_frame_length: usize,
    input_symbols: Vec<usize>,
    encoder: ArithmeticEncoder,
    probability_scratch: ProbabilityScratch,
    cdf_scratch: CdfScratch,
    frame_scratch: FrameCodingScratch,
    prefix: Vec<u8>,
    pushed_steps: usize,
    bitstream_version: u8,
    parameters: EntropyParameters,
}

#[wasm_bindgen]
impl QuantizedLmChunkEncoder {
    /// `bitstream_version` selects the entropy rules and must match the `acv`
    /// of the header this chunk is written under. Omitted, it is `acv=2`.
    /// `acv=5` needs `extension`, the bundle's LM extension file.
    #[wasm_bindgen(constructor)]
    pub fn new(
        bundle_json: &str,
        weights: &[u8],
        scale: f32,
        bitstream_version: Option<u8>,
        extension: Option<Vec<u8>>,
    ) -> Result<QuantizedLmChunkEncoder, JsValue> {
        let meta = parse_bundle(bundle_json)?;
        validate_lm_metadata(&meta).map_err(to_js_error)?;
        let bitstream_version = bitstream_version.unwrap_or(QUANTIZED_LM_BITSTREAM_VERSION);
        let parameters = entropy_parameters(&meta, bitstream_version).map_err(to_js_error)?;
        let weights = load_lm_weights(&meta, weights, extension.as_deref(), bitstream_version)
            .map_err(to_js_error)?;
        let lm_window_frame_length = weights.frame_length.max(1);
        let lm = QuantizedLm::new(weights);
        let state = lm.initial_state();
        let mut prefix = Vec::new();
        if meta.normalize {
            prefix.extend_from_slice(&scale.to_be_bytes());
        }
        Ok(Self {
            input_symbols: vec![0; meta.num_codebooks],
            meta,
            lm,
            state,
            lm_window_frame_length,
            encoder: ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS).map_err(to_js_error)?,
            probability_scratch: ProbabilityScratch::default(),
            cdf_scratch: CdfScratch::default(),
            frame_scratch: FrameCodingScratch::default(),
            prefix,
            pushed_steps: 0,
            bitstream_version,
            parameters,
        })
    }

    pub fn bitstream_version(&self) -> u8 {
        self.bitstream_version
    }

    #[wasm_bindgen(js_name = lmWindowFrameLength)]
    pub fn lm_window_frame_length(&self) -> usize {
        self.lm_window_frame_length
    }

    pub fn push(&mut self, codes: &[u16]) -> Result<(), JsValue> {
        let symbols = symbols_from_codes(codes, &self.meta).map_err(to_js_error)?;
        self.push_symbols(&symbols).map_err(to_js_error)
    }

    #[wasm_bindgen(js_name = finishPadded)]
    pub fn finish_padded(&mut self, frame_length: usize) -> Result<Vec<u8>, JsValue> {
        let target = if frame_length == 0 {
            self.meta.frame_length
        } else {
            frame_length
        };
        if target > self.meta.frame_length {
            return Err(to_js_error(format!(
                "padded LM frame length {target} exceeds bundle frame length {}",
                self.meta.frame_length
            )));
        }
        if self.pushed_steps != target {
            return Err(to_js_error(format!(
                "zero-code padding is not permitted: pushed {} of {target} required steps",
                self.pushed_steps
            )));
        }
        Ok(self.finish())
    }

    fn push_symbols(&mut self, symbols: &[usize]) -> anyhow::Result<()> {
        if self.pushed_steps >= self.lm_window_frame_length {
            anyhow::bail!(
                "chunk exceeds LM positional capacity {}",
                self.lm_window_frame_length
            );
        }
        if symbols.len() != self.meta.num_codebooks {
            anyhow::bail!(
                "a frame has {} symbols, not {}",
                self.meta.num_codebooks,
                symbols.len(),
            );
        }
        encode_frame_step(
            &mut self.lm,
            &mut self.state,
            &self.input_symbols,
            symbols,
            self.meta.lm_cardinality(),
            ProbabilityParameters {
                tau: 1.0,
                logit_step: self.parameters.logit_step,
                fp_scale: self.parameters.fp_scale,
            },
            self.parameters.min_range,
            &mut self.encoder,
            &mut self.frame_scratch,
            &mut self.probability_scratch,
            &mut self.cdf_scratch,
        )?;
        for (dst, symbol) in self.input_symbols.iter_mut().zip(symbols.iter().copied()) {
            *dst = symbol + 1;
        }
        self.pushed_steps += 1;
        Ok(())
    }

    pub fn finish(&mut self) -> Vec<u8> {
        let mut out = std::mem::take(&mut self.prefix);
        finish_chunk_payload(&mut self.encoder, self.parameters.ending, &mut out);
        out
    }
}

/// Encodes a full-rate chunk and its codebook-prefix chunk with one retained
/// q8 weight set and two exact LM states.
#[wasm_bindgen]
pub struct QuantizedLmPairedChunkEncoder {
    primary_meta: FrameBundleMetadata,
    derived_meta: FrameBundleMetadata,
    lm: QuantizedLm,
    primary_state: QuantizedLmState,
    derived_state: QuantizedLmState,
    lm_window_frame_length: usize,
    primary_input: Vec<usize>,
    derived_input: Vec<usize>,
    primary_encoder: ArithmeticEncoder,
    derived_encoder: ArithmeticEncoder,
    primary_probability: ProbabilityScratch,
    derived_probability: ProbabilityScratch,
    primary_cdf: CdfScratch,
    derived_cdf: CdfScratch,
    primary_frame: FrameCodingScratch,
    derived_frame: FrameCodingScratch,
    primary_prefix: Vec<u8>,
    derived_prefix: Vec<u8>,
    pushed_steps: usize,
    primary_parameters: EntropyParameters,
    derived_parameters: EntropyParameters,
}

#[wasm_bindgen]
impl QuantizedLmPairedChunkEncoder {
    #[wasm_bindgen(constructor)]
    pub fn new(
        primary_bundle_json: &str,
        derived_bundle_json: &str,
        primary_weights: &[u8],
        derived_weights: &[u8],
        scale: f32,
        bitstream_version: Option<u8>,
        primary_extension: Option<Vec<u8>>,
        derived_extension: Option<Vec<u8>>,
    ) -> Result<QuantizedLmPairedChunkEncoder, JsValue> {
        let primary_meta = parse_bundle(primary_bundle_json)?;
        let derived_meta = parse_bundle(derived_bundle_json)?;
        let bitstream_version = bitstream_version.unwrap_or(QUANTIZED_LM_BITSTREAM_VERSION);
        let primary_parameters =
            entropy_parameters(&primary_meta, bitstream_version).map_err(to_js_error)?;
        let derived_parameters =
            entropy_parameters(&derived_meta, bitstream_version).map_err(to_js_error)?;
        validate_lm_metadata(&primary_meta).map_err(to_js_error)?;
        validate_lm_metadata(&derived_meta).map_err(to_js_error)?;
        validate_paired_lm_metadata(&primary_meta, &derived_meta).map_err(to_js_error)?;
        let primary_weights = load_lm_weights(
            &primary_meta,
            primary_weights,
            primary_extension.as_deref(),
            bitstream_version,
        )
        .map_err(to_js_error)?;
        let derived_weights = load_lm_weights(
            &derived_meta,
            derived_weights,
            derived_extension.as_deref(),
            bitstream_version,
        )
        .map_err(to_js_error)?;
        primary_weights
            .validate_prefix_compatible(&derived_weights)
            .map_err(to_js_error)?;
        let lm_window_frame_length = primary_weights.frame_length.max(1);
        let lm = QuantizedLm::new(primary_weights);
        let primary_state = lm.initial_state();
        let derived_state = lm.initial_state();
        let mut primary_prefix = Vec::new();
        let mut derived_prefix = Vec::new();
        if primary_meta.normalize {
            let bytes = scale.to_be_bytes();
            primary_prefix.extend_from_slice(&bytes);
            derived_prefix.extend_from_slice(&bytes);
        }
        Ok(Self {
            primary_input: vec![0; primary_meta.num_codebooks],
            derived_input: vec![0; derived_meta.num_codebooks],
            primary_meta,
            derived_meta,
            lm,
            primary_state,
            derived_state,
            lm_window_frame_length,
            primary_encoder: ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)
                .map_err(to_js_error)?,
            derived_encoder: ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)
                .map_err(to_js_error)?,
            primary_probability: ProbabilityScratch::default(),
            derived_probability: ProbabilityScratch::default(),
            primary_cdf: CdfScratch::default(),
            derived_cdf: CdfScratch::default(),
            primary_frame: FrameCodingScratch::default(),
            derived_frame: FrameCodingScratch::default(),
            primary_prefix,
            derived_prefix,
            pushed_steps: 0,
            primary_parameters,
            derived_parameters,
        })
    }

    #[wasm_bindgen(js_name = lmWindowFrameLength)]
    pub fn lm_window_frame_length(&self) -> usize {
        self.lm_window_frame_length
    }

    pub fn push(&mut self, codes: &[u16]) -> Result<(), JsValue> {
        if self.pushed_steps >= self.lm_window_frame_length {
            return Err(to_js_error(format!(
                "chunk exceeds LM positional capacity {}",
                self.lm_window_frame_length
            )));
        }
        let primary_symbols = symbols_from_codes(codes, &self.primary_meta).map_err(to_js_error)?;
        let derived_symbols = &primary_symbols[..self.derived_meta.num_codebooks];
        let same_frame = self.lm.has_same_frame_term();
        let (primary_logits, derived_logits) = self
            .lm
            .forward_step_pair_borrowed(
                &mut self.primary_state,
                &self.primary_input,
                &mut self.derived_state,
                &self.derived_input,
            )
            .map_err(to_js_error)?;
        if same_frame {
            self.primary_frame.hold(primary_logits);
            self.derived_frame.hold(derived_logits);
            push_conditioned_frame(
                &mut self.lm,
                &mut self.primary_frame,
                self.primary_meta.lm_cardinality(),
                &primary_symbols,
                ProbabilityParameters {
                    tau: 1.0,
                    logit_step: self.primary_parameters.logit_step,
                    fp_scale: self.primary_parameters.fp_scale,
                },
                self.primary_parameters.min_range,
                &mut self.primary_encoder,
                &mut self.primary_probability,
                &mut self.primary_cdf,
            )
            .map_err(to_js_error)?;
            push_conditioned_frame(
                &mut self.lm,
                &mut self.derived_frame,
                self.derived_meta.lm_cardinality(),
                derived_symbols,
                ProbabilityParameters {
                    tau: 1.0,
                    logit_step: self.derived_parameters.logit_step,
                    fp_scale: self.derived_parameters.fp_scale,
                },
                self.derived_parameters.min_range,
                &mut self.derived_encoder,
                &mut self.derived_probability,
                &mut self.derived_cdf,
            )
            .map_err(to_js_error)?;
            self.advance_inputs(&primary_symbols);
            return Ok(());
        }
        let primary_pdf = probability_columns_from_flat_logits(
            primary_logits,
            self.primary_meta.lm_cardinality(),
            self.primary_meta.num_codebooks,
            1,
            ProbabilityParameters {
                tau: 1.0,
                logit_step: self.primary_parameters.logit_step,
                fp_scale: self.primary_parameters.fp_scale,
            },
            &mut self.primary_probability,
        )
        .map_err(to_js_error)?;
        let derived_pdf = probability_columns_from_flat_logits(
            derived_logits,
            self.derived_meta.lm_cardinality(),
            self.derived_meta.num_codebooks,
            1,
            ProbabilityParameters {
                tau: 1.0,
                logit_step: self.derived_parameters.logit_step,
                fp_scale: self.derived_parameters.fp_scale,
            },
            &mut self.derived_probability,
        )
        .map_err(to_js_error)?;
        self.primary_encoder
            .push_valid_pdf_symbols_with_scratch(
                primary_pdf,
                self.primary_meta.lm_cardinality(),
                self.primary_meta.num_codebooks,
                &primary_symbols,
                self.primary_parameters.fp_scale,
                self.primary_parameters.min_range,
                &mut self.primary_cdf,
            )
            .map_err(to_js_error)?;
        self.derived_encoder
            .push_valid_pdf_symbols_with_scratch(
                derived_pdf,
                self.derived_meta.lm_cardinality(),
                self.derived_meta.num_codebooks,
                derived_symbols,
                self.derived_parameters.fp_scale,
                self.derived_parameters.min_range,
                &mut self.derived_cdf,
            )
            .map_err(to_js_error)?;
        self.advance_inputs(&primary_symbols);
        Ok(())
    }

    /// Accepts the frame encoder's codebook-major tensor and feeds every LM
    /// timestep in Rust. JavaScript should not own the codec's tensor layout.
    #[wasm_bindgen(js_name = pushFrameCodes)]
    pub fn push_frame_codes(&mut self, codes: &[u16], frame_length: usize) -> Result<(), JsValue> {
        if frame_length == 0 || frame_length > self.primary_meta.frame_length {
            return Err(to_js_error(format!(
                "paired ECDC frame length {frame_length} is outside 1..={}",
                self.primary_meta.frame_length
            )));
        }
        let codebooks = self.primary_meta.num_codebooks;
        let expected = codebooks
            .checked_mul(frame_length)
            .ok_or_else(|| to_js_error("paired ECDC code shape overflows usize"))?;
        if codes.len() != expected {
            return Err(to_js_error(format!(
                "paired ECDC code length {} does not match {codebooks} codebooks * {frame_length} frames",
                codes.len()
            )));
        }
        let mut symbols = vec![0_u16; codebooks];
        for step in 0..frame_length {
            for book in 0..codebooks {
                symbols[book] = codes[book * frame_length + step];
            }
            self.push(&symbols)?;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<JsValue, JsValue> {
        let (primary, derived) = self.finish_payloads();
        to_js_value(&PairedLmPayloads { primary, derived })
    }
}

impl QuantizedLmPairedChunkEncoder {
    /// Ends both streams and returns the `(primary, derived)` payloads.
    fn finish_payloads(&mut self) -> (Vec<u8>, Vec<u8>) {
        let mut primary = std::mem::take(&mut self.primary_prefix);
        finish_chunk_payload(
            &mut self.primary_encoder,
            self.primary_parameters.ending,
            &mut primary,
        );
        let mut derived = std::mem::take(&mut self.derived_prefix);
        finish_chunk_payload(
            &mut self.derived_encoder,
            self.derived_parameters.ending,
            &mut derived,
        );
        (primary, derived)
    }

    /// Makes this frame's symbols the LM input of the next step.
    fn advance_inputs(&mut self, primary_symbols: &[usize]) {
        for (dst, symbol) in self
            .primary_input
            .iter_mut()
            .zip(primary_symbols.iter().copied())
        {
            *dst = symbol + 1;
        }
        for (dst, symbol) in self
            .derived_input
            .iter_mut()
            .zip(primary_symbols.iter().copied())
        {
            *dst = symbol + 1;
        }
        self.pushed_steps += 1;
    }
}

fn validate_paired_lm_metadata(
    primary: &FrameBundleMetadata,
    derived: &FrameBundleMetadata,
) -> anyhow::Result<()> {
    if derived.num_codebooks >= primary.num_codebooks {
        anyhow::bail!(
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
        || primary.lm_entropy_logit_step().to_bits() != derived.lm_entropy_logit_step().to_bits()
    {
        anyhow::bail!("derived bundle geometry is incompatible with the primary bundle");
    }
    Ok(())
}

#[wasm_bindgen]
pub struct QuantizedLmChunkDecoder {
    inner: crate::chunk_decode::QuantizedLmChunkDecoder,
}

#[wasm_bindgen]
impl QuantizedLmChunkDecoder {
    /// `bitstream_version` is the `acv` of the stream header the chunk came
    /// from. Omitted, it is `acv=2`. `acv=5` needs `extension`, the bundle's
    /// LM extension file.
    #[wasm_bindgen(constructor)]
    pub fn new(
        bundle_json: &str,
        weights: &[u8],
        payload: &[u8],
        bitstream_version: Option<u8>,
        extension: Option<Vec<u8>>,
    ) -> Result<QuantizedLmChunkDecoder, JsValue> {
        Ok(Self {
            inner: crate::chunk_decode::QuantizedLmChunkDecoder::new_with_bitstream_version(
                bundle_json,
                weights,
                extension.as_deref(),
                payload,
                bitstream_version.unwrap_or(QUANTIZED_LM_BITSTREAM_VERSION),
            )
            .map_err(to_js_error)?,
        })
    }
    pub fn bitstream_version(&self) -> u8 { self.inner.bitstream_version() }
    #[wasm_bindgen(js_name = lmWindowFrameLength)]
    pub fn lm_window_frame_length(&self) -> usize { self.inner.lm_window_frame_length() }
    pub fn scale(&self) -> f32 { self.inner.scale() }
    pub fn pull(&mut self) -> Result<Vec<u16>, JsValue> { self.inner.pull().map_err(to_js_error) }
    #[wasm_bindgen(js_name = pullAll)]
    pub fn pull_all(&mut self, frame_length: usize) -> Result<Vec<u16>, JsValue> {
        self.inner.pull_all(frame_length).map_err(to_js_error)
    }
}

/// Reusable quantized LM session that parses weights (and optional `acv=5`
/// extension) once and reuses all internal scratch allocations across chunks.
///
/// Using one session per track eliminates copying and re-parsing 10–12 MB of
/// static LM weights across the JS/WASM boundary on every chunk.
#[wasm_bindgen]
pub struct QuantizedLmSession {
    meta: FrameBundleMetadata,
    lm: QuantizedLm,
    state: QuantizedLmState,
    lm_window_frame_length: usize,
    input_symbols: Vec<usize>,
    symbols: Vec<usize>,
    probability_scratch: ProbabilityScratch,
    cdf_scratch: CdfScratch,
    frame_scratch: FrameCodingScratch,
    bitstream_version: u8,
    parameters: EntropyParameters,
    last_scale: f32,
}

#[wasm_bindgen]
impl QuantizedLmSession {
    #[wasm_bindgen(constructor)]
    pub fn new(
        bundle_json: &str,
        weights: &[u8],
        bitstream_version: Option<u8>,
        extension: Option<Vec<u8>>,
    ) -> Result<QuantizedLmSession, JsValue> {
        let meta = parse_bundle(bundle_json)?;
        validate_lm_metadata(&meta).map_err(to_js_error)?;
        let version = bitstream_version.unwrap_or(QUANTIZED_LM_BITSTREAM_VERSION);
        let parameters = entropy_parameters(&meta, version).map_err(to_js_error)?;
        let loaded = load_lm_weights(&meta, weights, extension.as_deref(), version)
            .map_err(to_js_error)?;
        let lm_window_frame_length = loaded.frame_length.max(1);
        let lm = QuantizedLm::new(loaded);
        let state = lm.initial_state();
        let codebooks = meta.num_codebooks;
        Ok(Self {
            meta,
            lm,
            state,
            lm_window_frame_length,
            input_symbols: vec![0; codebooks],
            symbols: vec![0; codebooks],
            probability_scratch: ProbabilityScratch::default(),
            cdf_scratch: CdfScratch::default(),
            frame_scratch: FrameCodingScratch::default(),
            bitstream_version: version,
            parameters,
            last_scale: 1.0,
        })
    }

    pub fn bitstream_version(&self) -> u8 {
        self.bitstream_version
    }

    #[wasm_bindgen(js_name = lmWindowFrameLength)]
    pub fn lm_window_frame_length(&self) -> usize {
        self.lm_window_frame_length
    }

    #[wasm_bindgen(js_name = lastScale)]
    pub fn last_scale(&self) -> f32 {
        self.last_scale
    }

    /// Entropy-codes one frame `[codebooks, meta.frame_length]` as a framed
    /// CRC-32 ECDC chunk, resetting LM state without re-parsing weights.
    #[wasm_bindgen(js_name = encodeChunk)]
    pub fn encode_chunk(
        &mut self,
        scale: f32,
        codes: &[u16],
        frame_length: usize,
    ) -> Result<Vec<u8>, JsValue> {
        let codebooks = self.meta.num_codebooks;
        let expected_codes = codebooks
            .checked_mul(self.meta.frame_length)
            .ok_or_else(|| to_js_error("ECDC frame code shape overflows usize"))?;
        if codes.len() != expected_codes {
            return Err(to_js_error(format!(
                "ECDC frame code length {} does not match {} codebooks * {} frames",
                codes.len(),
                codebooks,
                self.meta.frame_length
            )));
        }
        validate_encoded_frame_length(&self.meta, frame_length).map_err(to_js_error)?;
        if frame_length > self.lm_window_frame_length {
            return Err(to_js_error(format!(
                "chunk exceeds LM positional capacity {}",
                self.lm_window_frame_length
            )));
        }

        self.lm.reset_state(&mut self.state);
        self.input_symbols.fill(0);
        let mut payload = Vec::new();
        if self.meta.normalize {
            payload.extend_from_slice(&scale.to_be_bytes());
        }
        let mut encoder =
            ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS).map_err(to_js_error)?;
        let probability = ProbabilityParameters {
            tau: 1.0,
            logit_step: self.parameters.logit_step,
            fp_scale: self.parameters.fp_scale,
        };
        let cardinality = self.meta.lm_cardinality();
        for step in 0..frame_length {
            for codebook in 0..codebooks {
                let symbol = codes[codebook * self.meta.frame_length + step] as usize;
                if symbol >= cardinality {
                    return Err(to_js_error(format!(
                        "symbol {symbol} exceeds cardinality {cardinality}"
                    )));
                }
                self.symbols[codebook] = symbol;
            }
            encode_frame_step(
                &mut self.lm,
                &mut self.state,
                &self.input_symbols,
                &self.symbols,
                cardinality,
                probability,
                self.parameters.min_range,
                &mut encoder,
                &mut self.frame_scratch,
                &mut self.probability_scratch,
                &mut self.cdf_scratch,
            )
            .map_err(to_js_error)?;
            for (dst, symbol) in self
                .input_symbols
                .iter_mut()
                .zip(self.symbols.iter().copied())
            {
                *dst = symbol + 1;
            }
        }
        finish_chunk_payload(&mut encoder, self.parameters.ending, &mut payload);
        lm_ecdc_chunk(&payload)
    }

    /// Entropy-decodes one chunk payload into `[codebooks, frame_length]` codes
    /// (returned directly as a `Uint16Array`). Call [`lastScale`] afterward for
    /// the chunk's scale.
    #[wasm_bindgen(js_name = decodeChunkCodes)]
    pub fn decode_chunk_codes(
        &mut self,
        payload: &[u8],
        frame_length: usize,
    ) -> Result<Vec<u16>, JsValue> {
        if frame_length > self.lm_window_frame_length {
            return Err(to_js_error(format!(
                "requested {frame_length} LM steps exceeding capacity {}",
                self.lm_window_frame_length
            )));
        }
        self.lm.reset_state(&mut self.state);
        self.input_symbols.fill(0);
        let mut cursor = Cursor::new(payload);
        let scale = if self.meta.normalize {
            let bytes = read_exactly(&mut cursor, 4).map_err(to_js_error)?;
            f32::from_be_bytes(bytes.try_into().expect("slice length"))
        } else {
            1.0
        };
        let remaining = payload.len().saturating_sub(cursor.position() as usize);
        let encoded = read_exactly(&mut cursor, remaining).map_err(to_js_error)?;
        let mut decoder = ArithmeticDecoder::new_with_ending(
            encoded,
            ARITHMETIC_TOTAL_RANGE_BITS,
            self.parameters.ending,
        )
        .map_err(to_js_error)?;

        let codebooks = self.meta.num_codebooks;
        let cardinality = self.meta.lm_cardinality();
        let probability = ProbabilityParameters {
            tau: 1.0,
            logit_step: self.parameters.logit_step,
            fp_scale: self.parameters.fp_scale,
        };
        let mut out = vec![0_u16; codebooks * frame_length];
        for step in 0..frame_length {
            decode_frame_step(
                &mut self.lm,
                &mut self.state,
                &self.input_symbols,
                cardinality,
                probability,
                self.parameters.min_range,
                &mut decoder,
                &mut self.frame_scratch,
                &mut self.probability_scratch,
                &mut self.cdf_scratch,
                &mut self.symbols,
            )
            .map_err(to_js_error)?;
            for (codebook, symbol) in self.symbols.iter().copied().enumerate() {
                out[codebook * frame_length + step] = u16::try_from(symbol).map_err(|_| {
                    to_js_error(format!("LM symbol {symbol} does not fit u16"))
                })?;
                self.input_symbols[codebook] = symbol + 1;
            }
        }
        self.last_scale = scale;
        Ok(out)
    }
}

fn parse_bundle(bundle_json: &str) -> Result<FrameBundleMetadata, JsValue> {
    let metadata: FrameBundleMetadata =
        serde_json::from_str(bundle_json).map_err(to_js_error)?;
    metadata.validate().map_err(to_js_error)?;
    Ok(metadata)
}

fn validate_lm_metadata(meta: &FrameBundleMetadata) -> anyhow::Result<()> {
    meta.validate_lm()
}

fn validate_encoded_frame_length(
    meta: &FrameBundleMetadata,
    frame_length: usize,
) -> anyhow::Result<()> {
    if frame_length == 0 || frame_length > meta.frame_length {
        anyhow::bail!(
            "ECDC frame length {frame_length} is outside 1..={}",
            meta.frame_length
        );
    }
    if fixed_context_samples(meta.segment_samples, meta.segment_stride)?.is_some()
        && frame_length != meta.frame_length
    {
        anyhow::bail!(
            "fixed-context ECDC requires all {} model-code frames; got {frame_length}",
            meta.frame_length
        );
    }
    Ok(())
}

fn symbols_from_codes(codes: &[u16], meta: &FrameBundleMetadata) -> anyhow::Result<Vec<usize>> {
    if codes.len() != meta.num_codebooks {
        anyhow::bail!(
            "LM code step length {} does not match num_codebooks {}",
            codes.len(),
            meta.num_codebooks
        );
    }
    let cardinality = meta.lm_cardinality();
    codes
        .iter()
        .copied()
        .map(|code| {
            let symbol = code as usize;
            if symbol >= cardinality {
                anyhow::bail!(
                    "LM symbol {} is outside cardinality {}",
                    symbol,
                    cardinality
                );
            }
            Ok(symbol)
        })
        .collect()
}

/// Crops each fully-decoded fixed model window (`segment_samples` long, the
/// same layout the native decoder produces) down to its owned region and
/// concatenates the results at logical stride positions. The output contains
/// exact cropped PCM. Callers can apply an optional seam repair after assembly.
fn fixed_context_crop_concat(
    meta: &FrameBundleMetadata,
    audio_length: usize,
    decoded_frames: &[f32],
    stride: usize,
    context: usize,
) -> anyhow::Result<Vec<f32>> {
    let starts = segment_starts(audio_length, stride);
    let frame_count = starts.len();
    let channels = meta.channels;
    let segment_samples = meta.segment_samples;

    let expected_total = frame_count
        .checked_mul(channels)
        .and_then(|value| value.checked_mul(segment_samples))
        .ok_or_else(|| {
            anyhow::anyhow!("decoded fixed-context frame buffer size overflows usize")
        })?;
    if decoded_frames.len() != expected_total {
        anyhow::bail!(
            "decoded frame sample count {} does not match expected {} for {} fixed-context frames",
            decoded_frames.len(),
            expected_total,
            frame_count
        );
    }

    let mut output = vec![0.0_f32; channels * audio_length];
    for (frame_index, offset) in starts.into_iter().enumerate() {
        let owned_len = (audio_length - offset).min(stride);
        if context + owned_len > segment_samples {
            anyhow::bail!(
                "decoded model output is too short: context={} owned_len={} decoded={}",
                context,
                owned_len,
                segment_samples
            );
        }
        let frame_base = frame_index * channels * segment_samples;
        for channel in 0..channels {
            let src_base = frame_base + channel * segment_samples + context;
            let dst_base = channel * audio_length + offset;
            output[dst_base..dst_base + owned_len]
                .copy_from_slice(&decoded_frames[src_base..src_base + owned_len]);
        }
    }
    Ok(output)
}

fn overlap_add_decoded_frames(
    meta: &FrameBundleMetadata,
    audio_length: usize,
    decoded_frames: &[f32],
    layout: EcdcChunkLayout,
) -> anyhow::Result<Vec<f32>> {
    let starts = segment_starts(audio_length, layout.stride);
    let frame_count = starts.len();
    if frame_count == 0 {
        return Ok(Vec::new());
    }

    let chunk_samples: Vec<usize> = starts
        .iter()
        .copied()
        .map(|offset| (audio_length - offset).min(layout.samples))
        .collect();
    let native_samples_per_code = meta
        .segment_samples
        .checked_div(meta.frame_length.max(1))
        .filter(|samples| *samples > 0)
        .unwrap_or(320);
    let native_decoded_samples: Vec<usize> = chunk_samples
        .iter()
        .copied()
        .map(|samples| {
            segment_frame_length(samples, meta.segment_samples, meta.frame_length)
                * native_samples_per_code
        })
        .collect();
    let exact_native_total: usize = native_decoded_samples
        .iter()
        .map(|samples| samples * meta.channels)
        .sum();
    let full_native_total = frame_count * meta.channels * meta.segment_samples;
    let exact_chunk_total: usize = chunk_samples
        .iter()
        .map(|samples| samples * meta.channels)
        .sum();
    let source_samples_per_frame = if decoded_frames.len() == exact_native_total {
        native_decoded_samples
    } else if decoded_frames.len() == full_native_total {
        vec![meta.segment_samples; frame_count]
    } else if decoded_frames.len() == exact_chunk_total {
        chunk_samples.clone()
    } else {
        let frame_channel_count = frame_count * meta.channels;
        if !decoded_frames.len().is_multiple_of(frame_channel_count) {
            anyhow::bail!(
                "decoded frame sample count {} is not divisible by {} frame channels for {} frames",
                decoded_frames.len(),
                frame_channel_count,
                frame_count
            );
        }
        vec![decoded_frames.len() / frame_channel_count; frame_count]
    };

    for (index, (decoded_samples, required_samples)) in source_samples_per_frame
        .iter()
        .copied()
        .zip(chunk_samples.iter().copied())
        .enumerate()
    {
        if decoded_samples < required_samples {
            anyhow::bail!(
                "decoded frame {index} sample count {decoded_samples} cannot satisfy ECDC chunk sample count {required_samples}"
            );
        }
    }
    let expected_total: usize = source_samples_per_frame
        .iter()
        .map(|samples| samples * meta.channels)
        .sum();
    if decoded_frames.len() != expected_total {
        anyhow::bail!(
            "decoded frame sample count {} does not match expected {} for {} ECDC frames",
            decoded_frames.len(),
            expected_total,
            frame_count
        );
    }

    let total_size = layout.stride * (frame_count - 1) + layout.samples;
    let mut output = vec![0.0_f32; meta.channels * total_size];
    let mut sum_weight = vec![0.0_f32; total_size];
    let weight = triangle_weight(layout.samples);
    let mut source_frame_base = 0usize;

    for frame in 0..frame_count {
        let offset = frame * layout.stride;
        let decoded_samples = source_samples_per_frame[frame];
        for sample in 0..chunk_samples[frame] {
            let w = weight[sample];
            sum_weight[offset + sample] += w;
            for channel in 0..meta.channels {
                let source_index = source_frame_base + channel * decoded_samples + sample;
                let target_index = channel * total_size + offset + sample;
                output[target_index] += decoded_frames[source_index] * w;
            }
        }
        source_frame_base += meta.channels * decoded_samples;
    }

    let mut trimmed = vec![0.0_f32; meta.channels * audio_length];
    for sample in 0..audio_length {
        let denom = sum_weight[sample];
        if denom <= 0.0 {
            continue;
        }
        for channel in 0..meta.channels {
            trimmed[channel * audio_length + sample] =
                output[channel * total_size + sample] / denom;
        }
    }
    Ok(trimmed)
}

fn triangle_weight(frame_length: usize) -> Vec<f32> {
    (0..frame_length)
        .map(|index| {
            let t = (index + 1) as f32 / (frame_length + 1) as f32;
            0.5 - (t - 0.5).abs()
        })
        .collect()
}

fn to_js_value<T: Serialize + ?Sized>(value: &T) -> Result<JsValue, JsValue> {
    let serializer = serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true);
    value.serialize(&serializer).map_err(to_js_error)
}

fn to_js_error(error: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::read_chunk_payload;
    use crate::ecdc::encode_lm_chunk_payload;
    use crate::format::ecdc_chunk_layout_for_chunk_count;
    use crate::portable_lm::PortableLmCodec;
    use ndarray::{Array2, Array3};
    use std::fs;
    use std::path::Path;

    fn test_bundle_json() -> String {
        serde_json::to_string(&FrameBundleMetadata {
            schema_version: 1,
            model_name: "encodec_48khz_test".to_string(),
            bandwidth_kbps: 12.0,
            sample_rate: 48_000,
            channels: 2,
            segment_samples: 48_000,
            segment_stride: 47_520,
            normalize: true,
            num_codebooks: 8,
            frame_length: 200,
            bits_per_codebook: Some(10),
            codebook_cardinality: Some(1024),
            encode_model: "encode_frame.onnx".to_string(),
            decode_model: "decode_frame.onnx".to_string(),
            lm_quant_weight_model: Some("lm_weights_q8.bin".to_string()),
            lm_extension_weight_model: None,
            lm_dim: Some(128),
            lm_num_layers: Some(1),
            lm_past_context: Some(0),
            lm_logit_step: Some(1.0 / 64.0),
            lm_entropy_logit_step: Some(crate::metadata::Q8_LM_LOGIT_STEP as f32),
            lm_cardinality: Some(1024),
            opset_version: 17,
        })
        .unwrap()
    }

    #[test]
    fn fixed_block_header_validates_one_packet_entry() {
        let bundle_json = test_bundle_json();
        let bundle_meta: FrameBundleMetadata = serde_json::from_str(&bundle_json).unwrap();
        let weights = [0x42_u8; 32];

        for block_samples in [48_123_usize, 65_537_usize] {
            let mut entry = lm_ecdc_fixed_header_for_weights(
                &bundle_json,
                block_samples,
                QUANTIZED_LM_BITSTREAM_VERSION,
                &weights,
            )
            .unwrap();
            write_chunk(&mut entry, &[1, 2, 3, 4], true).unwrap();

            let mut reader = Cursor::new(entry.as_slice());
            let metadata: EcdcMetadata = read_ecdc_header(&mut reader).unwrap();
            let mut packet_count = 0usize;
            while (reader.position() as usize) < entry.len() {
                read_chunk_payload(&mut reader, true).unwrap();
                packet_count += 1;
            }

            let layout =
                ecdc_chunk_layout_for_chunk_count(&bundle_meta, &metadata, packet_count).unwrap();
            assert_eq!(metadata.audio_length, block_samples);
            assert_eq!(layout.samples, block_samples);
            assert_eq!(layout.stride, block_samples);
            assert_eq!(packet_count, 1);
        }
    }

    /// The real 1.333s fixed-context bundle geometry: a 64,960-sample
    /// private model window holding 480 previous-context samples, 64,000
    /// owned samples, and 480 following-context samples.
    fn fixed_block_bundle_json() -> String {
        serde_json::to_string(&FrameBundleMetadata {
            schema_version: 1,
            model_name: "encodec_48khz_test".to_string(),
            bandwidth_kbps: 12.0,
            sample_rate: 48_000,
            channels: 2,
            segment_samples: 64_960,
            segment_stride: 64_000,
            normalize: true,
            num_codebooks: 8,
            frame_length: 203,
            bits_per_codebook: Some(10),
            codebook_cardinality: Some(1024),
            encode_model: "encode_frame.onnx".to_string(),
            decode_model: "decode_frame.onnx".to_string(),
            lm_quant_weight_model: Some("lm_weights_q8.bin".to_string()),
            lm_extension_weight_model: None,
            lm_dim: Some(128),
            lm_num_layers: Some(1),
            lm_past_context: Some(0),
            lm_logit_step: Some(1.0 / 64.0),
            lm_entropy_logit_step: Some(crate::metadata::Q8_LM_LOGIT_STEP as f32),
            lm_cardinality: Some(1024),
            opset_version: 17,
        })
        .unwrap()
    }

    #[test]
    fn fixed_block_header_uses_logical_audio_length_and_full_frame_length() {
        // The public ECDC header reports logical owned audio length (al =
        // 64,000), never the private 64,960-sample model window, and the
        // full bundle frame_length (fl = 203), never a proportion of al.
        let bundle_json = fixed_block_bundle_json();
        let weights = [0x42_u8; 32];
        let header = lm_ecdc_fixed_header_for_weights(
            &bundle_json,
            64_000,
            QUANTIZED_LM_BITSTREAM_VERSION,
            &weights,
        )
        .unwrap();
        let metadata: EcdcMetadata = read_ecdc_header(&mut Cursor::new(header.as_slice())).unwrap();
        assert_eq!(metadata.audio_length, 64_000);
        assert_eq!(metadata.lm_frame_length, Some(203));
        assert!(metadata.extra.is_empty());
    }

    #[test]
    fn fixed_context_geometry_is_recognized_with_480_sample_context() {
        assert_eq!(fixed_context_samples(64_960, 64_000).unwrap(), Some(480));
    }

    #[test]
    fn non_fixed_geometry_is_not_misclassified_as_fixed_context() {
        // Legacy EnCodec bundles may also have segment_samples >
        // segment_stride for ordinary overlap-add; only the explicitly
        // recognised fixed-context geometries should be treated specially.
        assert_eq!(fixed_context_samples(48_000, 47_520).unwrap(), None);
        assert_eq!(fixed_context_samples(64_960, 64_960).unwrap(), None);
        assert_eq!(fixed_context_samples(87_360, 86_400).unwrap(), None);
    }

    #[test]
    fn fixed_context_geometry_rejects_malformed_profiles() {
        // segment_samples smaller than segment_stride for a recognized
        // owned-duration stride.
        assert!(fixed_context_samples(63_999, 64_000).is_err());
        // Odd context excess (cannot be split symmetrically).
        assert!(fixed_context_samples(64_961, 64_000).is_err());
        // Even excess, but not the required 480 samples per side.
        assert!(fixed_context_samples(65_000, 64_000).is_err());
    }

    #[test]
    fn fixed_context_entropy_rejects_partial_model_codes() {
        let meta: FrameBundleMetadata =
            serde_json::from_str(&fixed_block_bundle_json()).unwrap();
        assert!(validate_encoded_frame_length(&meta, meta.frame_length).is_ok());
        assert!(validate_encoded_frame_length(&meta, meta.frame_length - 1).is_err());
        assert!(validate_encoded_frame_length(&meta, 0).is_err());
    }

    #[test]
    fn fixed_context_crop_concat_returns_untouched_owned_audio() {
        let meta: FrameBundleMetadata =
            serde_json::from_str(&fixed_block_bundle_json()).unwrap();
        let stride = meta.segment_stride;
        let context = 480usize;

        // Two full chunks plus a final partial chunk of 2,000 owned samples.
        let audio_length = stride * 2 + 2_000;
        let frame_count = 3usize;
        let mut decoded = vec![0.0_f32; frame_count * meta.channels * meta.segment_samples];
        for frame in 0..frame_count {
            for channel in 0..meta.channels {
                let base =
                    frame * meta.channels * meta.segment_samples + channel * meta.segment_samples;
                for index in 0..meta.segment_samples {
                    // Encode a value that lets us check exactly which
                    // window position (and therefore which logical sample)
                    // ended up in the output.
                    decoded[base + index] = (frame * 1_000_000 + channel * 100_000 + index) as f32;
                }
            }
        }

        let output =
            fixed_context_crop_concat(&meta, audio_length, &decoded, stride, context).unwrap();
        assert_eq!(output.len(), meta.channels * audio_length);

        // First owned sample of chunk 0 comes from model index `context`.
        assert_eq!(output[0], 480.0);
        // Every output sample is an exact crop result.
        assert_eq!(output[stride - 13], (context + stride - 13) as f32);
        assert_eq!(output[stride + 12], (1_000_000 + context + 12) as f32);
        assert_eq!(output[stride - 1], (context + stride - 1) as f32);
        assert_eq!(output[stride], (1_000_000 + context) as f32);
        // The final partial chunk contributes only its true owned length.
        assert_eq!(output[2 * stride + 12], (2_000_000 + context + 12) as f32);
        assert_eq!(output[audio_length - 1], (2_000_000 + 480 + 1_999) as f32);
    }

    #[test]
    fn fixed_context_crop_concat_rejects_too_short_decoded_output() {
        let meta: FrameBundleMetadata =
            serde_json::from_str(&fixed_block_bundle_json()).unwrap();
        let stride = meta.segment_stride;
        let context = 480usize;
        let audio_length = stride;
        // Too short: missing the full segment_samples length per channel.
        let decoded = vec![0.0_f32; meta.channels * (context + stride - 1)];
        assert!(fixed_context_crop_concat(&meta, audio_length, &decoded, stride, context).is_err());
    }

    /// The paired encoder shares one LM pass between two profiles. Each of
    /// its streams must equal what a single encoder writes for that profile,
    /// with and without the LM extension.
    #[test]
    fn paired_wasm_encoder_matches_two_single_encoders_for_every_version() {
        let root = Path::new("dist/wasm-fixed-bundles/bundles");
        let load = |name: &str| {
            let dir = root.join(name);
            let bundle_json = fs::read_to_string(dir.join("bundle.json")).ok()?;
            let weights = fs::read(dir.join("lm_weights_q8.bin")).ok()?;
            let extension = fs::read(dir.join("lm_extension_acv5.bin")).ok()?;
            Some((bundle_json, weights, extension))
        };
        let (Some(primary), Some(derived)) = (
            load("encodec_48khz_12kbps_1333ms"),
            load("encodec_48khz_6kbps_1333ms"),
        ) else {
            eprintln!("skipping paired entropy test; fixed bundles are unavailable");
            return;
        };
        let (codebooks, derived_codebooks, steps) = (8_usize, 4_usize, 6_usize);
        let scale = f32::from_bits(0x3f12_3456);
        let frames: Vec<Vec<u16>> = (0..steps)
            .map(|time| {
                (0..codebooks)
                    .map(|codebook| ((time * 257 + codebook * 73 + 19) % 1024) as u16)
                    .collect()
            })
            .collect();

        for version in [
            QUANTIZED_LM_BITSTREAM_VERSION,
            crate::format::FINE_GRID_LM_BITSTREAM_VERSION,
        ] {
            let extension = |bundle: &(String, Vec<u8>, Vec<u8>)| {
                (version == crate::format::FINE_GRID_LM_BITSTREAM_VERSION)
                    .then(|| bundle.2.clone())
            };
            let single = |bundle: &(String, Vec<u8>, Vec<u8>), codebooks: usize| {
                let mut encoder = QuantizedLmChunkEncoder::new(
                    &bundle.0,
                    &bundle.1,
                    scale,
                    Some(version),
                    extension(bundle),
                )
                .unwrap();
                for frame in &frames {
                    encoder.push(&frame[..codebooks]).unwrap();
                }
                encoder.finish()
            };

            let mut paired = QuantizedLmPairedChunkEncoder::new(
                &primary.0,
                &derived.0,
                &primary.1,
                &derived.1,
                scale,
                Some(version),
                extension(&primary),
                extension(&derived),
            )
            .unwrap();
            for frame in &frames {
                paired.push(frame).unwrap();
            }
            // `finish` wraps these payloads in a JavaScript value.
            let (paired_primary, paired_derived) = paired.finish_payloads();

            assert_eq!(paired_primary, single(&primary, codebooks), "acv={version}");
            assert_eq!(
                paired_derived,
                single(&derived, derived_codebooks),
                "acv={version}"
            );
        }
    }

    #[test]
    fn native_and_wasm_entropy_paths_preserve_codebook_time_order() {
        let Some(bundle_dir) = [
            "onnx-bundles/encodec_48khz_12kbps_1333ms",
            "dist/wasm-fixed-bundles/bundles/encodec_48khz_12kbps_1333ms",
        ]
        .into_iter()
        .map(Path::new)
        .find(|dir| dir.join("bundle.json").exists() && dir.join("lm_weights_q8.bin").exists()) else {
            eprintln!("skipping entropy parity test; fixed q8 bundle is unavailable");
            return;
        };
        let bundle_path = bundle_dir.join("bundle.json");
        let weights_path = bundle_dir.join("lm_weights_q8.bin");

        let bundle_json = fs::read_to_string(bundle_path).unwrap();
        let metadata: FrameBundleMetadata = serde_json::from_str(&bundle_json).unwrap();
        let weights = fs::read(weights_path).unwrap();
        // acv=5 runs the q8 weights with the bundle's extension applied.
        let extension = metadata
            .lm_extension_weight_model
            .as_deref()
            .map(|name| fs::read(bundle_dir.join(name)).unwrap());
        let steps = 4;
        let scale = f32::from_bits(0x3f12_3456);
        let mut codes = Array3::<i64>::zeros((1, metadata.num_codebooks, steps));
        for time in 0..steps {
            for codebook in 0..metadata.num_codebooks {
                codes[[0, codebook, time]] =
                    ((time * 257 + codebook * 73 + 19) % metadata.lm_cardinality()) as i64;
            }
        }

        let mut payloads = Vec::new();
        for version in [
            QUANTIZED_LM_BITSTREAM_VERSION,
            crate::format::FINE_GRID_LM_BITSTREAM_VERSION,
        ] {
            let fine = version == crate::format::FINE_GRID_LM_BITSTREAM_VERSION;
            if fine && extension.is_none() {
                eprintln!("skipping the acv=5 half; the bundle has no LM extension");
                continue;
            }
            let version_extension = if fine { extension.clone() } else { None };
            let parameters = entropy_parameters(&metadata, version).unwrap();
            let mut native_lm = match &version_extension {
                Some(extension) => {
                    PortableLmCodec::from_weights_with_extension(metadata.clone(), &weights, extension)
                        .unwrap()
                        .with_bitstream_version(version)
                        .unwrap()
                }
                None => PortableLmCodec::from_quantized_weights(metadata.clone(), &weights).unwrap(),
            };
            let scales = Array2::from_elem((1, 1), scale);
            let native_payload = encode_lm_chunk_payload(
                &mut native_lm,
                &codes,
                &scales,
                0,
                steps,
                parameters,
                1.0,
            )
            .unwrap();

            let mut wasm_encoder =
                QuantizedLmChunkEncoder::new(
                &bundle_json,
                &weights,
                scale,
                Some(version),
                version_extension.clone(),
            )
            .unwrap();
            assert_eq!(wasm_encoder.bitstream_version(), version);
            for time in 0..steps {
                let step_codes: Vec<u16> = (0..metadata.num_codebooks)
                    .map(|codebook| codes[[0, codebook, time]] as u16)
                    .collect();
                wasm_encoder.push(&step_codes).unwrap();
            }
            let wasm_payload = wasm_encoder.finish();
            assert_eq!(wasm_payload, native_payload);

            let mut wasm_decoder =
                QuantizedLmChunkDecoder::new(
                &bundle_json,
                &weights,
                &native_payload,
                Some(version),
                version_extension.clone(),
            )
            .unwrap();
            assert_eq!(wasm_decoder.scale().to_bits(), scale.to_bits());
            for time in 0..steps {
                let decoded = wasm_decoder.pull().unwrap();
                let expected: Vec<u16> = (0..metadata.num_codebooks)
                    .map(|codebook| codes[[0, codebook, time]] as u16)
                    .collect();
                assert_eq!(decoded, expected);
            }

            let mut bulk_decoder =
                QuantizedLmChunkDecoder::new(
                &bundle_json,
                &weights,
                &native_payload,
                Some(version),
                version_extension.clone(),
            )
            .unwrap();
            let decoded = bulk_decoder.pull_all(steps).unwrap();
            let codes_ref = &codes;
            let expected: Vec<u16> = (0..metadata.num_codebooks)
                .flat_map(|codebook| {
                    (0..steps).map(move |time| codes_ref[[0, codebook, time]] as u16)
                })
                .collect();
            assert_eq!(decoded, expected);
            payloads.push(native_payload);
        }

        // An omitted version is acv=2, as every existing JavaScript caller expects.
        let mut default_encoder =
            QuantizedLmChunkEncoder::new(&bundle_json, &weights, scale, None, None).unwrap();
        assert_eq!(default_encoder.bitstream_version(), QUANTIZED_LM_BITSTREAM_VERSION);
        for time in 0..steps {
            let step_codes: Vec<u16> = (0..metadata.num_codebooks)
                .map(|codebook| codes[[0, codebook, time]] as u16)
                .collect();
            default_encoder.push(&step_codes).unwrap();
        }
        assert_eq!(default_encoder.finish(), payloads[0]);
        if let Some(fine_payload) = payloads.get(1) {
            assert_ne!(&payloads[0], fine_payload);
        }
    }

    #[test]
    fn reusable_lm_session_matches_per_chunk_encode_and_decode() {
        let Some(bundle_dir) = [
            "onnx-bundles/encodec_48khz_12kbps_1333ms",
            "dist/wasm-fixed-bundles/bundles/encodec_48khz_12kbps_1333ms",
        ]
        .into_iter()
        .map(Path::new)
        .find(|dir| dir.join("bundle.json").exists() && dir.join("lm_weights_q8.bin").exists())
        else {
            eprintln!("skipping QuantizedLmSession test; fixed q8 bundle is unavailable");
            return;
        };

        let bundle_json = fs::read_to_string(bundle_dir.join("bundle.json")).unwrap();
        let metadata: FrameBundleMetadata = serde_json::from_str(&bundle_json).unwrap();
        let weights = fs::read(bundle_dir.join("lm_weights_q8.bin")).unwrap();
        let extension = metadata
            .lm_extension_weight_model
            .as_deref()
            .map(|name| fs::read(bundle_dir.join(name)).unwrap());
        let steps = metadata.frame_length;
        let scales = [f32::from_bits(0x3f12_3456), f32::from_bits(0x3ea8_7654)];
        let chunk_codes: Vec<Vec<u16>> = (0..scales.len())
            .map(|chunk_idx| {
                let mut codes = vec![0_u16; metadata.num_codebooks * metadata.frame_length];
                for codebook in 0..metadata.num_codebooks {
                    for time in 0..steps {
                        codes[codebook * metadata.frame_length + time] = ((chunk_idx * 409
                            + time * 257
                            + codebook * 73
                            + 19)
                            % metadata.lm_cardinality())
                            as u16;
                    }
                }
                codes
            })
            .collect();

        for version in [
            QUANTIZED_LM_BITSTREAM_VERSION,
            crate::format::FINE_GRID_LM_BITSTREAM_VERSION,
        ] {
            let fine = version == crate::format::FINE_GRID_LM_BITSTREAM_VERSION;
            if fine && extension.is_none() {
                continue;
            }
            let version_extension = if fine { extension.clone() } else { None };
            let mut session = QuantizedLmSession::new(
                &bundle_json,
                &weights,
                Some(version),
                version_extension.clone(),
            )
            .unwrap();
            assert_eq!(session.bitstream_version(), version);

            for (scale, codes) in scales.iter().copied().zip(chunk_codes.iter()) {
                let session_chunk = session.encode_chunk(scale, codes, steps).unwrap();
                let reference_chunk = lm_ecdc_chunk_from_frame_with_bitstream_version(
                    &bundle_json,
                    &weights,
                    scale,
                    codes,
                    steps,
                    version,
                    version_extension.clone(),
                )
                .unwrap();
                assert_eq!(session_chunk, reference_chunk, "acv={version}");

                let mut cursor = Cursor::new(session_chunk.as_slice());
                let raw_payload = crate::binary::read_chunk_payload(&mut cursor, true).unwrap();
                let decoded = session.decode_chunk_codes(&raw_payload, steps).unwrap();
                assert_eq!(session.last_scale().to_bits(), scale.to_bits());

                let mut reference_decoder = QuantizedLmChunkDecoder::new(
                    &bundle_json,
                    &weights,
                    &raw_payload,
                    Some(version),
                    version_extension.clone(),
                )
                .unwrap();
                let reference_decoded = reference_decoder.pull_all(steps).unwrap();
                assert_eq!(decoded, reference_decoded, "acv={version}");

                let expected: Vec<u16> = (0..metadata.num_codebooks)
                    .flat_map(|codebook| {
                        (0..steps).map(move |time| codes[codebook * metadata.frame_length + time])
                    })
                    .collect();
                assert_eq!(decoded, expected, "acv={version}");
            }
        }
    }
}
