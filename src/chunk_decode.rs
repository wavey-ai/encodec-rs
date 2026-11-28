//! Reusable packet decoder extracted unchanged from the browser bindings.
//! SoundKit and the existing WASM API call this same entropy implementation.
use crate::arithmetic::{ArithmeticDecoder, CdfScratch, StreamEnding};
use crate::binary::{read_chunk_payload, read_ecdc_header, read_exactly};
use crate::ecdc_presets::fixed_context_samples;
use crate::entropy::{ProbabilityParameters, ProbabilityScratch};
use crate::format::{
    ecdc_chunk_layout_for_chunk_count, ecdc_lm_frame_length, entropy_parameters, segment_starts,
    validate_metadata, EcdcMetadata, EntropyParameters, ARITHMETIC_TOTAL_RANGE_BITS,
    QUANTIZED_LM_BITSTREAM_VERSION,
};
use crate::frame_coding::{decode_frame_step, load_lm_weights, FrameCodingScratch};
use crate::metadata::FrameBundleMetadata;
use crate::quantized_lm::{QuantizedLm, QuantizedLmState};
use std::io::Cursor;

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LmEcdcChunk {
    pub offset: usize,
    pub samples: usize,
    pub frame_length: usize,
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LmEcdcChunks {
    pub metadata: EcdcMetadata,
    pub chunks: Vec<LmEcdcChunk>,
}

/// Splits an `acv=2` stream into its chunks.
///
/// Callers of this function build chunk decoders with
/// [`QuantizedLmChunkDecoder::new`], which assumes `acv=2`. A stream written
/// with another version would decode to wrong codes without any error, so it
/// is refused here. Use [`lm_ecdc_decode_chunks_versioned`] to accept it.
pub fn lm_ecdc_decode_chunks(
    bundle_json: &str,
    payload: &[u8],
) -> Result<LmEcdcChunks, anyhow::Error> {
    let chunks = lm_ecdc_decode_chunks_versioned(bundle_json, payload)?;
    if chunks.metadata.bitstream_version != QUANTIZED_LM_BITSTREAM_VERSION {
        return Err(anyhow::anyhow!(format!(
            "ECDC stream is acv={}; this caller only decodes acv={}. Split it with \
             lm_ecdc_decode_chunks_versioned and pass that version to each chunk decoder",
            chunks.metadata.bitstream_version, QUANTIZED_LM_BITSTREAM_VERSION,
        )));
    }
    Ok(chunks)
}

/// Splits a stream of any supported entropy version into its chunks.
///
/// The caller must decode each chunk with
/// [`QuantizedLmChunkDecoder::new_with_bitstream_version`], passing
/// `metadata.bitstream_version` from the result.
pub fn lm_ecdc_decode_chunks_versioned(
    bundle_json: &str,
    payload: &[u8],
) -> Result<LmEcdcChunks, anyhow::Error> {
    let meta = parse_bundle(bundle_json)?;
    let mut reader = Cursor::new(payload);
    let metadata: EcdcMetadata = read_ecdc_header(&mut reader)?;
    validate_metadata(&meta, &metadata)?;
    if !metadata.use_lm {
        return Err(anyhow::anyhow!("ECDC payload does not use LM coding"));
    }

    let mut raw_chunks = Vec::new();
    while (reader.position() as usize) < payload.len() {
        raw_chunks.push(read_chunk_payload(&mut reader, true)?);
    }

    let layout = ecdc_chunk_layout_for_chunk_count(&meta, &metadata, raw_chunks.len())?;
    let context = fixed_context_samples(meta.segment_samples, meta.segment_stride)?;
    let mut chunks = Vec::new();
    let starts = segment_starts(metadata.audio_length, layout.stride);
    if starts.len() != raw_chunks.len() {
        return Err(anyhow::anyhow!(format!(
            "LM ECDC payload has {} chunks, but metadata implies {} chunks",
            raw_chunks.len(),
            starts.len()
        )));
    }
    for (offset, payload) in starts.into_iter().zip(raw_chunks) {
        // `samples` is the logical owned length of this chunk, bounded by
        // segment_stride; it must never include the private context
        // samples that make up the rest of a fixed model window.
        let samples = (metadata.audio_length - offset).min(layout.stride);
        let frame_length = if context.is_some() {
            metadata
                .lm_frame_length
                .filter(|value| *value > 0)
                .unwrap_or(meta.frame_length)
        } else {
            ecdc_lm_frame_length(&metadata, samples, meta.segment_samples, meta.frame_length)
        };
        chunks.push(LmEcdcChunk {
            offset,
            samples,
            frame_length,
            payload,
        });
    }
    Ok(LmEcdcChunks { metadata, chunks })
}

pub struct QuantizedLmChunkDecoder {
    meta: FrameBundleMetadata,
    lm: QuantizedLm,
    state: QuantizedLmState,
    lm_window_frame_length: usize,
    input_symbols: Vec<usize>,
    decoder: ArithmeticDecoder,
    probability_scratch: ProbabilityScratch,
    cdf_scratch: CdfScratch,
    frame_scratch: FrameCodingScratch,
    scale: f32,
    pulled_steps: usize,
    bitstream_version: u8,
    parameters: EntropyParameters,
}

impl QuantizedLmChunkDecoder {
    /// Decodes one `acv=2` chunk. A chunk carries no version of its own, so
    /// pass the stream header's `acv`, and the LM extension it needs, to
    /// [`QuantizedLmChunkDecoder::new_with_bitstream_version`] for any other.
    pub fn new(
        bundle_json: &str,
        weights: &[u8],
        payload: &[u8],
    ) -> Result<QuantizedLmChunkDecoder, anyhow::Error> {
        Self::new_with_bitstream_version(
            bundle_json,
            weights,
            None,
            payload,
            QUANTIZED_LM_BITSTREAM_VERSION,
        )
    }

    /// Decodes one chunk of a stream whose header says `bitstream_version`.
    ///
    /// `weights` is the bundle's q8 file. `acv=5` also needs `extension`, the
    /// file the bundle names as `lm_extension_weight_model`; `acv=2` ignores
    /// it.
    pub fn new_with_bitstream_version(
        bundle_json: &str,
        weights: &[u8],
        extension: Option<&[u8]>,
        payload: &[u8],
        bitstream_version: u8,
    ) -> Result<QuantizedLmChunkDecoder, anyhow::Error> {
        Self::build(
            bundle_json,
            weights,
            extension,
            payload,
            bitstream_version,
            false,
        )
    }

    /// Like [`QuantizedLmChunkDecoder::new_with_bitstream_version`], but bits
    /// past the end of the payload always read as zeros, as they do for
    /// `acv=5`. It decodes a payload that
    /// [`QuantizedLmChunkDecoder::shortest_payload`] shortened, whatever the
    /// version; `container-report` uses it to measure `acv=2` files.
    pub fn new_zero_filled(
        bundle_json: &str,
        weights: &[u8],
        extension: Option<&[u8]>,
        payload: &[u8],
        bitstream_version: u8,
    ) -> Result<QuantizedLmChunkDecoder, anyhow::Error> {
        Self::build(
            bundle_json,
            weights,
            extension,
            payload,
            bitstream_version,
            true,
        )
    }

    fn build(
        bundle_json: &str,
        weights: &[u8],
        extension: Option<&[u8]>,
        payload: &[u8],
        bitstream_version: u8,
        zero_fill: bool,
    ) -> Result<QuantizedLmChunkDecoder, anyhow::Error> {
        let meta = parse_bundle(bundle_json)?;
        validate_lm_metadata(&meta)?;
        let parameters = entropy_parameters(&meta, bitstream_version)?;
        let weights = load_lm_weights(&meta, weights, extension, bitstream_version)?;
        let lm_window_frame_length = weights.frame_length.max(1);
        let lm = QuantizedLm::new(weights);
        let state = lm.initial_state();
        let mut cursor = Cursor::new(payload);
        let scale = if meta.normalize {
            let bytes = read_exactly(&mut cursor, 4)?;
            f32::from_be_bytes(bytes.try_into().expect("slice length"))
        } else {
            1.0
        };
        let remaining = payload.len().saturating_sub(cursor.position() as usize);
        let encoded = read_exactly(&mut cursor, remaining)?;
        Ok(Self {
            input_symbols: vec![0; meta.num_codebooks],
            meta,
            lm,
            state,
            lm_window_frame_length,
            decoder: ArithmeticDecoder::new_with_ending(
                encoded,
                ARITHMETIC_TOTAL_RANGE_BITS,
                if zero_fill {
                    StreamEnding::Shortest
                } else {
                    parameters.ending
                },
            )?,
            probability_scratch: ProbabilityScratch::default(),
            cdf_scratch: CdfScratch::default(),
            frame_scratch: FrameCodingScratch::default(),
            scale,
            pulled_steps: 0,
            bitstream_version,
            parameters,
        })
    }

    pub fn bitstream_version(&self) -> u8 {
        self.bitstream_version
    }

    /// This chunk's payload with the shortest arithmetic ending that
    /// [`QuantizedLmChunkDecoder::new_zero_filled`] decodes to the same
    /// codes. Call it after pulling every frame of the chunk. An `acv=5`
    /// payload already ends that way and comes back unchanged.
    pub fn shortest_payload(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        if self.meta.normalize {
            payload.extend_from_slice(&self.scale.to_be_bytes());
        }
        payload.extend_from_slice(&self.decoder.shortest_stream());
        payload
    }

    pub fn lm_window_frame_length(&self) -> usize {
        self.lm_window_frame_length
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn pull(&mut self) -> Result<Vec<u16>, anyhow::Error> {
        let mut symbols = vec![0; self.meta.num_codebooks];
        self.pull_symbols_into(&mut symbols)?;
        symbols
            .into_iter()
            .map(|symbol| {
                u16::try_from(symbol)
                    .map_err(|_| anyhow::anyhow!(format!("LM symbol {symbol} does not fit u16")))
            })
            .collect()
    }

    pub fn pull_all(&mut self, frame_length: usize) -> Result<Vec<u16>, anyhow::Error> {
        let remaining = self
            .lm_window_frame_length
            .saturating_sub(self.pulled_steps);
        if frame_length > remaining {
            return Err(anyhow::anyhow!(format!(
                "requested {frame_length} LM steps with only {remaining} remaining",
            )));
        }

        let codebooks = self.meta.num_codebooks;
        let mut codes = vec![0_u16; codebooks * frame_length];
        let mut symbols = vec![0_usize; codebooks];
        for step in 0..frame_length {
            self.pull_symbols_into(&mut symbols)?;
            for (codebook, symbol) in symbols.iter().copied().enumerate() {
                codes[codebook * frame_length + step] = u16::try_from(symbol)
                    .map_err(|_| anyhow::anyhow!(format!("LM symbol {symbol} does not fit u16")))?;
            }
        }
        Ok(codes)
    }
}

impl QuantizedLmChunkDecoder {
    fn pull_symbols_into(&mut self, symbols: &mut [usize]) -> Result<(), anyhow::Error> {
        if self.pulled_steps >= self.lm_window_frame_length {
            return Err(anyhow::anyhow!(format!(
                "chunk exceeds LM positional capacity {}",
                self.lm_window_frame_length
            )));
        }
        if symbols.len() != self.meta.num_codebooks {
            return Err(anyhow::anyhow!(format!(
                "a frame has {} symbols, not {}",
                self.meta.num_codebooks,
                symbols.len(),
            )));
        }
        decode_frame_step(
            &mut self.lm,
            &mut self.state,
            &self.input_symbols,
            self.meta.lm_cardinality(),
            ProbabilityParameters {
                tau: 1.0,
                logit_step: self.parameters.logit_step,
                fp_scale: self.parameters.fp_scale,
            },
            self.parameters.min_range,
            &mut self.decoder,
            &mut self.frame_scratch,
            &mut self.probability_scratch,
            &mut self.cdf_scratch,
            symbols,
        )?;
        for (dst, symbol) in self.input_symbols.iter_mut().zip(symbols.iter().copied()) {
            *dst = symbol + 1;
        }
        self.pulled_steps += 1;
        Ok(())
    }
}

fn parse_bundle(bundle_json: &str) -> anyhow::Result<FrameBundleMetadata> {
    let metadata: FrameBundleMetadata = serde_json::from_str(bundle_json)?;
    metadata.validate()?;
    Ok(metadata)
}
fn validate_lm_metadata(meta: &FrameBundleMetadata) -> anyhow::Result<()> {
    meta.validate_lm()
}
