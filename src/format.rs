use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ecdc_presets::fixed_context_samples;
use crate::arithmetic::StreamEnding;
use crate::metadata::FrameBundleMetadata;

pub const DEFAULT_FP_SCALE: i64 = 1 << 13;
pub const DEFAULT_MIN_RANGE: i64 = 2;
/// The original q8 entropy rules: the bundle's coarse logit grid (2.1 for the
/// shipped bundles) and a 2^13 probability scale.
pub const QUANTIZED_LM_BITSTREAM_VERSION: u8 = 2;
/// The same arithmetic coder and codes with sharper probabilities. Logits
/// snap to 1/64 and probabilities are counted at 2^16, and the q8 LM runs
/// with the bundle's extension file applied (`lm_extension_weight_model`):
/// finer attention weights, plus a term that conditions each codebook on the
/// lower codebooks of the same frame. Each chunk's arithmetic stream also
/// ends with only the bits a decoder cannot supply, where `acv=2` writes
/// about two bytes more. Payloads are about 6% smaller for the same codes.
/// The number skips 3 and 4, which the Wavey Python coder and the
/// layered-ECDC design note already use for other formats.
pub const FINE_GRID_LM_BITSTREAM_VERSION: u8 = 5;
pub const FINE_GRID_LOGIT_STEP: f64 = 1.0 / 64.0;
pub const FINE_GRID_FP_SCALE: i64 = 1 << 16;
/// The version an encoder writes unless the caller selects another one.
/// Decoders accept every supported version regardless of this value.
pub const DEFAULT_WRITE_BITSTREAM_VERSION: u8 = QUANTIZED_LM_BITSTREAM_VERSION;
pub const ARITHMETIC_TOTAL_RANGE_BITS: u32 = 24;

/// The probability and CDF rules that turn LM logits into arithmetic-coder
/// ranges. The `acv` field of an ECDC header selects them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntropyParameters {
    pub logit_step: f64,
    pub fp_scale: i64,
    pub min_range: i64,
    /// How each chunk's arithmetic stream ends.
    pub ending: StreamEnding,
}

pub fn is_supported_bitstream_version(bitstream_version: u8) -> bool {
    matches!(
        bitstream_version,
        QUANTIZED_LM_BITSTREAM_VERSION | FINE_GRID_LM_BITSTREAM_VERSION
    )
}

pub fn ensure_supported_bitstream_version(bitstream_version: u8) -> Result<()> {
    if !is_supported_bitstream_version(bitstream_version) {
        bail!(
            "unsupported ECDC bitstream version {}; supported versions are acv={} and acv={}",
            bitstream_version,
            QUANTIZED_LM_BITSTREAM_VERSION,
            FINE_GRID_LM_BITSTREAM_VERSION,
        );
    }
    Ok(())
}

/// Returns the entropy rules for one bitstream version.
///
/// Only `acv=2` reads its logit step from the bundle. The fine-grid rules are
/// fixed by the version itself, so a payload stays decodable whatever a
/// bundle's `lm_entropy_logit_step` says.
pub fn entropy_parameters(
    bundle: &FrameBundleMetadata,
    bitstream_version: u8,
) -> Result<EntropyParameters> {
    ensure_supported_bitstream_version(bitstream_version)?;
    if bitstream_version == FINE_GRID_LM_BITSTREAM_VERSION {
        return Ok(EntropyParameters {
            logit_step: FINE_GRID_LOGIT_STEP,
            fp_scale: FINE_GRID_FP_SCALE,
            min_range: DEFAULT_MIN_RANGE,
            ending: StreamEnding::Shortest,
        });
    }
    Ok(EntropyParameters {
        logit_step: bundle.lm_entropy_logit_step(),
        fp_scale: DEFAULT_FP_SCALE,
        min_range: DEFAULT_MIN_RANGE,
        ending: StreamEnding::Full,
    })
}

#[derive(Debug, Clone, Default)]
pub struct SourceAudioMetadata {
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
    pub total_frames: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EcdcChunkLayout {
    pub samples: usize,
    pub stride: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcdcMetadata {
    #[serde(rename = "m")]
    pub model_name: String,
    #[serde(rename = "al")]
    pub audio_length: usize,
    #[serde(rename = "nc")]
    pub num_codebooks: usize,
    #[serde(rename = "lm")]
    pub use_lm: bool,
    #[serde(rename = "fp", default = "default_fp_scale")]
    pub fp_scale: i64,
    #[serde(rename = "mr", default = "default_min_range")]
    pub min_range: i64,
    #[serde(rename = "acv", default)]
    pub bitstream_version: u8,
    #[serde(rename = "tau", skip_serializing_if = "Option::is_none")]
    pub lm_tau: Option<f32>,
    #[serde(rename = "lmh", skip_serializing_if = "Option::is_none")]
    pub lm_hash: Option<String>,
    #[serde(rename = "fl", skip_serializing_if = "Option::is_none")]
    pub lm_frame_length: Option<usize>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl EcdcMetadata {
    /// Builds `acv=2` metadata. Use
    /// [`EcdcMetadata::from_bundle_with_bitstream_version`] for another version.
    pub fn from_bundle(
        bundle: &FrameBundleMetadata,
        audio_length: usize,
        _source: Option<&SourceAudioMetadata>,
        lm_hash: Option<String>,
    ) -> Self {
        Self {
            model_name: bundle.model_name.clone(),
            audio_length,
            num_codebooks: bundle.num_codebooks,
            use_lm: true,
            fp_scale: DEFAULT_FP_SCALE,
            min_range: DEFAULT_MIN_RANGE,
            bitstream_version: QUANTIZED_LM_BITSTREAM_VERSION,
            lm_tau: Some(1.0),
            lm_hash,
            lm_frame_length: None,
            extra: BTreeMap::new(),
        }
    }

    pub fn from_bundle_with_bitstream_version(
        bundle: &FrameBundleMetadata,
        audio_length: usize,
        source: Option<&SourceAudioMetadata>,
        lm_hash: Option<String>,
        bitstream_version: u8,
    ) -> Result<Self> {
        let parameters = entropy_parameters(bundle, bitstream_version)?;
        let mut metadata = Self::from_bundle(bundle, audio_length, source, lm_hash);
        metadata.bitstream_version = bitstream_version;
        metadata.fp_scale = parameters.fp_scale;
        metadata.min_range = parameters.min_range;
        Ok(metadata)
    }
}

pub fn validate_metadata(
    bundle_meta: &FrameBundleMetadata,
    metadata: &EcdcMetadata,
) -> Result<()> {
    if metadata.model_name != bundle_meta.model_name {
        bail!(
            "ECDC payload model {} does not match bundle model {}",
            metadata.model_name,
            bundle_meta.model_name
        );
    }
    if metadata.num_codebooks != bundle_meta.num_codebooks {
        bail!(
            "ECDC payload num_codebooks {} does not match bundle {}",
            metadata.num_codebooks,
            bundle_meta.num_codebooks
        );
    }
    let parameters = entropy_parameters(bundle_meta, metadata.bitstream_version)?;
    if !metadata.use_lm {
        bail!("q8 ECDC payload unexpectedly advertises lm=false");
    }
    if metadata.fp_scale != parameters.fp_scale {
        bail!(
            "unsupported ECDC probability scale {} for acv={}; expected {}",
            metadata.fp_scale,
            metadata.bitstream_version,
            parameters.fp_scale,
        );
    }
    if metadata.min_range != parameters.min_range {
        bail!(
            "unsupported ECDC minimum range {} for acv={}; expected {}",
            metadata.min_range,
            metadata.bitstream_version,
            parameters.min_range,
        );
    }
    if metadata.lm_tau != Some(1.0) {
        bail!("unsupported ECDC LM temperature; expected binary32 value 1.0");
    }
    if let Some(lm_frame_length) = metadata.lm_frame_length {
        if lm_frame_length == 0 {
            bail!("ECDC LM frame length must be positive");
        }
    }
    Ok(())
}

pub fn ecdc_chunk_layout_from_ms(
    bundle_meta: &FrameBundleMetadata,
    chunk_ms: Option<f64>,
) -> Result<EcdcChunkLayout> {
    if fixed_context_samples(bundle_meta.segment_samples, bundle_meta.segment_stride)?.is_some() {
        if let Some(ms) = chunk_ms {
            if !ms.is_finite() || ms <= 0.0 {
                bail!("chunk_ms must be a positive finite value");
            }
            let bundle_ms =
                bundle_meta.segment_stride as f64 * 1000.0 / bundle_meta.sample_rate as f64;
            if (ms - bundle_ms).abs() > 5.0 {
                bail!("fixed bundle owns {bundle_ms:.3}ms per chunk; requested chunk_ms was {ms}");
            }
        }
        return Ok(EcdcChunkLayout {
            samples: bundle_meta.segment_samples,
            stride: bundle_meta.segment_stride,
        });
    }

    match chunk_ms {
        None => Ok(EcdcChunkLayout {
            samples: bundle_meta.segment_samples,
            stride: bundle_meta.segment_stride.max(1),
        }),
        Some(ms) => {
            if !ms.is_finite() || ms <= 0.0 {
                bail!("chunk_ms must be a positive finite value");
            }

            let samples_f64 = ms * bundle_meta.sample_rate as f64 / 1000.0;
            if !samples_f64.is_finite() || samples_f64 < 1.0 || samples_f64 > usize::MAX as f64 {
                bail!("chunk_ms {ms} cannot be represented as a valid PCM sample count");
            }

            let samples = samples_f64.round() as usize;
            if samples == 0 {
                bail!("chunk_ms {ms} rounds to zero PCM samples");
            }

            Ok(EcdcChunkLayout {
                samples,
                stride: samples,
            })
        }
    }
}

/// Returns the chunk geometry declared by the bundle itself, without
/// consulting ECDC stream metadata.
///
/// Use this when the caller is working from model-window payload structure or
/// separately tracked chunk counts rather than a single logical audio-length
/// field from one ECDC header. Recognised fixed-context bundles preserve their
/// private model-window/sample-domain split here.
pub fn ecdc_chunk_layout_from_bundle(
    bundle_meta: &FrameBundleMetadata,
) -> Result<EcdcChunkLayout> {
    match fixed_context_samples(bundle_meta.segment_samples, bundle_meta.segment_stride)? {
        Some(_context) => Ok(EcdcChunkLayout {
            samples: bundle_meta.segment_samples,
            stride: bundle_meta.segment_stride,
        }),
        None => Ok(EcdcChunkLayout {
            samples: bundle_meta.segment_samples,
            stride: bundle_meta.segment_stride.max(1),
        }),
    }
}

pub fn ecdc_chunk_layout_from_metadata(
    _bundle_meta: &FrameBundleMetadata,
    metadata: &EcdcMetadata,
) -> Result<EcdcChunkLayout> {
    // Each ECDC stream carries a single chunk spanning the whole audio, so the
    // chunk geometry is just the audio length; there is no separate `cs`/`cst`.
    let samples = metadata.audio_length;
    if samples == 0 {
        bail!("ECDC metadata has invalid audio length 0");
    }

    Ok(EcdcChunkLayout {
        samples,
        stride: samples,
    })
}

pub fn ecdc_chunk_layout_for_chunk_count(
    bundle_meta: &FrameBundleMetadata,
    metadata: &EcdcMetadata,
    chunk_count: usize,
) -> Result<EcdcChunkLayout> {
    // Recognised fixed-context bundles carry a private model window
    // (segment_samples) larger than the logical owned stride
    // (segment_stride). `metadata.audio_length` is logical output length,
    // not model-window length, so the bundle's own geometry must be used
    // here rather than substituting audio_length for both samples and
    // stride.
    let layout =
        match fixed_context_samples(bundle_meta.segment_samples, bundle_meta.segment_stride)? {
            Some(_context) => ecdc_chunk_layout_from_bundle(bundle_meta)?,
            None => ecdc_chunk_layout_from_metadata(bundle_meta, metadata)?,
        };
    let implied = segment_starts(metadata.audio_length, layout.stride).len();
    if implied != chunk_count {
        bail!("ECDC payload has {chunk_count} chunks, but metadata implies {implied} chunks");
    }
    Ok(layout)
}

/// Walks the length-prefixed ECDC packet stream starting at `payload_start`
/// (the byte offset just past the metadata header) and returns the byte range
/// of each packet. The 4-byte big-endian length prefix does not include the
/// prefix bytes themselves; packets carry either a 4- or 8-byte overhead before
/// the payload, so try the 8-byte framing first and require it to land exactly
/// on the payload end, else fall back to 4. This mirrors the JS port that used
/// to live in apps/shared/ecdc-pcm-layout.js.
pub fn ecdc_frame_ranges(
    bytes: &[u8],
    payload_start: usize,
) -> Result<Vec<std::ops::Range<usize>>> {
    if let Ok((ranges, true)) = ecdc_frame_ranges_with_overhead(bytes, payload_start, 8) {
        return Ok(ranges);
    }
    ecdc_frame_ranges_with_overhead(bytes, payload_start, 4).map(|(ranges, _exact)| ranges)
}

fn ecdc_frame_ranges_with_overhead(
    bytes: &[u8],
    mut offset: usize,
    overhead: usize,
) -> Result<(Vec<std::ops::Range<usize>>, bool)> {
    let mut ranges = Vec::new();

    while offset < bytes.len() {
        if offset + 4 > bytes.len() {
            bail!(
                "truncated ECDC frame length at byte {offset}: payload_len={}",
                bytes.len()
            );
        }

        let frame_len =
            u32::from_be_bytes(bytes[offset..offset + 4].try_into().expect("slice length"))
                as usize;

        if frame_len < 4 {
            bail!("invalid ECDC packet length at byte {offset}: {frame_len}");
        }

        let frame_end = offset
            .checked_add(overhead + frame_len)
            .ok_or_else(|| anyhow::anyhow!("ECDC packet length overflow"))?;

        if frame_end > bytes.len() {
            bail!(
                "ECDC packet at byte {} exceeds payload length: frame_end={}, payload_len={}",
                offset,
                frame_end,
                bytes.len()
            );
        }

        ranges.push(offset..frame_end);
        offset = frame_end;
    }

    Ok((ranges, offset == bytes.len()))
}

pub fn segment_starts(total_samples: usize, stride: usize) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut offset = 0usize;
    while offset < total_samples {
        starts.push(offset);
        offset += stride.max(1);
    }
    starts
}

pub fn segment_frame_length(samples: usize, segment_samples: usize, frame_length: usize) -> usize {
    (samples * frame_length).div_ceil(segment_samples)
}

pub fn ecdc_lm_frame_length(
    metadata: &EcdcMetadata,
    samples: usize,
    segment_samples: usize,
    frame_length: usize,
) -> usize {
    metadata
        .lm_frame_length
        .filter(|value| *value > 0)
        .unwrap_or_else(|| segment_frame_length(samples, segment_samples, frame_length))
}

fn default_fp_scale() -> i64 {
    DEFAULT_FP_SCALE
}

fn default_min_range() -> i64 {
    DEFAULT_MIN_RANGE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_serde_roundtrip_preserves_unknown_source_fields() {
        let metadata = EcdcMetadata {
            model_name: "encodec_48khz".into(),
            audio_length: 48000,
            num_codebooks: 4,
            use_lm: false,
            fp_scale: DEFAULT_FP_SCALE,
            min_range: DEFAULT_MIN_RANGE,
            bitstream_version: QUANTIZED_LM_BITSTREAM_VERSION,
            lm_tau: None,
            lm_hash: None,
            lm_frame_length: None,
            extra: BTreeMap::new(),
        };
        let json = serde_json::to_string(&metadata).unwrap();
        let source_json =
            json.trim_end_matches('}').to_owned() + ",\"osr\":44100,\"och\":2,\"ofr\":44100}";
        let decoded: EcdcMetadata = serde_json::from_str(&source_json).unwrap();
        assert_eq!(
            decoded.extra.get("osr").and_then(Value::as_u64),
            Some(44_100)
        );
        assert_eq!(decoded.extra.get("och").and_then(Value::as_u64), Some(2));
        assert_eq!(
            decoded.extra.get("ofr").and_then(Value::as_u64),
            Some(44_100)
        );
    }

    #[test]
    fn metadata_version_is_q8_only() {
        let bundle = FrameBundleMetadata {
            schema_version: 1,
            model_name: "encodec_48khz".into(),
            bandwidth_kbps: 12.0,
            sample_rate: 48_000,
            channels: 2,
            segment_samples: 48_000,
            segment_stride: 47_040,
            normalize: true,
            num_codebooks: 8,
            frame_length: 150,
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
        };

        let lm = EcdcMetadata::from_bundle(&bundle, 48_000, None, Some("hash".into()));
        assert_eq!(lm.bitstream_version, QUANTIZED_LM_BITSTREAM_VERSION);
        validate_metadata(&bundle, &lm).unwrap();

        let mut unsupported = lm.clone();
        unsupported.bitstream_version = 1;
        assert!(validate_metadata(&bundle, &unsupported).is_err());

        // 3 and 4 belong to other Wavey formats and must not be read as q8.
        for other in [0, 3, 4, 6] {
            let mut unsupported = lm.clone();
            unsupported.bitstream_version = other;
            assert!(validate_metadata(&bundle, &unsupported).is_err());
        }
    }

    #[test]
    fn fine_grid_version_carries_its_own_entropy_rules() {
        let mut bundle = fixed_1333ms_bundle();
        let coarse = entropy_parameters(&bundle, QUANTIZED_LM_BITSTREAM_VERSION).unwrap();
        assert_eq!(coarse.logit_step, 2.1_f32 as f64);
        assert_eq!(coarse.fp_scale, 1 << 13);
        assert_eq!(coarse.min_range, 2);
        assert_eq!(coarse.ending, StreamEnding::Full);

        // The fine-grid rules do not depend on what the bundle declares.
        bundle.lm_entropy_logit_step = Some(4.0);
        let fine = entropy_parameters(&bundle, FINE_GRID_LM_BITSTREAM_VERSION).unwrap();
        assert_eq!(fine.logit_step, 1.0 / 64.0);
        assert_eq!(fine.fp_scale, 1 << 16);
        assert_eq!(fine.min_range, 2);
        assert_eq!(fine.ending, StreamEnding::Shortest);
        assert!(entropy_parameters(&bundle, 3).is_err());

        let metadata = EcdcMetadata::from_bundle_with_bitstream_version(
            &bundle,
            64_000,
            None,
            Some("hash".into()),
            FINE_GRID_LM_BITSTREAM_VERSION,
        )
        .unwrap();
        assert_eq!(metadata.bitstream_version, FINE_GRID_LM_BITSTREAM_VERSION);
        assert_eq!(metadata.fp_scale, 1 << 16);
        validate_metadata(&bundle, &metadata).unwrap();

        // A header whose scale disagrees with its version is rejected.
        let mut mixed = metadata.clone();
        mixed.fp_scale = DEFAULT_FP_SCALE;
        assert!(validate_metadata(&bundle, &mixed).is_err());
        let mut mixed = EcdcMetadata::from_bundle(&bundle, 64_000, None, Some("hash".into()));
        mixed.fp_scale = FINE_GRID_FP_SCALE;
        assert!(validate_metadata(&bundle, &mixed).is_err());

        let json = serde_json::to_string(&metadata).unwrap();
        assert!(json.contains("\"acv\":5"));
        assert!(json.contains("\"fp\":65536"));
    }

    fn fixed_1333ms_bundle() -> FrameBundleMetadata {
        FrameBundleMetadata {
            schema_version: 1,
            model_name: "encodec_48khz".into(),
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

    #[test]
    fn frame_length_matches_python_formula() {
        assert_eq!(segment_frame_length(48_000, 48_000, 75), 75);
        assert_eq!(segment_frame_length(24_000, 48_000, 75), 38);
        assert_eq!(segment_frame_length(1, 48_000, 75), 1);
    }

    #[test]
    fn chunk_ms_uses_sample_rate_and_rounds_to_samples() {
        let bundle = FrameBundleMetadata {
            schema_version: 1,
            model_name: "encodec_48khz".into(),
            bandwidth_kbps: 12.0,
            sample_rate: 48_000,
            channels: 2,
            segment_samples: 48_000,
            segment_stride: 47_040,
            normalize: true,
            num_codebooks: 8,
            frame_length: 150,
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
        };

        let default_layout = ecdc_chunk_layout_from_ms(&bundle, None).unwrap();
        assert_eq!(default_layout.samples, 48_000);
        assert_eq!(default_layout.stride, 47_040);

        let custom_layout = ecdc_chunk_layout_from_ms(&bundle, Some(250.0)).unwrap();
        assert_eq!(custom_layout.samples, 12_000);
        assert_eq!(custom_layout.stride, 12_000);
    }

    #[test]
    fn chunk_layout_from_bundle_preserves_fixed_context_geometry() {
        let bundle = FrameBundleMetadata {
            schema_version: 1,
            model_name: "encodec_48khz".into(),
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
        };

        let layout = ecdc_chunk_layout_from_bundle(&bundle).unwrap();
        assert_eq!(layout.samples, 64_960);
        assert_eq!(layout.stride, 64_000);
    }

    #[test]
    fn chunk_ms_preserves_fixed_model_geometry() {
        let bundle = FrameBundleMetadata {
            schema_version: 1,
            model_name: "encodec_48khz".into(),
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
        };

        let layout = ecdc_chunk_layout_from_ms(&bundle, Some(1333.0)).unwrap();
        assert_eq!(layout.samples, 64_960);
        assert_eq!(layout.stride, 64_000);
        assert!(ecdc_chunk_layout_from_ms(&bundle, Some(250.0)).is_err());
    }
}
