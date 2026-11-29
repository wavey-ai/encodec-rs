use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "encodec-rs")]
#[command(about = "Deterministic EnCodec runtime with custom neural kernels")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[cfg(all(feature = "ecdc", feature = "native-kernel"))]
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum RdoPreset {
    /// Greedy RVQ (`lambda=0.0, beam=1`, byte-identical to standard EnCodec).
    Off,
    /// Perceptual winner (`lambda=0.5, beam=4`): beats greedy on SNR/SI-SDR/Mel-LSD/MR-STFT while shrinking 6–7% vs acv=5 (12–13% vs acv=2).
    Quality,
    /// Compression + quality winner (`lambda=1.0, beam=8`): ~11% smaller than acv=5 (~17% vs acv=2) while improving SNR/SI-SDR/Side SNR.
    Balanced,
    /// Maximum compression (`lambda=1.5, beam=8`): ~15% smaller than acv=5 (~20% vs acv=2), smaller than 7cb with higher SNR.
    Compact,
}

#[cfg(all(feature = "ecdc", feature = "native-kernel"))]
impl RdoPreset {
    fn defaults(self) -> (f32, usize) {
        match self {
            Self::Off => (0.0, 1),
            Self::Quality => (0.5, 4),
            Self::Balanced => (1.0, 8),
            Self::Compact => (1.5, 8),
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    #[cfg(not(feature = "ecdc"))]
    Unavailable,
    /// Assemble fixed wasm bundles: copy models + write manifests for each
    /// bundle, then write the top-level manifest. Replaces the python/bash
    /// glue in scripts/build_wasm_fixed_bundles.sh.
    #[cfg(feature = "ecdc")]
    FixBundles {
        /// Output root that will contain `bundles/<name>` and `manifest.json`.
        #[arg(long)]
        out_dir: std::path::PathBuf,
        /// Source model directory holding each `<name>` bundle.
        #[arg(long)]
        onnx_bundles_dir: std::path::PathBuf,
        /// Bundle names to assemble, in manifest order.
        bundles: Vec<String>,
    },
    /// Report where a file's container bytes go and what tighter chunk
    /// endings and framing would save. It writes nothing. Every chunk is
    /// decoded again from its shortened payload to prove the codes and scale
    /// survive. `acv=5` chunks already end the short way.
    #[cfg(feature = "ecdc")]
    ContainerReport {
        /// Bundle directory holding bundle.json and the LM weights.
        #[arg(long)]
        bundle: std::path::PathBuf,
        /// ECDC file to analyse.
        #[arg(long)]
        input: std::path::PathBuf,
    },
    /// Build the LM extension file that `acv=5` reads beside a bundle's q8
    /// LM weights, and record it in the bundle's bundle.json.
    #[cfg(feature = "ecdc")]
    BuildLmExtension {
        /// Bundle directory to extend: bundle.json and the q8 LM weights.
        #[arg(long)]
        bundle: std::path::PathBuf,
        /// The float (`ELMW0001`) LM weights the q8 file was quantized from.
        #[arg(long)]
        float_weights: std::path::PathBuf,
        /// Bundle whose encoder holds the full RVQ table. Use the profile
        /// with the most codebooks for every bundle, so that each smaller
        /// profile gets an exact prefix of the larger one's same-frame term.
        #[arg(long)]
        rvq_bundle: std::path::PathBuf,
        /// Strength of the same-frame term for codebooks 1, 2, ... (comma
        /// separated; codebook 0 has none). Omit to build without the term.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        strengths: Vec<f32>,
        /// Dimension of the subspace the same-frame term is evaluated in.
        #[arg(long, default_value_t = 64)]
        same_frame_dim: usize,
        /// Codebooks `1..N` define that subspace.
        #[arg(long, default_value_t = 8)]
        basis_codebooks: usize,
        /// File name of the extension inside the bundle directory.
        #[arg(long, default_value = "lm_extension_acv5.bin")]
        output: String,
    },
    /// Decode an ECDC payload with the native C neural decoder.
    #[cfg(all(feature = "ecdc", feature = "native-kernel"))]
    Decode {
        /// Bundle directory holding bundle.json, the q8 LM weights and decoder/.
        #[arg(long)]
        bundle: std::path::PathBuf,
        /// Input ECDC file.
        #[arg(long)]
        input: std::path::PathBuf,
        /// Output float32 WAV file.
        #[arg(long)]
        output: std::path::PathBuf,
    },
    /// Encode a WAV into ECDC with the native C neural encoder.
    #[cfg(all(feature = "ecdc", feature = "native-kernel"))]
    Encode {
        /// Bundle directory holding bundle.json, the q8 LM weights, encoder/ and decoder/.
        #[arg(long)]
        bundle: std::path::PathBuf,
        /// Input WAV file (48 kHz, 16/24/32-bit PCM or 32-bit float).
        #[arg(long)]
        input: std::path::PathBuf,
        /// Output ECDC file.
        #[arg(long)]
        output: std::path::PathBuf,
        /// Entropy coding version (`acv`) to write: 2 is the long-standing
        /// coder, 5 the finer coder (about 6% smaller, same audio). Version 5
        /// needs the bundle's LM extension file, and decoders older than it
        /// cannot read it.
        #[arg(long, default_value_t = encodec_rs::format::DEFAULT_WRITE_BITSTREAM_VERSION)]
        bitstream_version: u8,
        /// Named rate-distortion preset (`off`, `quality`, `balanced`, `compact`).
        /// Explicit `--rdo-lambda` or `--rvq-beam` flags override the preset.
        #[arg(long, value_enum, default_value_t = RdoPreset::Off)]
        rdo_preset: RdoPreset,
        /// Rate-distortion Lagrangian weight (`D + lambda * R`) for entropy-aware
        /// RVQ encoding. Overrides `--rdo-preset` when specified.
        #[arg(long)]
        rdo_lambda: Option<f32>,
        /// Beam width across RVQ codebook stages (`1` = greedy, `4..=16` = multi-stage
        /// beam search). Overrides `--rdo-preset` when specified.
        #[arg(long)]
        rvq_beam: Option<usize>,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        #[cfg(not(feature = "ecdc"))]
        Commands::Unavailable => Err("encodec-rs CLI requires the `ecdc` feature".into()),
        #[cfg(feature = "ecdc")]
        Commands::FixBundles {
            out_dir,
            onnx_bundles_dir,
            bundles,
        } => fix_bundles(&out_dir, &onnx_bundles_dir, &bundles),
        #[cfg(feature = "ecdc")]
        Commands::ContainerReport { bundle, input } => {
            container_report(&bundle, &input).map_err(|error| format!("{error:#}").into())
        }
        #[cfg(feature = "ecdc")]
        Commands::BuildLmExtension {
            bundle,
            float_weights,
            rvq_bundle,
            strengths,
            same_frame_dim,
            basis_codebooks,
            output,
        } => build_lm_extension_file(
            &bundle,
            &float_weights,
            &rvq_bundle,
            &strengths,
            same_frame_dim,
            basis_codebooks,
            &output,
        )
        .map_err(|error| format!("{error:#}").into()),
        #[cfg(all(feature = "ecdc", feature = "native-kernel"))]
        Commands::Decode {
            bundle,
            input,
            output,
        } => decode_native(&bundle, &input, &output).map_err(|error| error.to_string().into()),
        #[cfg(all(feature = "ecdc", feature = "native-kernel"))]
        Commands::Encode {
            bundle,
            input,
            output,
            bitstream_version,
            rdo_preset,
            rdo_lambda,
            rvq_beam,
        } => {
            let (default_lambda, default_beam) = rdo_preset.defaults();
            let lambda = rdo_lambda.unwrap_or(default_lambda);
            let beam = rvq_beam.unwrap_or(default_beam);
            encode_native(&bundle, &input, &output, bitstream_version, lambda, beam)
                .map_err(|error| error.to_string().into())
        }
    }
}

// ---------------------------------------------------------------------------
// Container report: where a file's structural bytes go.
// ---------------------------------------------------------------------------

/// Bytes of an unsigned LEB128 integer.
#[cfg(feature = "ecdc")]
fn varint_len(value: usize) -> usize {
    let bits = (usize::BITS - value.leading_zeros()).max(1) as usize;
    bits.div_ceil(7)
}

#[cfg(feature = "ecdc")]
fn container_report(bundle_dir: &std::path::Path, input: &std::path::Path) -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use encodec_rs::chunk_decode::{lm_ecdc_decode_chunks_versioned, QuantizedLmChunkDecoder};
    use encodec_rs::format::FINE_GRID_LM_BITSTREAM_VERSION;
    use encodec_rs::metadata::FrameBundleMetadata;

    let read = |name: &str| {
        std::fs::read(bundle_dir.join(name))
            .with_context(|| format!("failed to read {name} in {}", bundle_dir.display()))
    };
    let bundle_json = String::from_utf8(read("bundle.json")?).context("bundle.json is not UTF-8")?;
    let bundle: FrameBundleMetadata =
        serde_json::from_str(&bundle_json).context("failed to parse bundle.json")?;
    let weights = read(
        bundle
            .lm_quant_weight_model
            .as_deref()
            .context("bundle does not include lm_quant_weight_model")?,
    )?;
    let file =
        std::fs::read(input).with_context(|| format!("failed to read {}", input.display()))?;
    let parsed = lm_ecdc_decode_chunks_versioned(&bundle_json, &file)?;
    let version = parsed.metadata.bitstream_version;
    let extension = if version == FINE_GRID_LM_BITSTREAM_VERSION {
        Some(read(
            bundle
                .lm_extension_weight_model
                .as_deref()
                .context("the stream is acv=5 but the bundle has no LM extension")?,
        )?)
    } else {
        None
    };

    // Current framing: a 4-byte length and a 4-byte CRC-32 before each payload.
    const CHUNK_FRAMING: usize = 8;
    let scale_bytes = if bundle.normalize { 4 } else { 0 };
    let chunks = parsed.chunks.len();
    let payload_bytes: usize = parsed.chunks.iter().map(|chunk| chunk.payload.len()).sum();
    let header_bytes = file
        .len()
        .checked_sub(payload_bytes + CHUNK_FRAMING * chunks)
        .context("chunk payloads exceed the file length")?;

    let mut tight_payload_bytes = 0_usize;
    let mut tight_length_bytes = 0_usize;
    for (index, chunk) in parsed.chunks.iter().enumerate() {
        let mut decoder = QuantizedLmChunkDecoder::new_with_bitstream_version(
            &bundle_json,
            &weights,
            extension.as_deref(),
            &chunk.payload,
            version,
        )?;
        let codes = decoder.pull_all(chunk.frame_length)?;
        let tight = decoder.shortest_payload();
        if tight.len() > chunk.payload.len() {
            bail!("chunk {index}: the shortened payload is longer than the original");
        }
        // The shortened payload, and the original, through the decoder a
        // tighter format would use.
        for payload in [&tight, &chunk.payload] {
            let mut check = QuantizedLmChunkDecoder::new_zero_filled(
                &bundle_json,
                &weights,
                extension.as_deref(),
                payload,
                version,
            )?;
            if check.pull_all(chunk.frame_length)? != codes
                || check.scale().to_bits() != decoder.scale().to_bits()
            {
                bail!("chunk {index}: the zero-filling decoder returned different codes");
            }
        }
        tight_payload_bytes += tight.len();
        tight_length_bytes += varint_len(tight.len());
    }

    let current = file.len();
    let percent = |bytes: usize| {
        let change = 100.0 * (bytes as f64 - current as f64) / current as f64;
        (change * 1000.0).round() / 1000.0
    };
    let layout = |bytes: usize| serde_json::json!({ "bytes": bytes, "changePercent": percent(bytes) });
    let tight_ending = header_bytes + CHUNK_FRAMING * chunks + tight_payload_bytes;
    let tight_varint_crc32 = header_bytes + tight_length_bytes + 4 * chunks + tight_payload_bytes;
    let tight_varint_crc16 = header_bytes + tight_length_bytes + 2 * chunks + tight_payload_bytes;
    // docs/profile-1-container.md: 100 + 20 * chunk_count structural bytes.
    let profile_1 = |payloads: usize| 100 + 20 * chunks + payloads;

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "input": input.display().to_string(),
            "acv": version,
            "chunks": chunks,
            "roundTrip": "every chunk decodes to the same codes and scale from its shortened payload",
            "current": {
                "fileBytes": current,
                "headerBytes": header_bytes,
                "framingBytes": CHUNK_FRAMING * chunks,
                "scaleBytes": scale_bytes * chunks,
                "arithmeticBytes": payload_bytes - scale_bytes * chunks,
            },
            "tightEnding": {
                "arithmeticBytes": tight_payload_bytes - scale_bytes * chunks,
                "savedBytes": payload_bytes - tight_payload_bytes,
                "savedBytesPerChunk":
                    ((payload_bytes - tight_payload_bytes) as f64 / chunks.max(1) as f64 * 100.0).round() / 100.0,
            },
            "layouts": {
                "tightEnding": layout(tight_ending),
                "tightEndingVarintLength": layout(tight_varint_crc32),
                "tightEndingVarintLengthCrc16": layout(tight_varint_crc16),
                "profile1Proposed": layout(profile_1(payload_bytes)),
                "profile1ProposedTightEnding": layout(profile_1(tight_payload_bytes)),
            },
        }))?
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// LM extension: the acv=5 companion of a bundle's q8 LM weights.
// ---------------------------------------------------------------------------

#[cfg(feature = "ecdc")]
#[allow(clippy::too_many_arguments)]
fn build_lm_extension_file(
    bundle_dir: &std::path::Path,
    float_weights: &std::path::Path,
    rvq_bundle: &std::path::Path,
    strengths: &[f32],
    same_frame_dim: usize,
    basis_codebooks: usize,
    output: &str,
) -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use encodec_rs::lm_extension::{build_lm_extension, read_bundle_rvq_table, SameFrameSource};
    use encodec_rs::metadata::FrameBundleMetadata;
    use encodec_rs::quantized_lm::QuantizedLmWeights;
    use encodec_rs::stable_hash::stable_hash_hex;

    let bundle_path = bundle_dir.join("bundle.json");
    let bundle_text = std::fs::read_to_string(&bundle_path)
        .with_context(|| format!("failed to read {}", bundle_path.display()))?;
    let bundle: FrameBundleMetadata = serde_json::from_str(&bundle_text)
        .with_context(|| format!("failed to parse {}", bundle_path.display()))?;
    bundle.validate_lm()?;
    let base_name = bundle
        .lm_quant_weight_model
        .as_deref()
        .context("bundle does not include lm_quant_weight_model")?;
    let base = std::fs::read(bundle_dir.join(base_name))
        .with_context(|| format!("failed to read {base_name} in {}", bundle_dir.display()))?;
    let float = std::fs::read(float_weights)
        .with_context(|| format!("failed to read {}", float_weights.display()))?;

    let cardinality = bundle.lm_cardinality();
    let (rvq, rvq_codebooks, rvq_dimension) = read_bundle_rvq_table(rvq_bundle, cardinality)?;
    // The bundle's own codec must use a prefix of that table, or the term
    // would be built from vectors this profile never decodes with.
    let (own, own_codebooks, own_dimension) = read_bundle_rvq_table(bundle_dir, cardinality)?;
    if own_dimension != rvq_dimension
        || own_codebooks > rvq_codebooks
        || own
            .iter()
            .zip(&rvq)
            .any(|(left, right)| left.to_bits() != right.to_bits())
    {
        bail!(
            "the RVQ table of {} is not a prefix of the one in {}",
            bundle_dir.display(),
            rvq_bundle.display(),
        );
    }
    // Index 0 is unused; the command line lists codebooks 1 and up.
    let mut all_strengths = vec![0.0_f32];
    all_strengths.extend_from_slice(strengths);
    let source = SameFrameSource {
        rvq: &rvq,
        rvq_dimension,
        dimension: same_frame_dim,
        basis_codebooks,
        strengths: &all_strengths,
    };
    let (extension, report) = build_lm_extension(
        &base,
        &float,
        (!strengths.is_empty()).then_some(&source),
    )?;
    // Refuse to write a file the runtime would not load.
    QuantizedLmWeights::from_bytes_with_extension(&base, &extension)?
        .validate_for_metadata(&bundle)?;

    let output_path = bundle_dir.join(output);
    std::fs::write(&output_path, &extension)
        .with_context(|| format!("failed to write {}", output_path.display()))?;

    // Record the file in bundle.json without disturbing its key order.
    let entry = format!("\"lm_extension_weight_model\": \"{output}\",");
    let mut lines: Vec<String> = bundle_text.lines().map(str::to_owned).collect();
    if let Some(line) = lines
        .iter_mut()
        .find(|line| line.trim_start().starts_with("\"lm_extension_weight_model\""))
    {
        let indent = line.len() - line.trim_start().len();
        *line = format!("{}{entry}", " ".repeat(indent));
    } else {
        let at = lines
            .iter()
            .position(|line| line.trim_start().starts_with("\"lm_quant_weight_model\""))
            .context("bundle.json has no lm_quant_weight_model line to insert after")?;
        if !lines[at].trim_end().ends_with(',') {
            bail!("lm_quant_weight_model is the last key of bundle.json; cannot insert after it");
        }
        let indent = lines[at].len() - lines[at].trim_start().len();
        lines.insert(at + 1, format!("{}{entry}", " ".repeat(indent)));
    }
    let updated = lines.join("\n") + "\n";
    let reparsed: FrameBundleMetadata =
        serde_json::from_str(&updated).context("updated bundle.json no longer parses")?;
    if reparsed.lm_extension_weight_model.as_deref() != Some(output) {
        bail!("updated bundle.json does not name the extension");
    }
    std::fs::write(&bundle_path, updated)
        .with_context(|| format!("failed to write {}", bundle_path.display()))?;

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "bundle": bundle_dir.display().to_string(),
            "extension": output,
            "bytes": extension.len(),
            "sha256": stable_hash_hex(&extension),
            "codebooks": report.codebooks,
            "attentionWeights": report.attention_weights,
            "requantizationMismatches": report.requantization_mismatches,
            "largestResidual": report.largest_residual,
            "sameFrameDimension": report.same_frame_dimension,
            "subspaceEnergy": report.subspace_energy,
        }))?
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Decode: native C neural decoder + deterministic q8 LM.
// ---------------------------------------------------------------------------

#[cfg(all(feature = "ecdc", feature = "native-kernel"))]
fn decode_native(
    bundle_dir: &std::path::Path,
    input: &std::path::Path,
    output: &std::path::Path,
) -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use encodec_rs::ecdc::decode_ecdc_with_batch_size;
    use encodec_rs::metadata::FrameBundleMetadata;
    use encodec_rs::native_kernel::NativeFrameCodec;
    use encodec_rs::portable_lm::PortableLmCodec;

    let bundle_path = bundle_dir.join("bundle.json");
    let bundle: FrameBundleMetadata =
        serde_json::from_slice(&std::fs::read(&bundle_path).with_context(|| {
            format!("failed to read {}", bundle_path.display())
        })?)
        .with_context(|| format!("failed to parse {}", bundle_path.display()))?;
    bundle.validate_lm()?;

    let mut codec = NativeFrameCodec::from_bundle_dir(bundle_dir)?;
    let mut lm_codec = PortableLmCodec::from_dir(bundle_dir)?;
    let payload = std::fs::read(input)
        .with_context(|| format!("failed to read {}", input.display()))?;

    const DECODE_BATCH_SIZE: usize = 8;
    let decoded = decode_ecdc_with_batch_size(&mut codec, &mut lm_codec, &payload, DECODE_BATCH_SIZE)?;
    let audio_length = decoded.metadata.audio_length;
    let frame_count = encodec_rs::format::segment_starts(audio_length, bundle.segment_stride).len();
    let audio = decoded
        .audio
        .as_slice()
        .context("decoded audio buffer is not contiguous")?;
    if audio.len() != bundle.channels * audio_length {
        bail!(
            "decoded audio length {} does not match {} channels * {audio_length} samples",
            audio.len(),
            bundle.channels,
        );
    }

    write_float_wav(output, audio, bundle.channels, bundle.sample_rate)?;
    println!(
        "decoded {} frames, {} samples, {} Hz, {} channels -> {}",
        frame_count,
        audio_length,
        bundle.sample_rate,
        bundle.channels,
        output.display(),
    );
    Ok(())
}

#[cfg(all(feature = "ecdc", feature = "native-kernel"))]
fn write_float_wav(
    path: &std::path::Path,
    planar: &[f32],
    channels: usize,
    sample_rate: usize,
) -> anyhow::Result<()> {
    use anyhow::{bail, Context};

    if channels == 0 {
        bail!("WAV output requires at least one channel");
    }
    let frames = planar.len() / channels;
    if frames * channels != planar.len() {
        bail!("planar audio length is not a multiple of the channel count");
    }
    let data_bytes = planar.len() * 4;
    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&3_u16.to_le_bytes());
    out.extend_from_slice(&(channels as u16).to_le_bytes());
    out.extend_from_slice(&(sample_rate as u32).to_le_bytes());
    out.extend_from_slice(&((sample_rate * channels * 4) as u32).to_le_bytes());
    out.extend_from_slice(&((channels * 4) as u16).to_le_bytes());
    out.extend_from_slice(&32_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    for frame in 0..frames {
        for channel in 0..channels {
            out.extend_from_slice(&planar[channel * frames + frame].to_le_bytes());
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    std::fs::write(path, out).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Encode: deterministic q8 LM + native C neural encoder.
// ---------------------------------------------------------------------------

#[cfg(all(feature = "ecdc", feature = "native-kernel"))]
fn encode_native(
    bundle_dir: &std::path::Path,
    input: &std::path::Path,
    output: &std::path::Path,
    bitstream_version: u8,
    rdo_lambda: f32,
    rvq_beam: usize,
) -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use encodec_rs::binary::write_chunk;
    use encodec_rs::ecdc::{
        encode_ecdc_header_with_bitstream_version, encode_ecdc_segment_batch_with_options, LmCodec,
    };
    use encodec_rs::ecdc_presets::fixed_context_samples;
    use encodec_rs::format::{entropy_parameters, segment_starts};
    use encodec_rs::metadata::FrameBundleMetadata;
    use encodec_rs::native_kernel::NativeFrameCodec;
    use encodec_rs::portable_lm::PortableLmCodec;
    use encodec_rs::rdo::{encode_rdo_lm_chunks_parallel, RdoConfig};
    use ndarray::Array3;

    let rdo_config = RdoConfig {
        lambda: rdo_lambda,
        beam_width: rvq_beam,
    }
    .validate()?;

    let bundle_path = bundle_dir.join("bundle.json");
    let bundle: FrameBundleMetadata = serde_json::from_slice(
        &std::fs::read(&bundle_path)
            .with_context(|| format!("failed to read {}", bundle_path.display()))?,
    )
    .with_context(|| format!("failed to parse {}", bundle_path.display()))?;
    bundle.validate_lm()?;

    let (planar, channels, frames, sample_rate) = read_wav(input)?;
    if sample_rate != bundle.sample_rate {
        bail!(
            "WAV sample rate {sample_rate} does not match the bundle's {}",
            bundle.sample_rate
        );
    }
    if channels != bundle.channels {
        bail!(
            "WAV channel count {channels} does not match the bundle's {}",
            bundle.channels
        );
    }

    let mut codec = NativeFrameCodec::from_bundle_dir_encoder_only(bundle_dir)?;
    let mut lm_codec = PortableLmCodec::from_dir(bundle_dir)?.with_bitstream_version(bitstream_version)?;
    let lm_hash = lm_codec
        .bitstream_lm_hash()
        .map(str::to_owned)
        .context("bundle LM does not expose its weight hash")?;
    let header = encode_ecdc_header_with_bitstream_version(
        &codec,
        frames,
        None,
        Some(lm_hash),
        None,
        lm_codec.bitstream_version(),
    )?;
    let context = fixed_context_samples(bundle.segment_samples, bundle.segment_stride)?
        .context("the native encode CLI supports fixed-context bundles only")?;

    let mut packets: Vec<u8> = Vec::new();
    let starts = segment_starts(frames, bundle.segment_stride);
    let chunk_count = starts.len();
    const ENCODE_BATCH_SIZE: usize = 8;
    let window_len = channels * bundle.segment_samples;
    if rdo_config.is_active() {
        lm_codec.prepare_bitstream_version(lm_codec.bitstream_version())?;
        let weights_arc = lm_codec
            .prepared_weights_arc()
            .context("portable LM did not expose shared weights")?;
        let params = entropy_parameters(&bundle, lm_codec.bitstream_version())?;
        for chunk_starts in starts.chunks(ENCODE_BATCH_SIZE) {
            let batch_len = chunk_starts.len();
            let mut batch_data = vec![0.0f32; batch_len * window_len];
            for (batch_idx, &start) in chunk_starts.iter().enumerate() {
                let dst_base = batch_idx * window_len;
                for channel in 0..channels {
                    for sample in 0..bundle.segment_samples {
                        let absolute = start as isize - context as isize + sample as isize;
                        if absolute >= 0 && (absolute as usize) < frames {
                            batch_data[dst_base + channel * bundle.segment_samples + sample] =
                                planar[channel * frames + absolute as usize];
                        }
                    }
                }
            }
            let window_slices: Vec<&[f32]> = (0..batch_len)
                .map(|idx| &batch_data[idx * window_len..(idx + 1) * window_len])
                .collect();
            let encoder = codec
                .encoder_mut()
                .context("native codec has no encoder loaded")?;
            let chunk_latents = encoder.encode_latents_batch_parallel(&window_slices)?;
            let (_, _, rvq_dim) = encoder.rvq_geometry();
            let jobs: Vec<(&[f32], f32, usize)> = chunk_latents
                .iter()
                .map(|(latents, scale)| (latents.as_slice(), *scale, bundle.frame_length))
                .collect();
            let payloads = encode_rdo_lm_chunks_parallel(
                &weights_arc,
                &bundle,
                &jobs,
                encoder.rvq_embeddings(),
                encoder.rvq_norms(),
                rvq_dim,
                params,
                rdo_config,
            )?;
            for payload in payloads {
                write_chunk(&mut packets, &payload, true)?;
            }
        }
    } else {
        for chunk_starts in starts.chunks(ENCODE_BATCH_SIZE) {
            let batch_len = chunk_starts.len();
            let mut batch_data = vec![0.0f32; batch_len * window_len];
            for (batch_idx, &start) in chunk_starts.iter().enumerate() {
                let dst_base = batch_idx * window_len;
                for channel in 0..channels {
                    for sample in 0..bundle.segment_samples {
                        let absolute = start as isize - context as isize + sample as isize;
                        if absolute >= 0 && (absolute as usize) < frames {
                            batch_data[dst_base + channel * bundle.segment_samples + sample] =
                                planar[channel * frames + absolute as usize];
                        }
                    }
                }
            }
            let batch =
                Array3::from_shape_vec((batch_len, channels, bundle.segment_samples), batch_data)
                    .context("failed to shape the encoder window batch")?;
            let frame_lengths = vec![bundle.frame_length; batch_len];
            encode_ecdc_segment_batch_with_options(
                &mut codec,
                &mut lm_codec,
                &batch,
                &frame_lengths,
                |bytes| {
                    packets.extend_from_slice(bytes);
                    Ok(())
                },
            )?;
        }
    }

    let mut out = header;
    out.extend_from_slice(&packets);
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    std::fs::write(output, &out)
        .with_context(|| format!("failed to write {}", output.display()))?;
    println!(
        "encoded {frames} frames in {chunk_count} chunks -> {} ({} bytes)",
        output.display(),
        out.len(),
    );
    Ok(())
}

#[cfg(all(feature = "ecdc", feature = "native-kernel"))]
fn read_wav(path: &std::path::Path) -> anyhow::Result<(Vec<f32>, usize, usize, usize)> {
    use anyhow::{bail, Context};

    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("{} is not a RIFF/WAVE file", path.display());
    }
    let mut format: Option<(u32, usize, usize, usize)> = None;
    let mut data: Option<&[u8]> = None;
    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let body = offset + 8;
        if body + size > bytes.len() {
            bail!("a WAV chunk runs past the end of the file");
        }
        if id == b"fmt " {
            if size < 16 {
                bail!("the WAV fmt chunk is too small");
            }
            let tag = u16::from_le_bytes([bytes[body], bytes[body + 1]]) as u32;
            let channels = u16::from_le_bytes([bytes[body + 2], bytes[body + 3]]) as usize;
            let rate = u32::from_le_bytes([
                bytes[body + 4],
                bytes[body + 5],
                bytes[body + 6],
                bytes[body + 7],
            ]) as usize;
            let bits = u16::from_le_bytes([bytes[body + 14], bytes[body + 15]]) as usize;
            let sub = if tag == 0xfffe && size >= 40 {
                u32::from_le_bytes([
                    bytes[body + 24],
                    bytes[body + 25],
                    bytes[body + 26],
                    bytes[body + 27],
                ])
            } else {
                tag
            };
            format = Some((sub, channels, rate, bits));
        } else if id == b"data" {
            data = Some(&bytes[body..body + size]);
        }
        offset = body + size + (size & 1);
    }
    let (sub, channels, rate, bits) = format.context("the WAV has no fmt chunk")?;
    let data = data.context("the WAV has no data chunk")?;
    if channels == 0 {
        bail!("the WAV has no channels");
    }
    let bytes_per_sample = bits / 8;
    if bytes_per_sample == 0 {
        bail!("the WAV bit depth is zero");
    }
    let frames = data.len() / (channels * bytes_per_sample);
    let mut planar = vec![0.0f32; channels * frames];
    for frame in 0..frames {
        for channel in 0..channels {
            let at = (frame * channels + channel) * bytes_per_sample;
            planar[channel * frames + frame] = match (sub, bits) {
                (1, 16) => i16::from_le_bytes([data[at], data[at + 1]]) as f32 / 32_768.0,
                (1, 24) => {
                    let packed =
                        data[at] as i32 | (data[at + 1] as i32) << 8 | (data[at + 2] as i32) << 16;
                    let signed = (packed << 8) >> 8;
                    signed as f32 / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as f32
                        / 2_147_483_648.0
                }
                (3, 32) => {
                    f32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
                }
                _ => bail!("unsupported WAV format: subformat {sub} at {bits} bits"),
            };
        }
    }
    Ok((planar, channels, frames, rate))
}

// ---------------------------------------------------------------------------
// FixBundles: copy the models and the q8 LM, and write the manifests.
// ---------------------------------------------------------------------------

#[cfg(feature = "ecdc")]
type FixResult<T> = Result<T, Box<dyn std::error::Error>>;

#[cfg(feature = "ecdc")]
#[derive(serde::Serialize)]
struct LmHeader {
    dim: u32,
    layers: u32,
    heads: u32,
    codebooks: u32,
    cardinality: u32,
    frame_length: u32,
    past_context: u32,
}

#[cfg(feature = "ecdc")]
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct BundleManifest {
    name: String,
    bundle_json: String,
    lm_weights: String,
    encode_model: String,
    decode_model: String,
    model_name: serde_json::Value,
    bandwidth_kbps: serde_json::Value,
    sample_rate: serde_json::Value,
    channels: serde_json::Value,
    segment_samples: serde_json::Value,
    segment_stride: serde_json::Value,
    frame_length: serde_json::Value,
    num_codebooks: serde_json::Value,
    lm: LmHeader,
}

#[cfg(feature = "ecdc")]
#[derive(serde::Serialize)]
struct TopManifest<'a> {
    pkg: &'a str,
    bundles: Vec<BundleManifest>,
}

#[cfg(feature = "ecdc")]
fn fix_bundles(
    out_dir: &std::path::Path,
    onnx_bundles_dir: &std::path::Path,
    bundles: &[String],
) -> FixResult<()> {
    use std::fs;

    if bundles.is_empty() {
        return Err("fix-bundles requires at least one bundle name".into());
    }

    let mut manifests = Vec::with_capacity(bundles.len());
    for name in bundles {
        let src = onnx_bundles_dir.join(name);
        let dst = out_dir.join("bundles").join(name);

        let bundle_json_path = src.join("bundle.json");
        let lm_weights_path = src.join("lm_weights_q8.bin");
        if !bundle_json_path.is_file() {
            return Err(format!("missing {}", bundle_json_path.display()).into());
        }
        if !lm_weights_path.is_file() {
            return Err(format!("missing {}", lm_weights_path.display()).into());
        }

        fs::create_dir_all(&dst)?;
        fs::copy(&bundle_json_path, dst.join("bundle.json"))?;
        fs::copy(&lm_weights_path, dst.join("lm_weights_q8.bin"))?;

        let bundle: serde_json::Value = serde_json::from_slice(&fs::read(&bundle_json_path)?)?;
        let encode_model = bundle
            .get("encode_model")
            .and_then(|v| v.as_str())
            .unwrap_or("encode_frame.onnx")
            .to_string();
        let decode_model = bundle
            .get("decode_model")
            .and_then(|v| v.as_str())
            .unwrap_or("decode_frame.onnx")
            .to_string();

        copy_model_asset(&src, &dst, &encode_model)?;
        copy_model_asset(&src, &dst, &decode_model)?;

        let lm = read_lm_header(&lm_weights_path)?;
        let field = |key: &str| bundle.get(key).cloned().unwrap_or(serde_json::Value::Null);
        let manifest = BundleManifest {
            name: name.clone(),
            bundle_json: "bundle.json".to_string(),
            lm_weights: "lm_weights_q8.bin".to_string(),
            encode_model,
            decode_model,
            model_name: field("model_name"),
            bandwidth_kbps: field("bandwidth_kbps"),
            sample_rate: field("sample_rate"),
            channels: field("channels"),
            segment_samples: field("segment_samples"),
            segment_stride: field("segment_stride"),
            frame_length: field("frame_length"),
            num_codebooks: field("num_codebooks"),
            lm,
        };
        write_json(&dst.join("manifest.json"), &manifest)?;
        manifests.push(manifest);
    }

    let top = TopManifest {
        pkg: "pkg",
        bundles: manifests,
    };
    write_json(&out_dir.join("manifest.json"), &top)?;
    println!("{}", serde_json::to_string_pretty(&top)?);
    Ok(())
}

// Copy a model asset that is either a single file `<model>` or a split
// `<model>.parts.json` describing chunk files to copy alongside it.
#[cfg(feature = "ecdc")]
fn copy_model_asset(
    src_dir: &std::path::Path,
    dst_dir: &std::path::Path,
    model_name: &str,
) -> FixResult<()> {
    use std::fs;

    let direct = src_dir.join(model_name);
    if direct.is_file() {
        fs::copy(&direct, dst_dir.join(model_name))?;
        return Ok(());
    }

    let parts_name = format!("{model_name}.parts.json");
    let parts_path = src_dir.join(&parts_name);
    if parts_path.is_file() {
        fs::copy(&parts_path, dst_dir.join(&parts_name))?;
        let parts: serde_json::Value = serde_json::from_slice(&fs::read(&parts_path)?)?;
        if let Some(entries) = parts.get("parts").and_then(|v| v.as_array()) {
            for entry in entries {
                let Some(part) = entry.as_str() else { continue };
                let dst = dst_dir.join(part);
                if let Some(parent) = dst.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::copy(src_dir.join(part), dst)?;
            }
        }
        return Ok(());
    }

    Err(format!(
        "missing {} or {} in {}",
        model_name,
        parts_name,
        src_dir.display()
    )
    .into())
}

// Read the 7 little-endian u32 header values that follow the 8-byte magic in a
// quantized LM weight file (see quantized_lm.rs).
#[cfg(feature = "ecdc")]
fn read_lm_header(path: &std::path::Path) -> FixResult<LmHeader> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 36 {
        return Err(format!("{} is too small to hold an LM header", path.display()).into());
    }
    let read = |index: usize| -> u32 {
        let start = 8 + index * 4;
        u32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ])
    };
    Ok(LmHeader {
        dim: read(0),
        layers: read(1),
        heads: read(2),
        codebooks: read(3),
        cardinality: read(4),
        frame_length: read(5),
        past_context: read(6),
    })
}

#[cfg(feature = "ecdc")]
fn write_json<T: serde::Serialize>(path: &std::path::Path, value: &T) -> FixResult<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    std::fs::write(path, text)?;
    Ok(())
}
