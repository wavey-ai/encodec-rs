//! Cross-OS / cross-architecture determinism and golden-vector checks.
//!
//! These tests lock the exact byte-level output of the q8 LM, `ELMX0001`
//! extension, probability quantization, deterministic CDF, and arithmetic
//! coder across `aarch64`, `x86_64`, and `wasm32`.
//!
//! Because `synthetic_lm_and_entropy_golden_vectors_match_bit_for_bit` builds
//! its own small weights in memory, it runs on every platform and CI runner
//! without external bundle files.
#![cfg(feature = "ecdc")]

use anyhow::Result;
use encodec_rs::chunk_decode::{lm_ecdc_decode_chunks_versioned, QuantizedLmChunkDecoder};
use encodec_rs::ecdc::{encode_audio_to_ecdc_with_options, FrameCodec};
use encodec_rs::format::{FINE_GRID_LM_BITSTREAM_VERSION, QUANTIZED_LM_BITSTREAM_VERSION};
use encodec_rs::lm_extension::{build_lm_extension, SameFrameSource};
use encodec_rs::metadata::FrameBundleMetadata;
use encodec_rs::portable_lm::PortableLmCodec;
use encodec_rs::quantized_lm::QuantizedLmWeights;
use encodec_rs::stable_hash::stable_hash_hex;
use ndarray::{Array2, Array3};

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) / ((1_u64 << 24) as f32) * 2.0 - 1.0;
        unit * scale
    }
}

fn push_f32s(out: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn push_quantized_matrix(
    float_out: &mut Vec<u8>,
    q8_out: &mut Vec<u8>,
    rows: usize,
    cols: usize,
    rng: &mut Lcg,
) {
    let mut matrix = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols {
        matrix.push(rng.next_f32(0.45));
    }
    push_f32s(float_out, &matrix);

    let mut scales = Vec::with_capacity(rows);
    let mut weights = Vec::with_capacity(rows * cols);
    for row in matrix.chunks_exact(cols) {
        let max_abs = row.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        scales.push(scale);
        for &val in row {
            let q = libm::roundf(val / scale).clamp(-127.0, 127.0) as i8;
            weights.push(q as u8);
        }
    }
    push_f32s(q8_out, &scales);
    q8_out.extend_from_slice(&weights);
}

fn build_synthetic_fixture() -> (FrameBundleMetadata, Vec<u8>, Vec<u8>, Array3<i64>, Array2<f32>) {
    let dim = 16_usize;
    let layers = 2_usize;
    let heads = 4_usize;
    let codebooks = 4_usize;
    let cardinality = 32_usize;
    let frame_length = 16_usize;
    let past_context = 8_usize;
    let hidden = dim * 4;
    let mut rng = Lcg(0x7c5f_91a3_4d2b_e811);

    let mut float_bytes = Vec::new();
    let mut q8_bytes = Vec::new();
    float_bytes.extend_from_slice(b"ELMW0001");
    q8_bytes.extend_from_slice(b"ELMQ0001");
    for value in [
        dim,
        layers,
        heads,
        codebooks,
        cardinality,
        frame_length,
        past_context,
    ] {
        let le = (value as u32).to_le_bytes();
        float_bytes.extend_from_slice(&le);
        q8_bytes.extend_from_slice(&le);
    }

    let push_shared = |f: &mut Vec<u8>, q: &mut Vec<u8>, len: usize, scale: f32, rng: &mut Lcg| {
        let vals: Vec<f32> = (0..len).map(|_| rng.next_f32(scale)).collect();
        push_f32s(f, &vals);
        push_f32s(q, &vals);
    };

    // norm_in_weight, norm_in_bias, pos_emb
    let norm_w: Vec<f32> = (0..dim).map(|_| 1.0 + rng.next_f32(0.1)).collect();
    push_f32s(&mut float_bytes, &norm_w);
    push_f32s(&mut q8_bytes, &norm_w);
    push_shared(&mut float_bytes, &mut q8_bytes, dim, 0.05, &mut rng);
    push_shared(
        &mut float_bytes,
        &mut q8_bytes,
        frame_length * dim,
        0.2,
        &mut rng,
    );

    for _ in 0..layers {
        push_quantized_matrix(&mut float_bytes, &mut q8_bytes, 3 * dim, dim, &mut rng);
        push_shared(&mut float_bytes, &mut q8_bytes, 3 * dim, 0.05, &mut rng);
        push_quantized_matrix(&mut float_bytes, &mut q8_bytes, dim, dim, &mut rng);
        push_shared(&mut float_bytes, &mut q8_bytes, dim, 0.05, &mut rng);
        push_quantized_matrix(&mut float_bytes, &mut q8_bytes, hidden, dim, &mut rng);
        push_shared(&mut float_bytes, &mut q8_bytes, hidden, 0.05, &mut rng);
        push_quantized_matrix(&mut float_bytes, &mut q8_bytes, dim, hidden, &mut rng);
        push_shared(&mut float_bytes, &mut q8_bytes, dim, 0.05, &mut rng);
        for _ in 0..2 {
            let w: Vec<f32> = (0..dim).map(|_| 1.0 + rng.next_f32(0.1)).collect();
            push_f32s(&mut float_bytes, &w);
            push_f32s(&mut q8_bytes, &w);
            push_shared(&mut float_bytes, &mut q8_bytes, dim, 0.05, &mut rng);
        }
    }

    for _ in 0..codebooks {
        push_shared(
            &mut float_bytes,
            &mut q8_bytes,
            (cardinality + 1) * dim,
            0.3,
            &mut rng,
        );
    }
    for _ in 0..codebooks {
        push_quantized_matrix(&mut float_bytes, &mut q8_bytes, cardinality, dim, &mut rng);
        push_shared(&mut float_bytes, &mut q8_bytes, cardinality, 0.2, &mut rng);
    }

    let rvq_dim = 16_usize;
    let rvq: Vec<f32> = (0..codebooks * cardinality * rvq_dim)
        .map(|_| rng.next_f32(0.5))
        .collect();
    let strengths = [0.0_f32, -0.35, -0.25, -0.20];
    let same_frame = SameFrameSource {
        rvq: &rvq,
        rvq_dimension: rvq_dim,
        dimension: 8,
        basis_codebooks: codebooks,
        strengths: &strengths,
    };
    let (ext_bytes, _report) =
        build_lm_extension(&q8_bytes, &float_bytes, Some(&same_frame)).unwrap();

    let mut codes = Array3::<i64>::zeros((1, codebooks, frame_length));
    for t in 0..frame_length {
        for k in 0..codebooks {
            codes[[0, k, t]] = ((rng.next_u64() as usize) % cardinality) as i64;
        }
    }
    let scale = Array2::from_elem((1, 1), 0.3125_f32);

    let metadata = FrameBundleMetadata {
        schema_version: 1,
        model_name: "encodec_synth_cross_arch".into(),
        bandwidth_kbps: 6.0,
        sample_rate: 48_000,
        channels: 2,
        segment_samples: 512,
        segment_stride: 512,
        normalize: true,
        num_codebooks: codebooks,
        frame_length,
        bits_per_codebook: Some(5),
        codebook_cardinality: Some(cardinality),
        encode_model: "synthetic".into(),
        decode_model: "synthetic".into(),
        lm_quant_weight_model: Some("synthetic_q8.bin".into()),
        lm_extension_weight_model: Some("synthetic_ext.bin".into()),
        lm_dim: Some(dim),
        lm_num_layers: Some(layers),
        lm_past_context: Some(past_context),
        lm_logit_step: Some(1.0 / 64.0),
        lm_entropy_logit_step: Some(2.1),
        lm_cardinality: Some(cardinality),
        opset_version: 17,
    };

    (metadata, q8_bytes, ext_bytes, codes, scale)
}

struct MockFrameCodec {
    meta: FrameBundleMetadata,
    codes: Array3<i64>,
    scale: Array2<f32>,
}

impl FrameCodec for MockFrameCodec {
    fn metadata(&self) -> &FrameBundleMetadata {
        &self.meta
    }

    fn encode_frame(&mut self, _audio: &Array3<f32>) -> Result<(Array3<i64>, Array2<f32>)> {
        Ok((self.codes.clone(), self.scale.clone()))
    }

    fn decode_frame(&mut self, _codes: &Array3<i64>, _scale: &Array2<f32>) -> Result<Array3<f32>> {
        Ok(Array3::zeros((1, self.meta.channels, self.meta.segment_samples)))
    }
}

#[test]
fn synthetic_lm_and_entropy_golden_vectors_match_bit_for_bit() -> Result<()> {
    let (meta, q8_bytes, ext_bytes, codes, scale) = build_synthetic_fixture();
    let bundle_json = serde_json::to_string(&meta)?;
    let dummy_audio = Array3::<f32>::zeros((1, meta.channels, meta.segment_samples));

    let mut frame_codec = MockFrameCodec {
        meta: meta.clone(),
        codes: codes.clone(),
        scale: scale.clone(),
    };

    let mut lm_acv2 = PortableLmCodec::from_weights_with_extension(
        meta.clone(),
        &q8_bytes,
        &ext_bytes,
    )?;
    lm_acv2.set_bitstream_version(QUANTIZED_LM_BITSTREAM_VERSION)?;
    let ecdc_acv2 =
        encode_audio_to_ecdc_with_options(&mut frame_codec, &mut lm_acv2, &dummy_audio, None, 1, true, None)?;

    let mut lm_acv5 = PortableLmCodec::from_weights_with_extension(
        meta.clone(),
        &q8_bytes,
        &ext_bytes,
    )?;
    lm_acv5.set_bitstream_version(FINE_GRID_LM_BITSTREAM_VERSION)?;
    let ecdc_acv5 =
        encode_audio_to_ecdc_with_options(&mut frame_codec, &mut lm_acv5, &dummy_audio, None, 1, true, None)?;

    let q8_sha = stable_hash_hex(&q8_bytes);
    let ext_sha = stable_hash_hex(&ext_bytes);
    let acv2_sha = stable_hash_hex(&ecdc_acv2);
    let acv5_sha = stable_hash_hex(&ecdc_acv5);

    // Golden SHA-256 digests locked across aarch64, x86_64, and wasm32.
    const EXPECTED_Q8_SHA: &str =
        "519a5011692b8576b82b9dd5abe2a82dc8172890c67006a88f7d9cd49ce25879";
    const EXPECTED_EXT_SHA: &str =
        "b65b01d97eee4e7ae4afc95a70ace8be689e2161c7e2e504e2c407d6d284c70e";
    const EXPECTED_ACV2_SHA: &str =
        "6b8d6fdf497fe6661b6ddb36d615bf0fe1b36e1bdb05b6166cbb04274b4aef6d";
    const EXPECTED_ACV5_SHA: &str =
        "20735b54151aea4d0d68a3cfaa032a18aeb81cff4f6a9905bfc661cce5bfaf64";

    assert_eq!(q8_sha, EXPECTED_Q8_SHA, "q8 weight hash drifted");
    assert_eq!(ext_sha, EXPECTED_EXT_SHA, "ELMX0001 extension hash drifted");
    assert_eq!(acv2_sha, EXPECTED_ACV2_SHA, "acv=2 ECDC bytes drifted across arch");
    assert_eq!(acv5_sha, EXPECTED_ACV5_SHA, "acv=5 ECDC bytes drifted across arch");

    let codes_ref = &codes;
    let expected_flat_codes: Vec<u16> = (0..meta.num_codebooks)
        .flat_map(|k| (0..meta.frame_length).map(move |t| codes_ref[[0, k, t]] as u16))
        .collect();

    for (version, stream, ext) in [
        (QUANTIZED_LM_BITSTREAM_VERSION, &ecdc_acv2, None),
        (FINE_GRID_LM_BITSTREAM_VERSION, &ecdc_acv5, Some(ext_bytes.as_slice())),
    ] {
        let parsed = lm_ecdc_decode_chunks_versioned(&bundle_json, stream)?;
        assert_eq!(parsed.chunks.len(), 1);
        let chunk = &parsed.chunks[0];
        let mut decoder = QuantizedLmChunkDecoder::new_with_bitstream_version(
            &bundle_json,
            &q8_bytes,
            ext,
            &chunk.payload,
            version,
        )?;
        let recovered = decoder.pull_all(chunk.frame_length)?;
        assert_eq!(recovered, expected_flat_codes, "acv={version} codes mismatch");
        assert_eq!(decoder.scale().to_bits(), scale[[0, 0]].to_bits());
    }

    // Corrupting base_sha256 inside ELMX0001 while leaving base_crc32 intact
    // must be rejected.
    let mut bad_ext = ext_bytes.clone();
    // Header layout: 8B magic + 5*4B dims + 4B crc32 = offset 32..64 is base_sha256.
    bad_ext[32] ^= 0x01;
    let err = QuantizedLmWeights::from_bytes_with_extension(&q8_bytes, &bad_ext)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("SHA-256"),
        "expected SHA-256 mismatch error, got: {err}"
    );
    Ok(())
}

#[cfg(feature = "native-kernel")]
mod native_cross_arch {
    use std::path::{Path, PathBuf};

    use encodec_rs::chunk_decode::{lm_ecdc_decode_chunks_versioned, QuantizedLmChunkDecoder};
    use encodec_rs::ecdc::{decode_ecdc_with_batch_size, encode_audio_to_ecdc_with_options};
    use encodec_rs::format::{FINE_GRID_LM_BITSTREAM_VERSION, QUANTIZED_LM_BITSTREAM_VERSION};
    use encodec_rs::native_kernel::NativeFrameCodec;
    use encodec_rs::portable_lm::PortableLmCodec;
    use encodec_rs::stable_hash::stable_hash_hex;
    use ndarray::Array3;

    const BUNDLE: &str = "dist/wasm-fixed-bundles/bundles/encodec_48khz_12kbps_1333ms";
    const EXTENSION: &str = "lm_extension_acv5.bin";
    const FIXTURE: &str = "testdata/westside_4s_48khz_stereo.wav";

    fn bundle_dir() -> Option<PathBuf> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(BUNDLE);
        let complete = [
            "bundle.json",
            "lm_weights_q8.bin",
            EXTENSION,
            "encoder/weights.f32le",
            "decoder/weights.f32le",
        ]
        .iter()
        .all(|file| dir.join(file).exists());
        complete.then_some(dir)
    }

    fn fixture_audio() -> Array3<f32> {
        let bytes = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)).unwrap();
        let mut offset = 12;
        let mut data: &[u8] = &[];
        while offset + 8 <= bytes.len() {
            let id = &bytes[offset..offset + 4];
            let size =
                u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
            let body = &bytes[offset + 8..(offset + 8 + size).min(bytes.len())];
            if id == b"data" {
                data = body;
            }
            offset += 8 + size + (size & 1);
        }
        let channels = 2_usize;
        let samples = data.len() / (2 * channels);
        let mut audio = Array3::<f32>::zeros((1, channels, samples));
        for sample in 0..samples {
            for channel in 0..channels {
                let at = (sample * channels + channel) * 2;
                audio[[0, channel, sample]] =
                    i16::from_le_bytes([data[at], data[at + 1]]) as f32 / 32_768.0;
            }
        }
        audio
    }

    fn decode_all_codes(
        dir: &Path,
        stream: &[u8],
        version: u8,
    ) -> Vec<(u32, Vec<u16>)> {
        let bundle_json = std::fs::read_to_string(dir.join("bundle.json")).unwrap();
        let weights = std::fs::read(dir.join("lm_weights_q8.bin")).unwrap();
        let ext = (version == FINE_GRID_LM_BITSTREAM_VERSION)
            .then(|| std::fs::read(dir.join(EXTENSION)).unwrap());
        lm_ecdc_decode_chunks_versioned(&bundle_json, stream)
            .unwrap()
            .chunks
            .iter()
            .map(|chunk| {
                let mut dec = QuantizedLmChunkDecoder::new_with_bitstream_version(
                    &bundle_json,
                    &weights,
                    ext.as_deref(),
                    &chunk.payload,
                    version,
                )
                .unwrap();
                let codes = dec.pull_all(chunk.frame_length).unwrap();
                (dec.scale().to_bits(), codes)
            })
            .collect()
    }

    #[test]
    fn native_fixture_cross_arch_emit_and_verify() {
        let Some(dir) = bundle_dir() else {
            eprintln!("skipping native cross-arch fixture test; bundle not present");
            return;
        };
        let audio = fixture_audio();
        let encode = |version: u8| -> Vec<u8> {
            let mut codec = NativeFrameCodec::from_bundle_dir_with_encoder(&dir).unwrap();
            let mut lm = PortableLmCodec::from_dir(&dir).unwrap();
            lm.set_bitstream_version(version).unwrap();
            encode_audio_to_ecdc_with_options(&mut codec, &mut lm, &audio, None, 1, true, None)
                .unwrap()
        };

        let acv2 = encode(QUANTIZED_LM_BITSTREAM_VERSION);
        let acv5 = encode(FINE_GRID_LM_BITSTREAM_VERSION);
        let codes_acv2 = decode_all_codes(&dir, &acv2, QUANTIZED_LM_BITSTREAM_VERSION);
        let codes_acv5 = decode_all_codes(&dir, &acv5, FINE_GRID_LM_BITSTREAM_VERSION);
        assert_eq!(codes_acv2, codes_acv5);

        if let Ok(emit_dir) = std::env::var("ENCODEC_CROSS_ARCH_EMIT_DIR") {
            let out = Path::new(&emit_dir);
            std::fs::create_dir_all(out).unwrap();
            std::fs::write(out.join("westside_acv2.ecdc"), &acv2).unwrap();
            std::fs::write(out.join("westside_acv5.ecdc"), &acv5).unwrap();
            std::fs::write(
                out.join("digests.txt"),
                format!(
                    "acv2={}\nacv5={}\n",
                    stable_hash_hex(&acv2),
                    stable_hash_hex(&acv5)
                ),
            )
            .unwrap();
        }

        if let Ok(verify_dir) = std::env::var("ENCODEC_CROSS_ARCH_VERIFY_DIR") {
            let incoming = Path::new(&verify_dir);
            let foreign_acv2 = std::fs::read(incoming.join("westside_acv2.ecdc")).unwrap();
            let foreign_acv5 = std::fs::read(incoming.join("westside_acv5.ecdc")).unwrap();

            // Foreign streams must decode to bit-identical codes and match our
            // locally encoded bytes identically.
            assert_eq!(
                decode_all_codes(&dir, &foreign_acv2, QUANTIZED_LM_BITSTREAM_VERSION),
                codes_acv2,
                "foreign acv=2 stream decoded to different codes"
            );
            assert_eq!(
                decode_all_codes(&dir, &foreign_acv5, FINE_GRID_LM_BITSTREAM_VERSION),
                codes_acv5,
                "foreign acv=5 stream decoded to different codes"
            );
            assert_eq!(foreign_acv2, acv2, "foreign acv=2 stream bytes differ");
            assert_eq!(foreign_acv5, acv5, "foreign acv=5 stream bytes differ");

            let mut codec = NativeFrameCodec::from_bundle_dir(&dir).unwrap();
            let mut lm = PortableLmCodec::from_dir(&dir).unwrap();
            let decoded_acv2 =
                decode_ecdc_with_batch_size(&mut codec, &mut lm, &foreign_acv2, 1).unwrap();
            let decoded_acv5 =
                decode_ecdc_with_batch_size(&mut codec, &mut lm, &foreign_acv5, 1).unwrap();
            assert_eq!(decoded_acv2.audio, decoded_acv5.audio);
        }
    }
}
