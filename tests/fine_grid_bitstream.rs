//! End-to-end checks for the fine-grid entropy version (`acv=5`).
//!
//! The real 12 kbps encoder, q8 LM and decoder run on the four-second fixture,
//! so these tests cover the bytes a shipping encoder writes.
#![cfg(all(feature = "ecdc", feature = "native-kernel"))]

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use encodec_rs::chunk_decode::{
    lm_ecdc_decode_chunks, lm_ecdc_decode_chunks_versioned, QuantizedLmChunkDecoder,
};
use encodec_rs::ecdc::{decode_ecdc_with_batch_size, encode_audio_to_ecdc_with_options, LmCodec};
use encodec_rs::format::{
    DEFAULT_WRITE_BITSTREAM_VERSION, FINE_GRID_FP_SCALE, FINE_GRID_LM_BITSTREAM_VERSION,
    QUANTIZED_LM_BITSTREAM_VERSION,
};
use encodec_rs::native_kernel::NativeFrameCodec;
use encodec_rs::portable_lm::PortableLmCodec;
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
    if !complete {
        eprintln!("skipping fine-grid bitstream test; {BUNDLE} is incomplete");
        return None;
    }
    Some(dir)
}

/// Reads the 16-bit PCM fixture as `[1, channels, samples]`.
fn fixture_audio() -> Array3<f32> {
    let bytes = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut channels = 0_usize;
    let mut data: &[u8] = &[];
    let mut offset = 12;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
        let body = &bytes[offset + 8..(offset + 8 + size).min(bytes.len())];
        if id == b"fmt " {
            assert_eq!(u16::from_le_bytes([body[0], body[1]]), 1, "fixture is PCM");
            channels = u16::from_le_bytes([body[2], body[3]]) as usize;
            assert_eq!(u32::from_le_bytes(body[4..8].try_into().unwrap()), 48_000);
            assert_eq!(u16::from_le_bytes([body[14], body[15]]), 16);
        } else if id == b"data" {
            data = body;
        }
        offset += 8 + size + (size & 1);
    }
    assert_eq!(channels, 2);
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

fn encode(dir: &Path, audio: &Array3<f32>, bitstream_version: Option<u8>) -> Vec<u8> {
    let mut codec = NativeFrameCodec::from_bundle_dir_with_encoder(dir).unwrap();
    let mut lm = PortableLmCodec::from_dir(dir).unwrap();
    if let Some(version) = bitstream_version {
        lm.set_bitstream_version(version).unwrap();
    }
    encode_audio_to_ecdc_with_options(&mut codec, &mut lm, audio, None, 1, true, None).unwrap()
}

/// The fixture encoded as `acv=5`, shared by both tests.
fn fine_stream(dir: &Path) -> &'static [u8] {
    static STREAM: OnceLock<Vec<u8>> = OnceLock::new();
    STREAM.get_or_init(|| encode(dir, &fixture_audio(), Some(FINE_GRID_LM_BITSTREAM_VERSION)))
}

/// Entropy-decodes every chunk to `(scale bits, codes)` as `version`.
fn chunk_codes(dir: &Path, payload: &[u8], version: u8) -> anyhow::Result<Vec<(u32, Vec<u16>)>> {
    let bundle_json = std::fs::read_to_string(dir.join("bundle.json"))?;
    let weights = std::fs::read(dir.join("lm_weights_q8.bin"))?;
    let extension = (version == FINE_GRID_LM_BITSTREAM_VERSION)
        .then(|| std::fs::read(dir.join(EXTENSION)))
        .transpose()?;
    lm_ecdc_decode_chunks_versioned(&bundle_json, payload)?
        .chunks
        .iter()
        .map(|chunk| {
            let mut decoder = QuantizedLmChunkDecoder::new_with_bitstream_version(
                &bundle_json,
                &weights,
                extension.as_deref(),
                &chunk.payload,
                version,
            )?;
            let codes = decoder.pull_all(chunk.frame_length)?;
            Ok((decoder.scale().to_bits(), codes))
        })
        .collect()
}

#[test]
fn fine_grid_stream_is_smaller_and_decodes_to_the_same_codes_and_audio() {
    let Some(dir) = bundle_dir() else { return };
    let audio = fixture_audio();

    let legacy = encode(&dir, &audio, Some(QUANTIZED_LM_BITSTREAM_VERSION));
    let fine = fine_stream(&dir);

    // The writer default is unchanged: an encoder that sets nothing still
    // produces the same acv=2 bytes.
    assert_eq!(
        DEFAULT_WRITE_BITSTREAM_VERSION,
        QUANTIZED_LM_BITSTREAM_VERSION
    );
    assert_eq!(encode(&dir, &audio, None), legacy);

    let bundle_json = std::fs::read_to_string(dir.join("bundle.json")).unwrap();
    let legacy_chunks = lm_ecdc_decode_chunks_versioned(&bundle_json, &legacy).unwrap();
    let fine_chunks = lm_ecdc_decode_chunks_versioned(&bundle_json, fine).unwrap();
    assert_eq!(
        legacy_chunks.metadata.bitstream_version,
        QUANTIZED_LM_BITSTREAM_VERSION
    );
    assert_eq!(legacy_chunks.metadata.fp_scale, 1 << 13);
    assert_eq!(
        fine_chunks.metadata.bitstream_version,
        FINE_GRID_LM_BITSTREAM_VERSION
    );
    assert_eq!(fine_chunks.metadata.fp_scale, FINE_GRID_FP_SCALE);
    assert_eq!(legacy_chunks.chunks.len(), 3);
    assert_eq!(fine_chunks.chunks.len(), 3);

    // Every chunk shrinks; on this fixture the stream is at least 3% smaller.
    for (legacy_chunk, fine_chunk) in legacy_chunks.chunks.iter().zip(&fine_chunks.chunks) {
        assert!(fine_chunk.payload.len() < legacy_chunk.payload.len());
    }
    assert!(
        fine.len() * 100 < legacy.len() * 97,
        "fine-grid stream is {} bytes against {} for acv=2",
        fine.len(),
        legacy.len(),
    );

    // Both streams carry exactly the same codes and scales.
    let legacy_codes = chunk_codes(&dir, &legacy, QUANTIZED_LM_BITSTREAM_VERSION).unwrap();
    let fine_codes = chunk_codes(&dir, fine, FINE_GRID_LM_BITSTREAM_VERSION).unwrap();
    assert_eq!(legacy_codes, fine_codes);

    // The file decoder follows the header, whatever the codec would write.
    let mut codec = NativeFrameCodec::from_bundle_dir(&dir).unwrap();
    let mut lm = PortableLmCodec::from_dir(&dir).unwrap();
    assert_eq!(lm.bitstream_version(), QUANTIZED_LM_BITSTREAM_VERSION);
    let legacy_audio = decode_ecdc_with_batch_size(&mut codec, &mut lm, &legacy, 1).unwrap();
    let fine_audio = decode_ecdc_with_batch_size(&mut codec, &mut lm, fine, 1).unwrap();
    assert_eq!(fine_audio.metadata.audio_length, audio.shape()[2]);
    assert_eq!(legacy_audio.audio, fine_audio.audio);
}

/// `acv=5` ends each chunk with only the bits a decoder cannot supply;
/// `acv=2` keeps its full ending, byte for byte.
#[test]
fn fine_grid_chunks_end_with_the_shortest_arithmetic_tail() {
    let Some(dir) = bundle_dir() else { return };
    let audio = fixture_audio();
    let bundle_json = std::fs::read_to_string(dir.join("bundle.json")).unwrap();
    let weights = std::fs::read(dir.join("lm_weights_q8.bin")).unwrap();
    let extension = std::fs::read(dir.join(EXTENSION)).unwrap();

    let fine = lm_ecdc_decode_chunks_versioned(&bundle_json, fine_stream(&dir)).unwrap();
    for chunk in &fine.chunks {
        let mut decoder = QuantizedLmChunkDecoder::new_with_bitstream_version(
            &bundle_json,
            &weights,
            Some(&extension),
            &chunk.payload,
            FINE_GRID_LM_BITSTREAM_VERSION,
        )
        .unwrap();
        let codes = decoder.pull_all(chunk.frame_length).unwrap();
        // Nothing is left to trim.
        assert_eq!(decoder.shortest_payload(), chunk.payload);
        assert_ne!(chunk.payload.last(), Some(&0));

        // Bits past the end read as zeros, so zero bytes change nothing.
        let mut padded = chunk.payload.clone();
        padded.extend_from_slice(&[0, 0]);
        let mut padded_decoder = QuantizedLmChunkDecoder::new_with_bitstream_version(
            &bundle_json,
            &weights,
            Some(&extension),
            &padded,
            FINE_GRID_LM_BITSTREAM_VERSION,
        )
        .unwrap();
        assert_eq!(padded_decoder.pull_all(chunk.frame_length).unwrap(), codes);
    }

    let legacy_stream = encode(&dir, &audio, Some(QUANTIZED_LM_BITSTREAM_VERSION));
    let legacy = lm_ecdc_decode_chunks_versioned(&bundle_json, &legacy_stream).unwrap();
    let mut spare = 0;
    for chunk in &legacy.chunks {
        let decode = |payload: &[u8]| {
            let mut decoder = QuantizedLmChunkDecoder::new_with_bitstream_version(
                &bundle_json,
                &weights,
                None,
                payload,
                QUANTIZED_LM_BITSTREAM_VERSION,
            )?;
            let codes = decoder.pull_all(chunk.frame_length)?;
            Ok::<_, anyhow::Error>((codes, decoder.shortest_payload()))
        };
        let (codes, shortest) = decode(&chunk.payload).unwrap();
        assert!(shortest.len() <= chunk.payload.len());
        spare += chunk.payload.len() - shortest.len();

        // acv=2 still needs every byte it wrote: its decoder does not fill
        // in zeros, so the shortened payload is refused, not misread.
        if shortest.len() < chunk.payload.len() {
            let error = decode(&shortest).unwrap_err();
            assert!(error.to_string().contains("exhausted"), "{error}");
        }
        // The zero-filling decoder reads the shortened payload exactly.
        let mut filled = QuantizedLmChunkDecoder::new_zero_filled(
            &bundle_json,
            &weights,
            None,
            &shortest,
            QUANTIZED_LM_BITSTREAM_VERSION,
        )
        .unwrap();
        assert_eq!(filled.pull_all(chunk.frame_length).unwrap(), codes);
    }
    assert!(spare > 0, "the acv=2 chunks carried no spare ending bytes");
}

#[test]
fn a_decoder_that_assumes_the_wrong_version_never_returns_the_codes_silently() {
    let Some(dir) = bundle_dir() else { return };
    let fine = fine_stream(&dir);
    let bundle_json = std::fs::read_to_string(dir.join("bundle.json")).unwrap();

    // The version-less listing, used by callers that build acv=2 chunk
    // decoders, refuses the stream outright.
    let error = lm_ecdc_decode_chunks(&bundle_json, fine).unwrap_err();
    assert!(error.to_string().contains("acv=5"), "{error}");

    // Forcing the wrong version through the versioned API is the hazard the
    // refusal guards against: it yields different codes or an error.
    let right = chunk_codes(&dir, fine, FINE_GRID_LM_BITSTREAM_VERSION).unwrap();
    match chunk_codes(&dir, fine, QUANTIZED_LM_BITSTREAM_VERSION) {
        Ok(wrong) => assert_ne!(wrong, right),
        Err(_) => {}
    }

    // Unknown versions are rejected before any decoding.
    assert!(chunk_codes(&dir, fine, 3).is_err());
    assert!(PortableLmCodec::from_dir(&dir)
        .unwrap()
        .with_bitstream_version(4)
        .is_err());
}
