//! Codes one frame one codebook at a time, for LM weights whose extension
//! conditions each codebook on the lower codebooks of the same frame.
//!
//! Without that term every codebook of a frame is priced from one LM pass and
//! the existing all-columns path applies. With it, codebook `k` can only be
//! priced once codebooks `< k` are known, so the decoder has to alternate
//! between pricing a column and pulling its symbol. The encoder follows the
//! same order so that both sides run the same arithmetic.
use anyhow::{bail, Result};

use crate::arithmetic::{ArithmeticDecoder, ArithmeticEncoder, CdfScratch, StreamEnding};
use crate::entropy::{
    probability_columns_from_flat_logits, ProbabilityParameters, ProbabilityScratch,
};
use crate::format::{ensure_supported_bitstream_version, FINE_GRID_LM_BITSTREAM_VERSION};
use crate::metadata::FrameBundleMetadata;
use crate::quantized_lm::{QuantizedLm, QuantizedLmState, QuantizedLmWeights};

/// Parses the LM weights that serve one entropy version: the q8 file alone
/// for `acv=2`, and the q8 file with its extension applied for `acv=5`.
pub(crate) fn load_lm_weights(
    meta: &FrameBundleMetadata,
    weights: &[u8],
    extension: Option<&[u8]>,
    bitstream_version: u8,
) -> Result<QuantizedLmWeights> {
    ensure_supported_bitstream_version(bitstream_version)?;
    let weights = if bitstream_version == FINE_GRID_LM_BITSTREAM_VERSION {
        let Some(extension) = extension else {
            bail!(
                "acv={FINE_GRID_LM_BITSTREAM_VERSION} needs the LM extension file named by the \
                 bundle's lm_extension_weight_model"
            );
        };
        QuantizedLmWeights::from_bytes_with_extension(weights, extension)?
    } else {
        QuantizedLmWeights::from_bytes(weights)?
    };
    weights.validate_for_metadata(meta)?;
    Ok(weights)
}

/// The container rejects a chunk payload shorter than this.
const MIN_CHUNK_PAYLOAD_BYTES: usize = 4;

/// Ends a chunk's arithmetic stream as `ending` says and appends it to the
/// chunk payload, which may already hold the scale.
pub(crate) fn finish_chunk_payload(
    encoder: &mut ArithmeticEncoder,
    ending: StreamEnding,
    payload: &mut Vec<u8>,
) {
    payload.extend_from_slice(&encoder.finish_with(ending));
    if ending == StreamEnding::Shortest {
        // A decoder reads zeros past the end, so zero bytes are free
        // padding. Only a payload with no scale can be this short.
        while payload.len() < MIN_CHUNK_PAYLOAD_BYTES {
            payload.push(0);
        }
    }
}

/// Runs one LM step and encodes the frame's symbols.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_frame_step(
    lm: &mut QuantizedLm,
    state: &mut QuantizedLmState,
    input_symbols: &[usize],
    symbols: &[usize],
    cardinality: usize,
    probability: ProbabilityParameters,
    min_range: i64,
    encoder: &mut ArithmeticEncoder,
    scratch: &mut FrameCodingScratch,
    probability_scratch: &mut ProbabilityScratch,
    cdf_scratch: &mut CdfScratch,
) -> Result<()> {
    let same_frame = lm.has_same_frame_term();
    let logits = lm.forward_step_borrowed(state, input_symbols)?;
    if same_frame {
        scratch.hold(logits);
        return push_conditioned_frame(
            lm,
            scratch,
            cardinality,
            symbols,
            probability,
            min_range,
            encoder,
            probability_scratch,
            cdf_scratch,
        );
    }
    let pdf = probability_columns_from_flat_logits(
        logits,
        cardinality,
        symbols.len(),
        1,
        probability,
        probability_scratch,
    )?;
    encoder.push_valid_pdf_symbols_with_scratch(
        pdf,
        cardinality,
        symbols.len(),
        symbols,
        probability.fp_scale,
        min_range,
        cdf_scratch,
    )
}

/// Runs one LM step and decodes the frame's symbols.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_frame_step(
    lm: &mut QuantizedLm,
    state: &mut QuantizedLmState,
    input_symbols: &[usize],
    cardinality: usize,
    probability: ProbabilityParameters,
    min_range: i64,
    decoder: &mut ArithmeticDecoder,
    scratch: &mut FrameCodingScratch,
    probability_scratch: &mut ProbabilityScratch,
    cdf_scratch: &mut CdfScratch,
    symbols: &mut [usize],
) -> Result<()> {
    let same_frame = lm.has_same_frame_term();
    let logits = lm.forward_step_borrowed(state, input_symbols)?;
    if same_frame {
        scratch.hold(logits);
        return pull_conditioned_frame(
            lm,
            scratch,
            cardinality,
            probability,
            min_range,
            decoder,
            probability_scratch,
            cdf_scratch,
            symbols,
        );
    }
    let pdf = probability_columns_from_flat_logits(
        logits,
        cardinality,
        symbols.len(),
        1,
        probability,
        probability_scratch,
    )?;
    decoder.pull_valid_pdf_symbols_into_with_scratch(
        pdf,
        cardinality,
        symbols.len(),
        probability.fp_scale,
        min_range,
        cdf_scratch,
        symbols,
    )
}

/// Supplies the same-frame term of an entropy model.
pub(crate) trait SameFrameModel {
    /// The values to add to the logits of `codebook` (1 or higher), given the
    /// symbols of every lower codebook of the frame.
    fn same_frame_term(&mut self, codebook: usize, lower_symbols: &[usize]) -> Result<&[f32]>;
}

impl SameFrameModel for QuantizedLm {
    fn same_frame_term(&mut self, codebook: usize, lower_symbols: &[usize]) -> Result<&[f32]> {
        QuantizedLm::same_frame_term(self, codebook, lower_symbols)
    }
}

#[derive(Debug, Default)]
pub(crate) struct FrameCodingScratch {
    logits: Vec<f32>,
    column: Vec<f32>,
}

impl FrameCodingScratch {
    /// Copies a frame's `[cardinality, codebooks]` logits out of the model,
    /// which is then free to compute same-frame terms.
    pub(crate) fn hold(&mut self, logits: &[f32]) {
        self.logits.clear();
        self.logits.extend_from_slice(logits);
    }

    /// Fills `column` with the logits of `codebook`, plus its same-frame term.
    fn conditioned_column(
        &mut self,
        model: &mut dyn SameFrameModel,
        cardinality: usize,
        codebooks: usize,
        codebook: usize,
        lower_symbols: &[usize],
    ) -> Result<()> {
        if self.logits.len() != cardinality * codebooks {
            bail!(
                "held logits length {} does not match cardinality {} * codebooks {}",
                self.logits.len(),
                cardinality,
                codebooks,
            );
        }
        self.column.clear();
        if codebook == 0 {
            self.column
                .extend((0..cardinality).map(|bin| self.logits[bin * codebooks]));
            return Ok(());
        }
        let term = model.same_frame_term(codebook, lower_symbols)?;
        if term.len() != cardinality {
            bail!(
                "same-frame term length {} does not match cardinality {}",
                term.len(),
                cardinality,
            );
        }
        self.column.extend(
            term.iter()
                .enumerate()
                .map(|(bin, term)| self.logits[bin * codebooks + codebook] + term),
        );
        Ok(())
    }
}

/// Encodes the symbols of the frame whose logits `scratch` holds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_conditioned_frame(
    model: &mut dyn SameFrameModel,
    scratch: &mut FrameCodingScratch,
    cardinality: usize,
    symbols: &[usize],
    probability: ProbabilityParameters,
    min_range: i64,
    encoder: &mut ArithmeticEncoder,
    probability_scratch: &mut ProbabilityScratch,
    cdf_scratch: &mut CdfScratch,
) -> Result<()> {
    let codebooks = symbols.len();
    for codebook in 0..codebooks {
        scratch.conditioned_column(
            model,
            cardinality,
            codebooks,
            codebook,
            &symbols[..codebook],
        )?;
        let pdf = probability_columns_from_flat_logits(
            &scratch.column,
            cardinality,
            1,
            1,
            probability,
            probability_scratch,
        )?;
        encoder.push_valid_pdf_symbols_with_scratch(
            pdf,
            cardinality,
            1,
            &symbols[codebook..codebook + 1],
            probability.fp_scale,
            min_range,
            cdf_scratch,
        )?;
    }
    Ok(())
}

/// Decodes the symbols of the frame whose logits `scratch` holds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pull_conditioned_frame(
    model: &mut dyn SameFrameModel,
    scratch: &mut FrameCodingScratch,
    cardinality: usize,
    probability: ProbabilityParameters,
    min_range: i64,
    decoder: &mut ArithmeticDecoder,
    probability_scratch: &mut ProbabilityScratch,
    cdf_scratch: &mut CdfScratch,
    symbols: &mut [usize],
) -> Result<()> {
    let codebooks = symbols.len();
    for codebook in 0..codebooks {
        let (lower, rest) = symbols.split_at_mut(codebook);
        scratch.conditioned_column(model, cardinality, codebooks, codebook, lower)?;
        let pdf = probability_columns_from_flat_logits(
            &scratch.column,
            cardinality,
            1,
            1,
            probability,
            probability_scratch,
        )?;
        decoder.pull_valid_pdf_symbols_into_with_scratch(
            pdf,
            cardinality,
            1,
            probability.fp_scale,
            min_range,
            cdf_scratch,
            &mut rest[..1],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::ARITHMETIC_TOTAL_RANGE_BITS;

    /// A model whose term is zero, so column-by-column coding must reproduce
    /// the all-columns path byte for byte.
    struct ZeroTerm(Vec<f32>);

    impl SameFrameModel for ZeroTerm {
        fn same_frame_term(&mut self, _codebook: usize, _lower: &[usize]) -> Result<&[f32]> {
            Ok(&self.0)
        }
    }

    /// A model whose term depends on the lower symbols.
    struct ShiftTerm(Vec<f32>);

    impl SameFrameModel for ShiftTerm {
        fn same_frame_term(&mut self, codebook: usize, lower: &[usize]) -> Result<&[f32]> {
            let cardinality = self.0.len();
            let favoured = (lower.iter().sum::<usize>() + codebook) % cardinality;
            for (bin, value) in self.0.iter_mut().enumerate() {
                *value = if bin == favoured { 3.0 } else { -0.25 };
            }
            Ok(&self.0)
        }
    }

    fn test_logits(cardinality: usize, codebooks: usize, frames: usize) -> Vec<Vec<f32>> {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        (0..frames)
            .map(|_| {
                (0..cardinality * codebooks)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        ((seed >> 40) as f32 / (1_u64 << 24) as f32 - 0.5) * 12.0
                    })
                    .collect()
            })
            .collect()
    }

    /// The container needs four payload bytes. A shortest ending is padded
    /// with zero bytes, which its decoder supplies anyway; a full ending is
    /// left exactly as the coder wrote it.
    #[test]
    fn a_short_chunk_payload_is_padded_only_for_the_shortest_ending() -> Result<()> {
        let pdf = [0.5_f64, 0.5];
        let finish = |ending: StreamEnding, prefix: &[u8]| -> Result<Vec<u8>> {
            let mut encoder = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
            encoder.push_pdf_symbols(&pdf, 2, 1, &[1], 1 << 16, 2)?;
            let mut payload = prefix.to_vec();
            finish_chunk_payload(&mut encoder, ending, &mut payload);
            Ok(payload)
        };
        let mut raw = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
        raw.push_pdf_symbols(&pdf, 2, 1, &[1], 1 << 16, 2)?;
        let full = raw.finish();
        assert_eq!(finish(StreamEnding::Full, &[])?, full);

        // One bit is enough for this symbol; the rest is padding.
        let shortest = finish(StreamEnding::Shortest, &[])?;
        assert_eq!(shortest, vec![1, 0, 0, 0]);
        let mut decoder = ArithmeticDecoder::new_with_ending(
            shortest,
            ARITHMETIC_TOTAL_RANGE_BITS,
            StreamEnding::Shortest,
        )?;
        assert_eq!(decoder.pull_symbols(&pdf, 2, 1, 1 << 16, 2)?, vec![1]);

        // With a scale in front there is nothing to pad.
        let scale = 0.25_f32.to_be_bytes();
        assert_eq!(
            finish(StreamEnding::Shortest, &scale)?,
            [&scale[..], &[1]].concat()
        );
        Ok(())
    }

    #[test]
    fn each_version_loads_the_weights_it_is_defined_on() -> Result<()> {
        use crate::format::QUANTIZED_LM_BITSTREAM_VERSION;
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("dist/wasm-fixed-bundles/bundles/encodec_48khz_6kbps_1333ms");
        let (Ok(bundle), Ok(weights), Ok(extension)) = (
            std::fs::read_to_string(dir.join("bundle.json")),
            std::fs::read(dir.join("lm_weights_q8.bin")),
            std::fs::read(dir.join("lm_extension_acv5.bin")),
        ) else {
            eprintln!("skipping LM loading test; the 6 kbps dist bundle is incomplete");
            return Ok(());
        };
        let meta: FrameBundleMetadata = serde_json::from_str(&bundle)?;
        assert_eq!(
            meta.lm_extension_weight_model.as_deref(),
            Some("lm_extension_acv5.bin")
        );

        let fine = FINE_GRID_LM_BITSTREAM_VERSION;
        assert!(load_lm_weights(&meta, &weights, Some(&extension), fine)?.has_same_frame_term());
        // acv=5 never falls back to the q8 weights alone.
        let error = load_lm_weights(&meta, &weights, None, fine).unwrap_err();
        assert!(
            error.to_string().contains("needs the LM extension"),
            "{error}"
        );
        // acv=2 is the q8 file alone, whether or not an extension is offered.
        for offered in [None, Some(extension.as_slice())] {
            let q8 = load_lm_weights(&meta, &weights, offered, QUANTIZED_LM_BITSTREAM_VERSION)?;
            assert!(!q8.has_extension());
        }
        assert!(load_lm_weights(&meta, &weights, Some(&extension), 3).is_err());
        Ok(())
    }

    #[test]
    fn a_zero_term_matches_the_all_columns_path_byte_for_byte() -> Result<()> {
        let (cardinality, codebooks, frames) = (37, 5, 40);
        let probability = ProbabilityParameters {
            tau: 1.0,
            logit_step: 1.0 / 64.0,
            fp_scale: 1 << 16,
        };
        let logits = test_logits(cardinality, codebooks, frames);
        let symbols: Vec<Vec<usize>> = (0..frames)
            .map(|frame| {
                (0..codebooks)
                    .map(|k| (frame * 7 + k * 11) % cardinality)
                    .collect()
            })
            .collect();

        let mut probability_scratch = ProbabilityScratch::default();
        let mut cdf_scratch = CdfScratch::default();
        let mut together = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
        for (frame_logits, frame_symbols) in logits.iter().zip(&symbols) {
            let pdf = probability_columns_from_flat_logits(
                frame_logits,
                cardinality,
                codebooks,
                1,
                probability,
                &mut probability_scratch,
            )?;
            together.push_valid_pdf_symbols_with_scratch(
                pdf,
                cardinality,
                codebooks,
                frame_symbols,
                probability.fp_scale,
                2,
                &mut cdf_scratch,
            )?;
        }

        let mut model = ZeroTerm(vec![0.0; cardinality]);
        let mut scratch = FrameCodingScratch::default();
        let mut one_by_one = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
        for (frame_logits, frame_symbols) in logits.iter().zip(&symbols) {
            scratch.hold(frame_logits);
            push_conditioned_frame(
                &mut model,
                &mut scratch,
                cardinality,
                frame_symbols,
                probability,
                2,
                &mut one_by_one,
                &mut probability_scratch,
                &mut cdf_scratch,
            )?;
        }
        assert_eq!(together.finish(), one_by_one.finish());
        Ok(())
    }

    #[test]
    fn a_term_that_depends_on_lower_symbols_round_trips() -> Result<()> {
        let (cardinality, codebooks, frames) = (29, 4, 60);
        let probability = ProbabilityParameters {
            tau: 1.0,
            logit_step: 1.0 / 64.0,
            fp_scale: 1 << 16,
        };
        let logits = test_logits(cardinality, codebooks, frames);
        let symbols: Vec<Vec<usize>> = (0..frames)
            .map(|frame| {
                (0..codebooks)
                    .map(|k| (frame * 5 + k * 3) % cardinality)
                    .collect()
            })
            .collect();
        let mut probability_scratch = ProbabilityScratch::default();
        let mut cdf_scratch = CdfScratch::default();
        let mut scratch = FrameCodingScratch::default();

        let mut model = ShiftTerm(vec![0.0; cardinality]);
        let mut encoder = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
        for (frame_logits, frame_symbols) in logits.iter().zip(&symbols) {
            scratch.hold(frame_logits);
            push_conditioned_frame(
                &mut model,
                &mut scratch,
                cardinality,
                frame_symbols,
                probability,
                2,
                &mut encoder,
                &mut probability_scratch,
                &mut cdf_scratch,
            )?;
        }
        let bytes = encoder.finish();

        let mut decoder = ArithmeticDecoder::new(bytes.clone(), ARITHMETIC_TOTAL_RANGE_BITS)?;
        let mut decoded = vec![0_usize; codebooks];
        for (frame_logits, frame_symbols) in logits.iter().zip(&symbols) {
            scratch.hold(frame_logits);
            pull_conditioned_frame(
                &mut model,
                &mut scratch,
                cardinality,
                probability,
                2,
                &mut decoder,
                &mut probability_scratch,
                &mut cdf_scratch,
                &mut decoded,
            )?;
            assert_eq!(&decoded, frame_symbols);
        }
        Ok(())
    }
}
