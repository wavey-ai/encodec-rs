//! Rate-Distortion Optimized (RDO) and multi-stage beam-search RVQ encoding.
//!
//! Standard EnCodec quantization picks each codebook index greedily by
//! Euclidean distance (`argmin ||r_k - e_{k,c}||^2`) with no awareness of bit
//! cost or downstream RVQ compensation. Because the decoder simply sums the
//! selected codebook vectors (`sum_k e_{k, c_k}`), an encoder can jointly
//! optimize latent distortion and LM bit cost:
//!
//! ```text
//! J = ||z_t - sum_{k=0}^{K-1} e_{k, c_k}||^2 + lambda * sum_{k=0}^{K-1} (-log2 P_LM(c_k | h_t, c_{<k}))
//! ```
//!
//! using a width-`B` beam search across codebooks `0..K-1`, while writing a
//! 100% standard `acv=2` or `acv=5` ECDC stream that every existing decoder
//! reads unchanged.
use anyhow::{bail, Result};
use ndarray::Array3;

use crate::arithmetic::{ArithmeticEncoder, CdfScratch};
use crate::ecdc::LmCodec;
use crate::entropy::{
    probability_columns_from_flat_logits, ProbabilityParameters, ProbabilityScratch,
};
use crate::format::{entropy_parameters, ARITHMETIC_TOTAL_RANGE_BITS};
#[cfg(not(target_arch = "wasm32"))]
use crate::format::EntropyParameters;
use crate::frame_coding::{
    finish_chunk_payload, push_conditioned_frame, FrameCodingScratch, SameFrameModel,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::metadata::FrameBundleMetadata;
#[cfg(not(target_arch = "wasm32"))]
use crate::quantized_lm::{QuantizedLm, QuantizedLmState, QuantizedLmWeights};

/// Parameters controlling rate-distortion RVQ search during encoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RdoConfig {
    /// Rate-distortion Lagrangian weight (latent squared error per bit).
    /// `0.0` minimizes pure latent distortion without a rate penalty.
    pub lambda: f32,
    /// Number of surviving partial paths per RVQ codebook stage (`>= 1`).
    pub beam_width: usize,
}

impl Default for RdoConfig {
    fn default() -> Self {
        Self {
            lambda: 0.0,
            beam_width: 1,
        }
    }
}

impl RdoConfig {
    pub fn validate(self) -> Result<Self> {
        if !self.lambda.is_finite() || self.lambda < 0.0 {
            bail!("rdo_lambda must be a finite non-negative value");
        }
        if self.beam_width == 0 || self.beam_width > 64 {
            bail!(
                "rvq_beam must be between 1 and 64, got {}",
                self.beam_width
            );
        }
        Ok(self)
    }

    pub fn is_active(self) -> bool {
        self.lambda > 0.0 || self.beam_width > 1
    }
}

struct LmCodecSameFrame<'a>(&'a mut dyn LmCodec);

impl SameFrameModel for LmCodecSameFrame<'_> {
    fn same_frame_term(&mut self, codebook: usize, lower_symbols: &[usize]) -> Result<&[f32]> {
        self.0.same_frame_term(codebook, lower_symbols)
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    cost: f32,
    parent: usize,
    code: usize,
    rate_bits: f32,
}

/// Reusable zero-allocation scratch buffers for RDO beam search.
struct RdoScratch {
    beam_residuals: Vec<f32>,
    next_residuals: Vec<f32>,
    beam_norms: Vec<f32>,
    next_norms: Vec<f32>,
    beam_rates: Vec<f32>,
    next_rates: Vec<f32>,
    beam_symbols: Vec<usize>,
    next_symbols: Vec<usize>,
    top_candidates: Vec<Candidate>,
    rate_bits: Vec<f32>,
    unconditioned_rates: Vec<f32>,
    column_logits: Vec<f32>,
    base_logits_hold: Vec<f32>,
    probability_scratch: ProbabilityScratch,
    cdf_scratch: CdfScratch,
    frame_scratch: FrameCodingScratch,
}

impl RdoScratch {
    fn new(beam_width: usize, codebooks: usize, cardinality: usize, rvq_dim: usize) -> Self {
        Self {
            beam_residuals: vec![0.0_f32; beam_width * rvq_dim],
            next_residuals: vec![0.0_f32; beam_width * rvq_dim],
            beam_norms: vec![0.0_f32; beam_width],
            next_norms: vec![0.0_f32; beam_width],
            beam_rates: vec![0.0_f32; beam_width],
            next_rates: vec![0.0_f32; beam_width],
            beam_symbols: vec![0_usize; beam_width * codebooks],
            next_symbols: vec![0_usize; beam_width * codebooks],
            top_candidates: Vec::with_capacity(beam_width),
            rate_bits: vec![0.0_f32; cardinality],
            unconditioned_rates: vec![0.0_f32; codebooks * cardinality],
            column_logits: vec![0.0_f32; cardinality],
            base_logits_hold: Vec::with_capacity(cardinality * codebooks),
            probability_scratch: ProbabilityScratch::default(),
            cdf_scratch: CdfScratch::default(),
            frame_scratch: FrameCodingScratch::default(),
        }
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0_f32;
    let mut sum1 = 0.0_f32;
    let mut sum2 = 0.0_f32;
    let mut sum3 = 0.0_f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let base = i * 4;
        sum0 += a[base] * b[base];
        sum1 += a[base + 1] * b[base + 1];
        sum2 += a[base + 2] * b[base + 2];
        sum3 += a[base + 3] * b[base + 3];
    }
    let mut total = (sum0 + sum1) + (sum2 + sum3);
    for i in (chunks * 4)..a.len() {
        total += a[i] * b[i];
    }
    total
}

#[inline]
fn squared_norm_f32(v: &[f32]) -> f32 {
    dot_f32(v, v)
}

#[inline]
fn insert_top_k(top: &mut Vec<Candidate>, limit: usize, cand: Candidate) {
    if top.len() < limit {
        top.push(cand);
        let mut idx = top.len() - 1;
        while idx > 0 && top[idx].cost < top[idx - 1].cost {
            top.swap(idx, idx - 1);
            idx -= 1;
        }
    } else if cand.cost < top[limit - 1].cost {
        top[limit - 1] = cand;
        let mut idx = limit - 1;
        while idx > 0 && top[idx].cost < top[idx - 1].cost {
            top.swap(idx, idx - 1);
            idx -= 1;
        }
    }
}

fn fill_rate_bits_from_pdf(
    pdf: &[f64],
    cardinality: usize,
    stride: usize,
    col: usize,
    out: &mut [f32],
) {
    let floor_prob = 1.0 / (1_u64 << ARITHMETIC_TOTAL_RANGE_BITS) as f64;
    for bin in 0..cardinality {
        let p = pdf[bin * stride + col].max(floor_prob);
        out[bin] = -(p.log2() as f32);
    }
}

#[allow(clippy::too_many_arguments)]
fn rdo_select_frame_symbols(
    model: &mut dyn SameFrameModel,
    same_frame: bool,
    target_latent: &[f32],
    embeddings: &[f32],
    norms: &[f32],
    codebooks: usize,
    cardinality: usize,
    rvq_dim: usize,
    probability: ProbabilityParameters,
    config: RdoConfig,
    scratch: &mut RdoScratch,
) -> Result<()> {
    let beam_width = config.beam_width;
    let use_rate = config.lambda > 0.0;

    if use_rate && !same_frame {
        let pdf = probability_columns_from_flat_logits(
            &scratch.base_logits_hold,
            cardinality,
            codebooks,
            1,
            probability,
            &mut scratch.probability_scratch,
        )?;
        for k in 0..codebooks {
            fill_rate_bits_from_pdf(
                pdf,
                cardinality,
                codebooks,
                k,
                &mut scratch.unconditioned_rates[k * cardinality..(k + 1) * cardinality],
            );
        }
    }

    scratch.beam_residuals[..rvq_dim].copy_from_slice(target_latent);
    scratch.beam_norms[0] = squared_norm_f32(target_latent);
    scratch.beam_rates[0] = 0.0;
    let mut active_beams = 1_usize;

    for k in 0..codebooks {
        let cb_emb = &embeddings[k * cardinality * rvq_dim..(k + 1) * cardinality * rvq_dim];
        let cb_norms = &norms[k * cardinality..(k + 1) * cardinality];
        scratch.top_candidates.clear();

        if use_rate && same_frame && k == 0 {
            for bin in 0..cardinality {
                scratch.column_logits[bin] = scratch.base_logits_hold[bin * codebooks];
            }
            let pdf = probability_columns_from_flat_logits(
                &scratch.column_logits,
                cardinality,
                1,
                1,
                probability,
                &mut scratch.probability_scratch,
            )?;
            fill_rate_bits_from_pdf(pdf, cardinality, 1, 0, &mut scratch.rate_bits);
        }

        for parent_idx in 0..active_beams {
            if use_rate && same_frame && k > 0 {
                let lower =
                    &scratch.beam_symbols[parent_idx * codebooks..parent_idx * codebooks + k];
                let term = model.same_frame_term(k, lower)?;
                for bin in 0..cardinality {
                    scratch.column_logits[bin] =
                        scratch.base_logits_hold[bin * codebooks + k] + term[bin];
                }
                let pdf = probability_columns_from_flat_logits(
                    &scratch.column_logits,
                    cardinality,
                    1,
                    1,
                    probability,
                    &mut scratch.probability_scratch,
                )?;
                fill_rate_bits_from_pdf(pdf, cardinality, 1, 0, &mut scratch.rate_bits);
            }

            let rates: &[f32] = if !use_rate {
                &[]
            } else if !same_frame {
                &scratch.unconditioned_rates[k * cardinality..(k + 1) * cardinality]
            } else {
                &scratch.rate_bits
            };

            let res = &scratch.beam_residuals[parent_idx * rvq_dim..(parent_idx + 1) * rvq_dim];
            let res_norm = scratch.beam_norms[parent_idx];
            let base_rate = scratch.beam_rates[parent_idx];
            let lambda = config.lambda;

            // Evaluate 4 codewords per iteration to keep `res` hot in registers.
            let mut code = 0_usize;
            while code + 4 <= cardinality {
                let d0 = dot_f32(res, &cb_emb[code * rvq_dim..(code + 1) * rvq_dim]);
                let d1 = dot_f32(res, &cb_emb[(code + 1) * rvq_dim..(code + 2) * rvq_dim]);
                let d2 = dot_f32(res, &cb_emb[(code + 2) * rvq_dim..(code + 3) * rvq_dim]);
                let d3 = dot_f32(res, &cb_emb[(code + 3) * rvq_dim..(code + 4) * rvq_dim]);
                let dots = [d0, d1, d2, d3];
                for offset in 0..4 {
                    let c = code + offset;
                    let dist = (res_norm - 2.0 * dots[offset] + cb_norms[c]).max(0.0);
                    let r = if use_rate { base_rate + rates[c] } else { 0.0 };
                    let cost = dist + lambda * r;
                    insert_top_k(
                        &mut scratch.top_candidates,
                        beam_width,
                        Candidate {
                            cost,
                            parent: parent_idx,
                            code: c,
                            rate_bits: r,
                        },
                    );
                }
                code += 4;
            }
            while code < cardinality {
                let emb = &cb_emb[code * rvq_dim..(code + 1) * rvq_dim];
                let dot = dot_f32(res, emb);
                let dist = (res_norm - 2.0 * dot + cb_norms[code]).max(0.0);
                let r = if use_rate {
                    base_rate + rates[code]
                } else {
                    0.0
                };
                let cost = dist + lambda * r;
                insert_top_k(
                    &mut scratch.top_candidates,
                    beam_width,
                    Candidate {
                        cost,
                        parent: parent_idx,
                        code,
                        rate_bits: r,
                    },
                );
                code += 1;
            }
        }

        let next_count = scratch.top_candidates.len();
        for (slot, cand) in scratch.top_candidates.iter().enumerate() {
            let parent_res =
                &scratch.beam_residuals[cand.parent * rvq_dim..(cand.parent + 1) * rvq_dim];
            let next_res = &mut scratch.next_residuals[slot * rvq_dim..(slot + 1) * rvq_dim];
            let emb = &cb_emb[cand.code * rvq_dim..(cand.code + 1) * rvq_dim];
            let mut norm_acc = 0.0_f32;
            for d in 0..rvq_dim {
                let v = parent_res[d] - emb[d];
                norm_acc += v * v;
                next_res[d] = v;
            }
            scratch.next_norms[slot] = norm_acc;
            scratch.next_rates[slot] = cand.rate_bits;

            let parent_sym_start = cand.parent * codebooks;
            let next_sym_start = slot * codebooks;
            for j in 0..k {
                scratch.next_symbols[next_sym_start + j] =
                    scratch.beam_symbols[parent_sym_start + j];
            }
            scratch.next_symbols[next_sym_start + k] = cand.code;
        }
        std::mem::swap(&mut scratch.beam_residuals, &mut scratch.next_residuals);
        std::mem::swap(&mut scratch.beam_norms, &mut scratch.next_norms);
        std::mem::swap(&mut scratch.beam_rates, &mut scratch.next_rates);
        std::mem::swap(&mut scratch.beam_symbols, &mut scratch.next_symbols);
        active_beams = next_count;
    }

    Ok(())
}

/// Quantizes pre-RVQ latents `[frame_length, rvq_dim]` with rate-distortion
/// beam search and encodes the resulting chunk payload using the exact
/// `acv=2` or `acv=5` LM arithmetic coder.
#[allow(clippy::too_many_arguments)]
pub fn encode_rdo_lm_chunk_payload(
    lm_codec: &mut dyn LmCodec,
    latents: &[f32],
    scale: f32,
    embeddings: &[f32],
    norms: &[f32],
    rvq_dim: usize,
    frame_length: usize,
    config: RdoConfig,
) -> Result<Vec<u8>> {
    let config = config.validate()?;
    let version = lm_codec.bitstream_version();
    lm_codec.prepare_bitstream_version(version)?;
    let meta = lm_codec.metadata().clone();
    let parameters = entropy_parameters(&meta, version)?;
    let codebooks = meta.num_codebooks;
    let cardinality = meta.lm_cardinality();
    validate_rdo_inputs(
        latents.len(),
        embeddings.len(),
        norms.len(),
        codebooks,
        cardinality,
        rvq_dim,
        frame_length,
        lm_codec.lm_window_frame_length().max(1),
    )?;

    let mut payload = Vec::new();
    if meta.normalize {
        payload.extend_from_slice(&scale.to_be_bytes());
    }

    let mut encoder = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
    let mut states = lm_codec.initial_states(1)?;
    let mut offset = 0_i64;
    let mut input = Array3::<i64>::zeros((1, codebooks, 1));
    let mut lm_logits_scratch = Vec::new();
    let same_frame = lm_codec.has_same_frame_term();
    let probability = ProbabilityParameters {
        tau: 1.0,
        logit_step: parameters.logit_step,
        fp_scale: parameters.fp_scale,
    };
    let mut scratch = RdoScratch::new(config.beam_width, codebooks, cardinality, rvq_dim);

    for t in 0..frame_length {
        let (logits, next_offset, next_states) =
            lm_codec.forward_logits_flat(&input, offset, &states, &mut lm_logits_scratch)?;
        scratch.base_logits_hold.clear();
        scratch.base_logits_hold.extend_from_slice(logits);

        rdo_select_frame_symbols(
            &mut LmCodecSameFrame(&mut *lm_codec),
            same_frame,
            &latents[t * rvq_dim..(t + 1) * rvq_dim],
            embeddings,
            norms,
            codebooks,
            cardinality,
            rvq_dim,
            probability,
            config,
            &mut scratch,
        )?;

        let chosen = &scratch.beam_symbols[..codebooks];
        for (codebook, &symbol) in chosen.iter().enumerate() {
            input[[0, codebook, 0]] = (symbol + 1) as i64;
        }

        if same_frame {
            scratch.frame_scratch.hold(&scratch.base_logits_hold);
            push_conditioned_frame(
                &mut LmCodecSameFrame(&mut *lm_codec),
                &mut scratch.frame_scratch,
                cardinality,
                chosen,
                probability,
                parameters.min_range,
                &mut encoder,
                &mut scratch.probability_scratch,
                &mut scratch.cdf_scratch,
            )?;
        } else {
            let pdf = probability_columns_from_flat_logits(
                &scratch.base_logits_hold,
                cardinality,
                codebooks,
                1,
                probability,
                &mut scratch.probability_scratch,
            )?;
            encoder.push_valid_pdf_symbols_with_scratch(
                pdf,
                cardinality,
                codebooks,
                chosen,
                probability.fp_scale,
                parameters.min_range,
                &mut scratch.cdf_scratch,
            )?;
        }

        states = next_states;
        offset = next_offset;
    }

    finish_chunk_payload(&mut encoder, parameters.ending, &mut payload);
    Ok(payload)
}

/// Encodes multiple independent chunks' pre-RVQ latents in parallel across CPU
/// threads, sharing a single immutable [`QuantizedLmWeights`] via `Arc`.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn encode_rdo_lm_chunks_parallel(
    weights: &std::sync::Arc<QuantizedLmWeights>,
    meta: &FrameBundleMetadata,
    chunks: &[(&[f32], f32, usize)],
    embeddings: &[f32],
    norms: &[f32],
    rvq_dim: usize,
    parameters: EntropyParameters,
    config: RdoConfig,
) -> Result<Vec<Vec<u8>>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    let config = config.validate()?;
    let codebooks = meta.num_codebooks;
    let cardinality = meta.lm_cardinality();
    let lm_window_frame_length = weights.frame_length.max(1);
    for &(latents, _, frame_length) in chunks {
        validate_rdo_inputs(
            latents.len(),
            embeddings.len(),
            norms.len(),
            codebooks,
            cardinality,
            rvq_dim,
            frame_length,
            lm_window_frame_length,
        )?;
    }

    let count = chunks.len();
    let workers = if count <= 1 {
        1
    } else if let Ok(value) = std::env::var("ENCODEC_RS_LM_THREADS")
        .or_else(|_| std::env::var("ENCODEC_RS_THREADS"))
    {
        value.parse::<usize>().unwrap_or(count).clamp(1, count)
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(count)
    };

    let next_job = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<Vec<u8>>>>> =
        Mutex::new((0..count).map(|_| None).collect());
    let probability = ProbabilityParameters {
        tau: 1.0,
        logit_step: parameters.logit_step,
        fp_scale: parameters.fp_scale,
    };

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut lm = QuantizedLm::from_arc(std::sync::Arc::clone(weights));
                let mut state: QuantizedLmState = lm.initial_state();
                let same_frame = lm.has_same_frame_term();
                let mut input_symbols = vec![0_usize; codebooks];
                let mut scratch =
                    RdoScratch::new(config.beam_width, codebooks, cardinality, rvq_dim);

                loop {
                    let index = next_job.fetch_add(1, Ordering::Relaxed);
                    if index >= count {
                        break;
                    }
                    let (latents, scale, frame_length) = chunks[index];
                    let outcome = (|| -> Result<Vec<u8>> {
                        lm.reset_state(&mut state);
                        input_symbols.fill(0);
                        let mut payload = Vec::new();
                        if meta.normalize {
                            payload.extend_from_slice(&scale.to_be_bytes());
                        }
                        let mut encoder = ArithmeticEncoder::new(ARITHMETIC_TOTAL_RANGE_BITS)?;
                        for t in 0..frame_length {
                            let logits = lm.forward_step_borrowed(&mut state, &input_symbols)?;
                            scratch.base_logits_hold.clear();
                            scratch.base_logits_hold.extend_from_slice(logits);

                            rdo_select_frame_symbols(
                                &mut lm,
                                same_frame,
                                &latents[t * rvq_dim..(t + 1) * rvq_dim],
                                embeddings,
                                norms,
                                codebooks,
                                cardinality,
                                rvq_dim,
                                probability,
                                config,
                                &mut scratch,
                            )?;

                            let chosen = &scratch.beam_symbols[..codebooks];
                            for (codebook, &symbol) in chosen.iter().enumerate() {
                                input_symbols[codebook] = symbol + 1;
                            }

                            if same_frame {
                                scratch.frame_scratch.hold(&scratch.base_logits_hold);
                                push_conditioned_frame(
                                    &mut lm,
                                    &mut scratch.frame_scratch,
                                    cardinality,
                                    chosen,
                                    probability,
                                    parameters.min_range,
                                    &mut encoder,
                                    &mut scratch.probability_scratch,
                                    &mut scratch.cdf_scratch,
                                )?;
                            } else {
                                let pdf = probability_columns_from_flat_logits(
                                    &scratch.base_logits_hold,
                                    cardinality,
                                    codebooks,
                                    1,
                                    probability,
                                    &mut scratch.probability_scratch,
                                )?;
                                encoder.push_valid_pdf_symbols_with_scratch(
                                    pdf,
                                    cardinality,
                                    codebooks,
                                    chosen,
                                    probability.fp_scale,
                                    parameters.min_range,
                                    &mut scratch.cdf_scratch,
                                )?;
                            }
                        }
                        finish_chunk_payload(&mut encoder, parameters.ending, &mut payload);
                        Ok(payload)
                    })();
                    results.lock().expect("parallel RDO lock")[index] = Some(outcome);
                }
            });
        }
    });

    let mut out = Vec::with_capacity(count);
    for slot in results.into_inner().expect("parallel RDO lock") {
        out.push(slot.expect("RDO chunk encoded")?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn validate_rdo_inputs(
    latents_len: usize,
    embeddings_len: usize,
    norms_len: usize,
    codebooks: usize,
    cardinality: usize,
    rvq_dim: usize,
    frame_length: usize,
    lm_window_frame_length: usize,
) -> Result<()> {
    if latents_len != frame_length * rvq_dim {
        bail!(
            "RDO latents length {latents_len} does not match frame_length {frame_length} * rvq_dim {rvq_dim}"
        );
    }
    if embeddings_len != codebooks * cardinality * rvq_dim {
        bail!(
            "RVQ embeddings length {embeddings_len} does not match {codebooks} * {cardinality} * {rvq_dim}"
        );
    }
    if norms_len != codebooks * cardinality {
        bail!("RVQ norms length {norms_len} does not match {codebooks} * {cardinality}");
    }
    if frame_length > lm_window_frame_length {
        bail!(
            "chunk frame length {frame_length} exceeds LM positional capacity {lm_window_frame_length}"
        );
    }
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::chunk_decode::QuantizedLmChunkDecoder;
    use crate::format::{FINE_GRID_LM_BITSTREAM_VERSION, QUANTIZED_LM_BITSTREAM_VERSION};
    use crate::portable_lm::PortableLmCodec;
    use std::path::Path;

    #[test]
    fn rdo_beam_search_shrinks_stream_and_decodes_with_standard_decoder() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("dist/wasm-fixed-bundles/bundles/encodec_48khz_6kbps_1333ms");
        let (Ok(bundle_json), Ok(weights), Ok(ext)) = (
            std::fs::read_to_string(dir.join("bundle.json")),
            std::fs::read(dir.join("lm_weights_q8.bin")),
            std::fs::read(dir.join("lm_extension_acv5.bin")),
        ) else {
            return Ok(());
        };
        let meta: FrameBundleMetadata = serde_json::from_str(&bundle_json)?;
        let (rvq, codebooks, rvq_dim) =
            crate::lm_extension::read_bundle_rvq_table(&dir, meta.lm_cardinality())?;
        assert_eq!(codebooks, meta.num_codebooks);
        let norms: Vec<f32> = rvq
            .chunks_exact(rvq_dim)
            .map(|v| v.iter().map(|x| x * x).sum())
            .collect();

        let frames = 24_usize;
        let mut latents = vec![0.0_f32; frames * rvq_dim];
        let mut seed = 0x1234_5678_9abc_def0_u64;
        for t in 0..frames {
            for k in 0..codebooks {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let code = ((seed >> 48) as usize) % meta.lm_cardinality();
                let emb = &rvq[(k * meta.lm_cardinality() + code) * rvq_dim..];
                for d in 0..rvq_dim {
                    latents[t * rvq_dim + d] += emb[d] * 0.4;
                }
            }
        }

        for version in [QUANTIZED_LM_BITSTREAM_VERSION, FINE_GRID_LM_BITSTREAM_VERSION] {
            let mut lm =
                PortableLmCodec::from_weights_with_extension(meta.clone(), &weights, &ext)?
                    .with_bitstream_version(version)?;
            let greedy = encode_rdo_lm_chunk_payload(
                &mut lm,
                &latents,
                0.25,
                &rvq,
                &norms,
                rvq_dim,
                frames,
                RdoConfig {
                    lambda: 0.0,
                    beam_width: 1,
                },
            )?;
            let rdo = encode_rdo_lm_chunk_payload(
                &mut lm,
                &latents,
                0.25,
                &rvq,
                &norms,
                rvq_dim,
                frames,
                RdoConfig {
                    lambda: 6.0,
                    beam_width: 4,
                },
            )?;
            assert!(
                rdo.len() < greedy.len(),
                "acv={version}: expected RDO ({} B) < greedy ({} B)",
                rdo.len(),
                greedy.len()
            );

            // Parallel RDO path must match the serial path byte for byte.
            lm.prepare_bitstream_version(version)?;
            let weights_arc = lm.prepared_weights_arc().expect("weights arc");
            let params = entropy_parameters(&meta, version)?;
            let parallel = encode_rdo_lm_chunks_parallel(
                &weights_arc,
                &meta,
                &[(&latents, 0.25, frames), (&latents, 0.25, frames)],
                &rvq,
                &norms,
                rvq_dim,
                params,
                RdoConfig {
                    lambda: 6.0,
                    beam_width: 4,
                },
            )?;
            assert_eq!(parallel[0], rdo);
            assert_eq!(parallel[1], rdo);

            // Standard unmodified chunk decoder must decode the RDO payload cleanly.
            let mut decoder = QuantizedLmChunkDecoder::new_with_bitstream_version(
                &bundle_json,
                &weights,
                (version == FINE_GRID_LM_BITSTREAM_VERSION).then_some(ext.as_slice()),
                &rdo,
                version,
            )?;
            let codes = decoder.pull_all(frames)?;
            assert_eq!(codes.len(), codebooks * frames);
            assert_eq!(decoder.scale().to_bits(), 0.25_f32.to_bits());
        }
        Ok(())
    }
}
