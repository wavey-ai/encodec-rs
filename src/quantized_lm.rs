use anyhow::{bail, Result};
use sha2::{Digest, Sha256};
use std::sync::{Arc, OnceLock};

use crate::fp_env::Ieee754Guard;
use crate::metadata::FrameBundleMetadata;

const MAGIC: &[u8; 8] = b"ELMQ0001";
const HEADER_U32S: usize = 7;
/// Magic of the LM extension file that `acv=5` adds beside the q8 weights.
pub const EXTENSION_MAGIC: &[u8; 8] = b"ELMX0001";
/// An attention weight with a residual is `16 * q8 + residual`, in units of
/// one sixteenth of the row's q8 scale.
pub const RESIDUAL_SHIFT: u32 = 4;
const LAYER_NORM_EPS: f64 = 1.0e-5;

#[derive(Clone, Debug)]
pub struct QuantizedLmWeights {
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub codebooks: usize,
    pub cardinality: usize,
    pub frame_length: usize,
    pub past_context: usize,
    attention_scale: f64,
    norm_in_weight: Vec<f32>,
    norm_in_bias: Vec<f32>,
    pos_emb: Vec<f32>,
    layer_weights: Vec<QuantizedTransformerLayerWeights>,
    embeddings: Vec<Vec<f32>>,
    output_weights: Vec<QuantizedLinear>,
    output_biases: Vec<Vec<f32>>,
    /// Present once an extension file has been applied.
    extension: Option<ExtensionWeights>,
}

/// What an `ELMX0001` extension adds to the q8 model, besides the residual
/// planes it attaches to the attention matrices.
#[derive(Clone, Debug)]
struct ExtensionWeights {
    base_sha256: [u8; 32],
    same_frame: Option<SameFrameWeights>,
}

/// Conditions codebook `k` on the symbols already coded for codebooks `< k`
/// of the same frame: `term_k = outputs[k - 1] * quantize(sum_j inputs[j][c_j])`.
#[derive(Clone, Debug)]
struct SameFrameWeights {
    dim: usize,
    /// `inputs[j]` is `[cardinality, dim]` for codebook `j`.
    inputs: Vec<Vec<i16>>,
    /// `outputs[k - 1]` is the `[cardinality, dim]` matrix of codebook `k`.
    outputs: Vec<QuantizedLinear>,
    zero_bias: Vec<f32>,
}

#[derive(Clone, Debug)]
struct QuantizedTransformerLayerWeights {
    in_proj_weight: QuantizedLinear,
    in_proj_bias: Vec<f32>,
    out_proj_weight: QuantizedLinear,
    out_proj_bias: Vec<f32>,
    linear1_weight: QuantizedLinear,
    linear1_bias: Vec<f32>,
    linear2_weight: QuantizedLinear,
    linear2_bias: Vec<f32>,
    norm1_weight: Vec<f32>,
    norm1_bias: Vec<f32>,
    norm2_weight: Vec<f32>,
    norm2_bias: Vec<f32>,
}

#[derive(Clone, Debug)]
struct QuantizedLinear {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    weights: Vec<i8>,
    /// Extra low-order weight bits from an extension file.
    residual: Option<ResidualPlane>,
    #[cfg(target_arch = "aarch64")]
    row_sums: Vec<i32>,
    #[cfg(target_arch = "aarch64")]
    use_dotprod: bool,
}

/// The low-order part of a higher-precision weight matrix. Row `r` computes
/// `(16 * dot(q8[r], x) + dot(residual[r], x)) * scales[r]`, both dot products
/// as exact integers.
#[derive(Clone, Debug)]
struct ResidualPlane {
    weights: Vec<i8>,
    /// The q8 row scale divided by 16.
    scales: Vec<f32>,
    #[cfg(target_arch = "aarch64")]
    row_sums: Vec<i32>,
}

#[derive(Clone, Debug)]
pub struct QuantizedLmState {
    pub(crate) offset: usize,
    layers: Vec<LayerState>,
}

#[derive(Clone, Debug)]
struct LayerState {
    keys: Vec<f32>,
    values: Vec<f32>,
    len: usize,
}

#[derive(Debug)]
pub struct QuantizedLm {
    weights: Arc<QuantizedLmWeights>,
    scratch: QuantizedLmScratch,
    paired_scratch: Option<Box<QuantizedLmScratch>>,
    same_frame_scratch: SameFrameScratch,
}

#[derive(Debug, Default)]
struct SameFrameScratch {
    sum: Vec<f32>,
    quantized_input: QuantizedInputScratch,
    term: Vec<f32>,
}

#[derive(Debug, Default)]
struct QuantizedLmScratch {
    x: Vec<f32>,
    y: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    ff: Vec<f32>,
    scores: Vec<f64>,
    quantized_input: QuantizedInputScratch,
    logit_column: Vec<f32>,
    logits: Vec<f32>,
}

#[derive(Debug, Default)]
struct QuantizedInputScratch {
    values: Vec<i16>,
    #[cfg(target_arch = "aarch64")]
    dotprod_low: Vec<i8>,
    #[cfg(target_arch = "aarch64")]
    dotprod_high: Vec<i8>,
    #[cfg(target_arch = "aarch64")]
    dotprod_prepared: bool,
}

impl QuantizedLmWeights {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut reader = WeightReader { bytes, pos: 0 };
        let magic = reader.read_bytes(MAGIC.len())?;
        if magic != MAGIC {
            bail!("invalid quantized LM weight file magic");
        }

        let mut header = [0_u32; HEADER_U32S];
        for value in &mut header {
            *value = reader.read_u32()?;
        }
        let dim = header[0] as usize;
        let layers = header[1] as usize;
        let heads = header[2] as usize;
        let codebooks = header[3] as usize;
        let cardinality = header[4] as usize;
        let frame_length = header[5] as usize;
        let past_context = header[6] as usize;
        if dim == 0 || layers == 0 || heads == 0 || codebooks == 0 || cardinality == 0 {
            bail!("quantized LM weight header contains a zero dimension");
        }
        if !dim.is_multiple_of(heads) {
            bail!("quantized LM dim {dim} is not divisible by heads {heads}");
        }
        let hidden_dim = dim * 4;
        let attention_scale = 1.0 / ((dim / heads) as f64).sqrt();

        let norm_in_weight = reader.read_f32_vec(dim)?;
        let norm_in_bias = reader.read_f32_vec(dim)?;
        let pos_emb = reader.read_f32_vec(frame_length * dim)?;

        let mut layer_weights = Vec::with_capacity(layers);
        for _ in 0..layers {
            layer_weights.push(QuantizedTransformerLayerWeights {
                in_proj_weight: reader.read_quantized_linear(3 * dim, dim)?,
                in_proj_bias: reader.read_f32_vec(3 * dim)?,
                out_proj_weight: reader.read_quantized_linear(dim, dim)?,
                out_proj_bias: reader.read_f32_vec(dim)?,
                linear1_weight: reader.read_quantized_linear(hidden_dim, dim)?,
                linear1_bias: reader.read_f32_vec(hidden_dim)?,
                linear2_weight: reader.read_quantized_linear(dim, hidden_dim)?,
                linear2_bias: reader.read_f32_vec(dim)?,
                norm1_weight: reader.read_f32_vec(dim)?,
                norm1_bias: reader.read_f32_vec(dim)?,
                norm2_weight: reader.read_f32_vec(dim)?,
                norm2_bias: reader.read_f32_vec(dim)?,
            });
        }

        let mut embeddings = Vec::with_capacity(codebooks);
        for _ in 0..codebooks {
            embeddings.push(reader.read_f32_vec((cardinality + 1) * dim)?);
        }

        let mut output_weights = Vec::with_capacity(codebooks);
        let mut output_biases = Vec::with_capacity(codebooks);
        for _ in 0..codebooks {
            output_weights.push(reader.read_quantized_linear(cardinality, dim)?);
            output_biases.push(reader.read_f32_vec(cardinality)?);
        }

        if reader.remaining() != 0 {
            bail!(
                "quantized LM weight file has {} trailing bytes",
                reader.remaining()
            );
        }

        Ok(Self {
            dim,
            layers,
            heads,
            codebooks,
            cardinality,
            frame_length,
            past_context,
            attention_scale,
            norm_in_weight,
            norm_in_bias,
            pos_emb,
            layer_weights,
            embeddings,
            output_weights,
            output_biases,
            extension: None,
        })
    }

    /// Parses q8 weights and applies the `ELMX0001` extension built for them.
    ///
    /// The extension refines the attention matrices and may add the
    /// same-frame term. It names the q8 file it was built for; any other base
    /// file is refused, because the residuals would refine the wrong weights.
    pub fn from_bytes_with_extension(base: &[u8], extension: &[u8]) -> Result<Self> {
        let mut weights = Self::from_bytes(base)?;
        let mut reader = WeightReader {
            bytes: extension,
            pos: 0,
        };
        if reader.read_bytes(EXTENSION_MAGIC.len())? != EXTENSION_MAGIC {
            bail!("invalid LM extension file magic");
        }
        let dim = reader.read_u32()? as usize;
        let layers = reader.read_u32()? as usize;
        let codebooks = reader.read_u32()? as usize;
        let cardinality = reader.read_u32()? as usize;
        let same_frame_dim = reader.read_u32()? as usize;
        if dim != weights.dim
            || layers != weights.layers
            || codebooks != weights.codebooks
            || cardinality != weights.cardinality
        {
            bail!(
                "LM extension shape (dim {dim}, layers {layers}, codebooks {codebooks}, \
                 cardinality {cardinality}) does not match the q8 weights",
            );
        }
        let base_crc32 = reader.read_u32()?;
        if crc32fast::hash(base) != base_crc32 {
            bail!("LM extension was built for a different q8 weight file");
        }
        let base_sha256: [u8; 32] = reader.read_bytes(32)?.try_into().expect("slice length");
        if Sha256::digest(base).as_slice() != base_sha256 {
            bail!("LM extension SHA-256 does not match the q8 weight file");
        }

        for layer in &mut weights.layer_weights {
            reader.read_residual_plane(&mut layer.in_proj_weight)?;
            reader.read_residual_plane(&mut layer.out_proj_weight)?;
        }

        let same_frame = if same_frame_dim == 0 {
            None
        } else {
            let table_len = cardinality
                .checked_mul(same_frame_dim)
                .ok_or_else(|| anyhow::anyhow!("LM extension same-frame table overflow"))?;
            let conditioned = codebooks.saturating_sub(1);
            let mut inputs = Vec::with_capacity(conditioned);
            for _ in 0..conditioned {
                inputs.push(reader.read_i16_vec(table_len)?);
            }
            let mut outputs = Vec::with_capacity(conditioned);
            for _ in 0..conditioned {
                outputs.push(reader.read_quantized_linear(cardinality, same_frame_dim)?);
            }
            Some(SameFrameWeights {
                dim: same_frame_dim,
                inputs,
                outputs,
                zero_bias: vec![0.0; cardinality],
            })
        };
        if reader.remaining() != 0 {
            bail!(
                "LM extension file has {} trailing bytes",
                reader.remaining()
            );
        }
        weights.extension = Some(ExtensionWeights {
            base_sha256,
            same_frame,
        });
        Ok(weights)
    }

    /// Whether an extension file has been applied to these weights.
    pub fn has_extension(&self) -> bool {
        self.extension.is_some()
    }

    /// SHA-256 of the q8 file the applied extension was built for.
    pub fn extension_base_sha256(&self) -> Option<&[u8; 32]> {
        self.extension
            .as_ref()
            .map(|extension| &extension.base_sha256)
    }

    /// Whether each codebook is conditioned on the lower codebooks of the
    /// same frame. The entropy coder must then code a frame one codebook at a
    /// time, adding [`QuantizedLm::same_frame_term`] to each logit column.
    pub fn has_same_frame_term(&self) -> bool {
        self.same_frame()
            .is_some_and(|same_frame| !same_frame.outputs.is_empty())
    }

    fn same_frame(&self) -> Option<&SameFrameWeights> {
        self.extension
            .as_ref()
            .and_then(|extension| extension.same_frame.as_ref())
    }

    pub fn validate_for_codebooks(&self, codebooks: usize) -> Result<()> {
        if codebooks > self.codebooks {
            bail!(
                "quantized LM weights contain {} codebooks, but {} were requested",
                self.codebooks,
                codebooks
            );
        }
        Ok(())
    }

    pub fn validate_for_metadata(&self, metadata: &FrameBundleMetadata) -> Result<()> {
        metadata.validate_lm()?;
        if self.codebooks != metadata.num_codebooks {
            bail!(
                "quantized LM weights contain {} codebooks, but bundle requires {}",
                self.codebooks,
                metadata.num_codebooks,
            );
        }
        if self.cardinality != metadata.lm_cardinality() {
            bail!(
                "quantized LM cardinality {} does not match bundle {}",
                self.cardinality,
                metadata.lm_cardinality(),
            );
        }
        if self.dim != metadata.lm_dim()? {
            bail!(
                "quantized LM dimension {} does not match bundle {}",
                self.dim,
                metadata.lm_dim()?,
            );
        }
        if self.layers != metadata.lm_num_layers()? {
            bail!(
                "quantized LM layer count {} does not match bundle {}",
                self.layers,
                metadata.lm_num_layers()?,
            );
        }
        if self.past_context != metadata.lm_past_context()? {
            bail!(
                "quantized LM past context {} does not match bundle {}",
                self.past_context,
                metadata.lm_past_context()?,
            );
        }
        if metadata.frame_length > self.frame_length {
            bail!(
                "bundle frame length {} exceeds quantized LM capacity {}",
                metadata.frame_length,
                self.frame_length,
            );
        }
        Ok(())
    }

    /// Verifies that another LM is an exact codebook-prefix view of these
    /// weights. This permits one retained weight set to reproduce both models
    /// without weakening bitstream determinism.
    pub fn validate_prefix_compatible(&self, derived: &Self) -> Result<()> {
        if derived.codebooks >= self.codebooks
            || self.dim != derived.dim
            || self.layers != derived.layers
            || self.heads != derived.heads
            || self.cardinality != derived.cardinality
            || self.frame_length != derived.frame_length
            || self.past_context != derived.past_context
            || self.attention_scale.to_bits() != derived.attention_scale.to_bits()
            || !f32_bits_equal(&self.norm_in_weight, &derived.norm_in_weight)
            || !f32_bits_equal(&self.norm_in_bias, &derived.norm_in_bias)
            || !f32_bits_equal(&self.pos_emb, &derived.pos_emb)
            || self.layer_weights.len() != derived.layer_weights.len()
        {
            bail!("derived LM does not share the primary transformer exactly");
        }
        for (primary, derived) in self.layer_weights.iter().zip(&derived.layer_weights) {
            if !transformer_layer_bits_equal(primary, derived) {
                bail!("derived LM transformer weights differ from the primary");
            }
        }
        for codebook in 0..derived.codebooks {
            if !f32_bits_equal(&self.embeddings[codebook], &derived.embeddings[codebook])
                || !quantized_linear_bits_equal(
                    &self.output_weights[codebook],
                    &derived.output_weights[codebook],
                )
                || !f32_bits_equal(
                    &self.output_biases[codebook],
                    &derived.output_biases[codebook],
                )
            {
                bail!("derived LM codebook {codebook} weights differ from the primary prefix");
            }
        }
        match (self.same_frame(), derived.same_frame()) {
            (None, None) => {}
            (Some(primary), Some(derived_term)) => {
                let shared = derived.codebooks.saturating_sub(1);
                if primary.dim != derived_term.dim
                    || derived_term.inputs.len() != shared
                    || derived_term.outputs.len() != shared
                    || primary.inputs.len() < shared
                    || primary.inputs[..shared] != derived_term.inputs[..]
                    || !primary.outputs[..shared]
                        .iter()
                        .zip(&derived_term.outputs)
                        .all(|(left, right)| quantized_linear_bits_equal(left, right))
                {
                    bail!("derived LM same-frame term differs from the primary prefix");
                }
            }
            _ => bail!("only one of the paired LMs has a same-frame term"),
        }
        if self.has_extension() != derived.has_extension() {
            bail!("only one of the paired LMs has an extension applied");
        }
        Ok(())
    }
}

fn f32_bits_equal(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn quantized_linear_bits_equal(left: &QuantizedLinear, right: &QuantizedLinear) -> bool {
    left.rows == right.rows
        && left.cols == right.cols
        && left.weights == right.weights
        && f32_bits_equal(&left.scales, &right.scales)
        && match (&left.residual, &right.residual) {
            (None, None) => true,
            (Some(left), Some(right)) => left.weights == right.weights,
            _ => false,
        }
}

fn transformer_layer_bits_equal(
    left: &QuantizedTransformerLayerWeights,
    right: &QuantizedTransformerLayerWeights,
) -> bool {
    quantized_linear_bits_equal(&left.in_proj_weight, &right.in_proj_weight)
        && f32_bits_equal(&left.in_proj_bias, &right.in_proj_bias)
        && quantized_linear_bits_equal(&left.out_proj_weight, &right.out_proj_weight)
        && f32_bits_equal(&left.out_proj_bias, &right.out_proj_bias)
        && quantized_linear_bits_equal(&left.linear1_weight, &right.linear1_weight)
        && f32_bits_equal(&left.linear1_bias, &right.linear1_bias)
        && quantized_linear_bits_equal(&left.linear2_weight, &right.linear2_weight)
        && f32_bits_equal(&left.linear2_bias, &right.linear2_bias)
        && f32_bits_equal(&left.norm1_weight, &right.norm1_weight)
        && f32_bits_equal(&left.norm1_bias, &right.norm1_bias)
        && f32_bits_equal(&left.norm2_weight, &right.norm2_weight)
        && f32_bits_equal(&left.norm2_bias, &right.norm2_bias)
}

impl QuantizedLm {
    pub fn new(weights: QuantizedLmWeights) -> Self {
        Self::from_arc(Arc::new(weights))
    }

    pub fn from_arc(weights: Arc<QuantizedLmWeights>) -> Self {
        Self {
            weights,
            scratch: QuantizedLmScratch::default(),
            paired_scratch: None,
            same_frame_scratch: SameFrameScratch::default(),
        }
    }

    pub fn weights(&self) -> &QuantizedLmWeights {
        &self.weights
    }

    pub fn weights_arc(&self) -> Arc<QuantizedLmWeights> {
        Arc::clone(&self.weights)
    }

    /// See [`QuantizedLmWeights::has_same_frame_term`].
    pub fn has_same_frame_term(&self) -> bool {
        self.weights.has_same_frame_term()
    }

    /// Returns the values to add to the logits of `codebook` (1 or higher),
    /// given the symbols of every lower codebook in the same frame.
    ///
    /// The result depends on nothing else: not on the LM state, and not on
    /// how many codebooks the stream carries. It follows the same exact path
    /// as an LM layer: integer table rows summed in order, quantized to
    /// `i16`, and multiplied by an `i8` matrix with integer accumulation.
    pub fn same_frame_term(&mut self, codebook: usize, lower_symbols: &[usize]) -> Result<&[f32]> {
        let _fp_guard = Ieee754Guard::enter();
        let Some(same_frame) = self
            .weights
            .extension
            .as_ref()
            .and_then(|extension| extension.same_frame.as_ref())
        else {
            bail!("these LM weights have no same-frame term");
        };
        if codebook == 0 || codebook > same_frame.outputs.len() {
            bail!(
                "same-frame term is defined for codebooks 1..={}, got {codebook}",
                same_frame.outputs.len(),
            );
        }
        if lower_symbols.len() != codebook {
            bail!(
                "same-frame term for codebook {codebook} needs {codebook} lower symbols, got {}",
                lower_symbols.len(),
            );
        }
        let dim = same_frame.dim;
        let scratch = &mut self.same_frame_scratch;
        scratch.sum.clear();
        scratch.sum.resize(dim, 0.0);
        for (table, symbol) in same_frame.inputs.iter().zip(lower_symbols.iter().copied()) {
            if symbol >= self.weights.cardinality {
                bail!(
                    "same-frame symbol {symbol} exceeds cardinality {}",
                    self.weights.cardinality,
                );
            }
            let row = &table[symbol * dim..(symbol + 1) * dim];
            for (sum, value) in scratch.sum.iter_mut().zip(row) {
                *sum += *value as f32;
            }
        }
        let input_scale = scratch.quantized_input.quantize(&scratch.sum);
        quantized_linear_part_with_input(
            &mut scratch.quantized_input,
            input_scale,
            &same_frame.outputs[codebook - 1],
            &same_frame.zero_bias,
            0,
            self.weights.cardinality,
            &mut scratch.term,
        );
        Ok(&scratch.term)
    }

    pub fn initial_state(&self) -> QuantizedLmState {
        let dim = self.weights.dim;
        let cache_capacity = self.state_cache_capacity();
        let mut layers = Vec::with_capacity(self.weights.layers);
        for layer in &self.weights.layer_weights {
            let mut keys = Vec::with_capacity(cache_capacity);
            let mut values = Vec::with_capacity(cache_capacity);
            keys.extend_from_slice(&layer.in_proj_bias[dim..2 * dim]);
            values.extend_from_slice(&layer.in_proj_bias[2 * dim..3 * dim]);
            layers.push(LayerState {
                keys,
                values,
                len: 1,
            });
        }
        QuantizedLmState { offset: 0, layers }
    }

    pub(crate) fn reset_state(&self, state: &mut QuantizedLmState) {
        if state.layers.len() != self.weights.layers {
            *state = self.initial_state();
            return;
        }

        let dim = self.weights.dim;
        let cache_capacity = self.state_cache_capacity();
        state.offset = 0;
        for (layer_state, layer) in state.layers.iter_mut().zip(&self.weights.layer_weights) {
            layer_state.keys.clear();
            layer_state.values.clear();
            if layer_state.keys.capacity() < cache_capacity {
                layer_state
                    .keys
                    .reserve(cache_capacity - layer_state.keys.capacity());
            }
            if layer_state.values.capacity() < cache_capacity {
                layer_state
                    .values
                    .reserve(cache_capacity - layer_state.values.capacity());
            }
            layer_state
                .keys
                .extend_from_slice(&layer.in_proj_bias[dim..2 * dim]);
            layer_state
                .values
                .extend_from_slice(&layer.in_proj_bias[2 * dim..3 * dim]);
            layer_state.len = 1;
        }
    }

    fn state_cache_capacity(&self) -> usize {
        let cached_steps = self
            .weights
            .frame_length
            .saturating_add(1)
            .min(self.weights.past_context.saturating_add(1));
        cached_steps.saturating_mul(self.weights.dim)
    }

    pub fn forward_step(
        &mut self,
        state: &mut QuantizedLmState,
        input_symbols: &[usize],
    ) -> Result<Vec<f32>> {
        Ok(self.forward_step_borrowed(state, input_symbols)?.to_vec())
    }

    pub(crate) fn forward_step_borrowed<'a>(
        &'a mut self,
        state: &mut QuantizedLmState,
        input_symbols: &[usize],
    ) -> Result<&'a [f32]> {
        let _fp_guard = Ieee754Guard::enter();
        let dim = self.weights.dim;
        let codebooks = input_symbols.len();
        self.weights.validate_for_codebooks(codebooks)?;
        if state.offset >= self.weights.frame_length {
            bail!(
                "LM offset {} exceeds frame_length {}",
                state.offset,
                self.weights.frame_length
            );
        }
        if state.layers.len() != self.weights.layers {
            bail!(
                "LM state layer count {} does not match weights {}",
                state.layers.len(),
                self.weights.layers
            );
        }

        self.scratch.x.resize(dim, 0.0);
        for value in &mut self.scratch.x {
            *value = 0.0;
        }
        for (codebook, symbol) in input_symbols.iter().copied().enumerate() {
            if symbol > self.weights.cardinality {
                bail!(
                    "LM input symbol {} exceeds cardinality {}",
                    symbol,
                    self.weights.cardinality
                );
            }
            let emb = &self.weights.embeddings[codebook];
            let base = symbol * dim;
            for d in 0..dim {
                self.scratch.x[d] += emb[base + d];
            }
        }

        layer_norm_into(
            &self.scratch.x,
            &self.weights.norm_in_weight,
            &self.weights.norm_in_bias,
            &mut self.scratch.y,
        );
        std::mem::swap(&mut self.scratch.x, &mut self.scratch.y);
        let pos_base = state.offset * dim;
        for d in 0..dim {
            self.scratch.x[d] += self.weights.pos_emb[pos_base + d];
        }

        for layer_index in 0..self.weights.layers {
            self.forward_layer(state, layer_index)?;
        }

        self.output_logits(codebooks);
        state.offset += 1;
        Ok(&self.scratch.logits)
    }

    /// Advances two exact LM trajectories that share the same weights.
    ///
    /// `derived_symbols` must be a strict prefix of `primary_symbols`. The
    /// implementation shares prefix embedding work and evaluates every common
    /// quantized matrix with a two-input kernel, while retaining independent
    /// nonlinear and attention state for each trajectory.
    pub(crate) fn forward_step_pair_borrowed<'a>(
        &'a mut self,
        primary_state: &mut QuantizedLmState,
        primary_symbols: &[usize],
        derived_state: &mut QuantizedLmState,
        derived_symbols: &[usize],
    ) -> Result<(&'a [f32], &'a [f32])> {
        let _fp_guard = Ieee754Guard::enter();
        let dim = self.weights.dim;
        let primary_codebooks = primary_symbols.len();
        let derived_codebooks = derived_symbols.len();
        self.weights.validate_for_codebooks(primary_codebooks)?;
        self.weights.validate_for_codebooks(derived_codebooks)?;
        if derived_codebooks >= primary_codebooks {
            bail!(
                "paired LM derived codebooks must be a strict prefix ({} >= {})",
                derived_codebooks,
                primary_codebooks,
            );
        }
        if &primary_symbols[..derived_codebooks] != derived_symbols {
            bail!("paired LM derived symbols do not match the primary prefix");
        }
        if primary_state.offset != derived_state.offset {
            bail!(
                "paired LM state offsets differ: primary={}, derived={}",
                primary_state.offset,
                derived_state.offset,
            );
        }
        if primary_state.offset >= self.weights.frame_length {
            bail!(
                "LM offset {} exceeds frame_length {}",
                primary_state.offset,
                self.weights.frame_length
            );
        }
        for (name, state) in [("primary", &*primary_state), ("derived", &*derived_state)] {
            if state.layers.len() != self.weights.layers {
                bail!(
                    "{name} LM state layer count {} does not match weights {}",
                    state.layers.len(),
                    self.weights.layers,
                );
            }
        }

        let primary = &mut self.scratch;
        let derived = self
            .paired_scratch
            .get_or_insert_with(|| Box::new(QuantizedLmScratch::default()));
        primary.x.resize(dim, 0.0);
        primary.x.fill(0.0);
        for (codebook, symbol) in derived_symbols.iter().copied().enumerate() {
            validate_symbol(symbol, self.weights.cardinality)?;
            let embedding = &self.weights.embeddings[codebook];
            let base = symbol * dim;
            for d in 0..dim {
                primary.x[d] += embedding[base + d];
            }
        }
        derived.x.clear();
        derived.x.extend_from_slice(&primary.x);
        for (codebook, symbol) in primary_symbols
            .iter()
            .copied()
            .enumerate()
            .skip(derived_codebooks)
        {
            validate_symbol(symbol, self.weights.cardinality)?;
            let embedding = &self.weights.embeddings[codebook];
            let base = symbol * dim;
            for d in 0..dim {
                primary.x[d] += embedding[base + d];
            }
        }

        layer_norm_into(
            &primary.x,
            &self.weights.norm_in_weight,
            &self.weights.norm_in_bias,
            &mut primary.y,
        );
        layer_norm_into(
            &derived.x,
            &self.weights.norm_in_weight,
            &self.weights.norm_in_bias,
            &mut derived.y,
        );
        std::mem::swap(&mut primary.x, &mut primary.y);
        std::mem::swap(&mut derived.x, &mut derived.y);
        let pos_base = primary_state.offset * dim;
        for d in 0..dim {
            let position = self.weights.pos_emb[pos_base + d];
            primary.x[d] += position;
            derived.x[d] += position;
        }

        for layer_index in 0..self.weights.layers {
            forward_layer_pair(
                &self.weights,
                primary,
                &mut primary_state.layers[layer_index],
                derived,
                &mut derived_state.layers[layer_index],
                layer_index,
            )?;
        }

        output_logits_pair(
            &self.weights,
            primary,
            primary_codebooks,
            derived,
            derived_codebooks,
        );
        primary_state.offset += 1;
        derived_state.offset += 1;
        Ok((&primary.logits, &derived.logits))
    }

    fn forward_layer(&mut self, state: &mut QuantizedLmState, layer_index: usize) -> Result<()> {
        let dim = self.weights.dim;
        let layer = &self.weights.layer_weights[layer_index];
        let layer_state = &mut state.layers[layer_index];
        if layer_state.len > self.weights.past_context + 1 {
            bail!("LM layer state exceeded past_context");
        }

        let input_scale = self.scratch.quantized_input.quantize(&self.scratch.x);
        quantized_linear_part_with_input(
            &mut self.scratch.quantized_input,
            input_scale,
            &layer.in_proj_weight,
            &layer.in_proj_bias,
            0,
            dim,
            &mut self.scratch.q,
        );
        quantized_linear_part_with_input(
            &mut self.scratch.quantized_input,
            input_scale,
            &layer.in_proj_weight,
            &layer.in_proj_bias,
            dim,
            dim,
            &mut self.scratch.k,
        );
        quantized_linear_part_with_input(
            &mut self.scratch.quantized_input,
            input_scale,
            &layer.in_proj_weight,
            &layer.in_proj_bias,
            2 * dim,
            dim,
            &mut self.scratch.v,
        );

        layer_state.keys.extend_from_slice(&self.scratch.k);
        layer_state.values.extend_from_slice(&self.scratch.v);
        layer_state.len += 1;
        if layer_state.len > self.weights.past_context + 1 {
            let remove = layer_state.len - (self.weights.past_context + 1);
            let remove_values = remove * dim;
            layer_state.keys.drain(0..remove_values);
            layer_state.values.drain(0..remove_values);
            layer_state.len -= remove;
        }

        attention_into(
            &self.scratch.q,
            &layer_state.keys,
            &layer_state.values,
            layer_state.len,
            self.weights.heads,
            self.weights.attention_scale,
            &mut self.scratch.attn,
            &mut self.scratch.scores,
        )?;

        quantized_linear(
            &self.scratch.attn,
            &layer.out_proj_weight,
            &layer.out_proj_bias,
            &mut self.scratch.quantized_input,
            &mut self.scratch.y,
        );
        for d in 0..dim {
            self.scratch.y[d] += self.scratch.x[d];
        }
        layer_norm_into(
            &self.scratch.y,
            &layer.norm1_weight,
            &layer.norm1_bias,
            &mut self.scratch.x,
        );

        quantized_linear(
            &self.scratch.x,
            &layer.linear1_weight,
            &layer.linear1_bias,
            &mut self.scratch.quantized_input,
            &mut self.scratch.ff,
        );
        for value in &mut self.scratch.ff {
            *value = gelu(*value as f64) as f32;
        }
        quantized_linear(
            &self.scratch.ff,
            &layer.linear2_weight,
            &layer.linear2_bias,
            &mut self.scratch.quantized_input,
            &mut self.scratch.y,
        );
        for d in 0..dim {
            self.scratch.y[d] += self.scratch.x[d];
        }
        layer_norm_into(
            &self.scratch.y,
            &layer.norm2_weight,
            &layer.norm2_bias,
            &mut self.scratch.x,
        );
        Ok(())
    }

    fn output_logits(&mut self, codebooks: usize) {
        let card = self.weights.cardinality;
        self.scratch.logits.resize(card * codebooks, 0.0);
        let input_scale = self.scratch.quantized_input.quantize(&self.scratch.x);
        for codebook in 0..codebooks {
            let weight = &self.weights.output_weights[codebook];
            let bias = &self.weights.output_biases[codebook];
            quantized_linear_part_with_input(
                &mut self.scratch.quantized_input,
                input_scale,
                weight,
                bias,
                0,
                card,
                &mut self.scratch.logit_column,
            );
            for bin in 0..card {
                self.scratch.logits[bin * codebooks + codebook] = self.scratch.logit_column[bin];
            }
        }
    }
}

fn validate_symbol(symbol: usize, cardinality: usize) -> Result<()> {
    if symbol > cardinality {
        bail!(
            "LM input symbol {} exceeds cardinality {}",
            symbol,
            cardinality
        );
    }
    Ok(())
}

fn forward_layer_pair(
    weights: &QuantizedLmWeights,
    primary: &mut QuantizedLmScratch,
    primary_state: &mut LayerState,
    derived: &mut QuantizedLmScratch,
    derived_state: &mut LayerState,
    layer_index: usize,
) -> Result<()> {
    let dim = weights.dim;
    let layer = &weights.layer_weights[layer_index];
    for (name, state) in [("primary", &*primary_state), ("derived", &*derived_state)] {
        if state.len > weights.past_context + 1 {
            bail!("{name} LM layer state exceeded past_context");
        }
    }

    let primary_scale = primary.quantized_input.quantize(&primary.x);
    let derived_scale = derived.quantized_input.quantize(&derived.x);
    quantized_linear_part_pair_with_input(
        &mut primary.quantized_input,
        primary_scale,
        &mut derived.quantized_input,
        derived_scale,
        &layer.in_proj_weight,
        &layer.in_proj_bias,
        0,
        dim,
        &mut primary.q,
        &mut derived.q,
    );
    quantized_linear_part_pair_with_input(
        &mut primary.quantized_input,
        primary_scale,
        &mut derived.quantized_input,
        derived_scale,
        &layer.in_proj_weight,
        &layer.in_proj_bias,
        dim,
        dim,
        &mut primary.k,
        &mut derived.k,
    );
    quantized_linear_part_pair_with_input(
        &mut primary.quantized_input,
        primary_scale,
        &mut derived.quantized_input,
        derived_scale,
        &layer.in_proj_weight,
        &layer.in_proj_bias,
        2 * dim,
        dim,
        &mut primary.v,
        &mut derived.v,
    );

    append_layer_state(
        primary_state,
        &primary.k,
        &primary.v,
        weights.past_context,
        dim,
    );
    append_layer_state(
        derived_state,
        &derived.k,
        &derived.v,
        weights.past_context,
        dim,
    );

    attention_into(
        &primary.q,
        &primary_state.keys,
        &primary_state.values,
        primary_state.len,
        weights.heads,
        weights.attention_scale,
        &mut primary.attn,
        &mut primary.scores,
    )?;
    attention_into(
        &derived.q,
        &derived_state.keys,
        &derived_state.values,
        derived_state.len,
        weights.heads,
        weights.attention_scale,
        &mut derived.attn,
        &mut derived.scores,
    )?;

    quantized_linear_pair(
        &primary.attn,
        &derived.attn,
        &layer.out_proj_weight,
        &layer.out_proj_bias,
        &mut primary.quantized_input,
        &mut derived.quantized_input,
        &mut primary.y,
        &mut derived.y,
    );
    for d in 0..dim {
        primary.y[d] += primary.x[d];
        derived.y[d] += derived.x[d];
    }
    layer_norm_into(
        &primary.y,
        &layer.norm1_weight,
        &layer.norm1_bias,
        &mut primary.x,
    );
    layer_norm_into(
        &derived.y,
        &layer.norm1_weight,
        &layer.norm1_bias,
        &mut derived.x,
    );

    quantized_linear_pair(
        &primary.x,
        &derived.x,
        &layer.linear1_weight,
        &layer.linear1_bias,
        &mut primary.quantized_input,
        &mut derived.quantized_input,
        &mut primary.ff,
        &mut derived.ff,
    );
    for value in &mut primary.ff {
        *value = gelu(*value as f64) as f32;
    }
    for value in &mut derived.ff {
        *value = gelu(*value as f64) as f32;
    }
    quantized_linear_pair(
        &primary.ff,
        &derived.ff,
        &layer.linear2_weight,
        &layer.linear2_bias,
        &mut primary.quantized_input,
        &mut derived.quantized_input,
        &mut primary.y,
        &mut derived.y,
    );
    for d in 0..dim {
        primary.y[d] += primary.x[d];
        derived.y[d] += derived.x[d];
    }
    layer_norm_into(
        &primary.y,
        &layer.norm2_weight,
        &layer.norm2_bias,
        &mut primary.x,
    );
    layer_norm_into(
        &derived.y,
        &layer.norm2_weight,
        &layer.norm2_bias,
        &mut derived.x,
    );
    Ok(())
}

fn append_layer_state(
    state: &mut LayerState,
    keys: &[f32],
    values: &[f32],
    past_context: usize,
    dim: usize,
) {
    state.keys.extend_from_slice(keys);
    state.values.extend_from_slice(values);
    state.len += 1;
    if state.len > past_context + 1 {
        let remove = state.len - (past_context + 1);
        let remove_values = remove * dim;
        state.keys.drain(0..remove_values);
        state.values.drain(0..remove_values);
        state.len -= remove;
    }
}

fn output_logits_pair(
    weights: &QuantizedLmWeights,
    primary: &mut QuantizedLmScratch,
    primary_codebooks: usize,
    derived: &mut QuantizedLmScratch,
    derived_codebooks: usize,
) {
    let cardinality = weights.cardinality;
    primary.logits.resize(cardinality * primary_codebooks, 0.0);
    derived.logits.resize(cardinality * derived_codebooks, 0.0);
    let primary_scale = primary.quantized_input.quantize(&primary.x);
    let derived_scale = derived.quantized_input.quantize(&derived.x);
    for codebook in 0..derived_codebooks {
        let weight = &weights.output_weights[codebook];
        let bias = &weights.output_biases[codebook];
        quantized_linear_part_pair_with_input(
            &mut primary.quantized_input,
            primary_scale,
            &mut derived.quantized_input,
            derived_scale,
            weight,
            bias,
            0,
            cardinality,
            &mut primary.logit_column,
            &mut derived.logit_column,
        );
        for bin in 0..cardinality {
            primary.logits[bin * primary_codebooks + codebook] = primary.logit_column[bin];
            derived.logits[bin * derived_codebooks + codebook] = derived.logit_column[bin];
        }
    }
    for codebook in derived_codebooks..primary_codebooks {
        let weight = &weights.output_weights[codebook];
        let bias = &weights.output_biases[codebook];
        quantized_linear_part_with_input(
            &mut primary.quantized_input,
            primary_scale,
            weight,
            bias,
            0,
            cardinality,
            &mut primary.logit_column,
        );
        for bin in 0..cardinality {
            primary.logits[bin * primary_codebooks + codebook] = primary.logit_column[bin];
        }
    }
}

impl QuantizedLinear {
    fn row(&self, row: usize) -> &[i8] {
        debug_assert!(row < self.rows);
        let start = row * self.cols;
        &self.weights[start..start + self.cols]
    }
}

impl QuantizedInputScratch {
    fn quantize(&mut self, input: &[f32]) -> f32 {
        let scale = quantize_input_i16(input, &mut self.values);
        #[cfg(target_arch = "aarch64")]
        {
            self.dotprod_prepared = false;
        }
        scale
    }

    #[cfg(target_arch = "aarch64")]
    fn prepare_dotprod(&mut self) {
        if self.dotprod_prepared {
            return;
        }
        self.dotprod_low.resize(self.values.len(), 0);
        self.dotprod_high.resize(self.values.len(), 0);
        for (index, value) in self.values.iter().copied().enumerate() {
            self.dotprod_low[index] = (((value as i32) & 0xff) - 128) as i8;
            self.dotprod_high[index] = (value >> 8) as i8;
        }
        self.dotprod_prepared = true;
    }
}

fn quantized_linear(
    input: &[f32],
    weight: &QuantizedLinear,
    bias: &[f32],
    input_q: &mut QuantizedInputScratch,
    out: &mut Vec<f32>,
) {
    let input_scale = input_q.quantize(input);
    quantized_linear_part_with_input(input_q, input_scale, weight, bias, 0, weight.rows, out);
}

#[allow(clippy::too_many_arguments)]
fn quantized_linear_pair(
    primary_input: &[f32],
    derived_input: &[f32],
    weight: &QuantizedLinear,
    bias: &[f32],
    primary_input_q: &mut QuantizedInputScratch,
    derived_input_q: &mut QuantizedInputScratch,
    primary_out: &mut Vec<f32>,
    derived_out: &mut Vec<f32>,
) {
    let primary_scale = primary_input_q.quantize(primary_input);
    let derived_scale = derived_input_q.quantize(derived_input);
    quantized_linear_part_pair_with_input(
        primary_input_q,
        primary_scale,
        derived_input_q,
        derived_scale,
        weight,
        bias,
        0,
        weight.rows,
        primary_out,
        derived_out,
    );
}

#[allow(clippy::too_many_arguments)]
fn quantized_linear_part_pair_with_input(
    primary_input_q: &mut QuantizedInputScratch,
    primary_scale: f32,
    derived_input_q: &mut QuantizedInputScratch,
    derived_scale: f32,
    weight: &QuantizedLinear,
    bias: &[f32],
    row_offset: usize,
    out_dim: usize,
    primary_out: &mut Vec<f32>,
    derived_out: &mut Vec<f32>,
) {
    debug_assert!(row_offset + out_dim <= weight.rows);
    debug_assert_eq!(primary_input_q.values.len(), weight.cols);
    debug_assert_eq!(derived_input_q.values.len(), weight.cols);
    primary_out.resize(out_dim, 0.0);
    derived_out.resize(out_dim, 0.0);

    if !paired_matrix_fusion_enabled() || weight.residual.is_some() {
        quantized_linear_part_with_input(
            primary_input_q,
            primary_scale,
            weight,
            bias,
            row_offset,
            out_dim,
            primary_out,
        );
        quantized_linear_part_with_input(
            derived_input_q,
            derived_scale,
            weight,
            bias,
            row_offset,
            out_dim,
            derived_out,
        );
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: the paired helper checks complete eight-row tiles and vector
        // bounds, then handles any remaining rows with checked single-row
        // helpers. Each trajectory retains the original accumulation order.
        unsafe {
            quantized_linear_part_pair_wasm_simd128(
                &primary_input_q.values,
                primary_scale,
                &derived_input_q.values,
                derived_scale,
                weight,
                bias,
                row_offset,
                primary_out,
                derived_out,
            );
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the paired helper checks complete four-row tiles and vector
        // bounds. On dot-product CPUs it loads each weight vector once for the
        // two inputs; the fallback retains the established exact kernels.
        unsafe {
            quantized_linear_part_pair_aarch64(
                primary_input_q,
                primary_scale,
                derived_input_q,
                derived_scale,
                weight,
                bias,
                row_offset,
                primary_out,
                derived_out,
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if x86_64_avx2_enabled() {
            // SAFETY: `x86_64_avx2_enabled` checked CPU AVX2 support; the helper
            // checks four-row tiles and 16-column vectors before unaligned loads.
            unsafe {
                quantized_linear_part_pair_avx2(
                    &primary_input_q.values,
                    primary_scale,
                    &derived_input_q.values,
                    derived_scale,
                    weight,
                    bias,
                    row_offset,
                    primary_out,
                    derived_out,
                );
            }
            return;
        }
    }

    #[cfg(all(
        not(target_arch = "aarch64"),
        not(all(target_arch = "wasm32", target_feature = "simd128"))
    ))]
    for row in 0..out_dim {
        let source_row = row_offset + row;
        let (primary_acc, derived_acc) = dot_i8_i16_pair_scalar(
            weight.row(source_row),
            &primary_input_q.values,
            &derived_input_q.values,
        );
        let row_scale = weight.scales[source_row];
        primary_out[row] = bias[source_row] + (primary_acc as f32) * primary_scale * row_scale;
        derived_out[row] = bias[source_row] + (derived_acc as f32) * derived_scale * row_scale;
    }
}

fn paired_matrix_fusion_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BITNEEDLE_LM_DISABLE_PAIRED_FUSION").is_none())
}

fn quantized_linear_part_with_input(
    input_q: &mut QuantizedInputScratch,
    input_scale: f32,
    weight: &QuantizedLinear,
    bias: &[f32],
    row_offset: usize,
    out_dim: usize,
    out: &mut Vec<f32>,
) {
    debug_assert!(row_offset + out_dim <= weight.rows);
    debug_assert_eq!(input_q.values.len(), weight.cols);
    out.resize(out_dim, 0.0);

    if let Some(residual) = &weight.residual {
        residual_linear_part_with_input(
            input_q,
            input_scale,
            weight,
            residual,
            bias,
            row_offset,
            out,
        );
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: the helper checks complete eight-row tiles and complete
        // eight-column vectors before each unaligned load. It handles all
        // remaining rows and columns with the checked one-row path.
        unsafe {
            quantized_linear_part_wasm_simd128(
                &input_q.values,
                input_scale,
                weight,
                bias,
                row_offset,
                out,
            );
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the helper checks complete eight-row tiles and complete
        // eight-column vectors before each unaligned load. It handles all
        // remaining rows and columns with the checked one-row path.
        unsafe {
            quantized_linear_part_aarch64(input_q, input_scale, weight, bias, row_offset, out);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if x86_64_avx2_enabled() {
            // SAFETY: `x86_64_avx2_enabled` checked CPU AVX2 support; the helper
            // checks eight-row tiles and 16-column vectors before unaligned loads.
            unsafe {
                quantized_linear_part_avx2(
                    &input_q.values,
                    input_scale,
                    weight,
                    bias,
                    row_offset,
                    out,
                );
            }
            return;
        }
    }

    #[cfg(all(
        not(target_arch = "aarch64"),
        not(all(target_arch = "wasm32", target_feature = "simd128"))
    ))]
    for (row, output) in out.iter_mut().enumerate() {
        let source_row = row_offset + row;
        let acc = dot_i8_i16(weight.row(source_row), &input_q.values);
        *output = bias[source_row] + (acc as f32) * input_scale * weight.scales[source_row];
    }
}

/// A linear layer whose weights carry a residual plane.
///
/// Each row's two integer dot products are combined before the single
/// conversion to `f32`, so the result is the exact product with the
/// higher-precision integer weights, on every target.
fn residual_linear_part_with_input(
    input_q: &mut QuantizedInputScratch,
    input_scale: f32,
    weight: &QuantizedLinear,
    residual: &ResidualPlane,
    bias: &[f32],
    row_offset: usize,
    out: &mut [f32],
) {
    let mut coarse = [0_i64; 8];
    let mut fine = [0_i64; 8];
    let mut row = 0_usize;
    while row < out.len() {
        let count = (out.len() - row).min(8);
        let source_row = row_offset + row;
        accumulate_rows(
            input_q,
            &weight.weights,
            #[cfg(target_arch = "aarch64")]
            &weight.row_sums,
            #[cfg(target_arch = "aarch64")]
            weight.use_dotprod,
            weight.cols,
            source_row,
            &mut coarse[..count],
        );
        accumulate_rows(
            input_q,
            &residual.weights,
            #[cfg(target_arch = "aarch64")]
            &residual.row_sums,
            #[cfg(target_arch = "aarch64")]
            weight.use_dotprod,
            weight.cols,
            source_row,
            &mut fine[..count],
        );
        for lane in 0..count {
            let output_row = source_row + lane;
            let accumulator = (coarse[lane] << RESIDUAL_SHIFT) + fine[lane];
            out[row + lane] =
                bias[output_row] + (accumulator as f32) * input_scale * residual.scales[output_row];
        }
        row += count;
    }
}

/// Exact integer dot products of up to eight consecutive rows of an `i8`
/// plane with the quantized input.
fn accumulate_rows(
    input_q: &mut QuantizedInputScratch,
    weights: &[i8],
    #[cfg(target_arch = "aarch64")] row_sums: &[i32],
    #[cfg(target_arch = "aarch64")] use_dotprod: bool,
    cols: usize,
    first_row: usize,
    out: &mut [i64],
) {
    debug_assert!(out.len() <= 8);
    debug_assert!((first_row + out.len()) * cols <= weights.len());

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: the eight-row helper is only called for a complete tile
        // inside the plane; both helpers check vector bounds before each
        // unaligned load.
        unsafe {
            if out.len() == 8 {
                out.copy_from_slice(&dot_i8_i16_8_rows_wasm_simd128(
                    weights,
                    first_row,
                    cols,
                    &input_q.values,
                ));
            } else {
                for (lane, accumulator) in out.iter_mut().enumerate() {
                    let start = (first_row + lane) * cols;
                    *accumulator =
                        dot_i8_i16_wasm_simd128(&weights[start..start + cols], &input_q.values);
                }
            }
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the eight-row helpers are only called for a complete tile
        // inside the plane; all helpers check vector bounds before each
        // unaligned load.
        unsafe {
            if out.len() == 8 {
                let accumulators = if use_dotprod {
                    input_q.prepare_dotprod();
                    dot_i8_i16_8_rows_dotprod_packed_aarch64(
                        weights,
                        row_sums,
                        first_row,
                        cols,
                        &input_q.dotprod_low,
                        &input_q.dotprod_high,
                    )
                } else {
                    dot_i8_i16_8_rows_aarch64(weights, first_row, cols, &input_q.values)
                };
                out.copy_from_slice(&accumulators);
            } else {
                for (lane, accumulator) in out.iter_mut().enumerate() {
                    let start = (first_row + lane) * cols;
                    *accumulator =
                        dot_i8_i16_aarch64(&weights[start..start + cols], &input_q.values);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if x86_64_avx2_enabled() {
            // SAFETY: `x86_64_avx2_enabled` checked CPU AVX2 support; the helpers
            // check full tile and vector bounds before unaligned loads.
            unsafe {
                if out.len() == 8 {
                    out.copy_from_slice(&dot_i8_i16_8_rows_avx2(
                        weights,
                        first_row,
                        cols,
                        &input_q.values,
                    ));
                } else {
                    for (lane, accumulator) in out.iter_mut().enumerate() {
                        let start = (first_row + lane) * cols;
                        *accumulator =
                            dot_i8_i16_avx2(&weights[start..start + cols], &input_q.values);
                    }
                }
            }
            return;
        }
    }

    #[cfg(all(
        not(target_arch = "aarch64"),
        not(all(target_arch = "wasm32", target_feature = "simd128"))
    ))]
    for (lane, accumulator) in out.iter_mut().enumerate() {
        let start = (first_row + lane) * cols;
        *accumulator = dot_i8_i16_scalar(&weights[start..start + cols], &input_q.values);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn quantized_linear_part_aarch64(
    input_q: &mut QuantizedInputScratch,
    input_scale: f32,
    weight: &QuantizedLinear,
    bias: &[f32],
    row_offset: usize,
    out: &mut [f32],
) {
    if weight.use_dotprod {
        input_q.prepare_dotprod();
    }
    let input_values = &input_q.values;
    let mut row = 0_usize;
    while row + 8 <= out.len() {
        let source_row = row_offset + row;
        let accumulators = if weight.use_dotprod {
            dot_i8_i16_8_rows_dotprod_packed_aarch64(
                &weight.weights,
                &weight.row_sums,
                source_row,
                weight.cols,
                &input_q.dotprod_low,
                &input_q.dotprod_high,
            )
        } else {
            dot_i8_i16_8_rows_aarch64(&weight.weights, source_row, weight.cols, input_values)
        };
        for lane in 0..8 {
            let output_row = source_row + lane;
            out[row + lane] = bias[output_row]
                + (accumulators[lane] as f32) * input_scale * weight.scales[output_row];
        }
        row += 8;
    }

    while row < out.len() {
        let source_row = row_offset + row;
        let acc = dot_i8_i16_aarch64(weight.row(source_row), input_values);
        out[row] = bias[source_row] + (acc as f32) * input_scale * weight.scales[source_row];
        row += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn quantized_linear_part_pair_aarch64(
    primary_input_q: &mut QuantizedInputScratch,
    primary_scale: f32,
    derived_input_q: &mut QuantizedInputScratch,
    derived_scale: f32,
    weight: &QuantizedLinear,
    bias: &[f32],
    row_offset: usize,
    primary_out: &mut [f32],
    derived_out: &mut [f32],
) {
    debug_assert_eq!(primary_out.len(), derived_out.len());
    if !weight.use_dotprod {
        quantized_linear_part_aarch64(
            primary_input_q,
            primary_scale,
            weight,
            bias,
            row_offset,
            primary_out,
        );
        quantized_linear_part_aarch64(
            derived_input_q,
            derived_scale,
            weight,
            bias,
            row_offset,
            derived_out,
        );
        return;
    }

    primary_input_q.prepare_dotprod();
    derived_input_q.prepare_dotprod();
    let mut row = 0_usize;
    while row + 4 <= primary_out.len() {
        let source_row = row_offset + row;
        let (primary_accumulators, derived_accumulators) =
            dot_i8_i16_4_rows_pair_dotprod_packed_aarch64(
                &weight.weights,
                &weight.row_sums,
                source_row,
                weight.cols,
                &primary_input_q.dotprod_low,
                &primary_input_q.dotprod_high,
                &derived_input_q.dotprod_low,
                &derived_input_q.dotprod_high,
            );
        for lane in 0..4 {
            let output_row = source_row + lane;
            let row_scale = weight.scales[output_row];
            primary_out[row + lane] =
                bias[output_row] + (primary_accumulators[lane] as f32) * primary_scale * row_scale;
            derived_out[row + lane] =
                bias[output_row] + (derived_accumulators[lane] as f32) * derived_scale * row_scale;
        }
        row += 4;
    }

    while row < primary_out.len() {
        let source_row = row_offset + row;
        let weights = weight.row(source_row);
        let primary_acc = dot_i8_i16_aarch64(weights, &primary_input_q.values);
        let derived_acc = dot_i8_i16_aarch64(weights, &derived_input_q.values);
        let row_scale = weight.scales[source_row];
        primary_out[row] = bias[source_row] + (primary_acc as f32) * primary_scale * row_scale;
        derived_out[row] = bias[source_row] + (derived_acc as f32) * derived_scale * row_scale;
        row += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn quantized_linear_part_wasm_simd128(
    input_q: &[i16],
    input_scale: f32,
    weight: &QuantizedLinear,
    bias: &[f32],
    row_offset: usize,
    out: &mut [f32],
) {
    let mut row = 0_usize;
    while row + 8 <= out.len() {
        let source_row = row_offset + row;
        let accumulators =
            dot_i8_i16_8_rows_wasm_simd128(&weight.weights, source_row, weight.cols, input_q);
        for lane in 0..8 {
            let output_row = source_row + lane;
            out[row + lane] = bias[output_row]
                + (accumulators[lane] as f32) * input_scale * weight.scales[output_row];
        }
        row += 8;
    }

    while row < out.len() {
        let source_row = row_offset + row;
        let acc = dot_i8_i16_wasm_simd128(weight.row(source_row), input_q);
        out[row] = bias[source_row] + (acc as f32) * input_scale * weight.scales[source_row];
        row += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "simd128")]
unsafe fn quantized_linear_part_pair_wasm_simd128(
    primary_input: &[i16],
    primary_scale: f32,
    derived_input: &[i16],
    derived_scale: f32,
    weight: &QuantizedLinear,
    bias: &[f32],
    row_offset: usize,
    primary_out: &mut [f32],
    derived_out: &mut [f32],
) {
    debug_assert_eq!(primary_out.len(), derived_out.len());
    let mut row = 0_usize;
    while row + 8 <= primary_out.len() {
        let source_row = row_offset + row;
        let (primary_accumulators, derived_accumulators) = dot_i8_i16_8_rows_pair_wasm_simd128(
            &weight.weights,
            source_row,
            weight.cols,
            primary_input,
            derived_input,
        );
        for lane in 0..8 {
            let output_row = source_row + lane;
            let row_scale = weight.scales[output_row];
            primary_out[row + lane] =
                bias[output_row] + (primary_accumulators[lane] as f32) * primary_scale * row_scale;
            derived_out[row + lane] =
                bias[output_row] + (derived_accumulators[lane] as f32) * derived_scale * row_scale;
        }
        row += 8;
    }

    while row < primary_out.len() {
        let source_row = row_offset + row;
        let weights = weight.row(source_row);
        let primary_acc = dot_i8_i16_wasm_simd128(weights, primary_input);
        let derived_acc = dot_i8_i16_wasm_simd128(weights, derived_input);
        let row_scale = weight.scales[source_row];
        primary_out[row] = bias[source_row] + (primary_acc as f32) * primary_scale * row_scale;
        derived_out[row] = bias[source_row] + (derived_acc as f32) * derived_scale * row_scale;
        row += 1;
    }
}

fn quantize_input_i16(input: &[f32], out: &mut Vec<i16>) -> f32 {
    out.resize(input.len(), 0);
    let mut max_abs = 0.0_f32;
    for value in input {
        max_abs = max_abs.max(value.abs());
    }
    if !max_abs.is_finite() || max_abs <= 0.0 {
        for value in out.iter_mut() {
            *value = 0;
        }
        return 1.0;
    }
    let scale = max_abs / i16::MAX as f32;
    let inv = 1.0 / scale;
    for (dst, src) in out.iter_mut().zip(input.iter().copied()) {
        *dst = libm::roundf(src * inv).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
    }
    scale
}

#[cfg_attr(
    any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    allow(dead_code)
)]
fn dot_i8_i16(weights: &[i8], input: &[i16]) -> i64 {
    debug_assert_eq!(weights.len(), input.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the helper only performs unaligned vector loads inside the
        // checked slice bounds and handles any tail elements with scalar code.
        unsafe { dot_i8_i16_aarch64(weights, input) }
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(target_arch = "aarch64")
    ))]
    {
        // SAFETY: the helper only performs unaligned vector loads inside the
        // checked slice bounds and handles any tail elements with scalar code.
        unsafe { dot_i8_i16_wasm_simd128(weights, input) }
    }
    #[cfg(all(
        not(target_arch = "aarch64"),
        not(all(target_arch = "wasm32", target_feature = "simd128"))
    ))]
    {
        dot_i8_i16_scalar(weights, input)
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn dot_i8_i16_scalar(weights: &[i8], input: &[i16]) -> i64 {
    let mut acc = 0_i64;
    for (w, x) in weights.iter().zip(input.iter()) {
        acc += (*w as i64) * (*x as i64);
    }
    acc
}

#[cfg_attr(
    any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    allow(dead_code)
)]
fn dot_i8_i16_pair_scalar(weights: &[i8], primary: &[i16], derived: &[i16]) -> (i64, i64) {
    debug_assert_eq!(weights.len(), primary.len());
    debug_assert_eq!(weights.len(), derived.len());
    let mut primary_acc = 0_i64;
    let mut derived_acc = 0_i64;
    for ((weight, primary), derived) in weights.iter().zip(primary).zip(derived) {
        primary_acc += (*weight as i64) * (*primary as i64);
        derived_acc += (*weight as i64) * (*derived as i64);
    }
    (primary_acc, derived_acc)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn add_wasm_i32x4_lanes(lanes: core::arch::wasm32::v128, acc: &mut i64) {
    use core::arch::wasm32::i32x4_extract_lane;

    *acc += i32x4_extract_lane::<0>(lanes) as i64;
    *acc += i32x4_extract_lane::<1>(lanes) as i64;
    *acc += i32x4_extract_lane::<2>(lanes) as i64;
    *acc += i32x4_extract_lane::<3>(lanes) as i64;
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn dot_i8_i16_8_rows_wasm_simd128(
    weights: &[i8],
    first_row: usize,
    cols: usize,
    input: &[i16],
) -> [i64; 8] {
    use core::arch::wasm32::{
        i16x8_extend_low_i8x16, i32x4_add, i32x4_dot_i16x8, i32x4_splat, v128_load,
        v128_load64_zero,
    };

    const VECTORS_PER_FLUSH: usize = 128;

    debug_assert_eq!(input.len(), cols);
    debug_assert!((first_row + 8) * cols <= weights.len());

    let row0 = weights.as_ptr().add(first_row * cols);
    let row1 = row0.add(cols);
    let row2 = row1.add(cols);
    let row3 = row2.add(cols);
    let row4 = row3.add(cols);
    let row5 = row4.add(cols);
    let row6 = row5.add(cols);
    let row7 = row6.add(cols);
    let mut lane0 = i32x4_splat(0);
    let mut lane1 = i32x4_splat(0);
    let mut lane2 = i32x4_splat(0);
    let mut lane3 = i32x4_splat(0);
    let mut lane4 = i32x4_splat(0);
    let mut lane5 = i32x4_splat(0);
    let mut lane6 = i32x4_splat(0);
    let mut lane7 = i32x4_splat(0);
    let mut accumulators = [0_i64; 8];
    let mut index = 0_usize;
    let mut vectors = 0_usize;

    while index + 8 <= cols {
        let input_i16 = v128_load(input.as_ptr().add(index).cast());
        let weights0 = i16x8_extend_low_i8x16(v128_load64_zero(row0.add(index).cast::<u64>()));
        let weights1 = i16x8_extend_low_i8x16(v128_load64_zero(row1.add(index).cast::<u64>()));
        let weights2 = i16x8_extend_low_i8x16(v128_load64_zero(row2.add(index).cast::<u64>()));
        let weights3 = i16x8_extend_low_i8x16(v128_load64_zero(row3.add(index).cast::<u64>()));
        let weights4 = i16x8_extend_low_i8x16(v128_load64_zero(row4.add(index).cast::<u64>()));
        let weights5 = i16x8_extend_low_i8x16(v128_load64_zero(row5.add(index).cast::<u64>()));
        let weights6 = i16x8_extend_low_i8x16(v128_load64_zero(row6.add(index).cast::<u64>()));
        let weights7 = i16x8_extend_low_i8x16(v128_load64_zero(row7.add(index).cast::<u64>()));
        lane0 = i32x4_add(lane0, i32x4_dot_i16x8(weights0, input_i16));
        lane1 = i32x4_add(lane1, i32x4_dot_i16x8(weights1, input_i16));
        lane2 = i32x4_add(lane2, i32x4_dot_i16x8(weights2, input_i16));
        lane3 = i32x4_add(lane3, i32x4_dot_i16x8(weights3, input_i16));
        lane4 = i32x4_add(lane4, i32x4_dot_i16x8(weights4, input_i16));
        lane5 = i32x4_add(lane5, i32x4_dot_i16x8(weights5, input_i16));
        lane6 = i32x4_add(lane6, i32x4_dot_i16x8(weights6, input_i16));
        lane7 = i32x4_add(lane7, i32x4_dot_i16x8(weights7, input_i16));
        vectors += 1;
        index += 8;

        if vectors == VECTORS_PER_FLUSH {
            add_wasm_i32x4_lanes(lane0, &mut accumulators[0]);
            add_wasm_i32x4_lanes(lane1, &mut accumulators[1]);
            add_wasm_i32x4_lanes(lane2, &mut accumulators[2]);
            add_wasm_i32x4_lanes(lane3, &mut accumulators[3]);
            add_wasm_i32x4_lanes(lane4, &mut accumulators[4]);
            add_wasm_i32x4_lanes(lane5, &mut accumulators[5]);
            add_wasm_i32x4_lanes(lane6, &mut accumulators[6]);
            add_wasm_i32x4_lanes(lane7, &mut accumulators[7]);
            lane0 = i32x4_splat(0);
            lane1 = i32x4_splat(0);
            lane2 = i32x4_splat(0);
            lane3 = i32x4_splat(0);
            lane4 = i32x4_splat(0);
            lane5 = i32x4_splat(0);
            lane6 = i32x4_splat(0);
            lane7 = i32x4_splat(0);
            vectors = 0;
        }
    }

    add_wasm_i32x4_lanes(lane0, &mut accumulators[0]);
    add_wasm_i32x4_lanes(lane1, &mut accumulators[1]);
    add_wasm_i32x4_lanes(lane2, &mut accumulators[2]);
    add_wasm_i32x4_lanes(lane3, &mut accumulators[3]);
    add_wasm_i32x4_lanes(lane4, &mut accumulators[4]);
    add_wasm_i32x4_lanes(lane5, &mut accumulators[5]);
    add_wasm_i32x4_lanes(lane6, &mut accumulators[6]);
    add_wasm_i32x4_lanes(lane7, &mut accumulators[7]);

    while index < cols {
        let value = *input.get_unchecked(index) as i64;
        accumulators[0] += (*row0.add(index) as i64) * value;
        accumulators[1] += (*row1.add(index) as i64) * value;
        accumulators[2] += (*row2.add(index) as i64) * value;
        accumulators[3] += (*row3.add(index) as i64) * value;
        accumulators[4] += (*row4.add(index) as i64) * value;
        accumulators[5] += (*row5.add(index) as i64) * value;
        accumulators[6] += (*row6.add(index) as i64) * value;
        accumulators[7] += (*row7.add(index) as i64) * value;
        index += 1;
    }
    accumulators
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn dot_i8_i16_8_rows_pair_wasm_simd128(
    weights: &[i8],
    first_row: usize,
    cols: usize,
    primary: &[i16],
    derived: &[i16],
) -> ([i64; 8], [i64; 8]) {
    use core::arch::wasm32::{
        i16x8_extend_low_i8x16, i32x4_add, i32x4_dot_i16x8, i32x4_splat, v128_load,
        v128_load64_zero,
    };

    const VECTORS_PER_FLUSH: usize = 128;

    debug_assert_eq!(primary.len(), cols);
    debug_assert_eq!(derived.len(), cols);
    debug_assert!((first_row + 8) * cols <= weights.len());

    let row0 = weights.as_ptr().add(first_row * cols);
    let row1 = row0.add(cols);
    let row2 = row1.add(cols);
    let row3 = row2.add(cols);
    let row4 = row3.add(cols);
    let row5 = row4.add(cols);
    let row6 = row5.add(cols);
    let row7 = row6.add(cols);
    let mut primary0 = i32x4_splat(0);
    let mut primary1 = i32x4_splat(0);
    let mut primary2 = i32x4_splat(0);
    let mut primary3 = i32x4_splat(0);
    let mut primary4 = i32x4_splat(0);
    let mut primary5 = i32x4_splat(0);
    let mut primary6 = i32x4_splat(0);
    let mut primary7 = i32x4_splat(0);
    let mut derived0 = i32x4_splat(0);
    let mut derived1 = i32x4_splat(0);
    let mut derived2 = i32x4_splat(0);
    let mut derived3 = i32x4_splat(0);
    let mut derived4 = i32x4_splat(0);
    let mut derived5 = i32x4_splat(0);
    let mut derived6 = i32x4_splat(0);
    let mut derived7 = i32x4_splat(0);
    let mut primary_accumulators = [0_i64; 8];
    let mut derived_accumulators = [0_i64; 8];
    let mut index = 0_usize;
    let mut vectors = 0_usize;

    macro_rules! flush {
        () => {{
            add_wasm_i32x4_lanes(primary0, &mut primary_accumulators[0]);
            add_wasm_i32x4_lanes(primary1, &mut primary_accumulators[1]);
            add_wasm_i32x4_lanes(primary2, &mut primary_accumulators[2]);
            add_wasm_i32x4_lanes(primary3, &mut primary_accumulators[3]);
            add_wasm_i32x4_lanes(primary4, &mut primary_accumulators[4]);
            add_wasm_i32x4_lanes(primary5, &mut primary_accumulators[5]);
            add_wasm_i32x4_lanes(primary6, &mut primary_accumulators[6]);
            add_wasm_i32x4_lanes(primary7, &mut primary_accumulators[7]);
            add_wasm_i32x4_lanes(derived0, &mut derived_accumulators[0]);
            add_wasm_i32x4_lanes(derived1, &mut derived_accumulators[1]);
            add_wasm_i32x4_lanes(derived2, &mut derived_accumulators[2]);
            add_wasm_i32x4_lanes(derived3, &mut derived_accumulators[3]);
            add_wasm_i32x4_lanes(derived4, &mut derived_accumulators[4]);
            add_wasm_i32x4_lanes(derived5, &mut derived_accumulators[5]);
            add_wasm_i32x4_lanes(derived6, &mut derived_accumulators[6]);
            add_wasm_i32x4_lanes(derived7, &mut derived_accumulators[7]);
            primary0 = i32x4_splat(0);
            primary1 = i32x4_splat(0);
            primary2 = i32x4_splat(0);
            primary3 = i32x4_splat(0);
            primary4 = i32x4_splat(0);
            primary5 = i32x4_splat(0);
            primary6 = i32x4_splat(0);
            primary7 = i32x4_splat(0);
            derived0 = i32x4_splat(0);
            derived1 = i32x4_splat(0);
            derived2 = i32x4_splat(0);
            derived3 = i32x4_splat(0);
            derived4 = i32x4_splat(0);
            derived5 = i32x4_splat(0);
            derived6 = i32x4_splat(0);
            derived7 = i32x4_splat(0);
            vectors = 0;
        }};
    }

    while index + 8 <= cols {
        let primary_input = v128_load(primary.as_ptr().add(index).cast());
        let derived_input = v128_load(derived.as_ptr().add(index).cast());
        macro_rules! accumulate {
            ($row:expr, $primary:ident, $derived:ident) => {{
                let packed =
                    i16x8_extend_low_i8x16(v128_load64_zero($row.add(index).cast::<u64>()));
                $primary = i32x4_add($primary, i32x4_dot_i16x8(packed, primary_input));
                $derived = i32x4_add($derived, i32x4_dot_i16x8(packed, derived_input));
            }};
        }
        accumulate!(row0, primary0, derived0);
        accumulate!(row1, primary1, derived1);
        accumulate!(row2, primary2, derived2);
        accumulate!(row3, primary3, derived3);
        accumulate!(row4, primary4, derived4);
        accumulate!(row5, primary5, derived5);
        accumulate!(row6, primary6, derived6);
        accumulate!(row7, primary7, derived7);
        vectors += 1;
        index += 8;
        if vectors == VECTORS_PER_FLUSH {
            flush!();
        }
    }
    add_wasm_i32x4_lanes(primary0, &mut primary_accumulators[0]);
    add_wasm_i32x4_lanes(primary1, &mut primary_accumulators[1]);
    add_wasm_i32x4_lanes(primary2, &mut primary_accumulators[2]);
    add_wasm_i32x4_lanes(primary3, &mut primary_accumulators[3]);
    add_wasm_i32x4_lanes(primary4, &mut primary_accumulators[4]);
    add_wasm_i32x4_lanes(primary5, &mut primary_accumulators[5]);
    add_wasm_i32x4_lanes(primary6, &mut primary_accumulators[6]);
    add_wasm_i32x4_lanes(primary7, &mut primary_accumulators[7]);
    add_wasm_i32x4_lanes(derived0, &mut derived_accumulators[0]);
    add_wasm_i32x4_lanes(derived1, &mut derived_accumulators[1]);
    add_wasm_i32x4_lanes(derived2, &mut derived_accumulators[2]);
    add_wasm_i32x4_lanes(derived3, &mut derived_accumulators[3]);
    add_wasm_i32x4_lanes(derived4, &mut derived_accumulators[4]);
    add_wasm_i32x4_lanes(derived5, &mut derived_accumulators[5]);
    add_wasm_i32x4_lanes(derived6, &mut derived_accumulators[6]);
    add_wasm_i32x4_lanes(derived7, &mut derived_accumulators[7]);

    while index < cols {
        let primary_value = *primary.get_unchecked(index) as i64;
        let derived_value = *derived.get_unchecked(index) as i64;
        let rows = [row0, row1, row2, row3, row4, row5, row6, row7];
        for row in 0..8 {
            let weight = *rows[row].add(index) as i64;
            primary_accumulators[row] += weight * primary_value;
            derived_accumulators[row] += weight * derived_value;
        }
        index += 1;
    }
    (primary_accumulators, derived_accumulators)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn dot_i8_i16_wasm_simd128(weights: &[i8], input: &[i16]) -> i64 {
    use core::arch::wasm32::{
        i16x8_extend_low_i8x16, i32x4_add, i32x4_dot_i16x8, i32x4_extract_lane, i32x4_splat,
        v128_load, v128_load64_zero,
    };

    const VECTORS_PER_FLUSH: usize = 128;

    let len = weights.len().min(input.len());
    let mut index = 0_usize;
    let mut vectors = 0_usize;
    let mut lanes = i32x4_splat(0);
    let mut acc = 0_i64;
    while index + 8 <= len {
        let packed_weights = v128_load64_zero(weights.as_ptr().add(index).cast::<u64>());
        let weights_i16 = i16x8_extend_low_i8x16(packed_weights);
        let input_i16 = v128_load(input.as_ptr().add(index).cast());
        lanes = i32x4_add(lanes, i32x4_dot_i16x8(weights_i16, input_i16));
        vectors += 1;
        index += 8;

        // Each lane contains two products per vector. Flushing after 128
        // vectors keeps even the i8/i16 extreme bound inside signed i32.
        if vectors == VECTORS_PER_FLUSH {
            acc += i32x4_extract_lane::<0>(lanes) as i64;
            acc += i32x4_extract_lane::<1>(lanes) as i64;
            acc += i32x4_extract_lane::<2>(lanes) as i64;
            acc += i32x4_extract_lane::<3>(lanes) as i64;
            lanes = i32x4_splat(0);
            vectors = 0;
        }
    }
    acc += i32x4_extract_lane::<0>(lanes) as i64;
    acc += i32x4_extract_lane::<1>(lanes) as i64;
    acc += i32x4_extract_lane::<2>(lanes) as i64;
    acc += i32x4_extract_lane::<3>(lanes) as i64;

    while index < len {
        acc += (*weights.get_unchecked(index) as i64) * (*input.get_unchecked(index) as i64);
        index += 1;
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sum_aarch64_i32x4_pair(
    low: core::arch::aarch64::int32x4_t,
    high: core::arch::aarch64::int32x4_t,
) -> i64 {
    use core::arch::aarch64::vaddvq_s32;

    vaddvq_s32(low) as i64 + vaddvq_s32(high) as i64
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_i16_8_rows_aarch64(
    weights: &[i8],
    first_row: usize,
    cols: usize,
    input: &[i16],
) -> [i64; 8] {
    use core::arch::aarch64::{
        vdupq_n_s32, vget_high_s16, vget_high_s8, vget_low_s16, vget_low_s8, vld1_s8, vld1q_s16,
        vld1q_s8, vmlal_s16, vmovl_s8,
    };

    const VECTORS_PER_FLUSH: usize = 128;

    debug_assert_eq!(input.len(), cols);
    debug_assert!((first_row + 8) * cols <= weights.len());

    let row0 = weights.as_ptr().add(first_row * cols);
    let row1 = row0.add(cols);
    let row2 = row1.add(cols);
    let row3 = row2.add(cols);
    let row4 = row3.add(cols);
    let row5 = row4.add(cols);
    let row6 = row5.add(cols);
    let row7 = row6.add(cols);
    let mut low0 = vdupq_n_s32(0);
    let mut low1 = vdupq_n_s32(0);
    let mut low2 = vdupq_n_s32(0);
    let mut low3 = vdupq_n_s32(0);
    let mut low4 = vdupq_n_s32(0);
    let mut low5 = vdupq_n_s32(0);
    let mut low6 = vdupq_n_s32(0);
    let mut low7 = vdupq_n_s32(0);
    let mut high0 = vdupq_n_s32(0);
    let mut high1 = vdupq_n_s32(0);
    let mut high2 = vdupq_n_s32(0);
    let mut high3 = vdupq_n_s32(0);
    let mut high4 = vdupq_n_s32(0);
    let mut high5 = vdupq_n_s32(0);
    let mut high6 = vdupq_n_s32(0);
    let mut high7 = vdupq_n_s32(0);
    let mut accumulators = [0_i64; 8];
    let mut index = 0_usize;
    let mut vectors = 0_usize;

    macro_rules! flush_accumulators {
        () => {{
            accumulators[0] += sum_aarch64_i32x4_pair(low0, high0);
            accumulators[1] += sum_aarch64_i32x4_pair(low1, high1);
            accumulators[2] += sum_aarch64_i32x4_pair(low2, high2);
            accumulators[3] += sum_aarch64_i32x4_pair(low3, high3);
            accumulators[4] += sum_aarch64_i32x4_pair(low4, high4);
            accumulators[5] += sum_aarch64_i32x4_pair(low5, high5);
            accumulators[6] += sum_aarch64_i32x4_pair(low6, high6);
            accumulators[7] += sum_aarch64_i32x4_pair(low7, high7);
            low0 = vdupq_n_s32(0);
            low1 = vdupq_n_s32(0);
            low2 = vdupq_n_s32(0);
            low3 = vdupq_n_s32(0);
            low4 = vdupq_n_s32(0);
            low5 = vdupq_n_s32(0);
            low6 = vdupq_n_s32(0);
            low7 = vdupq_n_s32(0);
            high0 = vdupq_n_s32(0);
            high1 = vdupq_n_s32(0);
            high2 = vdupq_n_s32(0);
            high3 = vdupq_n_s32(0);
            high4 = vdupq_n_s32(0);
            high5 = vdupq_n_s32(0);
            high6 = vdupq_n_s32(0);
            high7 = vdupq_n_s32(0);
            vectors = 0;
        }};
    }

    while index + 16 <= cols {
        let input0 = vld1q_s16(input.as_ptr().add(index));
        let input1 = vld1q_s16(input.as_ptr().add(index + 8));
        let input0_low = vget_low_s16(input0);
        let input0_high = vget_high_s16(input0);
        let input1_low = vget_low_s16(input1);
        let input1_high = vget_high_s16(input1);

        macro_rules! accumulate_row {
            ($row:expr, $low:ident, $high:ident) => {{
                let packed = vld1q_s8($row.add(index));
                let first = vmovl_s8(vget_low_s8(packed));
                let second = vmovl_s8(vget_high_s8(packed));
                $low = vmlal_s16($low, vget_low_s16(first), input0_low);
                $high = vmlal_s16($high, vget_high_s16(first), input0_high);
                $low = vmlal_s16($low, vget_low_s16(second), input1_low);
                $high = vmlal_s16($high, vget_high_s16(second), input1_high);
            }};
        }

        accumulate_row!(row0, low0, high0);
        accumulate_row!(row1, low1, high1);
        accumulate_row!(row2, low2, high2);
        accumulate_row!(row3, low3, high3);
        accumulate_row!(row4, low4, high4);
        accumulate_row!(row5, low5, high5);
        accumulate_row!(row6, low6, high6);
        accumulate_row!(row7, low7, high7);

        vectors += 2;
        index += 16;
        if vectors == VECTORS_PER_FLUSH {
            flush_accumulators!();
        }
    }

    if index + 8 <= cols {
        let input_i16 = vld1q_s16(input.as_ptr().add(index));
        let input_low = vget_low_s16(input_i16);
        let input_high = vget_high_s16(input_i16);

        macro_rules! accumulate_half_row {
            ($row:expr, $low:ident, $high:ident) => {{
                let packed = vmovl_s8(vld1_s8($row.add(index)));
                $low = vmlal_s16($low, vget_low_s16(packed), input_low);
                $high = vmlal_s16($high, vget_high_s16(packed), input_high);
            }};
        }

        accumulate_half_row!(row0, low0, high0);
        accumulate_half_row!(row1, low1, high1);
        accumulate_half_row!(row2, low2, high2);
        accumulate_half_row!(row3, low3, high3);
        accumulate_half_row!(row4, low4, high4);
        accumulate_half_row!(row5, low5, high5);
        accumulate_half_row!(row6, low6, high6);
        accumulate_half_row!(row7, low7, high7);

        index += 8;
    }

    accumulators[0] += sum_aarch64_i32x4_pair(low0, high0);
    accumulators[1] += sum_aarch64_i32x4_pair(low1, high1);
    accumulators[2] += sum_aarch64_i32x4_pair(low2, high2);
    accumulators[3] += sum_aarch64_i32x4_pair(low3, high3);
    accumulators[4] += sum_aarch64_i32x4_pair(low4, high4);
    accumulators[5] += sum_aarch64_i32x4_pair(low5, high5);
    accumulators[6] += sum_aarch64_i32x4_pair(low6, high6);
    accumulators[7] += sum_aarch64_i32x4_pair(low7, high7);

    while index < cols {
        let value = *input.get_unchecked(index) as i64;
        accumulators[0] += (*row0.add(index) as i64) * value;
        accumulators[1] += (*row1.add(index) as i64) * value;
        accumulators[2] += (*row2.add(index) as i64) * value;
        accumulators[3] += (*row3.add(index) as i64) * value;
        accumulators[4] += (*row4.add(index) as i64) * value;
        accumulators[5] += (*row5.add(index) as i64) * value;
        accumulators[6] += (*row6.add(index) as i64) * value;
        accumulators[7] += (*row7.add(index) as i64) * value;
        index += 1;
    }
    accumulators
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn dotprod_accumulate_aarch64(
    mut accumulator: core::arch::aarch64::int32x4_t,
    weights: core::arch::aarch64::int8x16_t,
    input: core::arch::aarch64::int8x16_t,
) -> core::arch::aarch64::int32x4_t {
    use core::arch::asm;

    asm!(
        "sdot {accumulator:v}.4s, {weights:v}.16b, {input:v}.16b",
        accumulator = inout(vreg) accumulator,
        weights = in(vreg) weights,
        input = in(vreg) input,
        options(pure, nomem, nostack, preserves_flags)
    );
    accumulator
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_i16_8_rows_dotprod_packed_aarch64(
    weights: &[i8],
    row_sums: &[i32],
    first_row: usize,
    cols: usize,
    input_low: &[i8],
    input_high: &[i8],
) -> [i64; 8] {
    use core::arch::aarch64::{vcombine_s8, vdup_n_s8, vdupq_n_s32, vld1_s8, vld1q_s8};

    debug_assert_eq!(input_low.len(), cols);
    debug_assert_eq!(input_high.len(), cols);
    debug_assert!((first_row + 8) * cols <= weights.len());
    debug_assert!(first_row + 8 <= row_sums.len());

    let row0 = weights.as_ptr().add(first_row * cols);
    let row1 = row0.add(cols);
    let row2 = row1.add(cols);
    let row3 = row2.add(cols);
    let row4 = row3.add(cols);
    let row5 = row4.add(cols);
    let row6 = row5.add(cols);
    let row7 = row6.add(cols);
    let mut low0 = vdupq_n_s32(0);
    let mut low1 = vdupq_n_s32(0);
    let mut low2 = vdupq_n_s32(0);
    let mut low3 = vdupq_n_s32(0);
    let mut low4 = vdupq_n_s32(0);
    let mut low5 = vdupq_n_s32(0);
    let mut low6 = vdupq_n_s32(0);
    let mut low7 = vdupq_n_s32(0);
    let mut high0 = vdupq_n_s32(0);
    let mut high1 = vdupq_n_s32(0);
    let mut high2 = vdupq_n_s32(0);
    let mut high3 = vdupq_n_s32(0);
    let mut high4 = vdupq_n_s32(0);
    let mut high5 = vdupq_n_s32(0);
    let mut high6 = vdupq_n_s32(0);
    let mut high7 = vdupq_n_s32(0);
    let zero_i8x8 = vdup_n_s8(0);
    let mut index = 0_usize;

    macro_rules! accumulate_row_16 {
        ($row:expr, $input_low:expr, $input_high:expr, $low:ident, $high:ident) => {{
            let packed = vld1q_s8($row.add(index));
            $low = dotprod_accumulate_aarch64($low, packed, $input_low);
            $high = dotprod_accumulate_aarch64($high, packed, $input_high);
        }};
    }

    while index + 16 <= cols {
        let input_low = vld1q_s8(input_low.as_ptr().add(index));
        let input_high = vld1q_s8(input_high.as_ptr().add(index));

        accumulate_row_16!(row0, input_low, input_high, low0, high0);
        accumulate_row_16!(row1, input_low, input_high, low1, high1);
        accumulate_row_16!(row2, input_low, input_high, low2, high2);
        accumulate_row_16!(row3, input_low, input_high, low3, high3);
        accumulate_row_16!(row4, input_low, input_high, low4, high4);
        accumulate_row_16!(row5, input_low, input_high, low5, high5);
        accumulate_row_16!(row6, input_low, input_high, low6, high6);
        accumulate_row_16!(row7, input_low, input_high, low7, high7);
        index += 16;
    }

    if index + 8 <= cols {
        let input_low = vcombine_s8(vld1_s8(input_low.as_ptr().add(index)), zero_i8x8);
        let input_high = vcombine_s8(vld1_s8(input_high.as_ptr().add(index)), zero_i8x8);

        macro_rules! accumulate_row_8 {
            ($row:expr, $low:ident, $high:ident) => {{
                let packed = vcombine_s8(vld1_s8($row.add(index)), zero_i8x8);
                $low = dotprod_accumulate_aarch64($low, packed, input_low);
                $high = dotprod_accumulate_aarch64($high, packed, input_high);
            }};
        }

        accumulate_row_8!(row0, low0, high0);
        accumulate_row_8!(row1, low1, high1);
        accumulate_row_8!(row2, low2, high2);
        accumulate_row_8!(row3, low3, high3);
        accumulate_row_8!(row4, low4, high4);
        accumulate_row_8!(row5, low5, high5);
        accumulate_row_8!(row6, low6, high6);
        accumulate_row_8!(row7, low7, high7);
        index += 8;
    }

    let vector_end = index;
    let mut tail_weight_sums = [0_i32; 8];
    let mut accumulators = [0_i64; 8];
    while index < cols {
        let value = *input_low.get_unchecked(index) as i64
            + 128
            + 256 * *input_high.get_unchecked(index) as i64;
        let weights = [
            *row0.add(index),
            *row1.add(index),
            *row2.add(index),
            *row3.add(index),
            *row4.add(index),
            *row5.add(index),
            *row6.add(index),
            *row7.add(index),
        ];
        for row in 0..8 {
            tail_weight_sums[row] += weights[row] as i32;
            accumulators[row] += weights[row] as i64 * value;
        }
        index += 1;
    }

    debug_assert_eq!(vector_end, cols - (cols % 8));
    let low = [low0, low1, low2, low3, low4, low5, low6, low7];
    let high = [high0, high1, high2, high3, high4, high5, high6, high7];
    for row in 0..8 {
        let vector_weight_sum = row_sums[first_row + row] - tail_weight_sums[row];
        accumulators[row] += sum_aarch64_i32x4_pair(low[row], high[row])
            + 255 * core::arch::aarch64::vaddvq_s32(high[row]) as i64
            + 128 * vector_weight_sum as i64;
    }
    accumulators
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_i16_4_rows_pair_dotprod_packed_aarch64(
    weights: &[i8],
    row_sums: &[i32],
    first_row: usize,
    cols: usize,
    primary_low: &[i8],
    primary_high: &[i8],
    derived_low: &[i8],
    derived_high: &[i8],
) -> ([i64; 4], [i64; 4]) {
    use core::arch::aarch64::{vcombine_s8, vdup_n_s8, vdupq_n_s32, vld1_s8, vld1q_s8};

    debug_assert_eq!(primary_low.len(), cols);
    debug_assert_eq!(primary_high.len(), cols);
    debug_assert_eq!(derived_low.len(), cols);
    debug_assert_eq!(derived_high.len(), cols);
    debug_assert!((first_row + 4) * cols <= weights.len());
    debug_assert!(first_row + 4 <= row_sums.len());

    let row0 = weights.as_ptr().add(first_row * cols);
    let row1 = row0.add(cols);
    let row2 = row1.add(cols);
    let row3 = row2.add(cols);
    let mut primary_low_acc = [vdupq_n_s32(0); 4];
    let mut primary_high_acc = [vdupq_n_s32(0); 4];
    let mut derived_low_acc = [vdupq_n_s32(0); 4];
    let mut derived_high_acc = [vdupq_n_s32(0); 4];
    let zero_i8x8 = vdup_n_s8(0);
    let mut index = 0_usize;

    macro_rules! accumulate_row {
        ($lane:expr, $row:expr, $primary_low_input:expr, $primary_high_input:expr, $derived_low_input:expr, $derived_high_input:expr) => {{
            let packed = vld1q_s8($row.add(index));
            primary_low_acc[$lane] =
                dotprod_accumulate_aarch64(primary_low_acc[$lane], packed, $primary_low_input);
            primary_high_acc[$lane] =
                dotprod_accumulate_aarch64(primary_high_acc[$lane], packed, $primary_high_input);
            derived_low_acc[$lane] =
                dotprod_accumulate_aarch64(derived_low_acc[$lane], packed, $derived_low_input);
            derived_high_acc[$lane] =
                dotprod_accumulate_aarch64(derived_high_acc[$lane], packed, $derived_high_input);
        }};
    }

    while index + 16 <= cols {
        let primary_low_input = vld1q_s8(primary_low.as_ptr().add(index));
        let primary_high_input = vld1q_s8(primary_high.as_ptr().add(index));
        let derived_low_input = vld1q_s8(derived_low.as_ptr().add(index));
        let derived_high_input = vld1q_s8(derived_high.as_ptr().add(index));
        accumulate_row!(
            0,
            row0,
            primary_low_input,
            primary_high_input,
            derived_low_input,
            derived_high_input
        );
        accumulate_row!(
            1,
            row1,
            primary_low_input,
            primary_high_input,
            derived_low_input,
            derived_high_input
        );
        accumulate_row!(
            2,
            row2,
            primary_low_input,
            primary_high_input,
            derived_low_input,
            derived_high_input
        );
        accumulate_row!(
            3,
            row3,
            primary_low_input,
            primary_high_input,
            derived_low_input,
            derived_high_input
        );
        index += 16;
    }

    if index + 8 <= cols {
        let primary_low_input = vcombine_s8(vld1_s8(primary_low.as_ptr().add(index)), zero_i8x8);
        let primary_high_input = vcombine_s8(vld1_s8(primary_high.as_ptr().add(index)), zero_i8x8);
        let derived_low_input = vcombine_s8(vld1_s8(derived_low.as_ptr().add(index)), zero_i8x8);
        let derived_high_input = vcombine_s8(vld1_s8(derived_high.as_ptr().add(index)), zero_i8x8);

        macro_rules! accumulate_half_row {
            ($lane:expr, $row:expr) => {{
                let packed = vcombine_s8(vld1_s8($row.add(index)), zero_i8x8);
                primary_low_acc[$lane] =
                    dotprod_accumulate_aarch64(primary_low_acc[$lane], packed, primary_low_input);
                primary_high_acc[$lane] =
                    dotprod_accumulate_aarch64(primary_high_acc[$lane], packed, primary_high_input);
                derived_low_acc[$lane] =
                    dotprod_accumulate_aarch64(derived_low_acc[$lane], packed, derived_low_input);
                derived_high_acc[$lane] =
                    dotprod_accumulate_aarch64(derived_high_acc[$lane], packed, derived_high_input);
            }};
        }
        accumulate_half_row!(0, row0);
        accumulate_half_row!(1, row1);
        accumulate_half_row!(2, row2);
        accumulate_half_row!(3, row3);
        index += 8;
    }

    let vector_end = index;
    let rows = [row0, row1, row2, row3];
    let mut tail_weight_sums = [0_i32; 4];
    let mut primary_accumulators = [0_i64; 4];
    let mut derived_accumulators = [0_i64; 4];
    while index < cols {
        let primary_value = *primary_low.get_unchecked(index) as i64
            + 128
            + 256 * *primary_high.get_unchecked(index) as i64;
        let derived_value = *derived_low.get_unchecked(index) as i64
            + 128
            + 256 * *derived_high.get_unchecked(index) as i64;
        for row in 0..4 {
            let weight = *rows[row].add(index);
            tail_weight_sums[row] += weight as i32;
            primary_accumulators[row] += weight as i64 * primary_value;
            derived_accumulators[row] += weight as i64 * derived_value;
        }
        index += 1;
    }

    debug_assert_eq!(vector_end, cols - (cols % 8));
    for row in 0..4 {
        let vector_weight_sum = row_sums[first_row + row] - tail_weight_sums[row];
        primary_accumulators[row] +=
            sum_aarch64_i32x4_pair(primary_low_acc[row], primary_high_acc[row])
                + 255 * core::arch::aarch64::vaddvq_s32(primary_high_acc[row]) as i64
                + 128 * vector_weight_sum as i64;
        derived_accumulators[row] +=
            sum_aarch64_i32x4_pair(derived_low_acc[row], derived_high_acc[row])
                + 255 * core::arch::aarch64::vaddvq_s32(derived_high_acc[row]) as i64
                + 128 * vector_weight_sum as i64;
    }
    (primary_accumulators, derived_accumulators)
}

#[cfg(all(target_arch = "aarch64", test))]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_i16_8_rows_dotprod_aarch64(
    weights: &[i8],
    row_sums: &[i32],
    first_row: usize,
    cols: usize,
    input: &[i16],
) -> [i64; 8] {
    let mut scratch = QuantizedInputScratch {
        values: input.to_vec(),
        ..QuantizedInputScratch::default()
    };
    scratch.prepare_dotprod();
    dot_i8_i16_8_rows_dotprod_packed_aarch64(
        weights,
        row_sums,
        first_row,
        cols,
        &scratch.dotprod_low,
        &scratch.dotprod_high,
    )
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_i16_aarch64(weights: &[i8], input: &[i16]) -> i64 {
    use core::arch::aarch64::{
        vaddvq_s32, vget_high_s16, vget_low_s16, vld1_s8, vld1q_s16, vmovl_s8, vmull_s16,
    };

    let len = weights.len().min(input.len());
    let mut index = 0usize;
    let mut acc = 0_i64;
    while index + 8 <= len {
        let w8 = vld1_s8(weights.as_ptr().add(index));
        let w16 = vmovl_s8(w8);
        let x16 = vld1q_s16(input.as_ptr().add(index));
        let lo = vmull_s16(vget_low_s16(w16), vget_low_s16(x16));
        let hi = vmull_s16(vget_high_s16(w16), vget_high_s16(x16));
        acc += vaddvq_s32(lo) as i64;
        acc += vaddvq_s32(hi) as i64;
        index += 8;
    }
    while index < len {
        acc += (*weights.get_unchecked(index) as i64) * (*input.get_unchecked(index) as i64);
        index += 1;
    }
    acc
}

fn layer_norm_into(input: &[f32], weight: &[f32], bias: &[f32], out: &mut Vec<f32>) {
    let dim = input.len();
    out.resize(dim, 0.0);
    let mut mean = 0.0_f64;
    for value in input {
        mean += *value as f64;
    }
    mean /= dim as f64;

    let mut var = 0.0_f64;
    for value in input {
        let delta = *value as f64 - mean;
        var += delta * delta;
    }
    var /= dim as f64;
    let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();

    for i in 0..dim {
        let normalized = (input[i] as f64 - mean) * inv_std;
        out[i] = (normalized * weight[i] as f64 + bias[i] as f64) as f32;
    }
}

fn attention_into(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    len: usize,
    heads: usize,
    scale: f64,
    out: &mut Vec<f32>,
    scores: &mut Vec<f64>,
) -> Result<()> {
    let dim = query.len();
    if !dim.is_multiple_of(heads) {
        bail!("attention dim {dim} is not divisible by heads {heads}");
    }
    if keys.len() != len * dim || values.len() != len * dim {
        bail!("attention cache shape mismatch");
    }
    let head_dim = dim / heads;
    out.clear();
    out.resize(dim, 0.0);
    scores.resize(len, 0.0);

    for head in 0..heads {
        let head_base = head * head_dim;
        let mut max_score = f64::NEG_INFINITY;
        for (t, output_score) in scores.iter_mut().enumerate().take(len) {
            let base = t * dim + head_base;
            let mut dot = 0.0_f64;
            for d in 0..head_dim {
                dot += (query[head_base + d] as f64) * (keys[base + d] as f64);
            }
            let score = dot * scale;
            *output_score = score;
            max_score = max_score.max(score);
        }

        let mut denom = 0.0_f64;
        for score in scores.iter_mut().take(len) {
            let value = libm::exp(*score - max_score);
            *score = value;
            denom += value;
        }
        if !denom.is_finite() || denom <= 0.0 {
            let uniform = 1.0 / len as f64;
            for t in 0..len {
                let base = t * dim + head_base;
                for d in 0..head_dim {
                    out[head_base + d] += (uniform * values[base + d] as f64) as f32;
                }
            }
            continue;
        }

        for (t, score) in scores.iter().copied().enumerate().take(len) {
            let prob = score / denom;
            let base = t * dim + head_base;
            for d in 0..head_dim {
                out[head_base + d] += (prob * values[base + d] as f64) as f32;
            }
        }
    }
    Ok(())
}

fn gelu(value: f64) -> f64 {
    0.5 * value * (1.0 + libm::erf(value / std::f64::consts::SQRT_2))
}

struct WeightReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WeightReader<'a> {
    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("quantized LM weight offset overflow"))?;
        let bytes = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| anyhow::anyhow!("quantized LM weight file ended early"))?;
        self.pos = end;
        Ok(bytes)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_le_bytes(bytes.try_into().expect("slice length")))
    }

    fn read_f32_vec(&mut self, len: usize) -> Result<Vec<f32>> {
        let bytes = self.read_bytes(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().expect("slice length")));
        }
        Ok(out)
    }

    fn read_quantized_linear(&mut self, rows: usize, cols: usize) -> Result<QuantizedLinear> {
        let scales = self.read_f32_vec(rows)?;
        let bytes = self.read_bytes(rows * cols)?;
        let weights: Vec<i8> = bytes.iter().map(|value| *value as i8).collect();
        #[cfg(target_arch = "aarch64")]
        let row_sums = weights
            .chunks_exact(cols)
            .map(|row| row.iter().map(|value| *value as i32).sum())
            .collect();
        Ok(QuantizedLinear {
            rows,
            cols,
            scales,
            weights,
            residual: None,
            #[cfg(target_arch = "aarch64")]
            row_sums,
            #[cfg(target_arch = "aarch64")]
            use_dotprod: aarch64_dotprod_enabled(),
        })
    }

    fn read_i16_vec(&mut self, len: usize) -> Result<Vec<i16>> {
        let bytes = self.read_bytes(len * 2)?;
        Ok(bytes
            .chunks_exact(2)
            .map(|chunk| i16::from_le_bytes(chunk.try_into().expect("slice length")))
            .collect())
    }

    /// Reads the residual plane of `linear` and attaches it.
    fn read_residual_plane(&mut self, linear: &mut QuantizedLinear) -> Result<()> {
        let bytes = self.read_bytes(linear.rows * linear.cols)?;
        let weights: Vec<i8> = bytes.iter().map(|value| *value as i8).collect();
        if weights.contains(&i8::MIN) {
            bail!("LM extension residual weights must lie in -127..=127");
        }
        #[cfg(target_arch = "aarch64")]
        let row_sums = weights
            .chunks_exact(linear.cols)
            .map(|row| row.iter().map(|value| *value as i32).sum())
            .collect();
        let step = 1.0 / (1_u32 << RESIDUAL_SHIFT) as f32;
        linear.residual = Some(ResidualPlane {
            weights,
            scales: linear.scales.iter().map(|scale| scale * step).collect(),
            #[cfg(target_arch = "aarch64")]
            row_sums,
        });
        Ok(())
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
}

#[cfg(target_arch = "aarch64")]
fn aarch64_dotprod_enabled() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
        && std::env::var_os("BITNEEDLE_LM_DISABLE_DOTPROD").is_none()
}

#[cfg(target_arch = "x86_64")]
fn x86_64_avx2_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2")
            && std::env::var_os("BITNEEDLE_LM_DISABLE_AVX2").is_none()
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add_avx2_i32x8_lanes(lanes: core::arch::x86_64::__m256i, acc: &mut i64) {
    use core::arch::x86_64::_mm256_storeu_si256;

    let mut tmp = [0_i32; 8];
    _mm256_storeu_si256(tmp.as_mut_ptr().cast(), lanes);
    for value in tmp {
        *acc += value as i64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i16_avx2(weights: &[i8], input: &[i16]) -> i64 {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_setzero_si256, _mm_loadu_si128,
    };

    const VECTORS_PER_FLUSH: usize = 128;

    let len = weights.len().min(input.len());
    let mut index = 0_usize;
    let mut vectors = 0_usize;
    let mut lanes = _mm256_setzero_si256();
    let mut acc = 0_i64;
    while index + 16 <= len {
        let w8 = _mm_loadu_si128(weights.as_ptr().add(index).cast());
        let w16 = _mm256_cvtepi8_epi16(w8);
        let x16 = _mm256_loadu_si256(input.as_ptr().add(index).cast());
        lanes = _mm256_add_epi32(lanes, _mm256_madd_epi16(w16, x16));
        vectors += 1;
        index += 16;
        if vectors == VECTORS_PER_FLUSH {
            add_avx2_i32x8_lanes(lanes, &mut acc);
            lanes = _mm256_setzero_si256();
            vectors = 0;
        }
    }
    add_avx2_i32x8_lanes(lanes, &mut acc);
    while index < len {
        acc += (*weights.get_unchecked(index) as i64) * (*input.get_unchecked(index) as i64);
        index += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i16_8_rows_avx2(
    weights: &[i8],
    first_row: usize,
    cols: usize,
    input: &[i16],
) -> [i64; 8] {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_setzero_si256, _mm_loadu_si128,
    };

    const VECTORS_PER_FLUSH: usize = 128;

    debug_assert_eq!(input.len(), cols);
    debug_assert!((first_row + 8) * cols <= weights.len());

    let row0 = weights.as_ptr().add(first_row * cols);
    let row1 = row0.add(cols);
    let row2 = row1.add(cols);
    let row3 = row2.add(cols);
    let row4 = row3.add(cols);
    let row5 = row4.add(cols);
    let row6 = row5.add(cols);
    let row7 = row6.add(cols);

    let mut lane0 = _mm256_setzero_si256();
    let mut lane1 = _mm256_setzero_si256();
    let mut lane2 = _mm256_setzero_si256();
    let mut lane3 = _mm256_setzero_si256();
    let mut lane4 = _mm256_setzero_si256();
    let mut lane5 = _mm256_setzero_si256();
    let mut lane6 = _mm256_setzero_si256();
    let mut lane7 = _mm256_setzero_si256();
    let mut accumulators = [0_i64; 8];
    let mut index = 0_usize;
    let mut vectors = 0_usize;

    while index + 16 <= cols {
        let x16 = _mm256_loadu_si256(input.as_ptr().add(index).cast());
        macro_rules! acc_row {
            ($row:expr, $lane:ident) => {{
                let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128($row.add(index).cast()));
                $lane = _mm256_add_epi32($lane, _mm256_madd_epi16(w16, x16));
            }};
        }
        acc_row!(row0, lane0);
        acc_row!(row1, lane1);
        acc_row!(row2, lane2);
        acc_row!(row3, lane3);
        acc_row!(row4, lane4);
        acc_row!(row5, lane5);
        acc_row!(row6, lane6);
        acc_row!(row7, lane7);
        vectors += 1;
        index += 16;
        if vectors == VECTORS_PER_FLUSH {
            add_avx2_i32x8_lanes(lane0, &mut accumulators[0]);
            add_avx2_i32x8_lanes(lane1, &mut accumulators[1]);
            add_avx2_i32x8_lanes(lane2, &mut accumulators[2]);
            add_avx2_i32x8_lanes(lane3, &mut accumulators[3]);
            add_avx2_i32x8_lanes(lane4, &mut accumulators[4]);
            add_avx2_i32x8_lanes(lane5, &mut accumulators[5]);
            add_avx2_i32x8_lanes(lane6, &mut accumulators[6]);
            add_avx2_i32x8_lanes(lane7, &mut accumulators[7]);
            lane0 = _mm256_setzero_si256();
            lane1 = _mm256_setzero_si256();
            lane2 = _mm256_setzero_si256();
            lane3 = _mm256_setzero_si256();
            lane4 = _mm256_setzero_si256();
            lane5 = _mm256_setzero_si256();
            lane6 = _mm256_setzero_si256();
            lane7 = _mm256_setzero_si256();
            vectors = 0;
        }
    }

    add_avx2_i32x8_lanes(lane0, &mut accumulators[0]);
    add_avx2_i32x8_lanes(lane1, &mut accumulators[1]);
    add_avx2_i32x8_lanes(lane2, &mut accumulators[2]);
    add_avx2_i32x8_lanes(lane3, &mut accumulators[3]);
    add_avx2_i32x8_lanes(lane4, &mut accumulators[4]);
    add_avx2_i32x8_lanes(lane5, &mut accumulators[5]);
    add_avx2_i32x8_lanes(lane6, &mut accumulators[6]);
    add_avx2_i32x8_lanes(lane7, &mut accumulators[7]);

    while index < cols {
        let value = *input.get_unchecked(index) as i64;
        accumulators[0] += (*row0.add(index) as i64) * value;
        accumulators[1] += (*row1.add(index) as i64) * value;
        accumulators[2] += (*row2.add(index) as i64) * value;
        accumulators[3] += (*row3.add(index) as i64) * value;
        accumulators[4] += (*row4.add(index) as i64) * value;
        accumulators[5] += (*row5.add(index) as i64) * value;
        accumulators[6] += (*row6.add(index) as i64) * value;
        accumulators[7] += (*row7.add(index) as i64) * value;
        index += 1;
    }
    accumulators
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantized_linear_part_avx2(
    input_q: &[i16],
    input_scale: f32,
    weight: &QuantizedLinear,
    bias: &[f32],
    row_offset: usize,
    out: &mut [f32],
) {
    let mut row = 0_usize;
    while row + 8 <= out.len() {
        let source_row = row_offset + row;
        let accumulators = dot_i8_i16_8_rows_avx2(&weight.weights, source_row, weight.cols, input_q);
        for lane in 0..8 {
            let output_row = source_row + lane;
            out[row + lane] = bias[output_row]
                + (accumulators[lane] as f32) * input_scale * weight.scales[output_row];
        }
        row += 8;
    }
    while row < out.len() {
        let source_row = row_offset + row;
        let acc = dot_i8_i16_avx2(weight.row(source_row), input_q);
        out[row] = bias[source_row] + (acc as f32) * input_scale * weight.scales[source_row];
        row += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn quantized_linear_part_pair_avx2(
    primary_input: &[i16],
    primary_scale: f32,
    derived_input: &[i16],
    derived_scale: f32,
    weight: &QuantizedLinear,
    bias: &[f32],
    row_offset: usize,
    primary_out: &mut [f32],
    derived_out: &mut [f32],
) {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_setzero_si256, _mm_loadu_si128,
    };

    const VECTORS_PER_FLUSH: usize = 128;

    let cols = weight.cols;
    let mut row = 0_usize;
    while row + 4 <= primary_out.len() {
        let source_row = row_offset + row;
        let row0 = weight.weights.as_ptr().add(source_row * cols);
        let row1 = row0.add(cols);
        let row2 = row1.add(cols);
        let row3 = row2.add(cols);

        let mut p = [_mm256_setzero_si256(); 4];
        let mut d = [_mm256_setzero_si256(); 4];
        let mut p_acc = [0_i64; 4];
        let mut d_acc = [0_i64; 4];
        let mut index = 0_usize;
        let mut vectors = 0_usize;

        while index + 16 <= cols {
            let px = _mm256_loadu_si256(primary_input.as_ptr().add(index).cast());
            let dx = _mm256_loadu_si256(derived_input.as_ptr().add(index).cast());
            let rows = [row0, row1, row2, row3];
            for lane in 0..4 {
                let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[lane].add(index).cast()));
                p[lane] = _mm256_add_epi32(p[lane], _mm256_madd_epi16(w16, px));
                d[lane] = _mm256_add_epi32(d[lane], _mm256_madd_epi16(w16, dx));
            }
            vectors += 1;
            index += 16;
            if vectors == VECTORS_PER_FLUSH {
                for lane in 0..4 {
                    add_avx2_i32x8_lanes(p[lane], &mut p_acc[lane]);
                    add_avx2_i32x8_lanes(d[lane], &mut d_acc[lane]);
                    p[lane] = _mm256_setzero_si256();
                    d[lane] = _mm256_setzero_si256();
                }
                vectors = 0;
            }
        }
        for lane in 0..4 {
            add_avx2_i32x8_lanes(p[lane], &mut p_acc[lane]);
            add_avx2_i32x8_lanes(d[lane], &mut d_acc[lane]);
        }
        let rows = [row0, row1, row2, row3];
        while index < cols {
            let pv = *primary_input.get_unchecked(index) as i64;
            let dv = *derived_input.get_unchecked(index) as i64;
            for lane in 0..4 {
                let w = *rows[lane].add(index) as i64;
                p_acc[lane] += w * pv;
                d_acc[lane] += w * dv;
            }
            index += 1;
        }
        for lane in 0..4 {
            let output_row = source_row + lane;
            let row_scale = weight.scales[output_row];
            primary_out[row + lane] =
                bias[output_row] + (p_acc[lane] as f32) * primary_scale * row_scale;
            derived_out[row + lane] =
                bias[output_row] + (d_acc[lane] as f32) * derived_scale * row_scale;
        }
        row += 4;
    }
    while row < primary_out.len() {
        let source_row = row_offset + row;
        let weights = weight.row(source_row);
        let p_acc = dot_i8_i16_avx2(weights, primary_input);
        let d_acc = dot_i8_i16_avx2(weights, derived_input);
        let row_scale = weight.scales[source_row];
        primary_out[row] = bias[source_row] + (p_acc as f32) * primary_scale * row_scale;
        derived_out[row] = bias[source_row] + (d_acc as f32) * derived_scale * row_scale;
        row += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIST_BUNDLES: &str = "dist/wasm-fixed-bundles/bundles";

    /// The q8 file and extension of a committed bundle, or `None` when the
    /// bundle has no extension on disk.
    fn dist_lm_files(profile: &str) -> Option<(Vec<u8>, Vec<u8>)> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(DIST_BUNDLES)
            .join(format!("encodec_48khz_{profile}_1333ms"));
        let base = std::fs::read(dir.join("lm_weights_q8.bin")).ok()?;
        let extension = std::fs::read(dir.join("lm_extension_acv5.bin")).ok()?;
        Some((base, extension))
    }

    fn test_values(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// A linear layer with a residual plane must equal one product with the
    /// wide integer weights `16 * q8 + residual`, for full eight-row tiles,
    /// row tails, column tails and extreme values alike.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn eight_row_x86_64_avx2_dot_matches_scalar_for_extreme_and_tail_lengths() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x4f1b_bcd3_92a7_11e9_u64;
        for cols in [1_usize, 7, 15, 16, 17, 31, 64, 200, 800, 2065] {
            let mut weights = Vec::with_capacity(8 * cols);
            let mut input = Vec::with_capacity(cols);
            for col in 0..cols {
                let x = match col % 19 {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    _ => (test_values(&mut seed) >> 48) as i16,
                };
                input.push(x);
            }
            for row in 0..8 {
                for col in 0..cols {
                    let w = match (row * 13 + col) % 23 {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        _ => (test_values(&mut seed) >> 56) as i8,
                    };
                    weights.push(w);
                }
            }
            let avx2 = unsafe { dot_i8_i16_8_rows_avx2(&weights, 0, cols, &input) };
            for row in 0..8 {
                let slice = &weights[row * cols..(row + 1) * cols];
                let expected = dot_i8_i16_scalar(slice, &input);
                assert_eq!(avx2[row], expected, "8-row AVX2 mismatch cols={cols} row={row}");
                let single = unsafe { dot_i8_i16_avx2(slice, &input) };
                assert_eq!(single, expected, "1-row AVX2 mismatch cols={cols} row={row}");
            }
        }
    }

    #[test]
    fn residual_plane_equals_one_product_with_the_wide_integer_weights() -> Result<()> {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for (rows, cols) in [(1, 1), (8, 8), (13, 25), (19, 200), (24, 801)] {
            let mut bytes = Vec::new();
            let scales: Vec<f32> = (0..rows)
                .map(|row| 0.0007 + row as f32 * 0.000_031)
                .collect();
            for scale in &scales {
                bytes.extend_from_slice(&scale.to_le_bytes());
            }
            let coarse: Vec<i8> = (0..rows * cols)
                .map(|index| match index % 97 {
                    0 => 127,
                    1 => -127,
                    _ => ((test_values(&mut seed) % 255) as i16 - 127) as i8,
                })
                .collect();
            bytes.extend(coarse.iter().map(|value| *value as u8));
            let fine: Vec<i8> = (0..rows * cols)
                .map(|index| match index % 89 {
                    0 => 127,
                    1 => -127,
                    _ => (test_values(&mut seed) % 17) as i8 - 8,
                })
                .collect();
            bytes.extend(fine.iter().map(|value| *value as u8));
            let mut reader = WeightReader {
                bytes: &bytes,
                pos: 0,
            };
            let mut linear = reader.read_quantized_linear(rows, cols)?;
            reader.read_residual_plane(&mut linear)?;
            assert_eq!(reader.remaining(), 0);

            let input: Vec<f32> = (0..cols)
                .map(|index| match index % 53 {
                    0 => 4.0,
                    1 => -4.0,
                    _ => (test_values(&mut seed) >> 40) as f32 / (1_u64 << 24) as f32 * 8.0 - 4.0,
                })
                .collect();
            let bias: Vec<f32> = (0..rows).map(|row| row as f32 * 0.125 - 1.0).collect();
            let mut input_q = QuantizedInputScratch::default();
            let input_scale = input_q.quantize(&input);

            // Whole matrix, then a part that starts mid-tile.
            for (row_offset, out_dim) in [(0, rows), (rows / 3, rows - rows / 3)] {
                let mut actual = Vec::new();
                quantized_linear_part_with_input(
                    &mut input_q,
                    input_scale,
                    &linear,
                    &bias,
                    row_offset,
                    out_dim,
                    &mut actual,
                );
                for (row, value) in actual.iter().enumerate() {
                    let source_row = row_offset + row;
                    let accumulator: i64 = (0..cols)
                        .map(|col| {
                            let at = source_row * cols + col;
                            let weight = 16 * coarse[at] as i64 + fine[at] as i64;
                            weight * input_q.values[col] as i64
                        })
                        .sum();
                    let expected = bias[source_row]
                        + (accumulator as f32) * input_scale * (scales[source_row] / 16.0);
                    assert_eq!(
                        value.to_bits(),
                        expected.to_bits(),
                        "{rows}x{cols} row {source_row}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn extension_is_refused_for_any_file_it_was_not_built_for() -> Result<()> {
        let (Some((base, extension)), Some((small_base, small_extension))) =
            (dist_lm_files("12kbps"), dist_lm_files("6kbps"))
        else {
            eprintln!("skipping LM extension test; the dist bundles have no extension");
            return Ok(());
        };
        let weights = QuantizedLmWeights::from_bytes_with_extension(&base, &extension)?;
        assert!(weights.has_extension());
        assert!(weights.has_same_frame_term());
        assert!(!QuantizedLmWeights::from_bytes(&base)?.has_extension());

        let rejection = |base: &[u8], extension: &[u8]| {
            QuantizedLmWeights::from_bytes_with_extension(base, extension)
                .unwrap_err()
                .to_string()
        };
        // One changed weight in the q8 file.
        let mut other_base = base.clone();
        let last = other_base.len() - 1;
        other_base[last] = if other_base[last] == 1 { 2 } else { 1 };
        assert!(rejection(&other_base, &extension).contains("different q8 weight file"));
        // Another profile's extension.
        assert!(rejection(&base, &small_extension).contains("does not match the q8 weights"));
        assert!(rejection(&small_base, &extension).contains("does not match the q8 weights"));
        // Wrong length or type.
        let mut long = extension.clone();
        long.push(0);
        assert!(rejection(&base, &long).contains("trailing bytes"));
        assert!(QuantizedLmWeights::from_bytes_with_extension(
            &base,
            &extension[..extension.len() - 1]
        )
        .is_err());
        assert!(rejection(&base, &base).contains("magic"));
        Ok(())
    }

    /// A lower profile's extended model is an exact prefix of a higher one's:
    /// the paired encoder relies on it, and so does anyone who derives a
    /// 6 kbps stream from 12 kbps codes.
    #[test]
    fn extended_models_are_prefix_compatible_and_share_the_same_frame_term() -> Result<()> {
        let profiles = ["24kbps", "12kbps", "12kbps_7cb", "6kbps", "3kbps"];
        let mut models = Vec::new();
        for profile in profiles {
            let Some((base, extension)) = dist_lm_files(profile) else {
                eprintln!("skipping LM extension test; {profile} has no extension");
                return Ok(());
            };
            models.push(QuantizedLmWeights::from_bytes_with_extension(
                &base, &extension,
            )?);
        }
        for pair in models.windows(2) {
            pair[0].validate_prefix_compatible(&pair[1])?;
        }
        // An extended model never pairs with a plain q8 one.
        let (plain, _) = dist_lm_files("6kbps").expect("checked above");
        assert!(models[1]
            .validate_prefix_compatible(&QuantizedLmWeights::from_bytes(&plain)?)
            .is_err());

        let symbols: Vec<usize> = (0..15).map(|index| (index * 173 + 29) % 1024).collect();
        let mut full = QuantizedLm::new(models[0].clone());
        let mut state = full.initial_state();
        for (model, codebooks) in models[1..].iter().zip([8, 7, 4, 2]) {
            let mut lower = QuantizedLm::new(model.clone());
            for codebook in 1..codebooks {
                let expected: Vec<u32> = full
                    .same_frame_term(codebook, &symbols[..codebook])?
                    .iter()
                    .map(|value| value.to_bits())
                    .collect();
                let actual: Vec<u32> = lower
                    .same_frame_term(codebook, &symbols[..codebook])?
                    .iter()
                    .map(|value| value.to_bits())
                    .collect();
                assert_eq!(actual, expected, "codebook {codebook} of {codebooks}");
                assert!(expected.iter().any(|bits| *bits != 0));
            }
            assert!(lower
                .same_frame_term(codebooks, &symbols[..codebooks])
                .is_err());
            assert!(lower.same_frame_term(0, &[]).is_err());
            assert!(lower.same_frame_term(1, &[1024]).is_err());
        }

        // The term ignores the LM state.
        let before: Vec<u32> = full
            .same_frame_term(5, &symbols[..5])?
            .iter()
            .map(|value| value.to_bits())
            .collect();
        let input: Vec<usize> = (0..16).map(|index| (index * 31 + 7) % 1025).collect();
        full.forward_step(&mut state, &input)?;
        full.forward_step(&mut state, &input)?;
        let after: Vec<u32> = full
            .same_frame_term(5, &symbols[..5])?
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(before, after);
        Ok(())
    }

    /// The extension changes the trunk, so the paired step must still equal
    /// two independent models bit for bit.
    #[test]
    fn extended_paired_steps_match_independent_models_bit_for_bit() -> Result<()> {
        let (Some((base, extension)), Some((small_base, small_extension))) =
            (dist_lm_files("12kbps"), dist_lm_files("6kbps"))
        else {
            eprintln!("skipping LM extension test; the dist bundles have no extension");
            return Ok(());
        };
        let full_weights = QuantizedLmWeights::from_bytes_with_extension(&base, &extension)?;
        let derived_weights =
            QuantizedLmWeights::from_bytes_with_extension(&small_base, &small_extension)?;
        let mut plain = QuantizedLm::new(QuantizedLmWeights::from_bytes(&base)?);
        let mut plain_state = plain.initial_state();
        let mut independent_full = QuantizedLm::new(full_weights.clone());
        let mut independent_derived = QuantizedLm::new(derived_weights);
        let mut paired = QuantizedLm::new(full_weights);
        let mut independent_full_state = independent_full.initial_state();
        let mut independent_derived_state = independent_derived.initial_state();
        let mut paired_full_state = paired.initial_state();
        let mut paired_derived_state = paired.initial_state();
        let mut differs_from_q8 = false;
        for step in 0..12 {
            let primary_symbols = (0..8)
                .map(|codebook| (step * 17 + codebook * 31 + 1) % 1025)
                .collect::<Vec<_>>();
            let derived_symbols = primary_symbols[..4].to_vec();
            let expected_full =
                independent_full.forward_step(&mut independent_full_state, &primary_symbols)?;
            let expected_derived = independent_derived
                .forward_step(&mut independent_derived_state, &derived_symbols)?;
            differs_from_q8 |=
                plain.forward_step(&mut plain_state, &primary_symbols)? != expected_full;
            let (actual_full, actual_derived) = paired.forward_step_pair_borrowed(
                &mut paired_full_state,
                &primary_symbols,
                &mut paired_derived_state,
                &derived_symbols,
            )?;
            assert_eq!(actual_full, expected_full, "primary differs at step {step}");
            assert_eq!(
                actual_derived, expected_derived,
                "derived differs at step {step}"
            );
        }
        assert!(differs_from_q8, "the extension did not change the logits");
        Ok(())
    }

    #[test]
    fn paired_full_and_prefix_steps_match_independent_models_bit_for_bit() -> Result<()> {
        fn load_weights(dir: &std::path::Path) -> Result<QuantizedLmWeights> {
            let metadata: FrameBundleMetadata =
                serde_json::from_str(&std::fs::read_to_string(dir.join("bundle.json"))?)?;
            let name = metadata
                .lm_quant_weight_model
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("fixture has no q8 LM weights"))?;
            QuantizedLmWeights::from_bytes(&std::fs::read(dir.join(name))?)
        }

        for profile in [1333] {
            let full_dir =
                std::path::PathBuf::from(format!("onnx-bundles/encodec_48khz_12kbps_{profile}ms"));
            let derived_dir =
                std::path::PathBuf::from(format!("onnx-bundles/encodec_48khz_6kbps_{profile}ms"));
            if !full_dir.exists() || !derived_dir.exists() {
                eprintln!(
                    "skipping paired LM fixture test; download both {profile} ms q8 bundles first"
                );
                continue;
            }

            let full_weights = load_weights(&full_dir)?;
            let derived_weights = load_weights(&derived_dir)?;
            full_weights.validate_prefix_compatible(&derived_weights)?;
            let mut independent_full = QuantizedLm::new(full_weights.clone());
            let mut independent_derived = QuantizedLm::new(derived_weights);
            let mut paired = QuantizedLm::new(full_weights);
            let mut independent_full_state = independent_full.initial_state();
            let mut independent_derived_state = independent_derived.initial_state();
            let mut paired_full_state = paired.initial_state();
            let mut paired_derived_state = paired.initial_state();

            for step in 0..16 {
                let primary_symbols = (0..8)
                    .map(|codebook| (step * 17 + codebook * 31 + 1) % 1025)
                    .collect::<Vec<_>>();
                let derived_symbols = primary_symbols[..4].to_vec();
                let expected_full =
                    independent_full.forward_step(&mut independent_full_state, &primary_symbols)?;
                let expected_derived = independent_derived
                    .forward_step(&mut independent_derived_state, &derived_symbols)?;
                let (actual_full, actual_derived) = paired.forward_step_pair_borrowed(
                    &mut paired_full_state,
                    &primary_symbols,
                    &mut paired_derived_state,
                    &derived_symbols,
                )?;
                assert_eq!(
                    actual_full, expected_full,
                    "primary differs for {profile} ms at step {step}"
                );
                assert_eq!(
                    actual_derived, expected_derived,
                    "derived differs for {profile} ms at step {step}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn benchmark_paired_lm_when_requested() -> Result<()> {
        if std::env::var_os("BITNEEDLE_LM_PAIR_BENCH").is_none() {
            eprintln!("skipping paired LM benchmark; set BITNEEDLE_LM_PAIR_BENCH=1");
            return Ok(());
        }

        fn load_weights(dir: &std::path::Path) -> Result<QuantizedLmWeights> {
            let metadata: FrameBundleMetadata =
                serde_json::from_str(&std::fs::read_to_string(dir.join("bundle.json"))?)?;
            let name = metadata
                .lm_quant_weight_model
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("fixture has no q8 LM weights"))?;
            QuantizedLmWeights::from_bytes(&std::fs::read(dir.join(name))?)
        }

        fn symbols(step: usize, codebooks: usize) -> Vec<usize> {
            (0..codebooks)
                .map(|codebook| (step * 17 + codebook * 31 + 7) % 1025)
                .collect()
        }

        fn run_separate(
            primary: &mut QuantizedLm,
            derived: &mut QuantizedLm,
            frame_length: usize,
        ) -> Result<(std::time::Duration, u64)> {
            let mut primary_state = primary.initial_state();
            let mut derived_state = derived.initial_state();
            let started = std::time::Instant::now();
            let mut checksum = 0_u64;
            for step in 0..frame_length {
                let logits =
                    primary.forward_step_borrowed(&mut primary_state, &symbols(step, 8))?;
                checksum ^= logits[step % logits.len()].to_bits() as u64;
            }
            for step in 0..frame_length {
                let logits =
                    derived.forward_step_borrowed(&mut derived_state, &symbols(step, 4))?;
                checksum ^= (logits[step % logits.len()].to_bits() as u64).rotate_left(7);
            }
            Ok((started.elapsed(), checksum))
        }

        fn run_paired(
            lm: &mut QuantizedLm,
            frame_length: usize,
        ) -> Result<(std::time::Duration, u64)> {
            let mut primary_state = lm.initial_state();
            let mut derived_state = lm.initial_state();
            let started = std::time::Instant::now();
            let mut checksum = 0_u64;
            for step in 0..frame_length {
                let primary_symbols = symbols(step, 8);
                let (primary_logits, derived_logits) = lm.forward_step_pair_borrowed(
                    &mut primary_state,
                    &primary_symbols,
                    &mut derived_state,
                    &primary_symbols[..4],
                )?;
                checksum ^= primary_logits[step % primary_logits.len()].to_bits() as u64;
                checksum ^=
                    (derived_logits[step % derived_logits.len()].to_bits() as u64).rotate_left(7);
            }
            Ok((started.elapsed(), checksum))
        }

        for profile in [1333] {
            let root = std::path::Path::new("onnx-bundles");
            let primary_weights =
                load_weights(&root.join(format!("encodec_48khz_12kbps_{profile}ms")))?;
            let derived_weights =
                load_weights(&root.join(format!("encodec_48khz_6kbps_{profile}ms")))?;
            let frame_length = primary_weights.frame_length;
            let mut primary = QuantizedLm::new(primary_weights.clone());
            let mut derived = QuantizedLm::new(derived_weights);
            let mut paired = QuantizedLm::new(primary_weights);
            run_separate(&mut primary, &mut derived, frame_length)?;
            run_paired(&mut paired, frame_length)?;
            let mut separate_ms = Vec::new();
            let mut paired_ms = Vec::new();
            for round in 0..7 {
                let (separate, separate_sum, paired_time, paired_sum) = if round % 2 == 0 {
                    let (separate, separate_sum) =
                        run_separate(&mut primary, &mut derived, frame_length)?;
                    let (paired_time, paired_sum) = run_paired(&mut paired, frame_length)?;
                    (separate, separate_sum, paired_time, paired_sum)
                } else {
                    let (paired_time, paired_sum) = run_paired(&mut paired, frame_length)?;
                    let (separate, separate_sum) =
                        run_separate(&mut primary, &mut derived, frame_length)?;
                    (separate, separate_sum, paired_time, paired_sum)
                };
                assert_eq!(separate_sum, paired_sum);
                separate_ms.push(separate.as_secs_f64() * 1_000.0);
                paired_ms.push(paired_time.as_secs_f64() * 1_000.0);
            }
            separate_ms.sort_by(f64::total_cmp);
            paired_ms.sort_by(f64::total_cmp);
            let separate_median = separate_ms[separate_ms.len() / 2];
            let paired_median = paired_ms[paired_ms.len() / 2];
            eprintln!(
                "paired_lm_benchmark profile_ms={profile} separate_ms={separate_median:.3} paired_ms={paired_median:.3} speedup={:.3}",
                separate_median / paired_median,
            );
        }
        Ok(())
    }

    #[test]
    fn reset_state_reuses_cache_storage_and_matches_a_fresh_state() -> Result<()> {
        let bundle_dir = std::path::Path::new("onnx-bundles/encodec_48khz_6kbps_1333ms");
        if !bundle_dir.exists() {
            eprintln!("skipping LM fixture test; run scripts/download-onnx-bundles.sh first");
            return Ok(());
        }
        let metadata: FrameBundleMetadata =
            serde_json::from_str(&std::fs::read_to_string(bundle_dir.join("bundle.json"))?)?;
        let weight_name = metadata
            .lm_quant_weight_model
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("fixture has no q8 LM weights"))?;
        let weights =
            QuantizedLmWeights::from_bytes(&std::fs::read(bundle_dir.join(weight_name))?)?;
        let mut reused_lm = QuantizedLm::new(weights.clone());
        let mut fresh_lm = QuantizedLm::new(weights);
        let mut reused_state = reused_lm.initial_state();
        let initial_storage = reused_state
            .layers
            .iter()
            .map(|layer| {
                (
                    layer.keys.as_ptr(),
                    layer.keys.capacity(),
                    layer.values.as_ptr(),
                    layer.values.capacity(),
                )
            })
            .collect::<Vec<_>>();

        for step in 0..8 {
            let symbols = (0..metadata.num_codebooks)
                .map(|codebook| (step * 17 + codebook * 31) % metadata.lm_cardinality())
                .collect::<Vec<_>>();
            reused_lm.forward_step_borrowed(&mut reused_state, &symbols)?;
        }
        reused_lm.reset_state(&mut reused_state);

        for (layer, (keys, keys_capacity, values, values_capacity)) in
            reused_state.layers.iter().zip(initial_storage)
        {
            assert_eq!(layer.keys.as_ptr(), keys);
            assert_eq!(layer.keys.capacity(), keys_capacity);
            assert_eq!(layer.values.as_ptr(), values);
            assert_eq!(layer.values.capacity(), values_capacity);
            assert_eq!(layer.len, 1);
        }

        let mut fresh_state = fresh_lm.initial_state();
        for step in 0..8 {
            let symbols = (0..metadata.num_codebooks)
                .map(|codebook| (step * 43 + codebook * 13) % metadata.lm_cardinality())
                .collect::<Vec<_>>();
            let reused = reused_lm
                .forward_step_borrowed(&mut reused_state, &symbols)?
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>();
            let fresh = fresh_lm
                .forward_step_borrowed(&mut fresh_state, &symbols)?
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>();
            assert_eq!(reused, fresh, "logits differ after reset at step {step}");
        }
        Ok(())
    }

    #[test]
    fn optimized_dot_matches_scalar_for_extreme_and_tail_lengths() {
        for len in [0, 1, 7, 8, 9, 25, 200, 800, 1025] {
            let weights: Vec<i8> = (0..len)
                .map(|index| match index % 4 {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    2 => -1,
                    _ => 1,
                })
                .collect();
            let input: Vec<i16> = (0..len)
                .map(|index| match index % 4 {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    2 => -17_123,
                    _ => 19_937,
                })
                .collect();
            assert_eq!(
                dot_i8_i16(&weights, &input),
                dot_i8_i16_scalar(&weights, &input)
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn eight_row_aarch64_dot_matches_scalar_for_extreme_and_tail_lengths() {
        for len in [0, 1, 7, 8, 9, 25, 200, 800, 1025] {
            let weights: Vec<i8> = (0..8 * len)
                .map(|index| match index % 4 {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    2 => -1,
                    _ => 1,
                })
                .collect();
            let input: Vec<i16> = (0..len)
                .map(|index| match index % 4 {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    2 => -17_123,
                    _ => 19_937,
                })
                .collect();

            // SAFETY: the test provides eight complete rows and an input with
            // exactly the declared column count.
            let actual = unsafe { dot_i8_i16_8_rows_aarch64(&weights, 0, len, &input) };
            for row in 0..8 {
                assert_eq!(
                    actual[row],
                    dot_i8_i16_scalar(&weights[row * len..(row + 1) * len], &input)
                );
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn eight_row_aarch64_dotprod_matches_scalar_for_extreme_and_tail_lengths() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }

        for len in [0, 1, 7, 8, 9, 25, 200, 800, 1025] {
            let weights: Vec<i8> = (0..8 * len)
                .map(|index| match index % 4 {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    2 => -1,
                    _ => 1,
                })
                .collect();
            let row_sums: Vec<i32> = weights
                .chunks_exact(len.max(1))
                .take(8)
                .map(|row| row.iter().map(|value| *value as i32).sum())
                .collect();
            let row_sums = if len == 0 { vec![0; 8] } else { row_sums };
            let input: Vec<i16> = (0..len)
                .map(|index| match index % 4 {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    2 => -17_123,
                    _ => 19_937,
                })
                .collect();

            // SAFETY: feature detection passed and the test provides eight
            // complete rows, row sums, and the declared input column count.
            let actual =
                unsafe { dot_i8_i16_8_rows_dotprod_aarch64(&weights, &row_sums, 0, len, &input) };
            for row in 0..8 {
                assert_eq!(
                    actual[row],
                    dot_i8_i16_scalar(&weights[row * len..(row + 1) * len], &input)
                );
            }
        }
    }
}
