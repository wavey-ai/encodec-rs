use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use ndarray::{Array3, Array4};

use crate::ecdc::LmCodec;
#[cfg(not(target_arch = "wasm32"))]
use crate::ecdc::PairedLmCodec;
use crate::format::{
    ensure_supported_bitstream_version, is_supported_bitstream_version,
    DEFAULT_WRITE_BITSTREAM_VERSION, FINE_GRID_LM_BITSTREAM_VERSION,
};
use crate::metadata::FrameBundleMetadata;
use crate::quantized_lm::{QuantizedLm, QuantizedLmState, QuantizedLmWeights};
use crate::stable_hash::stable_hash_hex;

/// One parsed weight set with its reusable state and the hash that streams
/// written with it carry in their header.
struct LoadedLm {
    lm: QuantizedLm,
    state: Option<QuantizedLmState>,
    hash: String,
}

impl LoadedLm {
    fn q8(metadata: &FrameBundleMetadata, weights: &[u8]) -> Result<Self> {
        let hash = stable_hash_hex(weights);
        let weights = QuantizedLmWeights::from_bytes(weights)
            .context("failed to parse quantized LM weights")?;
        weights.validate_for_metadata(metadata)?;
        Ok(Self {
            lm: QuantizedLm::new(weights),
            state: None,
            hash,
        })
    }

    /// The q8 weights with their extension applied. Streams name this model
    /// by the hash of the extension file, which in turn names the q8 file.
    fn extended(metadata: &FrameBundleMetadata, weights: &[u8], extension: &[u8]) -> Result<Self> {
        let hash = stable_hash_hex(extension);
        let weights = QuantizedLmWeights::from_bytes_with_extension(weights, extension)
            .context("failed to apply the LM extension to the quantized LM weights")?;
        weights.validate_for_metadata(metadata)?;
        Ok(Self {
            lm: QuantizedLm::new(weights),
            state: None,
            hash,
        })
    }

    fn step<'a>(&'a mut self, offset: i64, input_symbols: &[usize]) -> Result<&'a [f32]> {
        if offset == 0 {
            if let Some(state) = &mut self.state {
                self.lm.reset_state(state);
            } else {
                self.state = Some(self.lm.initial_state());
            }
        } else if self.state.is_none() {
            self.state = Some(self.lm.initial_state());
        }
        let state = self.state.as_mut().expect("state initialized");
        self.lm.forward_step_borrowed(state, input_symbols)
    }
}

fn read_bundle(dir: &Path) -> Result<FrameBundleMetadata> {
    let metadata_path = dir.join("bundle.json");
    serde_json::from_str(
        &fs::read_to_string(&metadata_path)
            .with_context(|| format!("failed to read {}", metadata_path.display()))?,
    )
    .with_context(|| format!("failed to parse {}", metadata_path.display()))
}

fn read_q8_weights(dir: &Path, metadata: &FrameBundleMetadata) -> Result<Vec<u8>> {
    let weights_name = metadata
        .lm_quant_weight_model
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("bundle does not include lm_quant_weight_model"))?;
    let weights_path = dir.join(weights_name);
    fs::read(&weights_path).with_context(|| format!("failed to read {}", weights_path.display()))
}

fn read_extension(dir: &Path, metadata: &FrameBundleMetadata) -> Result<Vec<u8>> {
    let name = metadata
        .lm_extension_weight_model
        .as_deref()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "acv={FINE_GRID_LM_BITSTREAM_VERSION} needs an LM extension, but the bundle does \
             not include lm_extension_weight_model"
            )
        })?;
    let path = dir.join(name);
    fs::read(&path).with_context(|| format!("failed to read {}", path.display()))
}

pub struct PortableLmCodec {
    bundle_dir: Option<PathBuf>,
    metadata: FrameBundleMetadata,
    lm_window_frame_length: usize,
    q8: LoadedLm,
    /// The `acv=5` model. Loaded on first use when the codec came from a
    /// bundle directory.
    extended: Option<LoadedLm>,
    input_symbols: Vec<usize>,
    /// The version this runtime writes.
    bitstream_version: u8,
    /// The version whose model the next LM step uses.
    prepared_version: u8,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct PortablePairedLmCodec {
    primary_dir: PathBuf,
    derived_dir: PathBuf,
    primary_metadata: FrameBundleMetadata,
    derived_metadata: FrameBundleMetadata,
    lm_window_frame_length: usize,
    lm: QuantizedLm,
    primary_state: Option<QuantizedLmState>,
    derived_state: Option<QuantizedLmState>,
    primary_hash: String,
    derived_hash: String,
    bitstream_version: u8,
}

#[cfg(not(target_arch = "wasm32"))]
impl PortablePairedLmCodec {
    pub(crate) fn from_dirs(
        primary_dir: impl AsRef<Path>,
        derived_dir: impl AsRef<Path>,
    ) -> Result<Self> {
        let primary_dir = primary_dir.as_ref().to_path_buf();
        let derived_dir = derived_dir.as_ref().to_path_buf();
        let primary_metadata = read_bundle(&primary_dir)?;
        let derived_metadata = read_bundle(&derived_dir)?;
        primary_metadata.validate_lm()?;
        derived_metadata.validate_lm()?;
        let (primary, derived) = Self::load_pair(
            &primary_dir,
            &derived_dir,
            &primary_metadata,
            &derived_metadata,
            DEFAULT_WRITE_BITSTREAM_VERSION,
        )?;
        let lm_window_frame_length = primary.lm.weights().frame_length.max(1);

        Ok(Self {
            primary_dir,
            derived_dir,
            primary_metadata,
            derived_metadata,
            lm_window_frame_length,
            lm: primary.lm,
            primary_state: None,
            derived_state: None,
            primary_hash: primary.hash,
            derived_hash: derived.hash,
            bitstream_version: DEFAULT_WRITE_BITSTREAM_VERSION,
        })
    }

    /// Loads both models of one entropy version and checks that the derived
    /// one is an exact codebook prefix of the primary.
    fn load_pair(
        primary_dir: &Path,
        derived_dir: &Path,
        primary_metadata: &FrameBundleMetadata,
        derived_metadata: &FrameBundleMetadata,
        bitstream_version: u8,
    ) -> Result<(LoadedLm, LoadedLm)> {
        ensure_supported_bitstream_version(bitstream_version)?;
        let load = |dir: &Path, metadata: &FrameBundleMetadata| -> Result<LoadedLm> {
            let weights = read_q8_weights(dir, metadata)?;
            if bitstream_version == FINE_GRID_LM_BITSTREAM_VERSION {
                LoadedLm::extended(metadata, &weights, &read_extension(dir, metadata)?)
            } else {
                LoadedLm::q8(metadata, &weights)
            }
        };
        let primary = load(primary_dir, primary_metadata).context("primary LM")?;
        let derived = load(derived_dir, derived_metadata).context("derived LM")?;
        primary
            .lm
            .weights()
            .validate_prefix_compatible(derived.lm.weights())?;
        Ok((primary, derived))
    }

    /// Selects the entropy version both streams are written with.
    pub(crate) fn set_bitstream_version(&mut self, bitstream_version: u8) -> Result<()> {
        if bitstream_version == self.bitstream_version {
            return Ok(());
        }
        let (primary, derived) = Self::load_pair(
            &self.primary_dir,
            &self.derived_dir,
            &self.primary_metadata,
            &self.derived_metadata,
            bitstream_version,
        )?;
        self.lm_window_frame_length = primary.lm.weights().frame_length.max(1);
        self.lm = primary.lm;
        self.primary_state = None;
        self.derived_state = None;
        self.primary_hash = primary.hash;
        self.derived_hash = derived.hash;
        self.bitstream_version = bitstream_version;
        Ok(())
    }
}

impl PortableLmCodec {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let bundle_dir = dir.as_ref().to_path_buf();
        let metadata = read_bundle(&bundle_dir)?;
        let weights = read_q8_weights(&bundle_dir, &metadata)?;
        let mut codec = Self::from_quantized_weights(metadata, &weights)?;
        codec.bundle_dir = Some(bundle_dir);
        Ok(codec)
    }

    /// Builds a runtime for `acv=2` only. Use
    /// [`PortableLmCodec::from_weights_with_extension`] to serve `acv=5` too.
    pub fn from_quantized_weights(metadata: FrameBundleMetadata, weights: &[u8]) -> Result<Self> {
        metadata.validate_lm()?;
        let q8 = LoadedLm::q8(&metadata, weights)?;
        let lm_window_frame_length = q8.lm.weights().frame_length.max(1);
        let num_codebooks = metadata.num_codebooks;
        Ok(Self {
            bundle_dir: None,
            metadata,
            lm_window_frame_length,
            q8,
            extended: None,
            input_symbols: Vec::with_capacity(num_codebooks),
            bitstream_version: DEFAULT_WRITE_BITSTREAM_VERSION,
            prepared_version: DEFAULT_WRITE_BITSTREAM_VERSION,
        })
    }

    /// Builds a runtime that serves `acv=2` from the q8 weights and `acv=5`
    /// from the same weights with `extension` applied.
    pub fn from_weights_with_extension(
        metadata: FrameBundleMetadata,
        weights: &[u8],
        extension: &[u8],
    ) -> Result<Self> {
        let mut codec = Self::from_quantized_weights(metadata, weights)?;
        codec.extended = Some(LoadedLm::extended(&codec.metadata, weights, extension)?);
        Ok(codec)
    }

    fn ensure_extended(&mut self) -> Result<()> {
        if self.extended.is_some() {
            return Ok(());
        }
        let Some(bundle_dir) = self.bundle_dir.as_deref() else {
            bail!(
                "acv={FINE_GRID_LM_BITSTREAM_VERSION} needs the LM extension; build this runtime \
                 with from_dir or from_weights_with_extension"
            );
        };
        let weights = read_q8_weights(bundle_dir, &self.metadata)?;
        if stable_hash_hex(&weights) != self.q8.hash {
            bail!("the bundle's q8 LM weights changed after this runtime loaded them");
        }
        let extension = read_extension(bundle_dir, &self.metadata)?;
        self.extended = Some(LoadedLm::extended(&self.metadata, &weights, &extension)?);
        Ok(())
    }

    fn ensure_version(&mut self, bitstream_version: u8) -> Result<()> {
        ensure_supported_bitstream_version(bitstream_version)?;
        if bitstream_version == FINE_GRID_LM_BITSTREAM_VERSION {
            self.ensure_extended()?;
        }
        Ok(())
    }

    fn loaded(&self, bitstream_version: u8) -> Option<&LoadedLm> {
        if bitstream_version == FINE_GRID_LM_BITSTREAM_VERSION {
            self.extended.as_ref()
        } else {
            Some(&self.q8)
        }
    }

    /// Selects the entropy version this runtime writes when it encodes.
    ///
    /// Decoding is unaffected: it follows each payload's header. `acv=5`
    /// loads the bundle's LM extension the first time it is selected.
    pub fn set_bitstream_version(&mut self, bitstream_version: u8) -> Result<()> {
        self.ensure_version(bitstream_version)?;
        self.bitstream_version = bitstream_version;
        self.prepared_version = bitstream_version;
        Ok(())
    }

    pub fn with_bitstream_version(mut self, bitstream_version: u8) -> Result<Self> {
        self.set_bitstream_version(bitstream_version)?;
        Ok(self)
    }

    pub fn bundle_dir(&self) -> Option<&Path> {
        self.bundle_dir.as_deref()
    }

    pub fn metadata(&self) -> &FrameBundleMetadata {
        &self.metadata
    }

    fn read_input_symbols(&mut self, indices: &Array3<i64>) -> Result<()> {
        let shape = indices.shape();
        if shape.len() != 3 {
            bail!("LM indices must have shape [batch, codebooks, steps]");
        }
        if shape[0] != 1 || shape[2] != 1 {
            bail!("q8 LM only supports shape [1, codebooks, 1]");
        }
        if shape[1] != self.metadata.num_codebooks {
            bail!(
                "LM indices use {} codebooks, but bundle requires {}",
                shape[1],
                self.metadata.num_codebooks
            );
        }
        self.input_symbols.clear();
        for codebook in 0..shape[1] {
            let value = indices[[0, codebook, 0]];
            if value < 0 {
                bail!("LM input symbol must be non-negative, got {value}");
            }
            self.input_symbols.push(value as usize);
        }
        Ok(())
    }

    fn prepared_step(&mut self, offset: i64) -> Result<&[f32]> {
        let loaded = if self.prepared_version == FINE_GRID_LM_BITSTREAM_VERSION {
            self.extended.as_mut()
        } else {
            Some(&mut self.q8)
        };
        let Some(loaded) = loaded else {
            bail!("the acv={} LM model is not loaded", self.prepared_version);
        };
        loaded.step(offset, &self.input_symbols)
    }
}

impl LmCodec for PortableLmCodec {
    fn metadata(&self) -> &FrameBundleMetadata {
        &self.metadata
    }

    fn bitstream_version(&self) -> u8 {
        self.bitstream_version
    }

    fn supports_bitstream_version(&self, bitstream_version: u8) -> bool {
        if !is_supported_bitstream_version(bitstream_version) {
            return false;
        }
        bitstream_version != FINE_GRID_LM_BITSTREAM_VERSION
            || self.extended.is_some()
            || (self.bundle_dir.is_some() && self.metadata.lm_extension_weight_model.is_some())
    }

    fn bitstream_lm_hash(&self) -> Option<&str> {
        self.loaded(self.bitstream_version)
            .map(|loaded| loaded.hash.as_str())
    }

    fn prepare_bitstream_version(&mut self, bitstream_version: u8) -> Result<()> {
        self.ensure_version(bitstream_version)?;
        self.prepared_version = bitstream_version;
        Ok(())
    }

    fn prepared_lm_hash(&self) -> Option<&str> {
        self.loaded(self.prepared_version)
            .map(|loaded| loaded.hash.as_str())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn prepared_weights_arc(&self) -> Option<std::sync::Arc<QuantizedLmWeights>> {
        self.loaded(self.prepared_version)
            .map(|loaded| loaded.lm.weights_arc())
    }

    fn has_same_frame_term(&self) -> bool {
        self.loaded(self.prepared_version)
            .is_some_and(|loaded| loaded.lm.has_same_frame_term())
    }

    fn same_frame_term(&mut self, codebook: usize, lower_symbols: &[usize]) -> Result<&[f32]> {
        let loaded = if self.prepared_version == FINE_GRID_LM_BITSTREAM_VERSION {
            self.extended.as_mut()
        } else {
            Some(&mut self.q8)
        };
        let Some(loaded) = loaded else {
            bail!("the acv={} LM model is not loaded", self.prepared_version);
        };
        loaded.lm.same_frame_term(codebook, lower_symbols)
    }

    fn lm_window_frame_length(&self) -> usize {
        self.lm_window_frame_length
    }

    fn initial_states(&self, batch: usize) -> Result<Vec<Array3<f32>>> {
        let dim = self.metadata.lm_dim()?;
        let layers = self.metadata.lm_num_layers()?;
        Ok((0..layers)
            .map(|_| Array3::<f32>::zeros((batch, 1, dim)))
            .collect())
    }

    fn forward_logits(
        &mut self,
        indices: &Array3<i64>,
        offset: i64,
        _states: &[Array3<f32>],
    ) -> Result<(Array4<f32>, i64, Vec<Array3<f32>>)> {
        self.read_input_symbols(indices)?;
        let logits = self.prepared_step(offset)?.to_vec();
        let card = self.metadata.lm_cardinality();
        let codebooks = self.metadata.num_codebooks;
        let logits = Array4::from_shape_vec((1, card, codebooks, 1), logits)
            .map_err(|error| anyhow::anyhow!("invalid LM logit shape: {error}"))?;
        Ok((logits, offset + 1, self.initial_states(1)?))
    }

    fn forward_logits_flat<'a>(
        &'a mut self,
        indices: &Array3<i64>,
        offset: i64,
        _states: &[Array3<f32>],
        _scratch: &'a mut Vec<f32>,
    ) -> Result<(&'a [f32], i64, Vec<Array3<f32>>)> {
        self.read_input_symbols(indices)?;
        let logits = self.prepared_step(offset)?;
        Ok((logits, offset + 1, Vec::new()))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl PairedLmCodec for PortablePairedLmCodec {
    fn primary_metadata(&self) -> &FrameBundleMetadata {
        &self.primary_metadata
    }

    fn derived_metadata(&self) -> &FrameBundleMetadata {
        &self.derived_metadata
    }

    fn primary_lm_hash(&self) -> &str {
        &self.primary_hash
    }

    fn derived_lm_hash(&self) -> &str {
        &self.derived_hash
    }

    fn bitstream_version(&self) -> u8 {
        self.bitstream_version
    }

    fn lm_window_frame_length(&self) -> usize {
        self.lm_window_frame_length
    }

    fn has_same_frame_term(&self) -> bool {
        self.lm.has_same_frame_term()
    }

    fn same_frame_term(&mut self, codebook: usize, lower_symbols: &[usize]) -> Result<&[f32]> {
        self.lm.same_frame_term(codebook, lower_symbols)
    }

    fn forward_logits_pair<'a>(
        &'a mut self,
        primary_symbols: &[usize],
        derived_symbols: &[usize],
        offset: usize,
    ) -> Result<(&'a [f32], &'a [f32])> {
        if primary_symbols.len() != self.primary_metadata.num_codebooks {
            bail!(
                "paired primary input uses {} codebooks, expected {}",
                primary_symbols.len(),
                self.primary_metadata.num_codebooks,
            );
        }
        if derived_symbols.len() != self.derived_metadata.num_codebooks {
            bail!(
                "paired derived input uses {} codebooks, expected {}",
                derived_symbols.len(),
                self.derived_metadata.num_codebooks,
            );
        }
        if offset == 0 {
            if let Some(state) = &mut self.primary_state {
                self.lm.reset_state(state);
            } else {
                self.primary_state = Some(self.lm.initial_state());
            }
            if let Some(state) = &mut self.derived_state {
                self.lm.reset_state(state);
            } else {
                self.derived_state = Some(self.lm.initial_state());
            }
        } else if self.primary_state.is_none() || self.derived_state.is_none() {
            bail!("paired LM received nonzero offset before state initialization");
        }
        let primary_state = self.primary_state.as_mut().expect("state initialized");
        let derived_state = self.derived_state.as_mut().expect("state initialized");
        if primary_state.offset != offset || derived_state.offset != offset {
            bail!(
                "paired LM state offset mismatch: requested {}, primary={}, derived={}",
                offset,
                primary_state.offset,
                derived_state.offset,
            );
        }
        self.lm.forward_step_pair_borrowed(
            primary_state,
            primary_symbols,
            derived_state,
            derived_symbols,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::from_str;
    use std::fs;
    use std::path::Path;

    #[test]
    fn downloaded_lm_weights_run_without_onnx() -> Result<()> {
        let bundle_dir = Path::new("onnx-bundles/encodec_48khz_6kbps_1333ms");
        if !bundle_dir.exists() {
            eprintln!("skipping LM fixture test; run scripts/download-onnx-bundles.sh first");
            return Ok(());
        }

        let mut codec = PortableLmCodec::from_dir(bundle_dir)?;
        let meta = codec.metadata().clone();
        let states = codec.initial_states(1)?;
        let indices = Array3::<i64>::zeros((1, meta.num_codebooks, 1));
        let (logits, next_offset, next_states) = codec.forward_logits(&indices, 0, &states)?;

        assert_eq!(
            logits.shape(),
            &[1, meta.lm_cardinality(), meta.num_codebooks, 1]
        );
        assert_eq!(next_offset, 1);
        assert_eq!(next_states.len(), meta.lm_num_layers()?);
        Ok(())
    }

    #[test]
    fn borrowed_logits_match_the_owned_portable_path_bit_for_bit() -> Result<()> {
        let bundle_dir = Path::new("onnx-bundles/encodec_48khz_6kbps_1333ms");
        if !bundle_dir.exists() {
            eprintln!("skipping LM fixture test; run scripts/download-onnx-bundles.sh first");
            return Ok(());
        }
        let metadata: FrameBundleMetadata =
            from_str(&fs::read_to_string(bundle_dir.join("bundle.json"))?)?;
        let weight_name = metadata
            .lm_quant_weight_model
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("fixture has no q8 LM weights"))?;
        let weights = fs::read(bundle_dir.join(weight_name))?;
        let mut owned = PortableLmCodec::from_quantized_weights(metadata.clone(), &weights)?;
        let mut borrowed = PortableLmCodec::from_quantized_weights(metadata.clone(), &weights)?;
        let mut owned_states = owned.initial_states(1)?;
        let mut borrowed_states = borrowed.initial_states(1)?;
        let mut flat_scratch = Vec::new();
        let mut indices = Array3::<i64>::zeros((1, metadata.num_codebooks, 1));

        for offset in 0..4_i64 {
            let (owned_logits, owned_offset, next_owned_states) =
                owned.forward_logits(&indices, offset, &owned_states)?;
            let (flat_logits, flat_offset, next_borrowed_states) = borrowed.forward_logits_flat(
                &indices,
                offset,
                &borrowed_states,
                &mut flat_scratch,
            )?;
            assert_eq!(owned_logits.as_slice().expect("contiguous"), flat_logits);
            assert_eq!(owned_offset, flat_offset);

            for codebook in 0..metadata.num_codebooks {
                indices[[0, codebook, 0]] =
                    ((offset as usize * 17 + codebook * 31) % metadata.lm_cardinality()) as i64;
            }
            owned_states = next_owned_states;
            borrowed_states = next_borrowed_states;
        }
        Ok(())
    }
}
