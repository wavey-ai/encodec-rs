//! Builds the `ELMX0001` LM extension file that `acv=5` reads beside the q8
//! weights.
//!
//! The extension holds two things, both derived without training the LM:
//!
//! * A residual plane for every attention matrix (`in_proj`, `out_proj`).
//!   The q8 file keeps 8 bits per weight; with the residual a weight is
//!   `16 * q8 + residual`, about 12 bits, taken from the original float
//!   weights. The other matrices stay 8-bit: on real music the attention
//!   matrices account for nearly all of the loss from 8-bit rounding.
//! * The same-frame term. The LM predicts every codebook of a frame from
//!   earlier frames only. The term adds, to the logits of codebook `k`, a
//!   multiple of the dot product between each of its RVQ vectors and the sum
//!   of the RVQ vectors already chosen for codebooks `< k` in that frame,
//!   evaluated in a reduced subspace. The only fitted numbers are one
//!   strength per codebook.
//!
//! Building is not part of the bitstream contract: any file that parses is a
//! valid model, and the header of each stream names the file by hash.
use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};

use crate::quantized_lm::{EXTENSION_MAGIC, RESIDUAL_SHIFT};

const BASE_MAGIC: &[u8; 8] = b"ELMQ0001";
const FLOAT_MAGIC: &[u8; 8] = b"ELMW0001";
const HEADER_U32S: usize = 7;

/// The codec geometry the same-frame term is built from.
#[derive(Debug, Clone)]
pub struct SameFrameSource<'a> {
    /// RVQ vectors as `[codebooks, cardinality, rvq_dimension]`. Pass the
    /// same full table for every profile, so that a profile with fewer
    /// codebooks gets an exact prefix of the larger profile's term.
    pub rvq: &'a [f32],
    pub rvq_dimension: usize,
    /// Dimension of the subspace the term is evaluated in.
    pub dimension: usize,
    /// Codebooks `1..basis_codebooks` define the subspace, and codebooks
    /// `0..basis_codebooks` define the unit of vector length.
    pub basis_codebooks: usize,
    /// Strength of the term for each codebook. Index 0 is unused.
    pub strengths: &'a [f32],
}

/// What [`build_lm_extension`] found while building.
#[derive(Debug, Clone)]
pub struct LmExtensionReport {
    pub codebooks: usize,
    pub attention_weights: usize,
    /// Attention weights whose float value does not round to the q8 value.
    /// A handful is normal; a large count means the float file is not the
    /// model the q8 file was quantized from.
    pub requantization_mismatches: usize,
    pub largest_residual: i32,
    pub same_frame_dimension: usize,
    /// Share of the basis codebooks' energy the subspace keeps.
    pub subspace_energy: f64,
}

struct Header {
    dim: usize,
    layers: usize,
    codebooks: usize,
    cardinality: usize,
    frame_length: usize,
}

fn read_header(bytes: &[u8], magic: &[u8; 8], what: &str) -> Result<Header> {
    if bytes.len() < magic.len() + HEADER_U32S * 4 || &bytes[..magic.len()] != magic {
        bail!("{what} is not a {} file", String::from_utf8_lossy(magic));
    }
    let value = |index: usize| {
        let at = magic.len() + index * 4;
        u32::from_le_bytes(bytes[at..at + 4].try_into().expect("slice length")) as usize
    };
    let header = Header {
        dim: value(0),
        layers: value(1),
        codebooks: value(3),
        cardinality: value(4),
        frame_length: value(5),
    };
    if header.dim == 0 || header.layers == 0 || header.codebooks == 0 || header.cardinality == 0 {
        bail!("{what} header contains a zero dimension");
    }
    Ok(header)
}

/// Byte ranges of one layer's attention matrices inside a weight file.
struct AttentionRanges {
    in_proj: std::ops::Range<usize>,
    out_proj: std::ops::Range<usize>,
}

/// Walks the transformer layers of a q8 (`element = 1`, with row scales) or
/// float (`element = 4`, no scales) weight file.
fn attention_ranges(header: &Header, element: usize) -> Vec<AttentionRanges> {
    let dim = header.dim;
    let hidden = dim * 4;
    let scales = |rows: usize| if element == 1 { rows * 4 } else { 0 };
    let matrix = |rows: usize, cols: usize| scales(rows) + rows * cols * element;
    let mut at = BASE_MAGIC.len() + HEADER_U32S * 4 + 2 * dim * 4 + header.frame_length * dim * 4;
    let mut out = Vec::with_capacity(header.layers);
    for _ in 0..header.layers {
        let in_proj = at..at + matrix(3 * dim, dim);
        at = in_proj.end + 3 * dim * 4;
        let out_proj = at..at + matrix(dim, dim);
        at = out_proj.end + dim * 4;
        at += matrix(hidden, dim) + hidden * 4;
        at += matrix(dim, hidden) + dim * 4;
        at += 4 * dim * 4;
        out.push(AttentionRanges { in_proj, out_proj });
    }
    out
}

fn f32_at(bytes: &[u8], index: usize) -> f32 {
    f32::from_le_bytes(
        bytes[index * 4..index * 4 + 4]
            .try_into()
            .expect("slice length"),
    )
}

/// Residuals of one matrix: `round(16 * w / scale) - 16 * q8` per weight.
fn residual_plane(
    base: &[u8],
    float: &[u8],
    rows: usize,
    cols: usize,
    report: &mut LmExtensionReport,
    out: &mut Vec<u8>,
) -> Result<()> {
    if base.len() != rows * 4 + rows * cols || float.len() != rows * cols * 4 {
        bail!("attention matrix size does not match the weight file header");
    }
    let (scales, quantized) = base.split_at(rows * 4);
    let step = (1_i32 << RESIDUAL_SHIFT) as f64;
    for row in 0..rows {
        let scale = f32_at(scales, row) as f64;
        if !scale.is_finite() || scale <= 0.0 {
            bail!("q8 attention row scale must be positive and finite");
        }
        for col in 0..cols {
            let index = row * cols + col;
            let q8 = quantized[index] as i8 as i32;
            let exact = f32_at(float, index) as f64 / scale;
            if (exact.round() as i32).clamp(-127, 127) != q8 {
                report.requantization_mismatches += 1;
            }
            let residual = (exact * step).round() as i32 - (q8 << RESIDUAL_SHIFT);
            report.largest_residual = report.largest_residual.max(residual.abs());
            out.push(residual.clamp(-127, 127) as i8 as u8);
        }
    }
    report.attention_weights += rows * cols;
    Ok(())
}

/// Builds the extension for one q8 weight file.
///
/// `float_weights` is the `ELMW0001` file the q8 model was quantized from. It
/// may carry a different number of codebooks or positions: only its
/// transformer layers are read, and every profile shares those.
pub fn build_lm_extension(
    base: &[u8],
    float_weights: &[u8],
    same_frame: Option<&SameFrameSource>,
) -> Result<(Vec<u8>, LmExtensionReport)> {
    let header = read_header(base, BASE_MAGIC, "q8 weight file")?;
    let float_header = read_header(float_weights, FLOAT_MAGIC, "float weight file")?;
    if float_header.dim != header.dim || float_header.layers != header.layers {
        bail!("float weights describe a different transformer than the q8 weights");
    }
    let dim = header.dim;
    let mut report = LmExtensionReport {
        codebooks: header.codebooks,
        attention_weights: 0,
        requantization_mismatches: 0,
        largest_residual: 0,
        same_frame_dimension: 0,
        subspace_energy: 0.0,
    };

    let mut out = Vec::new();
    out.extend_from_slice(EXTENSION_MAGIC);
    let same_frame_dimension = same_frame.map_or(0, |source| source.dimension);
    for value in [
        dim,
        header.layers,
        header.codebooks,
        header.cardinality,
        same_frame_dimension,
    ] {
        out.extend_from_slice(&(value as u32).to_le_bytes());
    }
    out.extend_from_slice(&crc32fast::hash(base).to_le_bytes());
    out.extend_from_slice(&Sha256::digest(base));

    let base_ranges = attention_ranges(&header, 1);
    let float_ranges = attention_ranges(&float_header, 4);
    for (base_layer, float_layer) in base_ranges.iter().zip(&float_ranges) {
        for (base_range, float_range, rows) in [
            (&base_layer.in_proj, &float_layer.in_proj, 3 * dim),
            (&base_layer.out_proj, &float_layer.out_proj, dim),
        ] {
            let base_matrix = base
                .get(base_range.clone())
                .context("q8 weight file ended early")?;
            let float_matrix = float_weights
                .get(float_range.clone())
                .context("float weight file ended early")?;
            residual_plane(base_matrix, float_matrix, rows, dim, &mut report, &mut out)?;
        }
    }
    if report.largest_residual > 127 {
        bail!(
            "an attention residual of {} does not fit; the float weights do not match the q8 file",
            report.largest_residual,
        );
    }
    if report.requantization_mismatches * 1000 > report.attention_weights {
        bail!(
            "{} of {} float attention weights do not round to the q8 file; wrong float weights",
            report.requantization_mismatches,
            report.attention_weights,
        );
    }

    if let Some(source) = same_frame {
        write_same_frame(&header, source, &mut report, &mut out)?;
    }
    Ok((out, report))
}

fn write_same_frame(
    header: &Header,
    source: &SameFrameSource,
    report: &mut LmExtensionReport,
    out: &mut Vec<u8>,
) -> Result<()> {
    let (cardinality, full, sub) = (header.cardinality, source.rvq_dimension, source.dimension);
    if full == 0 || sub == 0 || sub > full {
        bail!("same-frame dimension {sub} must be in 1..={full}");
    }
    let per_codebook = cardinality * full;
    let table_codebooks = source.rvq.len() / per_codebook;
    if table_codebooks * per_codebook != source.rvq.len() {
        bail!("RVQ table length is not a whole number of codebooks");
    }
    if source.basis_codebooks < 2 || source.basis_codebooks > table_codebooks {
        bail!(
            "basis_codebooks {} must be in 2..={table_codebooks}",
            source.basis_codebooks
        );
    }
    if header.codebooks > table_codebooks || header.codebooks > source.strengths.len() {
        bail!(
            "the q8 weights use {} codebooks, but the RVQ table has {table_codebooks} and {} \
             strengths were given",
            header.codebooks,
            source.strengths.len(),
        );
    }
    let codebook = |index: usize| &source.rvq[index * per_codebook..(index + 1) * per_codebook];

    // Unit of length: the mean vector norm of the basis codebooks.
    let basis_vectors = source.basis_codebooks * cardinality;
    let unit = source.rvq[..basis_vectors * full]
        .chunks_exact(full)
        .map(|vector| {
            vector
                .iter()
                .map(|v| (*v as f64).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .sum::<f64>()
        / basis_vectors as f64;
    if !unit.is_finite() || unit <= 0.0 {
        bail!("RVQ table has no usable vectors");
    }

    // Subspace: principal directions of codebooks 1.., each codebook weighted
    // to the same total energy so that the small high codebooks count too.
    let mut moment = vec![0.0_f64; full * full];
    for index in 1..source.basis_codebooks {
        let table = codebook(index);
        let energy: f64 = table.iter().map(|v| (*v as f64).powi(2)).sum();
        if energy <= 0.0 {
            continue;
        }
        for vector in table.chunks_exact(full) {
            for a in 0..full {
                let scaled = vector[a] as f64 / energy;
                for b in 0..full {
                    moment[a * full + b] += scaled * vector[b] as f64;
                }
            }
        }
    }
    let (values, vectors) = symmetric_eigen(&mut moment, full);
    let mut order: Vec<usize> = (0..full).collect();
    order.sort_by(|a, b| values[*b].total_cmp(&values[*a]).then(a.cmp(b)));
    let kept: f64 = order[..sub].iter().map(|index| values[*index]).sum();
    report.subspace_energy = kept / values.iter().sum::<f64>();
    report.same_frame_dimension = sub;
    // Columns of `basis`, each with its largest component positive.
    let mut basis = vec![0.0_f64; full * sub];
    for (column, source_column) in order[..sub].iter().enumerate() {
        let mut largest = 0.0_f64;
        for a in 0..full {
            let value = vectors[a * full + source_column];
            if value.abs() > largest.abs() {
                largest = value;
            }
        }
        let sign = if largest < 0.0 { -1.0 } else { 1.0 };
        for a in 0..full {
            basis[a * sub + column] = sign * vectors[a * full + source_column];
        }
    }

    // Every codebook's vectors in the subspace.
    let project = |table: &[f32]| -> Vec<f64> {
        let mut projected = Vec::with_capacity(cardinality * sub);
        for vector in table.chunks_exact(full) {
            for column in 0..sub {
                let mut sum = 0.0_f64;
                for a in 0..full {
                    sum += vector[a] as f64 * basis[a * sub + column];
                }
                projected.push(sum);
            }
        }
        projected
    };
    let projected: Vec<Vec<f64>> = (0..table_codebooks).map(|i| project(codebook(i))).collect();
    let largest = projected
        .iter()
        .flatten()
        .fold(0.0_f64, |max, value| max.max(value.abs()));
    if largest <= 0.0 {
        bail!("RVQ table projects to zero");
    }
    // One step for all input tables, so that their integer sums add up.
    let input_step = largest / i16::MAX as f64;

    for table in &projected[..header.codebooks - 1] {
        for value in table {
            let quantized = (value / input_step).round().clamp(-32767.0, 32767.0) as i16;
            out.extend_from_slice(&quantized.to_le_bytes());
        }
    }
    for index in 1..header.codebooks {
        let gain = source.strengths[index] as f64 * input_step / (unit * unit);
        if !gain.is_finite() {
            bail!("same-frame strength for codebook {index} is not finite");
        }
        let rows: Vec<f64> = projected[index].iter().map(|value| value * gain).collect();
        let mut scales = Vec::with_capacity(cardinality * 4);
        let mut weights = Vec::with_capacity(cardinality * sub);
        for row in rows.chunks_exact(sub) {
            let max_abs = row.iter().fold(0.0_f64, |max, value| max.max(value.abs()));
            let scale = if max_abs > 0.0 {
                (max_abs / 127.0) as f32
            } else {
                1.0
            };
            scales.extend_from_slice(&scale.to_le_bytes());
            for value in row {
                let quantized = (value / scale as f64).round().clamp(-127.0, 127.0) as i8;
                weights.push(quantized as u8);
            }
        }
        out.extend_from_slice(&scales);
        out.extend_from_slice(&weights);
    }
    Ok(())
}

/// Cyclic Jacobi eigen-decomposition of a symmetric matrix, which is
/// overwritten. Returns the eigenvalues and the eigenvectors as the columns
/// of a row-major matrix.
fn symmetric_eigen(matrix: &mut [f64], size: usize) -> (Vec<f64>, Vec<f64>) {
    let mut vectors = vec![0.0_f64; size * size];
    for index in 0..size {
        vectors[index * size + index] = 1.0;
    }
    let scale: f64 = (0..size)
        .map(|i| matrix[i * size + i].abs())
        .sum::<f64>()
        .max(1e-300);
    for _sweep in 0..100 {
        let mut off_diagonal = 0.0_f64;
        for p in 0..size {
            for q in p + 1..size {
                off_diagonal += matrix[p * size + q].powi(2);
            }
        }
        if off_diagonal.sqrt() < 1e-14 * scale {
            break;
        }
        for p in 0..size {
            for q in p + 1..size {
                let apq = matrix[p * size + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (matrix[q * size + q] - matrix[p * size + p]) / (2.0 * apq);
                let tangent = if theta == 0.0 {
                    1.0
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let cosine = 1.0 / (tangent * tangent + 1.0).sqrt();
                let sine = tangent * cosine;
                for k in 0..size {
                    let (akp, akq) = (matrix[k * size + p], matrix[k * size + q]);
                    matrix[k * size + p] = cosine * akp - sine * akq;
                    matrix[k * size + q] = sine * akp + cosine * akq;
                }
                for k in 0..size {
                    let (apk, aqk) = (matrix[p * size + k], matrix[q * size + k]);
                    matrix[p * size + k] = cosine * apk - sine * aqk;
                    matrix[q * size + k] = sine * apk + cosine * aqk;
                }
                for k in 0..size {
                    let (vkp, vkq) = (vectors[k * size + p], vectors[k * size + q]);
                    vectors[k * size + p] = cosine * vkp - sine * vkq;
                    vectors[k * size + q] = sine * vkp + cosine * vkq;
                }
            }
        }
    }
    let values = (0..size).map(|i| matrix[i * size + i]).collect();
    (values, vectors)
}

/// Reads the RVQ vectors of a fixed bundle as
/// `([codebooks, cardinality, dimension], codebooks, dimension)`.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_bundle_rvq_table(
    bundle_dir: &std::path::Path,
    cardinality: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    use serde_json::Value;
    let read_json = |name: &str| -> Result<Value> {
        let path = bundle_dir.join(name);
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("failed to parse {}", path.display()))
    };
    let manifest = read_json("encoder/weights.json")?;
    let tensor = &manifest["tensors"]["rvq-embeddings.f32le"];
    let (Some(offset), Some(length)) = (tensor["offsetBytes"].as_u64(), tensor["length"].as_u64())
    else {
        bail!("encoder/weights.json has no rvq-embeddings.f32le tensor");
    };
    let file = manifest["file"].as_str().unwrap_or("weights.f32le");
    let path = bundle_dir.join("encoder").join(file);
    let bytes =
        std::fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
    let (offset, length) = (offset as usize, length as usize);
    let raw = bytes
        .get(offset..offset + length * 4)
        .context("rvq-embeddings.f32le lies outside the encoder weights")?;
    let table: Vec<f32> = raw
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("slice length")))
        .collect();
    let bundle = read_json("bundle.json")?;
    let codebooks = bundle["num_codebooks"]
        .as_u64()
        .context("bundle.json has no num_codebooks")? as usize;
    if codebooks == 0 || table.len() % (codebooks * cardinality) != 0 {
        bail!(
            "RVQ table length {} does not fit {codebooks} codebooks",
            table.len()
        );
    }
    let dimension = table.len() / (codebooks * cardinality);
    Ok((table, codebooks, dimension))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_recovers_a_known_spectrum() {
        // A = Q diag(5, 2, -1) Q^T for a rotation Q.
        let (c, s) = (0.6_f64, 0.8_f64);
        let q = [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0];
        let diagonal = [5.0, 2.0, -1.0];
        let mut matrix = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    matrix[i * 3 + j] += q[i * 3 + k] * diagonal[k] * q[j * 3 + k];
                }
            }
        }
        let original = matrix.clone();
        let (values, vectors) = symmetric_eigen(&mut matrix, 3);
        let mut sorted = values.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        for (found, expected) in sorted.iter().zip(diagonal) {
            assert!((found - expected).abs() < 1e-12, "{found} vs {expected}");
        }
        // A v = lambda v for every returned pair.
        for column in 0..3 {
            for i in 0..3 {
                let product: f64 = (0..3)
                    .map(|j| original[i * 3 + j] * vectors[j * 3 + column])
                    .sum();
                assert!((product - values[column] * vectors[i * 3 + column]).abs() < 1e-12);
            }
        }
    }
}
