use anyhow::{bail, Result};

use crate::fp_env::Ieee754Guard;

const EPS_EDGE: f64 = 9.094_947_017_729_282e-13;
const EPS_PERTURB: f64 = 8.673_617_379_884_035e-19;

fn counts_from_pdf_flat(pdf: &[f64], fp_scale: i64, out: &mut Vec<i64>) {
    out.resize(pdf.len(), 0);
    let scale = fp_scale as f64;
    for (idx, (value, count)) in pdf.iter().zip(out.iter_mut()).enumerate() {
        let mut x = value.max(0.0) * scale;
        let mut floored = libm::floor(x);
        let frac = x - floored;
        if frac <= EPS_EDGE || frac >= 1.0 - EPS_EDGE {
            let sign = if idx % 2 == 0 { -1.0 } else { 1.0 };
            x = (x + sign * EPS_PERTURB).max(0.0);
            floored = libm::floor(x);
        }
        *count = floored as i64;
    }
}

#[derive(Debug, Default)]
pub struct CdfScratch {
    normalized: Vec<f64>,
    counts: Vec<i64>,
    cdf: Vec<i64>,
    base: Vec<i64>,
    order: Vec<(i64, usize)>,
}

impl CdfScratch {
    fn prepare(&mut self, pdf_len: usize, n_bins: usize, needs_normalized: bool) {
        if needs_normalized {
            self.normalized.resize(pdf_len, 0.0);
        }
        self.counts.resize(pdf_len, 0);
        self.cdf.resize(pdf_len, 0);
        self.base.resize(n_bins, 0);
        if self.order.capacity() < n_bins {
            self.order.reserve(n_bins - self.order.len());
        }
    }
}

fn increment_largest_remainders(base: &mut [i64], order: &mut [(i64, usize)], remainder: usize) {
    if remainder == 0 {
        return;
    }

    debug_assert!(remainder <= order.len());
    if remainder < order.len() {
        // The old implementation sorted every bin in descending tuple order.
        // Arithmetic output depends only on which rows occupy the first
        // `remainder` positions. Partitioning selects that exact set in linear
        // average time without ordering either partition.
        order.select_nth_unstable_by(remainder, |left, right| right.cmp(left));
    }
    for &(_, row) in &order[..remainder] {
        base[row] += 1;
    }
}

pub fn deterministic_cdf_multi(
    pdf: &[f64],
    n_bins: usize,
    n_cols: usize,
    total_range_bits: u32,
    fp_scale: i64,
    min_range: i64,
) -> Result<Vec<i64>> {
    let mut scratch = CdfScratch::default();
    deterministic_cdf_multi_with_scratch(
        pdf,
        n_bins,
        n_cols,
        total_range_bits,
        fp_scale,
        min_range,
        &mut scratch,
    )?;
    Ok(scratch.cdf)
}

pub fn deterministic_cdf_multi_with_scratch<'a>(
    pdf: &[f64],
    n_bins: usize,
    n_cols: usize,
    total_range_bits: u32,
    fp_scale: i64,
    min_range: i64,
    scratch: &'a mut CdfScratch,
) -> Result<&'a [i64]> {
    deterministic_cdf_multi_impl::<false>(
        pdf,
        n_bins,
        n_cols,
        total_range_bits,
        fp_scale,
        min_range,
        scratch,
    )
}

pub(crate) fn deterministic_cdf_multi_from_valid_pdf_with_scratch<'a>(
    pdf: &[f64],
    n_bins: usize,
    n_cols: usize,
    total_range_bits: u32,
    fp_scale: i64,
    min_range: i64,
    scratch: &'a mut CdfScratch,
) -> Result<&'a [i64]> {
    deterministic_cdf_multi_impl::<true>(
        pdf,
        n_bins,
        n_cols,
        total_range_bits,
        fp_scale,
        min_range,
        scratch,
    )
}

fn deterministic_cdf_multi_impl<'a, const VALID_PDF: bool>(
    pdf: &[f64],
    n_bins: usize,
    n_cols: usize,
    total_range_bits: u32,
    fp_scale: i64,
    min_range: i64,
    scratch: &'a mut CdfScratch,
) -> Result<&'a [i64]> {
    let _fp_guard = Ieee754Guard::enter();
    if n_bins == 0 || n_cols == 0 {
        bail!("pdf matrix must be non-empty");
    }
    if pdf.len() != n_bins * n_cols {
        bail!(
            "pdf matrix buffer length {} does not match shape {}x{}",
            pdf.len(),
            n_bins,
            n_cols
        );
    }

    let total = 1_i64
        .checked_shl(total_range_bits)
        .ok_or_else(|| anyhow::anyhow!("total_range_bits {total_range_bits} is too large"))?;
    let alloc = total - min_range * n_bins as i64;
    if alloc <= 0 {
        bail!("invalid total_range_bits/min_range combination");
    }

    scratch.prepare(pdf.len(), n_bins, !VALID_PDF);
    let CdfScratch {
        normalized,
        counts,
        cdf,
        base,
        order,
    } = scratch;
    if VALID_PDF {
        counts_from_pdf_flat(pdf, fp_scale, counts);
    } else {
        for col in 0..n_cols {
            let mut sum = 0.0_f64;
            for row in 0..n_bins {
                let value = pdf[row * n_cols + col].max(0.0);
                normalized[row * n_cols + col] = value;
                sum += value;
            }
            if !sum.is_finite() || sum <= 0.0 {
                for row in 0..n_bins {
                    normalized[row * n_cols + col] = 1.0;
                }
            }
        }

        counts_from_pdf_flat(normalized, fp_scale, counts);
        for col in 0..n_cols {
            let mut sum = 0_i64;
            for row in 0..n_bins {
                sum += counts[row * n_cols + col];
            }
            if sum <= 0 {
                for row in 0..n_bins {
                    counts[row * n_cols + col] = 1;
                }
            }
        }
    }

    for col in 0..n_cols {
        let mut num_sum = 0_i64;
        for row in 0..n_bins {
            num_sum += counts[row * n_cols + col];
        }
        if num_sum <= 0 {
            bail!("invalid zero-count column in pdf matrix");
        }

        let mut base_sum = 0_i64;
        for row in 0..n_bins {
            let num = counts[row * n_cols + col];
            let value = (alloc * num) / num_sum;
            base[row] = value;
            base_sum += value;
        }

        let remainder = alloc - base_sum;
        if remainder > 0 {
            order.clear();
            for row in 0..n_bins {
                let num = counts[row * n_cols + col];
                let prio = (alloc * num) - (num_sum * base[row]);
                let key = prio * (n_bins as i64 + 1) - row as i64;
                order.push((key, row));
            }
            increment_largest_remainders(base, order, remainder as usize);
        }

        let mut running = 0_i64;
        for row in 0..n_bins {
            running += base[row] + min_range;
            cdf[row * n_cols + col] = running;
        }
        if running != total {
            bail!("cdf sum mismatch: expected {total}, got {running}");
        }
    }

    Ok(cdf)
}

struct BitWriter {
    current_value: u64,
    current_bits: u8,
    bytes: Vec<u8>,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            current_value: 0,
            current_bits: 0,
            bytes: Vec::new(),
        }
    }

    fn push_bit(&mut self, bit: u8) {
        self.current_value += (bit as u64) << self.current_bits;
        self.current_bits += 1;
        while self.current_bits >= 8 {
            let lower = (self.current_value & 0xff) as u8;
            self.current_bits -= 8;
            self.current_value >>= 8;
            self.bytes.push(lower);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.current_bits > 0 {
            self.bytes.push(self.current_value as u8);
            self.current_value = 0;
            self.current_bits = 0;
        }
        self.bytes
    }
}

struct BitReader {
    data: Vec<u8>,
    offset: usize,
    current_value: u64,
    current_bits: u8,
}

impl BitReader {
    fn new(data: Vec<u8>) -> Self {
        Self {
            data,
            offset: 0,
            current_value: 0,
            current_bits: 0,
        }
    }

    fn pull_bit(&mut self) -> Option<u8> {
        while self.current_bits < 1 {
            let byte = *self.data.get(self.offset)?;
            self.offset += 1;
            self.current_value += (byte as u64) << self.current_bits;
            self.current_bits += 8;
        }
        let out = (self.current_value & 1) as u8;
        self.current_value >>= 1;
        self.current_bits -= 1;
        Some(out)
    }
}

/// The value in `low..=high` with the most trailing zero bits, and how many
/// of the `window` bits (most significant first) must be stored for a
/// decoder that supplies zeros for the rest.
fn shortest_tail(low: u64, high: u64, window: u32) -> (u64, u32) {
    debug_assert!(low <= high);
    for zeros in (1..=window).rev() {
        let step = 1_u128 << zeros;
        let value = (low as u128).div_ceil(step) * step;
        if value <= high as u128 {
            return (value as u64, window - zeros);
        }
    }
    (low, window)
}

fn strip_trailing_zero_bytes(bytes: &mut Vec<u8>) {
    while bytes.last() == Some(&0) {
        bytes.pop();
    }
}

/// How an arithmetic stream ends. The entropy version of a stream fixes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEnding {
    /// Every remaining bit of the coder's low bound is written, and a
    /// decoder fails if the data runs out. Used by `acv=2`.
    Full,
    /// Only the bits a decoder cannot supply are written, and a decoder
    /// reads zeros past the end of the data. About two bytes shorter per
    /// stream. Used by `acv=5`.
    Shortest,
}

pub struct ArithmeticEncoder {
    total_range_bits: u32,
    low: u64,
    high: u64,
    max_bit: i32,
    /// Number of unresolved E3 underflow bits (straddling the interval midpoint).
    /// Each bit resolves to the complement of the next emitted MSB, keeping
    /// `max_bit` bounded and matching arbitrary-precision arithmetic coding
    /// bit-for-bit.
    pending_e3: usize,
    writer: BitWriter,
}

impl ArithmeticEncoder {
    pub fn new(total_range_bits: u32) -> Result<Self> {
        if total_range_bits > 30 {
            bail!("total_range_bits must be <= 30");
        }
        Ok(Self {
            total_range_bits,
            low: 0,
            high: 0,
            max_bit: -1,
            pending_e3: 0,
            writer: BitWriter::new(),
        })
    }

    pub fn push_pdf_symbols(
        &mut self,
        pdf: &[f64],
        n_bins: usize,
        n_cols: usize,
        symbols: &[usize],
        fp_scale: i64,
        min_range: i64,
    ) -> Result<()> {
        let mut scratch = CdfScratch::default();
        self.push_pdf_symbols_with_scratch(
            pdf,
            n_bins,
            n_cols,
            symbols,
            fp_scale,
            min_range,
            &mut scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_pdf_symbols_with_scratch(
        &mut self,
        pdf: &[f64],
        n_bins: usize,
        n_cols: usize,
        symbols: &[usize],
        fp_scale: i64,
        min_range: i64,
        scratch: &mut CdfScratch,
    ) -> Result<()> {
        if symbols.len() != n_cols {
            bail!(
                "symbol length {} does not match pdf column count {}",
                symbols.len(),
                n_cols
            );
        }
        let cdf = deterministic_cdf_multi_with_scratch(
            pdf,
            n_bins,
            n_cols,
            self.total_range_bits,
            fp_scale,
            min_range,
            scratch,
        )?;
        for (col, symbol) in symbols.iter().copied().enumerate() {
            self.push_symbol(symbol, cdf, n_bins, n_cols, col)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_valid_pdf_symbols_with_scratch(
        &mut self,
        pdf: &[f64],
        n_bins: usize,
        n_cols: usize,
        symbols: &[usize],
        fp_scale: i64,
        min_range: i64,
        scratch: &mut CdfScratch,
    ) -> Result<()> {
        if symbols.len() != n_cols {
            bail!(
                "symbol length {} does not match pdf column count {}",
                symbols.len(),
                n_cols
            );
        }
        let cdf = deterministic_cdf_multi_from_valid_pdf_with_scratch(
            pdf,
            n_bins,
            n_cols,
            self.total_range_bits,
            fp_scale,
            min_range,
            scratch,
        )?;
        for (col, symbol) in symbols.iter().copied().enumerate() {
            self.push_symbol(symbol, cdf, n_bins, n_cols, col)?;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Vec<u8> {
        if self.max_bit >= 0 {
            let msb = ((self.low >> self.max_bit as u32) & 1) as u8;
            self.writer.push_bit(msb);
            self.max_bit -= 1;
            let follow = 1 - msb;
            while self.pending_e3 > 0 {
                self.writer.push_bit(follow);
                self.pending_e3 -= 1;
            }
            while self.max_bit >= 0 {
                let bit = ((self.low >> self.max_bit as u32) & 1) as u8;
                self.writer.push_bit(bit);
                self.max_bit -= 1;
            }
        }
        std::mem::replace(&mut self.writer, BitWriter::new()).finish()
    }

    /// Ends the stream as `ending` says.
    pub fn finish_with(&mut self, ending: StreamEnding) -> Vec<u8> {
        match ending {
            StreamEnding::Full => self.finish(),
            StreamEnding::Shortest => self.finish_minimal(),
        }
    }

    /// Ends the stream with the fewest bytes that still decode, for a
    /// decoder that reads zero bits past the end of its data
    /// ([`ArithmeticDecoder::new_zero_filled`]).
    ///
    /// [`ArithmeticEncoder::finish`] writes every remaining bit of `low`.
    /// Any value in `low..=high` decodes to the same symbols, so this writes
    /// the one with the most trailing zeros and leaves those zeros out,
    /// along with any zero bytes that then end the stream.
    pub fn finish_minimal(&mut self) -> Vec<u8> {
        if self.pending_e3 > 0 {
            // When E3 bits are pending, `low < 0.5 <= high`, so `1` followed by
            // all zeros is strictly inside `low..=high` and has the maximum
            // possible number of trailing zeros (`pending_e3 + max_bit`).
            self.writer.push_bit(1);
            self.pending_e3 = 0;
        } else {
            let window = (self.max_bit + 1) as u32;
            let (value, kept) = shortest_tail(self.low, self.high, window);
            for index in 0..kept {
                let bit = ((value >> (window - 1 - index)) & 1) as u8;
                self.writer.push_bit(bit);
            }
        }
        self.max_bit = -1;
        let mut bytes = std::mem::replace(&mut self.writer, BitWriter::new()).finish();
        strip_trailing_zero_bytes(&mut bytes);
        bytes
    }

    fn delta(&self) -> u64 {
        self.high - self.low + 1
    }

    fn flush_common_prefix(&mut self) {
        while self.max_bit >= 0 {
            let b1 = self.low >> self.max_bit as u32;
            let b2 = self.high >> self.max_bit as u32;
            if b1 == b2 {
                self.low -= b1 << self.max_bit as u32;
                self.high -= b1 << self.max_bit as u32;
                self.max_bit -= 1;
                let bit = b1 as u8;
                self.writer.push_bit(bit);
                let follow = 1 - bit;
                while self.pending_e3 > 0 {
                    self.writer.push_bit(follow);
                    self.pending_e3 -= 1;
                }
            } else {
                break;
            }
        }
        while self.max_bit >= 1 {
            let quarter = 1_u64 << (self.max_bit as u32 - 1);
            if self.low >= quarter && self.high < 3 * quarter {
                self.low -= quarter;
                self.high -= quarter;
                self.max_bit -= 1;
                self.pending_e3 += 1;
            } else {
                break;
            }
        }
    }

    fn push_symbol(
        &mut self,
        symbol: usize,
        cdf: &[i64],
        n_bins: usize,
        n_cols: usize,
        col: usize,
    ) -> Result<()> {
        while self.delta() < (1_u64 << self.total_range_bits) {
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.max_bit += 1;
        }
        if symbol >= n_bins {
            bail!("symbol {symbol} is out of range for {n_bins} bins");
        }
        let total = 1_u64 << self.total_range_bits;
        let range = self.delta();
        let cum_high = cdf[symbol * n_cols + col] as u64;
        let cum_low = if symbol == 0 {
            0
        } else {
            cdf[(symbol - 1) * n_cols + col] as u64
        };
        let base = self.low;
        self.low = base + (range * cum_low) / total;
        self.high = base + (range * cum_high) / total - 1;
        self.flush_common_prefix();
        Ok(())
    }
}

pub struct ArithmeticDecoder {
    total_range_bits: u32,
    low: u64,
    high: u64,
    current: u64,
    max_bit: i32,
    /// Unresolved E3 underflow bits matching [`ArithmeticEncoder::pending_e3`].
    pending_e3: usize,
    reader: BitReader,
    /// Read zero bits once the data runs out instead of failing.
    zero_fill: bool,
    /// Bits taken from the stream so far, filled zeros included.
    pulled_bits: usize,
}

impl ArithmeticDecoder {
    pub fn new(data: Vec<u8>, total_range_bits: u32) -> Result<Self> {
        if total_range_bits > 30 {
            bail!("total_range_bits must be <= 30");
        }
        Ok(Self {
            total_range_bits,
            low: 0,
            high: 0,
            current: 0,
            max_bit: -1,
            pending_e3: 0,
            reader: BitReader::new(data),
            zero_fill: false,
            pulled_bits: 0,
        })
    }

    /// A decoder for a stream that ends as `ending` says.
    pub fn new_with_ending(
        data: Vec<u8>,
        total_range_bits: u32,
        ending: StreamEnding,
    ) -> Result<Self> {
        match ending {
            StreamEnding::Full => Self::new(data, total_range_bits),
            StreamEnding::Shortest => Self::new_zero_filled(data, total_range_bits),
        }
    }

    /// A decoder for streams ended by [`ArithmeticEncoder::finish_minimal`]:
    /// it reads zero bits past the end of `data`. It also decodes streams
    /// ended by [`ArithmeticEncoder::finish`].
    ///
    /// A truncated stream no longer fails here, so the container has to
    /// protect the payload length and bytes (as the ECDC chunk CRC does).
    pub fn new_zero_filled(data: Vec<u8>, total_range_bits: u32) -> Result<Self> {
        let mut decoder = Self::new(data, total_range_bits)?;
        decoder.zero_fill = true;
        Ok(decoder)
    }

    /// The bytes [`ArithmeticEncoder::finish_minimal`] would have written
    /// for the symbols decoded so far. Call it after the last symbol of a
    /// stream ended by [`ArithmeticEncoder::finish`]: the decoder then holds
    /// the encoder's final interval, which is all the shorter ending needs.
    pub fn shortest_stream(&self) -> Vec<u8> {
        let window = (self.max_bit + 1) as u32;
        let prefix = self.pulled_bits - (window as usize + self.pending_e3);
        let mut writer = BitWriter::new();
        for index in 0..prefix {
            // Bits the reader never had are zeros it filled in.
            let byte = self.reader.data.get(index / 8).copied().unwrap_or(0);
            writer.push_bit((byte >> (index % 8)) & 1);
        }
        if self.pending_e3 > 0 {
            writer.push_bit(1);
        } else {
            let (value, kept) = shortest_tail(self.low, self.high, window);
            for index in 0..kept {
                writer.push_bit(((value >> (window - 1 - index)) & 1) as u8);
            }
        }
        let mut bytes = writer.finish();
        strip_trailing_zero_bytes(&mut bytes);
        bytes
    }

    pub fn pull_symbols(
        &mut self,
        pdf: &[f64],
        n_bins: usize,
        n_cols: usize,
        fp_scale: i64,
        min_range: i64,
    ) -> Result<Vec<usize>> {
        let mut scratch = CdfScratch::default();
        self.pull_symbols_with_scratch(pdf, n_bins, n_cols, fp_scale, min_range, &mut scratch)
    }

    pub fn pull_symbols_with_scratch(
        &mut self,
        pdf: &[f64],
        n_bins: usize,
        n_cols: usize,
        fp_scale: i64,
        min_range: i64,
        scratch: &mut CdfScratch,
    ) -> Result<Vec<usize>> {
        let mut out = vec![0; n_cols];
        self.pull_symbols_into_with_scratch(
            pdf, n_bins, n_cols, fp_scale, min_range, scratch, &mut out,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pull_symbols_into_with_scratch(
        &mut self,
        pdf: &[f64],
        n_bins: usize,
        n_cols: usize,
        fp_scale: i64,
        min_range: i64,
        scratch: &mut CdfScratch,
        out: &mut [usize],
    ) -> Result<()> {
        if out.len() != n_cols {
            bail!(
                "output symbol count {} does not match pdf column count {}",
                out.len(),
                n_cols,
            );
        }
        let cdf = deterministic_cdf_multi_with_scratch(
            pdf,
            n_bins,
            n_cols,
            self.total_range_bits,
            fp_scale,
            min_range,
            scratch,
        )?;
        for (col, symbol) in out.iter_mut().enumerate() {
            *symbol = self.pull_symbol(cdf, n_bins, n_cols, col)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pull_valid_pdf_symbols_into_with_scratch(
        &mut self,
        pdf: &[f64],
        n_bins: usize,
        n_cols: usize,
        fp_scale: i64,
        min_range: i64,
        scratch: &mut CdfScratch,
        out: &mut [usize],
    ) -> Result<()> {
        if out.len() != n_cols {
            bail!(
                "output symbol count {} does not match pdf column count {}",
                out.len(),
                n_cols,
            );
        }
        let cdf = deterministic_cdf_multi_from_valid_pdf_with_scratch(
            pdf,
            n_bins,
            n_cols,
            self.total_range_bits,
            fp_scale,
            min_range,
            scratch,
        )?;
        for (col, symbol) in out.iter_mut().enumerate() {
            *symbol = self.pull_symbol(cdf, n_bins, n_cols, col)?;
        }
        Ok(())
    }

    fn delta(&self) -> u64 {
        self.high - self.low + 1
    }

    fn flush_common_prefix(&mut self) -> Result<()> {
        while self.max_bit >= 0 {
            let b1 = self.low >> self.max_bit as u32;
            let b2 = self.high >> self.max_bit as u32;
            if b1 == b2 {
                let top = b1 << self.max_bit as u32;
                self.low -= top;
                self.high -= top;
                self.current = self
                    .current
                    .checked_sub(top)
                    .ok_or_else(|| anyhow::anyhow!("arithmetic decoder state underflow"))?;
                self.max_bit -= 1;
                self.pending_e3 = 0;
            } else {
                break;
            }
        }
        while self.max_bit >= 1 {
            let quarter = 1_u64 << (self.max_bit as u32 - 1);
            if self.low >= quarter && self.high < 3 * quarter {
                self.low -= quarter;
                self.high -= quarter;
                self.current = self
                    .current
                    .checked_sub(quarter)
                    .ok_or_else(|| anyhow::anyhow!("arithmetic decoder E3 state underflow"))?;
                self.max_bit -= 1;
                self.pending_e3 += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn pull_symbol(
        &mut self,
        cdf: &[i64],
        n_bins: usize,
        n_cols: usize,
        col: usize,
    ) -> Result<usize> {
        while self.delta() < (1_u64 << self.total_range_bits) {
            let bit = match self.reader.pull_bit() {
                Some(bit) => bit as u64,
                None if self.zero_fill => 0,
                None => bail!("arithmetic stream exhausted"),
            };
            self.pulled_bits += 1;
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.current = (self.current << 1) | bit;
            self.max_bit += 1;
        }

        if self.current < self.low || self.current > self.high {
            bail!("arithmetic decoder value outside active interval");
        }
        let total = 1_u64 << self.total_range_bits;
        let range = self.delta();
        let target = (((self.current - self.low + 1) * total) - 1) / range;
        let mut lo = 0usize;
        let mut hi = n_bins;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let value = cdf[mid * n_cols + col] as u64;
            if target < value {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        if lo >= n_bins {
            bail!("arithmetic decoder binary search failed");
        }
        let symbol = lo;
        let cum_high = cdf[symbol * n_cols + col] as u64;
        let cum_low = if symbol == 0 {
            0
        } else {
            cdf[(symbol - 1) * n_cols + col] as u64
        };
        let base = self.low;
        self.low = base + (range * cum_low) / total;
        self.high = base + (range * cum_high) / total - 1;
        self.flush_common_prefix()?;
        Ok(symbol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic CDF table and symbol stream for termination tests:
    /// skewed columns, so that some symbols cost a fraction of a bit and
    /// others most of the coder's precision.
    fn termination_fixture(seed: &mut u64, n_bins: usize, len: usize) -> (Vec<f64>, Vec<usize>) {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        };
        let mut pdf: Vec<f64> = (0..n_bins)
            .map(|_| ((next() >> 40) as f64 / (1_u64 << 24) as f64).powi(6) + 1e-9)
            .collect();
        let sum: f64 = pdf.iter().sum();
        for value in &mut pdf {
            *value /= sum;
        }
        let symbols = (0..len)
            .map(|_| (next() % n_bins as u64) as usize)
            .collect();
        (pdf, symbols)
    }

    #[test]
    fn shortest_tail_picks_the_value_with_the_most_trailing_zeros() {
        // (low, high, window) -> (value, stored bits)
        assert_eq!(shortest_tail(0, 0, 0), (0, 0));
        assert_eq!(shortest_tail(0, 5, 3), (0, 0));
        assert_eq!(shortest_tail(1, 7, 3), (4, 1));
        assert_eq!(shortest_tail(5, 7, 3), (6, 2));
        assert_eq!(shortest_tail(5, 5, 3), (5, 3));
        assert_eq!(shortest_tail(3, 4, 3), (4, 1));
        // Exhaustive over a small window: the result is in range, and no
        // value in range has more trailing zeros.
        let window = 6_u32;
        for low in 0..(1_u64 << window) {
            for high in low..(1_u64 << window) {
                let (value, kept) = shortest_tail(low, high, window);
                assert!((low..=high).contains(&value));
                let zeros = window - kept;
                assert_eq!(value & ((1_u64 << zeros) - 1), 0);
                let best = (low..=high)
                    .map(|candidate| {
                        if candidate == 0 {
                            window
                        } else {
                            candidate.trailing_zeros().min(window)
                        }
                    })
                    .max()
                    .unwrap();
                assert_eq!(zeros, best, "low {low} high {high}");
            }
        }
    }

    /// The shorter ending decodes to the same symbols, is never longer than
    /// the full one, and is what a decoder of the full stream reconstructs.
    #[test]
    fn minimal_termination_round_trips_and_matches_the_decoder_side_rewrite() -> Result<()> {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let (mut saved, mut streams) = (0_usize, 0_usize);
        for (n_bins, len) in [
            (2_usize, 0_usize),
            (2, 1),
            (5, 3),
            (64, 40),
            (1024, 200),
            (1024, 1624),
        ] {
            for _ in 0..12 {
                let (pdf, symbols) = termination_fixture(&mut seed, n_bins, len);
                let cdf = deterministic_cdf_multi(&pdf, n_bins, 1, 24, 1 << 16, 2)?;
                let encode = |minimal: bool| -> Result<Vec<u8>> {
                    let mut encoder = ArithmeticEncoder::new(24)?;
                    for symbol in &symbols {
                        encoder.push_symbol(*symbol, &cdf, n_bins, 1, 0)?;
                    }
                    Ok(if minimal {
                        encoder.finish_minimal()
                    } else {
                        encoder.finish()
                    })
                };
                let full = encode(false)?;
                let minimal = encode(true)?;
                assert!(minimal.len() <= full.len());
                assert_ne!(minimal.last(), Some(&0));
                saved += full.len() - minimal.len();
                streams += 1;

                let decode = |mut decoder: ArithmeticDecoder| -> Result<(Vec<usize>, Vec<u8>)> {
                    let mut decoded = Vec::with_capacity(len);
                    for _ in 0..len {
                        decoded.push(decoder.pull_symbol(&cdf, n_bins, 1, 0)?);
                    }
                    Ok((decoded, decoder.shortest_stream()))
                };
                // The existing strict decoder on the existing ending.
                let (decoded, rewritten) = decode(ArithmeticDecoder::new(full.clone(), 24)?)?;
                assert_eq!(decoded, symbols);
                assert_eq!(rewritten, minimal);
                // The zero-filling decoder on both endings.
                for stream in [&full, &minimal] {
                    let (decoded, rewritten) =
                        decode(ArithmeticDecoder::new_zero_filled(stream.clone(), 24)?)?;
                    assert_eq!(decoded, symbols);
                    assert_eq!(rewritten, minimal);
                }
            }
        }
        // The full ending carries about two spare bytes per stream.
        assert!(
            saved > streams,
            "saved {saved} bytes over {streams} streams"
        );
        Ok(())
    }

    #[test]
    fn e3_underflow_survives_deep_midpoint_straddles() -> Result<()> {
        // Symbol 1 sits strictly straddling 0.5 with tiny width, driving hundreds
        // of consecutive E3 underflow bits that would overflow u64 without E3.
        let pdf = [0.499_f64, 0.002_f64, 0.499_f64];
        let cdf = deterministic_cdf_multi(&pdf, 3, 1, 24, 1 << 16, 2)?;
        for tail in [vec![], vec![0], vec![2], vec![0, 1, 2, 1, 1, 0]] {
            let mut symbols = vec![1_usize; 40];
            symbols.extend(tail);
            let mut full_enc = ArithmeticEncoder::new(24)?;
            let mut min_enc = ArithmeticEncoder::new(24)?;
            for &sym in &symbols {
                full_enc.push_symbol(sym, &cdf, 3, 1, 0)?;
                min_enc.push_symbol(sym, &cdf, 3, 1, 0)?;
                assert!(
                    full_enc.max_bit <= 25,
                    "E3 must keep max_bit bounded, got {}",
                    full_enc.max_bit
                );
            }
            let full = full_enc.finish();
            let minimal = min_enc.finish_minimal();
            assert!(minimal.len() <= full.len());

            for (strict, stream) in [(true, &full), (false, &full), (false, &minimal)] {
                let mut dec = if strict {
                    ArithmeticDecoder::new(stream.clone(), 24)?
                } else {
                    ArithmeticDecoder::new_zero_filled(stream.clone(), 24)?
                };
                let mut decoded = Vec::with_capacity(symbols.len());
                for _ in 0..symbols.len() {
                    decoded.push(dec.pull_symbol(&cdf, 3, 1, 0)?);
                }
                assert_eq!(decoded, symbols);
                assert_eq!(dec.shortest_stream(), minimal);
            }
        }
        Ok(())
    }

    #[test]
    fn e3_rescaling_matches_unscaled_u128_reference_bit_for_bit() -> Result<()> {
        // Independent unscaled u128 encoder (equivalent to arbitrary-precision Python
        // for streams staying below 120 active bits) to prove E3 changes zero bits.
        fn encode_u128_ref(cdf: &[i64], symbols: &[usize], minimal: bool) -> Vec<u8> {
            let total: u128 = 1_u128 << 24;
            let mut low: u128 = 0;
            let mut high: u128 = 0;
            let mut max_bit: i32 = -1;
            let mut writer = BitWriter::new();
            for &sym in symbols {
                while high - low + 1 < total {
                    low <<= 1;
                    high = (high << 1) | 1;
                    max_bit += 1;
                }
                let range = high - low + 1;
                let cum_high = cdf[sym] as u128;
                let cum_low = if sym == 0 { 0 } else { cdf[sym - 1] as u128 };
                let base = low;
                low = base + (range * cum_low) / total;
                high = base + (range * cum_high) / total - 1;
                while max_bit >= 0 {
                    let b1 = low >> max_bit as u32;
                    let b2 = high >> max_bit as u32;
                    if b1 == b2 {
                        low -= b1 << max_bit as u32;
                        high -= b1 << max_bit as u32;
                        max_bit -= 1;
                        writer.push_bit(b1 as u8);
                    } else {
                        break;
                    }
                }
            }
            if minimal {
                let window = (max_bit + 1) as u32;
                let mut chosen = (low, window);
                for zeros in (1..=window).rev() {
                    let step = 1_u128 << zeros;
                    let value = low.div_ceil(step) * step;
                    if value <= high {
                        chosen = (value, window - zeros);
                        break;
                    }
                }
                let (value, kept) = chosen;
                for index in 0..kept {
                    writer.push_bit(((value >> (window - 1 - index)) & 1) as u8);
                }
                let mut bytes = writer.finish();
                strip_trailing_zero_bytes(&mut bytes);
                bytes
            } else {
                while max_bit >= 0 {
                    writer.push_bit(((low >> max_bit as u32) & 1) as u8);
                    max_bit -= 1;
                }
                writer.finish()
            }
        }

        let pdf = [0.49_f64, 0.02_f64, 0.49_f64];
        let cdf = deterministic_cdf_multi(&pdf, 3, 1, 24, 1 << 16, 2)?;
        for symbols in [
            vec![1; 10],
            vec![1, 1, 1, 1, 1, 1, 1, 1, 0],
            vec![1, 1, 1, 1, 1, 1, 1, 1, 2],
            vec![0, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 0, 2],
        ] {
            let mut full_enc = ArithmeticEncoder::new(24)?;
            let mut min_enc = ArithmeticEncoder::new(24)?;
            for &sym in &symbols {
                full_enc.push_symbol(sym, &cdf, 3, 1, 0)?;
                min_enc.push_symbol(sym, &cdf, 3, 1, 0)?;
            }
            assert_eq!(full_enc.finish(), encode_u128_ref(&cdf, &symbols, false));
            assert_eq!(
                min_enc.finish_minimal(),
                encode_u128_ref(&cdf, &symbols, true)
            );
        }
        Ok(())
    }

    #[test]
    fn valid_pdf_fast_path_matches_the_defensive_cdf_path() {
        let mut seed = 0x517c_c1b7_2722_0a95_u64;
        for (n_bins, n_cols) in [(1_usize, 1_usize), (7, 3), (31, 8), (1024, 8)] {
            let mut pdf = vec![0.0_f64; n_bins * n_cols];
            for col in 0..n_cols {
                let mut sum = 0.0_f64;
                for row in 0..n_bins {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let value = ((seed >> 32) as f64 + 1.0) / (u32::MAX as f64 + 1.0);
                    pdf[row * n_cols + col] = value;
                    sum += value;
                }
                for row in 0..n_bins {
                    pdf[row * n_cols + col] /= sum;
                }
            }

            let mut defensive_scratch = CdfScratch::default();
            let defensive = deterministic_cdf_multi_with_scratch(
                &pdf,
                n_bins,
                n_cols,
                24,
                1 << 13,
                2,
                &mut defensive_scratch,
            )
            .unwrap()
            .to_vec();
            let mut valid_scratch = CdfScratch::default();
            let valid = deterministic_cdf_multi_from_valid_pdf_with_scratch(
                &pdf,
                n_bins,
                n_cols,
                24,
                1 << 13,
                2,
                &mut valid_scratch,
            )
            .unwrap();
            assert_eq!(defensive, valid);
        }
    }

    fn increment_largest_remainders_by_full_sort(
        base: &mut [i64],
        order: &mut [(i64, usize)],
        remainder: usize,
    ) {
        order.sort_by(|left, right| right.cmp(left));
        for &(_, row) in &order[..remainder] {
            base[row] += 1;
        }
    }

    #[test]
    fn remainder_selection_matches_full_sort_exactly() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for n_bins in [1_usize, 2, 3, 7, 31, 256, 1024] {
            for remainder in 0..n_bins {
                let mut order = Vec::with_capacity(n_bins);
                for row in 0..n_bins {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    // Deliberately use a small priority range to exercise ties.
                    let priority = ((seed >> 32) % 17) as i64;
                    order.push((priority, row));
                }

                let mut selected_base = vec![0_i64; n_bins];
                let mut sorted_base = vec![0_i64; n_bins];
                let mut selected_order = order.clone();
                let mut sorted_order = order;
                increment_largest_remainders(&mut selected_base, &mut selected_order, remainder);
                increment_largest_remainders_by_full_sort(
                    &mut sorted_base,
                    &mut sorted_order,
                    remainder,
                );
                assert_eq!(
                    selected_base, sorted_base,
                    "n_bins={n_bins} remainder={remainder}"
                );
            }
        }
    }

    #[test]
    fn cdf_scratch_reuse_matches_fresh_storage_across_shapes() {
        let cases = [
            (3_usize, 2_usize, vec![0.7, 0.0, 0.2, 0.0, 0.1, 0.0]),
            (5, 1, vec![0.125, 0.25, 0.375, 0.125, 0.125]),
            (2, 4, vec![0.1, 0.2, 0.3, 0.4, 0.9, 0.8, 0.7, 0.6]),
            (1, 1, vec![1.0]),
        ];
        let mut scratch = CdfScratch::default();

        for _ in 0..2 {
            for (n_bins, n_cols, pdf) in &cases {
                let expected =
                    deterministic_cdf_multi(pdf, *n_bins, *n_cols, 24, 1 << 13, 2).unwrap();
                let actual = deterministic_cdf_multi_with_scratch(
                    pdf,
                    *n_bins,
                    *n_cols,
                    24,
                    1 << 13,
                    2,
                    &mut scratch,
                )
                .unwrap();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn arithmetic_roundtrip_matches_symbols() {
        let pdf = vec![
            0.7, 0.2, 0.1, //
            0.2, 0.5, 0.2, //
            0.1, 0.3, 0.7, //
        ];
        let symbols = vec![0, 1, 2];
        let mut encoder = ArithmeticEncoder::new(24).unwrap();
        encoder
            .push_pdf_symbols(&pdf, 3, 3, &symbols, 1 << 13, 2)
            .unwrap();
        let bytes = encoder.finish();

        let mut decoder = ArithmeticDecoder::new(bytes, 24).unwrap();
        let decoded = decoder.pull_symbols(&pdf, 3, 3, 1 << 13, 2).unwrap();
        assert_eq!(decoded, symbols);
    }
}
