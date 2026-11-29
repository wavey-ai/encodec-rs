# Cross-architecture parity

`encodec-rs` encodes and decodes both `acv=2` and `acv=5` streams deterministically
across macOS ARM64 (`aarch64`) and Linux x86-64 (`x86_64`), and builds the
entropy runtime cleanly for `wasm32` (both scalar and `simd128`).

## What guarantees cross-OS decoding

A neural encoder or decoder difference of 1 ULP cannot break decoding: it only
produces slightly different valid RVQ codes or reconstructed PCM. The fragile
boundary is the entropy path (q8 LM, `ELMX0001` extension, probability
quantization, deterministic CDF, and arithmetic coding), where a 1-ULP shift
that crosses a logit quantization boundary desynchronizes the arithmetic
decoder.

`encodec-rs` locks that boundary across OS and CPU architectures with five
invariants:

- **Pinned pure-Rust math (`libm = "=0.2.16"`).** `exp`, `erf`, `roundf`, and
  `floor` in `quantized_lm.rs`, `entropy.rs`, and `arithmetic.rs` call pinned
  pure-Rust `libm` routines rather than OS `libm` (`libSystem`, `glibc`,
  `musl`, or `UCRT`).
- **Thread FP-control guard (`src/fp_env.rs`).** `Ieee754Guard` clears FTZ/DAZ
  and enforces IEEE-754 Round-to-Nearest-Even in `FPCR` (AArch64) and `MXCSR`
  (`stmxcsr`/`ldmxcsr` on x86-64) on entry to LM and entropy code, restoring
  the caller's register on drop. Audio/DSP threads that enable FTZ/DAZ cannot
  flush subnormal intermediates differently from standard threads.
- **Exact integer dot products and E3 arithmetic rescaling.** All quantized LM
  dot products accumulate in exact `i64` across scalar, NEON, AArch64 `sdot`,
  x86-64 `avx2`, and WASM `simd128`. `ArithmeticEncoder` and `ArithmeticDecoder`
  use exact E3 follow-bit rescaling so consecutive midpoint straddles keep
  `max_bit <= 25` and match arbitrary-precision arithmetic coding bit-for-bit
  for both `StreamEnding::Full` (`acv=2`) and `StreamEnding::Shortest` (`acv=5`).
- **Full `ELMX0001` base verification.** `QuantizedLmWeights::from_bytes_with_extension`
  verifies both the CRC-32 and the SHA-256 of the base `lm_weights_q8.bin`
  before applying an extension; the browser WebGPU ECDC decoder verifies `lmh`
  for both `acv=2` and `acv=5`.
- **Shared C neural kernels with `-ffp-contract=off`.** `scripts/kernels/native/wasm_simd128.h`
  provides matching AArch64 NEON and x86-64 SSE4.1 shims compiled with
  `-ffp-contract=off`, so native encode and decode execute the same
  floating-point order on both architectures.

## Measured macOS ARM64 ↔ Linux x86-64 matrix

Measured on 2026-11-28 using `testdata/westside_4s_48khz_stereo.wav` (4.00 s,
192,000 stereo frames, 48 kHz) across all five shipped fixed profiles and both
entropy versions (`acv=2` and `acv=5`):

- **macOS host:** Apple Silicon (`aarch64-apple-darwin`), native C/NEON neural
  kernels + AArch64 `sdot` q8 LM.
- **Linux host:** Linode Arch Linux (`Linux 7.3.4-arch1-2 x86_64`, `rustc 1.100.0`),
  native C/SSE4.1 neural kernels + scalar q8 LM.

Every pair of independently encoded `.ecdc` files matched byte-for-byte
(identical size and SHA-256), and every cross-OS decode (`macOS → Linux` and
`Linux → macOS`, 20/20 cells) produced a bit-identical float32 WAV (`cmp -s`):

| Profile | `acv` | Bytes | ECDC SHA-256 (macOS == Linux) | Decoded WAV SHA-256 (both hosts & both cross-decodes) | macOS enc / dec | Linux x86-64 enc / dec |
|---|---:|---:|---|---|---:|---:|
| `encodec_48khz_3kbps_1333ms` | 2 | 1,200 | `43feb8059438a005d2f04a2dd5138fbba23f86bac921f5a4fcf3ff159dce9021` | `b19ab9846b65e1908694f80cff3aefc1c28a0ca02ad72394cb917b4223244a75` | 4.35 s / 6.46 s | 2.77 s / 2.60 s |
| `encodec_48khz_3kbps_1333ms` | 5 | 1,107 | `5b5837a3db9610d063d450d67794d0163ce743310e405115d4a60b34bf1047ce` | `b19ab9846b65e1908694f80cff3aefc1c28a0ca02ad72394cb917b4223244a75` | 10.30 s / 4.96 s | 3.01 s / 2.87 s |
| `encodec_48khz_6kbps_1333ms` | 2 | 2,218 | `6ef8ff3f8c40eed233198e231c2632d265b839d766982c77aa3918eb0f1b64b9` | `c610bf1ca2814c3f79711d04c385503bb02c73dd3d7049e953a3f3e716c85889` | 4.81 s / 4.01 s | 2.96 s / 2.75 s |
| `encodec_48khz_6kbps_1333ms` | 5 | 2,079 | `0eab35749a346724ea5efd619dcfa1ba345fdb0388b67916c301a6ea76122095` | `c610bf1ca2814c3f79711d04c385503bb02c73dd3d7049e953a3f3e716c85889` | 3.88 s / 2.76 s | 3.30 s / 3.08 s |
| `encodec_48khz_12kbps_7cb_1333ms` | 2 | 3,980 | `d3b5c1bf1dc89bc67c9b693859f9faf0a16103c84edf0dbc22bf1fbb6693e390` | `07224d59a3c81c81b97d65a158a0f590665cbf740a3a0a094fd68ad3bee8296d` | 2.76 s / 2.73 s | 3.34 s / 3.04 s |
| `encodec_48khz_12kbps_7cb_1333ms` | 5 | 3,723 | `abaa7e2411e0868f6e97c85ac7b33549cdb07ad59a07f4707c1735ded8d2455b` | `07224d59a3c81c81b97d65a158a0f590665cbf740a3a0a094fd68ad3bee8296d` | 2.33 s / 1.99 s | 3.70 s / 3.53 s |
| `encodec_48khz_12kbps_1333ms` | 2 | 4,589 | `4a5ca2259f63a2fa95dff9579432b25f7c5748a5654c3be9664ac58286427090` | `7a195ca6b27096e7b3332def7f8f6b68695f36a6c7211680238188bf7911f7d1` | 2.23 s / 2.62 s | 3.42 s / 3.19 s |
| `encodec_48khz_12kbps_1333ms` | 5 | 4,299 | `c8e56130dafaad0cc04e30d6ccbbd56f756f75f32c878e5e81fa364485872839` | `7a195ca6b27096e7b3332def7f8f6b68695f36a6c7211680238188bf7911f7d1` | 2.17 s / 2.10 s | 3.92 s / 4.06 s |
| `encodec_48khz_24kbps_1333ms` | 2 | 9,923 | `62b7203c5181c4c2a643784c332291f34bd8535996a4cd96d835fe54ad34d7a0` | `4f417a62f337d26384e0d3033e2dbd4db061234c6bcd9d5cbbf20005e27f1ed3` | 2.80 s / 1.87 s | 4.51 s / 4.21 s |
| `encodec_48khz_24kbps_1333ms` | 5 | 9,322 | `47f3603dde1c639fe3db9d96b139786fbad1f531e052ff5eb38da0abd901572a` | `4f417a62f337d26384e0d3033e2dbd4db061234c6bcd9d5cbbf20005e27f1ed3` | 2.20 s / 2.06 s | 5.04 s / 4.72 s |

Timings above were collected on active hosts without CPU pinning (single-chunk
CLI encode and scalar x86-64 LM baseline) and include process startup and bundle
loading.

### Post-optimisation & RDO cross-arch verification (AVX2 + parallel neural/LM)

After adding runtime-detected x86-64 AVX2 q8 LM kernels (`src/quantized_lm.rs`),
chunk-parallel native C neural encode/decode (`src/native_kernel.rs`),
encoder-only cold-start loading, GPU/CPU-pipelined LM encoding (`src/ecdc.rs`),
and encoder-side RDO beam search (`--rdo-preset`, `--rdo-lambda`, `--rvq-beam`),
re-verified on 2026-11-29 between Apple Silicon macOS ARM64 and Linode Arch
Linux x86-64 (`westside_4s_48khz_stereo.wav`, `acv=5`):

| Profile & mode | Bytes | ECDC SHA-256 (macOS == Linux == 1T) | Decoded WAV SHA-256 (macOS == Linux) | Linux x86-64 enc / dec |
|---|---:|---|---|---:|
| `12kbps` greedy (auto) | 4,299 | `c8e56130dafaad0cc04e30d6ccbbd56f756f75f32c878e5e81fa364485872839` | `7a195ca6b27096e7b3332def7f8f6b68695f36a6c7211680238188bf7911f7d1` | **0.84 s / 0.79 s** |
| `12kbps` greedy (`ENCODEC_RS_THREADS=1`) | 4,299 | `c8e56130dafaad0cc04e30d6ccbbd56f756f75f32c878e5e81fa364485872839` | `7a195ca6b27096e7b3332def7f8f6b68695f36a6c7211680238188bf7911f7d1` | **2.31 s / 2.04 s** |
| `24kbps` greedy (auto) | 9,322 | `47f3603dde1c639fe3db9d96b139786fbad1f531e052ff5eb38da0abd901572a` | `4f417a62f337d26384e0d3033e2dbd4db061234c6bcd9d5cbbf20005e27f1ed3` | **1.06 s / 0.99 s** |
| `12kbps` `--rdo-preset quality` (`b=4, λ=0.5`) | 4,024 | `9feaa9ddfc82efbf2c79bb9c6b8300b91050fa6673b26b01a346e7f6ad2382c4` | verified (`docs/listening-experiments/rdo-2026-11/`) | **1.44 s / 0.79 s** |
| `12kbps` `--rvq-beam 4 --rdo-lambda 1.0` | 3,830 | `08a34c14473d60c1988975947e1ae890e1bee37b126795942c44576803adedbc` | `47173f4befce05d4e2981466d1366aa538cc40a109b7d68938c70c2554d76272` | **1.41 s / 0.82 s** |
| `12kbps` `--rdo-preset balanced` (`b=8, λ=1.0`) | 3,814 | `de6624064c0a1173f997bbff099b8b1c91d3eca8b8327f3e945c36b66d4e5d2d` | `ef60e496e8ca4f8b5b87bbc664f8321b904a7e9a645836cac192e2ee62107740` | **1.96 s / 0.80 s** |
| `24kbps` `--rdo-preset quality` (`b=4, λ=0.5`) | 8,664 | `ca5dd0747db1f347d12fc9bb2d6ded86b7b2d6bfd7147ec7c892106030d6a1e7` | `486dc1dcc9f3163d73853a0734cf333aefc50537dfe8211ed2af472f663e4789` | **2.20 s / 0.95 s** |

## Automated verification and CI

- **Synthetic golden vectors (`tests/cross_arch_determinism.rs`)**: Builds a
  self-contained `ELMQ0001` + `ELMX0001` model in memory (no external bundle
  files required) and asserts locked SHA-256 digests for `acv=2` and `acv=5`
  streams, exact code recovery, and rejection of corrupted `ELMX0001` SHA-256
  headers.
- **Fixture emit/verify harness (`tests/cross_arch_determinism.rs`)**: Set
  `ENCODEC_CROSS_ARCH_EMIT_DIR` on one OS/arch to emit `westside_acv2.ecdc` and
  `westside_acv5.ecdc`, and `ENCODEC_CROSS_ARCH_VERIFY_DIR` on another OS/arch
  to assert bit-identical codes, streams, and decoded PCM.
- **GitHub Actions CI (`.github/workflows/cross-arch-ci.yml`)**: Runs unit,
  golden-vector, and `fine_grid_bitstream` suites across `macos-14` (ARM64),
  `ubuntu-latest` (x86-64), `ubuntu-24.04-arm` (ARM64), and `wasm32` (scalar
  and `simd128`), then cross-decodes macOS and Linux artifacts in both
  directions.

Run locally:

```bash
cargo test --release --features ecdc,seam,native-kernel --lib
cargo test --release --features ecdc,seam,native-kernel --test cross_arch_determinism --test fine_grid_bitstream
cargo check --lib --target wasm32-unknown-unknown --features wasm
RUSTFLAGS="-C target-feature=+simd128" cargo check --lib --target wasm32-unknown-unknown --features wasm
```

## Remaining work before making `acv=5` the default

- Run full browser WebGPU qualification (Chrome/WebKit) on the refreshed
  `dist/wasm-fixed-bundles/` package (`pkg` and runtime JS scripts are now
  updated and verified for `acv=2`/`acv=5` parity under Node/V8 WASM SIMD128).
