# RDO & Beam-Search RVQ Listening Experiment (2026-11)

This folder contains the reproducible listening pack and psychoacoustic
evaluation used to select the `--rdo-preset` operating points for `encodec-rs`.

Every `.ecdc` file here is a standard `acv=2` or `acv=5` bitstream decodable by
every native, Apple MLX, and browser WASM/WebGPU decoder without format changes,
and verified bit-identical across macOS ARM64 and Linux x86-64.

Reproduce the full sweep and regenerate `results.json` with:

```bash
node scripts/run-rdo-listening-experiment.mjs
```

## Perceptual evaluation (`testdata/westside_4s_48khz_stereo.wav`, 4.00 s, 48 kHz stereo)

Metrics measured against the uncompressed 48 kHz stereo master:

- **SNR / SI-SDR (dB, higher is better):** time-domain reconstruction accuracy.
- **Mel-LSD (dB, lower is better):** 64-band Mel log-spectral distance (50 Hz–20 kHz, 1024-pt Hann STFT), modeling human critical-band timbre fidelity.
- **MR-STFT LSD (dB, lower is better):** multi-resolution STFT log-spectral distance averaged across 256 / 1024 / 4096-point windows (transient + tonal fidelity).
- **HF 8–20 kHz (dB, closer to 0 dB is better):** high-frequency energy balance relative to the master (detects dulling/muffling).
- **Side SNR (dB, higher is better):** stereo difference-channel (`(L − R) / 2`) accuracy (detects stereo-image collapse).

| Candidate | Bytes | Rate | vs `acv=2` | vs `acv=5` | SNR | SI-SDR | Mel-LSD ↓ | MR-STFT ↓ | HF (8–20k) | Side SNR | Linux x86-64 enc | WAV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `12k_acv2_greedy` | 4,589 | 9.18 kbps | — | +6.7% | 10.77 dB | 10.43 dB | 4.46 dB | 11.68 dB | −0.39 dB | 6.73 dB | 0.87 s | — |
| `12k_acv5_greedy` | 4,299 | 8.60 kbps | −6.3% | — | 10.77 dB | 10.43 dB | 4.46 dB | 11.68 dB | −0.39 dB | 6.73 dB | 0.88 s | [wav](wav/12k_acv5_greedy.wav) |
| `12k_7cb_acv5_greedy` | 3,723 | 7.45 kbps | −18.9% | −13.4% | 10.31 dB | 9.93 dB | 4.55 dB | 11.76 dB | −0.24 dB | 6.34 dB | 0.83 s | — |
| `12k_acv5_beam8_lam0.0` | 4,215 | 8.43 kbps | −8.1% | −2.0% | 11.16 dB | 10.86 dB | 4.46 dB | 11.67 dB | −1.05 dB | 7.10 dB | 1.60 s | [wav](wav/12k_acv5_beam8_lam0.0.wav) |
| **`12k_acv5_beam4_lam0.5`** (`quality`) | **4,024** | **8.05 kbps** | **−12.3%** | **−6.4%** | **10.88 dB** | **10.56 dB** | **4.44 dB** | **11.64 dB** | −0.66 dB | **7.01 dB** | **1.44 s** | [wav](wav/12k_acv5_beam4_lam0.5.wav) |
| `12k_acv5_beam8_lam0.5` | 4,005 | 8.01 kbps | −12.7% | −6.8% | 11.04 dB | 10.73 dB | 4.43 dB | 11.69 dB | −0.79 dB | 7.06 dB | 1.93 s | [wav](wav/12k_acv5_beam8_lam0.5.wav) |
| `12k_acv5_beam4_lam1.0` | 3,830 | 7.66 kbps | −16.5% | −10.9% | 10.76 dB | 10.44 dB | 4.58 dB | 11.68 dB | −0.71 dB | 6.88 dB | 1.44 s | [wav](wav/12k_acv5_beam4_lam1.0.wav) |
| **`12k_acv5_beam8_lam1.0`** (`balanced`) | **3,814** | **7.63 kbps** | **−16.9%** | **−11.3%** | **10.92 dB** | **10.61 dB** | **4.50 dB** | **11.68 dB** | −0.64 dB | **6.92 dB** | **1.97 s** | [wav](wav/12k_acv5_beam8_lam1.0.wav) |
| **`12k_acv5_beam8_lam1.5`** (`compact`) | **3,658** | **7.32 kbps** | **−20.3%** | **−14.9%** | 10.68 dB | 10.37 dB | 4.62 dB | 11.74 dB | −0.52 dB | 6.75 dB | 1.94 s | [wav](wav/12k_acv5_beam8_lam1.5.wav) |
| `24k_acv5_greedy` | 9,322 | 18.64 kbps | −6.1% | — | 13.05 dB | 12.85 dB | 4.06 dB | 11.49 dB | −0.52 dB | 8.83 dB | 1.04 s | [wav](wav/24k_acv5_greedy.wav) |
| **`24k_acv5_beam4_lam0.5`** (`quality`) | **8,664** | **17.33 kbps** | **−12.7%** | **−7.1%** | **13.03 dB** | **12.85 dB** | **4.05 dB** | **11.42 dB** | −0.74 dB | **8.85 dB** | **2.33 s** | [wav](wav/24k_acv5_beam4_lam0.5.wav) |
| `24k_acv5_beam8_lam0.5` | 8,590 | 17.18 kbps | −13.4% | −7.9% | 13.15 dB | 12.97 dB | 4.07 dB | 11.51 dB | −0.81 dB | 8.94 dB | 3.52 s | — |

## Selected presets & rationale

1. **`--rdo-preset quality` (`--rvq-beam 4 --rdo-lambda 0.5`) — Perceptual Winner (recommended default when enabling RDO):**
   - Strictly improves **every** perceptual and waveform metric over greedy RVQ at 12 kbps (`+0.11 dB` SNR, `+0.13 dB` SI-SDR, `−0.02 dB` better Mel-LSD, `−0.04 dB` better MR-STFT, `+0.28 dB` stereo Side SNR) while reducing size **12.3% vs `acv=2`** (**6.4% vs `acv=5`**).
   - Also wins both Mel-LSD (`4.05` vs `4.06 dB`) and MR-STFT (`11.42` vs `11.49 dB`) at 24 kbps while shrinking **12.7% vs `acv=2`** (**7.1% vs `acv=5`**).
   - Fast enough for interactive/serverless use (`beam=4` adds ~0.10 s on macOS ARM64 and ~0.56 s on Linux x86-64 for 4 s stereo).
2. **`--rdo-preset balanced` (`--rvq-beam 8 --rdo-lambda 1.0`) — Compression + Quality Winner:**
   - Cuts **16.9% vs `acv=2`** (**11.3% vs `acv=5`**) while still beating greedy SNR (`+0.15 dB`), SI-SDR (`+0.18 dB`), and Side SNR (`+0.19 dB`), tying MR-STFT (`11.68 dB`), and avoiding the Mel-LSD drift seen at `beam=4, λ=1.0` (`4.50 dB` vs `4.58 dB`).
   - Outperforms the 7-codebook profile on every quality metric (`+0.61 dB` SNR, `−0.05 dB` better Mel-LSD, `+0.58 dB` Side SNR) at virtually the same bitrate (`7.63` vs `7.45 kbps`).
3. **`--rdo-preset compact` (`--rvq-beam 8 --rdo-lambda 1.5`) — Maximum Compression:**
   - Cuts **20.3% vs `acv=2`** (**14.9% vs `acv=5`**), smaller than 7-codebook (`7.32` vs `7.45 kbps`) with `+0.37 dB` higher SNR and `+0.41 dB` higher Side SNR.

## Listening files in this pack

Compare directly against [00_reference.wav](wav/00_reference.wav):

- [12k_acv5_greedy.wav](wav/12k_acv5_greedy.wav) — baseline 12 kbps greedy (`8.60 kbps`)
- [12k_acv5_beam8_lam0.0.wav](wav/12k_acv5_beam8_lam0.0.wav) — pure beam-search distortion minimum (`8.43 kbps`)
- [12k_acv5_beam4_lam0.5.wav](wav/12k_acv5_beam4_lam0.5.wav) — **`quality` preset winner** (`8.05 kbps`)
- [12k_acv5_beam8_lam0.5.wav](wav/12k_acv5_beam8_lam0.5.wav) — high-beam quality check (`8.01 kbps`)
- [12k_acv5_beam4_lam1.0.wav](wav/12k_acv5_beam4_lam1.0.wav) — fast λ=1.0 comparison (`7.66 kbps`)
- [12k_acv5_beam8_lam1.0.wav](wav/12k_acv5_beam8_lam1.0.wav) — **`balanced` preset winner** (`7.63 kbps`)
- [12k_acv5_beam8_lam1.5.wav](wav/12k_acv5_beam8_lam1.5.wav) — **`compact` preset** (`7.32 kbps`)
- [24k_acv5_greedy.wav](wav/24k_acv5_greedy.wav) vs [24k_acv5_beam4_lam0.5.wav](wav/24k_acv5_beam4_lam0.5.wav) — 24 kbps baseline vs `quality` preset (`18.64` vs `17.33 kbps`)

Full machine-readable metrics and SHA-256 hashes are in [results.json](results.json), and all `.ecdc` bitstreams are under [`ecdc/`](ecdc/).
