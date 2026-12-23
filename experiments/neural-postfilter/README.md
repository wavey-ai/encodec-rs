# Decoder-only neural post-filter experiment

Status: closed as a no-go on 2026-12-23.

## Question

Can a small, client-ready (~5–7 MB FP16) decoder-only neural post-filter trained
directly on `encodec-rs` round-trips improve the high-frequency stereo width and
top-end extension of the 48 kHz EnCodec decode without adding bitstream overhead
or retraining the codec?

## Fixture and zero-leakage split

- Holdout evaluation fixture: `WESTSIDE_V2_MIX 4 CONFIRMATION_140323.wav`
  (48 kHz stereo, 192.936 s, `-13.814 LUFS`), strictly excluded from training
  along with all other Westside mixes/masters.
- EnCodec payloads:
  - `12 kbps` bundle: `257,399` bytes (`10.673 kbps`)
  - `6 kbps` bundle: `125,002` bytes (`5.183 kbps`)
- Training pairs: 14 non-Westside 48 kHz / 24-bit stereo confirmation mixes and
  BG masters (7 songs x 2 versions = 45.85 min) encoded and decoded through the
  exact `encodec-rs` custom SIMD WASM runtime at both `12 kbps` and `6 kbps`
  (28 pairs total, 91.7 min).

Source audio, decoded WAV files, model checkpoints (`.safetensors`), and work
artifacts remain under the ignored `target/experiments/neural-postfilter/` tree
and are not committed.

## Candidates

All models protect `0–3 kHz` Mid and `>20.5 kHz` ultrasonic frequencies as exact
EnCodec pass-through and operate at 48 kHz stereo:

- `encodec_baseline`: unmodified `encodec-rs` decode.
- `v1_gan_best` (`EcdcGanPostNet`, `3.04M` params, `6.09 MB` FP16): 1-step
  `freq_pack=4` cubic-compressed M/S complex-STFT U-Net with envelope-gated HF
  excitation and a 3-scale Mid/Side PatchGAN discriminator.
- `v1_flow_best` (`EcdcFlowPostNet`, `3.41M` params, `6.82 MB` FP16): 2-step
  conditional flow matching over cubic-compressed M/S complex STFT.
- `v1_flow_cons` (`EcdcFlowV2`, `train_v2.py`): diagnostic follow-up adding
  time-domain-encoded STFT-consistent prior noise, explicit STFT consistency
  projection loss (`L_cons`), and short-hop (`hop=64/32`) modulation loss.
  Aborted at `VAL@300` when `hop93` remained `+23.7 dB`.
- `v2_carrier_best` (`EcdcCarrierNet`, `2.78M` params, `5.58 MB` FP16): 1-step
  native `F=1024` bilinear U-Net predicting 11 smooth real-valued gains over
  time-domain audio carriers (flat Schroeder allpass decorrelators, 63-tap
  Hilbert 90-deg shifter, alias-free SSB harmonic upward shifters, and gated
  time-domain noise) so complex phase is never hallucinated.

## Results (held-out `WESTSIDE_V2`)

### 12 kbps (`10.673 kbps` payload)

| Candidate | FP16 MB | Speed (M4) | SNR dB | SI-SDR dB | LSD dB | Log-Mel ↓ | Bark Lo/HF ↓ | 4–8k S/M Δ | 8–16k S/M Δ (IACC) | 16–20k LSD ↓ | `hop93` click | 512-cycle pulsing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `encodec_baseline` | — | — | 8.00 | 7.36 | 13.76 | 3.06 | 2.02 / 3.48 | -22.65 dB | -15.76 dB (0.995) | 21.63 | *(ref +0.3 dB)* | *(ref 1.07x)* |
| `v1_gan_best` | 6.09 | 7.4x RT | 7.53 | 6.86 | 11.41 | 2.67 | 2.13 / 3.34 | -3.42 dB | -3.76 dB (0.916) | 10.65 | **+14.3 dB** | **2.26x** |
| `v1_flow_best` | 6.82 | 4.7x RT | 7.73 | 7.07 | 11.41 | 2.63 | 2.02 / 3.33 | -2.77 dB | -0.91 dB (0.840) | 11.08 | **+22.2 dB** | **10.22x** |
| `v2_carrier_best` | 5.58 | 18.2x RT | 7.61 | 6.94 | 11.09 | 2.57 | 2.08 / 3.33 | -4.09 dB | -3.92 dB (0.917) | 9.66 | +0.3 dB | 1.10x |

### 6 kbps (`5.183 kbps` payload)

| Candidate | FP16 MB | Speed (M4) | SNR dB | SI-SDR dB | LSD dB | Log-Mel ↓ | Bark Lo/HF ↓ | 4–8k S/M Δ | 8–16k S/M Δ (IACC) | 16–20k LSD ↓ | `hop93` click | 512-cycle pulsing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `encodec_baseline` | — | — | 6.40 | 5.43 | 13.92 | 3.46 | 2.54 / 3.69 | -23.21 dB | -16.32 dB (0.995) | 21.90 | — | — |
| `v1_gan_best` | 6.09 | 10.7x RT | 6.15 | 5.15 | 11.52 | 3.02 | 2.56 / 3.56 | -4.15 dB | -4.28 dB (0.923) | 10.84 | — | — |
| `v1_flow_best` | 6.82 | 6.5x RT | 6.25 | 5.26 | 11.56 | 3.02 | 2.50 / 3.53 | -3.80 dB | -1.82 dB (0.868) | 11.43 | — | — |
| `v2_carrier_best` | 5.58 | 19.2x RT | 6.17 | 5.17 | 11.22 | 2.94 | 2.56 / 3.54 | -4.62 dB | -4.29 dB (0.923) | 9.84 | +0.9 dB | 1.07x |

## Listening findings and failure analysis

Sample-aligned, LUFS-matched A/B listening (`ab_player.mjs`) exposed a sharp gap
between spectral metrics and actual sound quality:

1. **Why v1 complex-STFT models clicked (`+14.3` to `+22.2 dB` at `93.75 Hz`):**
   Under magnitude and stereo-ratio losses, a `Conv2d` U-Net predicting raw
   complex `(Re, Im)` bins collapses cross-frequency phase (`dPhi ~= 0 deg`
   instead of `[0, +90, 180, -90 deg]` for `k mod 4`). In `iSTFT` (`hop=512`),
   adjacent bins sum in-phase at every 512-sample frame center (`10.22x`
   pulsing) and cancel 96% of `k % 4 == 2` bins (`E(k%4) = [2.49, 0.78, 0.04, 0.69]`),
   producing an audible rhythmic shadow/clicking distortion at `48000/512 = 93.75 Hz`.
2. **Why `v2_carrier_best` still sounded worse despite eliminating the click:**
   Time-domain carrier masking eliminated the `93.75 Hz` modulation completely
   (`+0.3 dB`, `1.10x`, `dPhi = [-0.8, 89.3, -179.7, -90.4 deg]`) and achieved
   the lowest `Log-Mel` (`2.57`) and `16–20 kHz LSD` (`9.66`) of any tested
   model. However, inspecting its learned gains showed `g_ss(S) = 2.57x`
   (`+8.2 dB`, pegged against the gain ceiling) on EnCodec's quantized `4–16 kHz`
   Side chatter, plus allpass/Hilbert leakage of center-panned vocals and snare
   into Side (`g_sd2 = -0.15`, `g_sdh` up to `1.49`) and HF noise (`g_sn = 0.096`).
   Perceptually, this sounded phasey, hissy, and noticeably worse than raw EnCodec.
3. **Key perceptual baseline takeaway:**
   Direct A/B listening showed the unmodified `encodec-rs` 12 kbps decode is
   **warmer and more cohesive** than any blind post-filter, with its main
   weakness simply being a slightly tight stereo spread.

## Decision

Do not integrate a decoder-only neural post-filter into ECDC.

Keep the current EnCodec decode output as-is. Blindly hallucinating discarded
`4–16 kHz` stereo Side and `16–20 kHz` air after decoding improves spectral
distances on paper while trading EnCodec's warm, tight decode for clicking,
phase smearing, or amplified quantization chatter.

## Frame-aligned A/B UI

`ui/index.html` provides a sample-locked 48 kHz Web Audio A/B deck (pure-JS
16/24/32-bit WAV decoder, 0-sample-drift parallel voices, LUFS/RMS level
matching, `O` Original toggle, Blind shuffle mode, 8s cue loop, real-time
oscilloscope + meters, and a `Stereo / Side Only / HF > 8k / Mid / Mono`
monitor matrix).

Run it locally against generated experiment outputs or drop any 2+ aligned
48 kHz WAVs directly onto the page:

```bash
node experiments/neural-postfilter/ab_player.mjs --port 4848
```

## Files

- `ui/index.html`: standalone frame-aligned 48 kHz Web Audio A/B listening UI.
- `ab_player.mjs`: local HTTP server exposing `ui/index.html` and optional WAV outputs.
- `model.py`: v1 `EcdcGanPostNet` and `EcdcFlowPostNet` complex-STFT models.
- `losses.py`: multi-resolution Mid/Side STFT loss and 3-scale PatchGAN discriminator.
- `carrier_net.py`: v2 `EcdcCarrierNet` time-domain carrier-masking model.
- `metrics.py`: standalone objective, psychoacoustic, and `93.75 Hz` click forensics.
- `build_dataset.py`: generates exact `encodec-rs` WASM 12k/6k round-trip training pairs.
- `train_shootout.py`, `train_v2.py`, `train_carrier.py`: training scripts.
- `eval_shootout.py`, `eval_carrier.py`: full-track holdout evaluation scripts.
- `results.json`: compact machine-readable metrics record (no audio or weights).
