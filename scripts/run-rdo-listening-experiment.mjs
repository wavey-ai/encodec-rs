#!/usr/bin/env node
/**
 * Generates the RDO listening experiment pack and computes objective +
 * psychoacoustic perceptual metrics (MR-STFT LSD, 64-band Mel LSD, HF 8-20 kHz
 * balance, Mid/Side stereo SNR, Segmental SNR, Waveform SNR, SI-SDR).
 */

import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(fileURLToPath(new URL("..", import.meta.url)));
const cliBin = path.join(repoRoot, "target", "release", "encodec-rs");
const bundlesRoot = path.join(repoRoot, "dist", "wasm-fixed-bundles", "bundles");
const refWavPath = path.join(repoRoot, "testdata", "westside_4s_48khz_stereo.wav");
const outDir = path.join(repoRoot, "docs", "listening-experiments", "rdo-2026-11");
const ecdcOutDir = path.join(outDir, "ecdc");
const wavOutDir = path.join(outDir, "wav");

fs.mkdirSync(ecdcOutDir, { recursive: true });
fs.mkdirSync(wavOutDir, { recursive: true });

const CANDIDATES = [
  { id: "12k_acv2_greedy", profile: "encodec_48khz_12kbps_1333ms", acv: 2, beam: 1, lambda: 0.0, saveWav: false },
  { id: "12k_acv5_greedy", profile: "encodec_48khz_12kbps_1333ms", acv: 5, beam: 1, lambda: 0.0, saveWav: true },
  { id: "12k_7cb_acv5_greedy", profile: "encodec_48khz_12kbps_7cb_1333ms", acv: 5, beam: 1, lambda: 0.0, saveWav: false },
  { id: "12k_acv5_beam8_lam0.0", profile: "encodec_48khz_12kbps_1333ms", acv: 5, beam: 8, lambda: 0.0, saveWav: true },
  { id: "12k_acv5_beam4_lam0.5", profile: "encodec_48khz_12kbps_1333ms", acv: 5, beam: 4, lambda: 0.5, saveWav: true },
  { id: "12k_acv5_beam8_lam0.5", profile: "encodec_48khz_12kbps_1333ms", acv: 5, beam: 8, lambda: 0.5, saveWav: true },
  { id: "12k_acv5_beam4_lam1.0", profile: "encodec_48khz_12kbps_1333ms", acv: 5, beam: 4, lambda: 1.0, saveWav: true },
  { id: "12k_acv5_beam8_lam1.0", profile: "encodec_48khz_12kbps_1333ms", acv: 5, beam: 8, lambda: 1.0, saveWav: true },
  { id: "12k_acv5_beam8_lam1.5", profile: "encodec_48khz_12kbps_1333ms", acv: 5, beam: 8, lambda: 1.5, saveWav: true },
  { id: "24k_acv5_greedy", profile: "encodec_48khz_24kbps_1333ms", acv: 5, beam: 1, lambda: 0.0, saveWav: true },
  { id: "24k_acv5_beam4_lam0.5", profile: "encodec_48khz_24kbps_1333ms", acv: 5, beam: 4, lambda: 0.5, saveWav: true },
  { id: "24k_acv5_beam8_lam0.5", profile: "encodec_48khz_24kbps_1333ms", acv: 5, beam: 8, lambda: 0.5, saveWav: false },
];

function readWavPlanar(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
    throw new Error(`Not a RIFF/WAVE file: ${filePath}`);
  }
  let offset = 12;
  let fmt = null;
  let data = null;
  while (offset + 8 <= buf.length) {
    const id = buf.toString("ascii", offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    const body = offset + 8;
    if (id === "fmt ") {
      fmt = {
        tag: buf.readUInt16LE(body),
        channels: buf.readUInt16LE(body + 2),
        sampleRate: buf.readUInt32LE(body + 4),
        bitsPerSample: buf.readUInt16LE(body + 14),
      };
    } else if (id === "data") {
      data = buf.subarray(body, body + size);
    }
    offset = body + size + (size & 1);
  }
  if (!fmt || !data) throw new Error(`Malformed WAV: ${filePath}`);
  const bytesPerSample = fmt.bitsPerSample / 8;
  const frames = Math.floor(data.length / (fmt.channels * bytesPerSample));
  const channels = Array.from({ length: fmt.channels }, () => new Float64Array(frames));
  for (let i = 0; i < frames; i += 1) {
    for (let ch = 0; ch < fmt.channels; ch += 1) {
      const pos = (i * fmt.channels + ch) * bytesPerSample;
      let sample = 0;
      if (fmt.tag === 3 && fmt.bitsPerSample === 32) {
        sample = data.readFloatLE(pos);
      } else if (fmt.tag === 1 && fmt.bitsPerSample === 16) {
        sample = data.readInt16LE(pos) / 32768.0;
      } else if (fmt.tag === 1 && fmt.bitsPerSample === 24) {
        const b0 = data[pos];
        const b1 = data[pos + 1];
        const b2 = data[pos + 2];
        let v = b0 | (b1 << 8) | (b2 << 16);
        if (v & 0x800000) v |= ~0xffffff;
        sample = v / 8388608.0;
      } else {
        throw new Error(`Unsupported WAV format tag=${fmt.tag} bits=${fmt.bitsPerSample}`);
      }
      channels[ch][i] = sample;
    }
  }
  return { channels, sampleRate: fmt.sampleRate, frames };
}

function writePcm16Wav(filePath, planarChannels, sampleRate) {
  const numCh = planarChannels.length;
  const frames = planarChannels[0].length;
  const dataBytes = frames * numCh * 2;
  const out = Buffer.alloc(44 + dataBytes);
  out.write("RIFF", 0, "ascii");
  out.writeUInt32LE(36 + dataBytes, 4);
  out.write("WAVE", 8, "ascii");
  out.write("fmt ", 12, "ascii");
  out.writeUInt32LE(16, 16);
  out.writeUInt16LE(1, 20);
  out.writeUInt16LE(numCh, 22);
  out.writeUInt32LE(sampleRate, 24);
  out.writeUInt32LE(sampleRate * numCh * 2, 28);
  out.writeUInt16LE(numCh * 2, 32);
  out.writeUInt16LE(16, 34);
  out.write("data", 36, "ascii");
  out.writeUInt32LE(dataBytes, 40);
  let pos = 44;
  for (let i = 0; i < frames; i += 1) {
    for (let ch = 0; ch < numCh; ch += 1) {
      const clamped = Math.max(-1.0, Math.min(1.0, planarChannels[ch][i]));
      const s16 = Math.max(-32768, Math.min(32767, Math.round(clamped * 32767.0)));
      out.writeInt16LE(s16, pos);
      pos += 2;
    }
  }
  fs.writeFileSync(filePath, out);
}

// Fast in-place radix-2 Cooley-Tukey FFT.
function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2.0 * Math.PI) / len;
    const wLenRe = Math.cos(ang);
    const wLenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let j = 0; j < half; j += 1) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextWRe;
      }
    }
  }
}

function hannWindow(n) {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    w[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / (n - 1)));
  }
  return w;
}

function hzToMel(hz) {
  return 2595.0 * Math.log10(1.0 + hz / 700.0);
}

function melToHz(mel) {
  return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
}

function buildMelFilterbank(nFft, sampleRate, numBands = 64, fMin = 50.0, fMax = 20000.0) {
  const bins = (nFft >> 1) + 1;
  const melMin = hzToMel(fMin);
  const melMax = hzToMel(fMax);
  const edges = new Float64Array(numBands + 2);
  for (let i = 0; i < numBands + 2; i += 1) {
    const mel = melMin + ((melMax - melMin) * i) / (numBands + 1);
    edges[i] = (melToHz(mel) * nFft) / sampleRate;
  }
  const filters = [];
  for (let m = 0; m < numBands; m += 1) {
    const left = edges[m];
    const center = edges[m + 1];
    const right = edges[m + 2];
    const weights = [];
    for (let k = Math.max(0, Math.floor(left)); k <= Math.min(bins - 1, Math.ceil(right)); k += 1) {
      let w = 0.0;
      if (k >= left && k <= center && center > left) {
        w = (k - left) / (center - left);
      } else if (k > center && k <= right && right > center) {
        w = (right - k) / (right - center);
      }
      if (w > 0) weights.push([k, w]);
    }
    filters.push(weights);
  }
  return filters;
}

function ratioDb(num, den) {
  return 10.0 * Math.log10(Math.max(num, 1e-30) / Math.max(den, 1e-30));
}

function evaluateMetrics(ref, deg) {
  const frames = Math.min(ref.frames, deg.frames);
  const sampleRate = ref.sampleRate;

  // Waveform SNR, SI-SDR, Mid/Side SNR
  let refEnergy = 0, errEnergy = 0, dot = 0, degEnergy = 0;
  let midRefE = 0, midErrE = 0, sideRefE = 0, sideErrE = 0;
  for (let i = 0; i < frames; i += 1) {
    const rL = ref.channels[0][i], rR = ref.channels[1][i];
    const dL = deg.channels[0][i], dR = deg.channels[1][i];
    refEnergy += rL * rL + rR * rR;
    degEnergy += dL * dL + dR * dR;
    dot += rL * dL + rR * dR;
    const eL = dL - rL, eR = dR - rR;
    errEnergy += eL * eL + eR * eR;

    const rM = 0.5 * (rL + rR), dM = 0.5 * (dL + dR);
    const rS = 0.5 * (rL - rR), dS = 0.5 * (dL - dR);
    midRefE += rM * rM;
    midErrE += (dM - rM) * (dM - rM);
    sideRefE += rS * rS;
    sideErrE += (dS - rS) * (dS - rS);
  }
  const snrDb = ratioDb(refEnergy, errEnergy);
  const alpha = dot / Math.max(refEnergy, 1e-30);
  let siTargetE = 0, siNoiseE = 0;
  for (let i = 0; i < frames; i += 1) {
    for (let ch = 0; ch < 2; ch += 1) {
      const t = alpha * ref.channels[ch][i];
      const n = deg.channels[ch][i] - t;
      siTargetE += t * t;
      siNoiseE += n * n;
    }
  }
  const siSdrDb = ratioDb(siTargetE, siNoiseE);
  const midSnrDb = ratioDb(midRefE, midErrE);
  const sideSnrDb = ratioDb(sideRefE, sideErrE);

  // Segmental SNR (20 ms frames, 10 ms hop, active frames > -40 dB)
  const segLen = 960;
  const segHop = 480;
  let segSum = 0, segCount = 0;
  for (let start = 0; start + segLen <= frames; start += segHop) {
    let sE = 0, eE = 0;
    for (let i = start; i < start + segLen; i += 1) {
      for (let ch = 0; ch < 2; ch += 1) {
        const r = ref.channels[ch][i];
        const e = deg.channels[ch][i] - r;
        sE += r * r;
        eE += e * e;
      }
    }
    if (sE / (segLen * 2) > 1e-5) {
      segSum += Math.max(-10, Math.min(35, ratioDb(sE, eE)));
      segCount += 1;
    }
  }
  const segSnrDb = segCount > 0 ? segSum / segCount : 0;

  // Multi-Resolution STFT Log-Spectral Distance (256, 1024, 4096) + 64-band Mel LSD + HF 8-20kHz balance
  const fftSizes = [256, 1024, 4096];
  const stftLsdBySize = {};
  let melLsdSum = 0, melFrames = 0;
  let hfRefPower = 0, hfDegPower = 0;
  const melFilters1024 = buildMelFilterbank(1024, sampleRate, 64, 50.0, 20000.0);

  for (const nFft of fftSizes) {
    const hop = nFft >> 1;
    const win = hannWindow(nFft);
    const bins = (nFft >> 1) + 1;
    const rRe = new Float64Array(nFft);
    const rIm = new Float64Array(nFft);
    const dRe = new Float64Array(nFft);
    const dIm = new Float64Array(nFft);
    const rMag2 = new Float64Array(bins);
    const dMag2 = new Float64Array(bins);
    const hfStartBin = Math.floor((8000.0 * nFft) / sampleRate);
    const hfEndBin = Math.min(bins - 1, Math.ceil((20000.0 * nFft) / sampleRate));
    let lsdAccum = 0;
    let count = 0;

    for (let ch = 0; ch < 2; ch += 1) {
      const rSig = ref.channels[ch];
      const dSig = deg.channels[ch];
      for (let start = 0; start + nFft <= frames; start += hop) {
        for (let i = 0; i < nFft; i += 1) {
          rRe[i] = rSig[start + i] * win[i];
          rIm[i] = 0.0;
          dRe[i] = dSig[start + i] * win[i];
          dIm[i] = 0.0;
        }
        fftRadix2(rRe, rIm);
        fftRadix2(dRe, dIm);
        let frameSq = 0.0;
        for (let k = 1; k < bins; k += 1) {
          const rp = rRe[k] * rRe[k] + rIm[k] * rIm[k];
          const dp = dRe[k] * dRe[k] + dIm[k] * dIm[k];
          rMag2[k] = rp;
          dMag2[k] = dp;
          const diff = 10.0 * Math.log10(rp + 1e-12) - 10.0 * Math.log10(dp + 1e-12);
          frameSq += diff * diff;
          if (nFft === 1024 && k >= hfStartBin && k <= hfEndBin) {
            hfRefPower += rp;
            hfDegPower += dp;
          }
        }
        lsdAccum += Math.sqrt(frameSq / (bins - 1));
        count += 1;

        if (nFft === 1024) {
          let melSq = 0.0;
          for (const weights of melFilters1024) {
            let rBand = 0.0;
            let dBand = 0.0;
            for (const [k, w] of weights) {
              rBand += rMag2[k] * w;
              dBand += dMag2[k] * w;
            }
            const diff = 10.0 * Math.log10(rBand + 1e-12) - 10.0 * Math.log10(dBand + 1e-12);
            melSq += diff * diff;
          }
          melLsdSum += Math.sqrt(melSq / melFilters1024.length);
          melFrames += 1;
        }
      }
    }
    stftLsdBySize[nFft] = lsdAccum / Math.max(count, 1);
  }

  const mrStftLsdDb = (stftLsdBySize[256] + stftLsdBySize[1024] + stftLsdBySize[4096]) / 3.0;
  const melLsdDb = melLsdSum / Math.max(melFrames, 1);
  const hfDeltaDb = 10.0 * Math.log10(Math.max(hfDegPower, 1e-30) / Math.max(hfRefPower, 1e-30));

  return {
    snrDb: Number(snrDb.toFixed(3)),
    siSdrDb: Number(siSdrDb.toFixed(3)),
    segSnrDb: Number(segSnrDb.toFixed(3)),
    mrStftLsdDb: Number(mrStftLsdDb.toFixed(3)),
    melLsdDb: Number(melLsdDb.toFixed(3)),
    hfDeltaDb: Number(hfDeltaDb.toFixed(3)),
    midSnrDb: Number(midSnrDb.toFixed(3)),
    sideSnrDb: Number(sideSnrDb.toFixed(3)),
  };
}

const ref = readWavPlanar(refWavPath);
const durationSec = ref.frames / ref.sampleRate;
fs.copyFileSync(refWavPath, path.join(wavOutDir, "00_reference.wav"));

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "encodec-rdo-exp-"));
const results = [];
try {
  for (const cand of CANDIDATES) {
    const bundleDir = path.join(bundlesRoot, cand.profile);
    const ecdcPath = path.join(ecdcOutDir, `${cand.id}.ecdc`);
    const decF32Path = path.join(tmpDir, `${cand.id}.wav`);

    const t0 = performance.now();
    execFileSync(cliBin, [
      "encode",
      "--bundle", bundleDir,
      "--bitstream-version", String(cand.acv),
      "--rdo-lambda", String(cand.lambda),
      "--rvq-beam", String(cand.beam),
      "--input", refWavPath,
      "--output", ecdcPath,
    ], { stdio: "pipe" });
    const encodeMs = performance.now() - t0;

    const t1 = performance.now();
    execFileSync(cliBin, [
      "decode",
      "--bundle", bundleDir,
      "--input", ecdcPath,
      "--output", decF32Path,
    ], { stdio: "pipe" });
    const decodeMs = performance.now() - t1;

    const ecdcBytes = fs.readFileSync(ecdcPath);
    const dec = readWavPlanar(decF32Path);
    const metrics = evaluateMetrics(ref, dec);

    let wavFile = null;
    if (cand.saveWav) {
      wavFile = `wav/${cand.id}.wav`;
      writePcm16Wav(path.join(outDir, wavFile), dec.channels, dec.sampleRate);
    }

    const row = {
      id: cand.id,
      profile: cand.profile,
      acv: cand.acv,
      beam: cand.beam,
      lambda: cand.lambda,
      bytes: ecdcBytes.length,
      kbps: Number(((ecdcBytes.length * 8) / (durationSec * 1000)).toFixed(2)),
      encodeMs: Number(encodeMs.toFixed(1)),
      decodeMs: Number(decodeMs.toFixed(1)),
      ecdcSha256: createHash("sha256").update(ecdcBytes).digest("hex"),
      ecdcFile: `ecdc/${cand.id}.ecdc`,
      wavFile,
      metrics,
    };
    results.push(row);
    console.log(
      `${row.id.padEnd(22)} | ${String(row.bytes).padStart(5)} B (${row.kbps.toFixed(2).padStart(5)} kbps) | ` +
      `SNR ${row.metrics.snrDb.toFixed(2)} | SI-SDR ${row.metrics.siSdrDb.toFixed(2)} | ` +
      `Mel-LSD ${row.metrics.melLsdDb.toFixed(2)} | MR-STFT ${row.metrics.mrStftLsdDb.toFixed(2)} | ` +
      `HF ${row.metrics.hfDeltaDb >= 0 ? "+" : ""}${row.metrics.hfDeltaDb.toFixed(2)} dB | ` +
      `Side ${row.metrics.sideSnrDb.toFixed(2)} | enc ${(row.encodeMs / 1000).toFixed(2)}s`,
    );
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

fs.writeFileSync(
  path.join(outDir, "results.json"),
  `${JSON.stringify({ fixture: "testdata/westside_4s_48khz_stereo.wav", durationSec, results }, null, 2)}\n`,
);
