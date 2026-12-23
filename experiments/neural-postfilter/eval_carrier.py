#!/usr/bin/env python3
"""Evaluate EcdcCarrierNet v2 on full-track held-out WESTSIDE_V2 (12 kbps & 6 kbps).

Computes full objective + psychoacoustic + anti-click modulation metrics:
  - SNR, SI-SDR, LSD, Log-Mel L1, Bark Lo/HF, Band Energy/LSD (0-4 .. 20-24 kHz)
  - 4-8 kHz & 8-16 kHz Stereo S/M Δ & IACC, flux ratio, LUFS
  - Exact clicking/comb forensics: hop93 (93.75 Hz dB), 187.5 Hz dB, E(k%4), dPhi(k%4), 512-cycle max/min
  - Exports full 24-bit WAVs, 8s excerpts (38/71/100/159s), and +6 dB isolated HF residuals
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
from safetensors.torch import load_file

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
WORK_DIR = Path(os.environ.get("POSTFILTER_WORK_DIR", str(REPO_ROOT / "target/experiments/neural-postfilter")))
sys.path.insert(0, str(SCRIPT_DIR))

from carrier_net import EcdcCarrierNet
from model import SAMPLE_RATE, SQRT2_INV, count_params
from metrics import compute_metrics, analyze_candidate, mel_filterbank, analyze_click_forensics

SRC_WAV = Path(os.environ.get("HOLDOUT_SRC", str(REPO_ROOT.parent / "lori-asha/confirmation-mixes/WESTSIDE_V2_MIX 4 CONFIRMATION_140323.wav")))
HOLDOUT_DIR = WORK_DIR / "holdout"
CKPT_DIR = WORK_DIR / "checkpoints"
OUT_DIR = WORK_DIR / "outputs"
EX_DIR = OUT_DIR / "excerpts"
DIAG_DIR = OUT_DIR / "diag"


def main() -> None:
    ckpt_name = sys.argv[1] if len(sys.argv) > 1 else "ecdc_carrier_v2_best.safetensors"
    ckpt_path = CKPT_DIR / ckpt_name
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ref, sr = sf.read(str(SRC_WAV), dtype="float32", always_2d=True)
    assert sr == SAMPLE_RATE
    duration_s = ref.shape[0] / SAMPLE_RATE
    meter = pyln.Meter(SAMPLE_RATE, block_size=0.400)
    ref_lufs = float(meter.integrated_loudness(ref))
    fb_mel = mel_filterbank(2048, n_mels=128)

    m = EcdcCarrierNet()
    sd = load_file(str(ckpt_path), device="cpu")
    m.net.load_state_dict({k: v.float() for k, v in sd.items()})
    m.to(device).eval()
    m.net.to(torch.float16)

    size_mb = ckpt_path.stat().st_size / 1e6
    out_json = {"checkpoint": ckpt_name, "params": count_params(m), "fp16_mb": round(size_mb, 2)}

    for rate, rt_file in [("12kbps", "westside_v2_12kbps_roundtrip.wav"), ("6kbps", "westside_v2_6kbps_roundtrip.wav")]:
        rt, _ = sf.read(str(HOLDOUT_DIR / rt_file), dtype="float32", always_2d=True)
        n = min(ref.shape[0], rt.shape[0])
        rt = rt[:n]
        ref_n = ref[:n]
        rt_t = torch.from_numpy(rt.T.copy())

        # Warmup
        _ = m.enhance_chunked(rt_t[:, :128000])
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        t0 = time.monotonic()
        enh_2n = m.enhance_chunked(rt_t)
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        elapsed = time.monotonic() - t0
        enh = enh_2n.numpy().T[:n].astype(np.float32)
        rtfx = duration_s / elapsed

        tag = f"{rate.replace('bps','')}_our_carrier_v2"
        out_wav = OUT_DIR / f"04_westside_v2_{tag}.wav"
        sf.write(str(out_wav), np.clip(enh, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_24")

        # Save 8s excerpts & +6 dB residuals at 38s, 71s, 159s for direct listening!
        EX_DIR.mkdir(parents=True, exist_ok=True)
        DIAG_DIR.mkdir(parents=True, exist_ok=True)
        for ts in (38, 71, 100, 159):
            i0, i1 = ts * SAMPLE_RATE, min(n, (ts + 8) * SAMPLE_RATE)
            sf.write(str(EX_DIR / f"{ts:03d}s_{rate}_our_carrier_v2.wav"), np.clip(enh[i0:i1], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_24")
            if rate == "12kbps" and ts in (38, 71):
                res = np.clip((enh[i0:i1] - rt[i0:i1]) * 2.0, -1.0, 1.0)
                sf.write(str(DIAG_DIR / f"{ts:03d}s_carrier_v2_residual_plus6db.wav"), res, SAMPLE_RATE, subtype="PCM_24")

        obj = compute_metrics(ref_n, enh, ref_lufs, meter)
        perc = analyze_candidate(ref_n, enh, fb_mel)
        forensics = analyze_click_forensics(enh, rt)
        enh_lufs = float(meter.integrated_loudness(enh))

        out_json[rate] = {
            "wav": str(out_wav),
            "lufs": round(enh_lufs, 3),
            "inference_seconds": round(elapsed, 2),
            "rtfx": round(rtfx, 2),
            "obj": obj,
            "perc": perc,
            "forensics": forensics,
        }

        r4 = perc["regions"]["4-8 kHz (pres)"]
        r8 = perc["regions"]["8-16 kHz (air)"]
        b16 = obj["bands"][4]
        b20 = obj["bands"][5]
        print(
            f"[{rate}] CarrierNet v2 ({size_mb:.2f}MB, {rtfx:.1f}xRT, LUFS={enh_lufs:.3f}) |\n"
            f"  SNR={obj['snr_db']:.2f} SI-SDR={obj['sisdr_db']:.2f} LSD={obj['lsd_db']:.2f} | "
            f"LogMel={perc['log_mel_l1_db']:.2f} Bark(Lo/HF)={perc['bark_rms_low_db']:.2f}/{perc['bark_rms_hf_db']:.2f}\n"
            f"  4-8k S/MΔ={r4['side_mid_delta_db']:+.2f}dB (IACC={r4['cand_iacc']:.3f} vs ref {r4['ref_iacc']:.3f}) | "
            f"8-16k S/MΔ={r8['side_mid_delta_db']:+.2f}dB (IACC={r8['cand_iacc']:.3f} vs ref {r8['ref_iacc']:.3f})\n"
            f"  16-20k LSD={b16['lsd_db']:.2f} EΔ={b16['energy_delta_db']:+.2f}dB | 20-24k EΔ={b20['energy_delta_db']:+.2f}dB\n"
            f"  CLICK FORENSICS: hop93={forensics['hop93_db']:+.1f}dB hop187={forensics['hop187_db']:+.1f}dB | "
            f"E(k%4)={forensics['e_mod4']} dPhi={forensics['dphi_mod4']} | c512={forensics['cycle512_max_min']:.2f}x",
            flush=True,
        )

    (WORK_DIR / "results_carrier_v2.json").write_text(json.dumps(out_json, indent=2) + "\n")
    print(f"Saved {WORK_DIR / 'results_carrier_v2.json'}", flush=True)


if __name__ == "__main__":
    main()
