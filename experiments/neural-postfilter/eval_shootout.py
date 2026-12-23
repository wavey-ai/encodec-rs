#!/usr/bin/env python3
"""Full held-out WESTSIDE_V2 evaluation: v1 1-step GAN (6.1 MB) vs v1 2-step Flow (6.8 MB)
vs EnCodec baseline (12 kbps & 6 kbps).

Exports:
- Full-track 24-bit WAVs + 8-second A/B excerpts (38, 71, 100, 159 s)
- Objective + psychoacoustic JSON report (results_shootout.json)
"""
from __future__ import annotations

import json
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

from model import EcdcGanPostNet, EcdcFlowPostNet, SAMPLE_RATE, count_params
from metrics import compute_metrics, analyze_candidate, mel_filterbank

SRC_WAV = Path(os.environ.get("HOLDOUT_SRC", str(REPO_ROOT.parent / "lori-asha/confirmation-mixes/WESTSIDE_V2_MIX 4 CONFIRMATION_140323.wav")))
HOLDOUT_DIR = WORK_DIR / "holdout"
CKPT_DIR = WORK_DIR / "checkpoints"
OUT_DIR = WORK_DIR / "outputs"
EX_DIR = OUT_DIR / "excerpts"

EXCERPT_STARTS = [38, 71, 100, 159]
EXCERPT_LEN = 8


def save_excerpts(tag: str, audio: np.ndarray) -> None:
    EX_DIR.mkdir(parents=True, exist_ok=True)
    for ts in EXCERPT_STARTS:
        i0 = ts * SAMPLE_RATE
        i1 = min(audio.shape[0], i0 + EXCERPT_LEN * SAMPLE_RATE)
        sf.write(str(EX_DIR / f"{ts:03d}s_{tag}.wav"), np.clip(audio[i0:i1], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_24")


def load_model(kind: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    m = EcdcGanPostNet() if kind == "gan" else EcdcFlowPostNet()
    sd = load_file(str(ckpt_path), device="cpu")
    m.net.load_state_dict({k: v.float() for k, v in sd.items()})
    m.to(device).eval()
    m.net.to(torch.float16)
    return m


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ref, sr = sf.read(str(SRC_WAV), dtype="float32", always_2d=True)
    assert sr == SAMPLE_RATE
    duration_s = ref.shape[0] / SAMPLE_RATE
    meter = pyln.Meter(SAMPLE_RATE, block_size=0.400)
    ref_lufs = float(meter.integrated_loudness(ref))
    fb_mel = mel_filterbank(2048, n_mels=128)

    models_to_eval = []
    for tag, kind, fname, steps in [
        ("our_gan_best", "gan", "ecdc_gan_best.safetensors", None),
        ("our_gan_final", "gan", "ecdc_gan_final.safetensors", None),
        ("our_flow_best", "flow", "ecdc_flow_best.safetensors", 2),
        ("our_flow_final", "flow", "ecdc_flow_final.safetensors", 2),
    ]:
        p = CKPT_DIR / fname
        if p.exists():
            models_to_eval.append((tag, kind, p, steps))

    results = {"duration_s": round(duration_s, 3), "reference_lufs": round(ref_lufs, 3)}

    for rate, rt_file in [("12kbps", "westside_v2_12kbps_roundtrip.wav"), ("6kbps", "westside_v2_6kbps_roundtrip.wav")]:
        rt, _ = sf.read(str(HOLDOUT_DIR / rt_file), dtype="float32", always_2d=True)
        n = min(ref.shape[0], rt.shape[0])
        rt = rt[:n]
        ref_n = ref[:n]
        rt_t = torch.from_numpy(rt.T.copy())

        results[rate] = {
            "encodec_baseline": {
                "obj": compute_metrics(ref_n, rt, ref_lufs, meter),
                "perc": analyze_candidate(ref_n, rt, fb_mel),
            }
        }
        print(f"\n=== HELD-OUT WESTSIDE_V2 EVALUATION: {rate} ===", flush=True)
        for tag, kind, ckpt_path, steps in models_to_eval:
            m = load_model(kind, ckpt_path, device)
            _ = m.enhance_chunked(rt_t[:, :128000], **({"steps": steps} if steps else {}))
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
            t0 = time.monotonic()
            enh_2n = m.enhance_chunked(rt_t, **({"steps": steps} if steps else {}))
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
            elapsed = time.monotonic() - t0
            enh = enh_2n.numpy().T[:n].astype(np.float32)
            rtfx = duration_s / elapsed

            if "best" in tag:
                out_wav = OUT_DIR / f"03_westside_v2_{rate.replace('bps', '')}_{tag}.wav"
                sf.write(str(out_wav), np.clip(enh, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_24")
                save_excerpts(f"{rate}_{tag}", enh)

            obj = compute_metrics(ref_n, enh, ref_lufs, meter)
            perc = analyze_candidate(ref_n, enh, fb_mel)
            size_mb = ckpt_path.stat().st_size / 1e6
            results[rate][tag] = {
                "params": count_params(m),
                "fp16_mb": round(size_mb, 2),
                "inference_seconds": round(elapsed, 2),
                "rtfx": round(rtfx, 2),
                "obj": obj,
                "perc": perc,
            }
            r4 = perc["regions"]["4-8 kHz (pres)"]
            r8 = perc["regions"]["8-16 kHz (air)"]
            b16 = obj["bands"][4]
            b20 = obj["bands"][5]
            print(
                f"  {tag:16s} ({size_mb:.1f}MB {rtfx:4.1f}xRT) | SNR={obj['snr_db']:5.2f} SI-SDR={obj['sisdr_db']:5.2f} | "
                f"LSD={obj['lsd_db']:5.2f} LogMel={perc['log_mel_l1_db']:4.2f} Bark(Lo/HF)={perc['bark_rms_low_db']:.2f}/{perc['bark_rms_hf_db']:.2f} | "
                f"4-8k S/MΔ={r4['side_mid_delta_db']:+6.2f}dB | 8-16k S/MΔ={r8['side_mid_delta_db']:+6.2f}dB (IACC={r8['cand_iacc']:.3f}) | "
                f"16-20k LSD={b16['lsd_db']:5.2f} | 20-24k EΔ={b20['energy_delta_db']:+5.2f}dB",
                flush=True,
            )

    (WORK_DIR / "results_shootout.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {WORK_DIR / 'results_shootout.json'}", flush=True)


if __name__ == "__main__":
    main()
