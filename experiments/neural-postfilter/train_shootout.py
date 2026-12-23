#!/usr/bin/env python3
"""Train both tiny (~3M param, ~6-7 MB FP16) EnCodec restoration models on Apple M4 MPS.

Usage:
  python train_shootout.py gan  [--steps 1500]
  python train_shootout.py flow [--steps 1500]
  python train_shootout.py both [--steps 1500]

Trains strictly on non-Westside 12 kbps & 6 kbps exact encodec-rs pairs.
Validates periodically on held-out WESTSIDE_V2 (32s canonical excerpts, NEVER trained on).
Saves best & final EMA weights as clean FP16 .safetensors.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
WORK_DIR = Path(os.environ.get("POSTFILTER_WORK_DIR", str(REPO_ROOT / "target/experiments/neural-postfilter")))
sys.path.insert(0, str(SCRIPT_DIR))

from model import EcdcGanPostNet, EcdcFlowPostNet, SAMPLE_RATE, count_params, rms_normalize
from losses import (
    StereoMultiResStftLoss,
    MultiResStereoDiscriminator,
    discriminator_hinge_loss,
    generator_hinge_fm_loss,
)

MANIFEST = WORK_DIR / "dataset/manifest.json"
CKPT_DIR = WORK_DIR / "checkpoints"
HOLDOUT_SRC = Path(os.environ.get("HOLDOUT_SRC", str(REPO_ROOT.parent / "lori-asha/confirmation-mixes/WESTSIDE_V2_MIX 4 CONFIRMATION_140323.wav")))
HOLDOUT_12K = Path(os.environ.get("HOLDOUT_12K", str(WORK_DIR / "holdout/westside_v2_12kbps_roundtrip.wav")))
HOLDOUT_6K = Path(os.environ.get("HOLDOUT_6K", str(WORK_DIR / "holdout/westside_v2_6kbps_roundtrip.wav")))


class InMemoryPairDataset:
    """Keeps all 28 stereo pairs in RAM (~2.1 GB total on 24 GB M4) for zero disk I/O stalls."""

    def __init__(self, manifest_path: Path, crop_samples: int = 96_000) -> None:
        meta = json.loads(manifest_path.read_text())
        self.crop = crop_samples
        self.sources: dict[str, np.ndarray] = {}
        self.pairs: list[tuple[str, str, np.ndarray]] = []  # (rate, src_path, decoded_2n)

        for rec in meta["pairs"]:
            src_p = rec["source"]
            assert "westside" not in src_p.lower(), f"Leakage detected: {src_p}"
            if src_p not in self.sources:
                wav, sr = sf.read(src_p, dtype="float32", always_2d=True)
                assert sr == SAMPLE_RATE and wav.shape[1] == 2
                self.sources[src_p] = np.ascontiguousarray(wav.T)  # [2, N]
            dec, sr2 = sf.read(rec["decoded"], dtype="float32", always_2d=True)
            assert sr2 == SAMPLE_RATE and dec.shape[1] == 2
            n = min(self.sources[src_p].shape[1], dec.shape[0])
            self.pairs.append((rec["rate"], src_p, np.ascontiguousarray(dec[:n].T)))

        # Separate index lists for balanced 50/50 12kbps + 6kbps sampling
        self.idx_12k = [i for i, p in enumerate(self.pairs) if p[0] == "12kbps"]
        self.idx_6k = [i for i, p in enumerate(self.pairs) if p[0] == "6kbps"]
        print(f"Loaded {len(self.pairs)} training pairs in RAM ({len(self.idx_12k)} x 12k, {len(self.idx_6k)} x 6k)", flush=True)

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for bi in range(batch_size):
            pool = self.idx_12k if (bi % 2 == 0) else self.idx_6k
            _, src_p, dec = self.pairs[random.choice(pool)]
            src = self.sources[src_p]
            n = min(src.shape[1], dec.shape[1])
            # Pick non-silent random 2.0s crop
            for _ in range(12):
                pos = random.randint(0, n - self.crop)
                gt_seg = src[:, pos : pos + self.crop]
                if float(np.sqrt(np.mean(gt_seg * gt_seg))) >= 0.015:
                    break
            in_seg = dec[:, pos : pos + self.crop].copy()
            gt_seg = gt_seg.copy()

            # Valid stereo-preserving augmentations (identical on input & target!)
            if random.random() < 0.5:
                in_seg = in_seg[::-1].copy()
                gt_seg = gt_seg[::-1].copy()
            if random.random() < 0.5:
                in_seg = -in_seg
                gt_seg = -gt_seg
            gain = 10.0 ** (random.uniform(-4.0, 2.0) / 20.0)
            xs.append(in_seg * gain)
            ys.append(gt_seg * gain)

        x_t = torch.from_numpy(np.stack(xs, axis=0)).to(device)
        y_t = torch.from_numpy(np.stack(ys, axis=0)).to(device)
        return x_t, y_t


def load_holdout_excerpts(device: torch.device) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """4 canonical 8s excerpts (38, 71, 100, 159 s) from held-out WESTSIDE_V2 for fast val tracking."""
    ref, _ = sf.read(str(HOLDOUT_SRC), dtype="float32", always_2d=True)
    rt12, _ = sf.read(str(HOLDOUT_12K), dtype="float32", always_2d=True)
    rt6, _ = sf.read(str(HOLDOUT_6K), dtype="float32", always_2d=True)
    slices = [(38, 46), (71, 79), (100, 108), (159, 167)]
    ref_ex = np.concatenate([ref[a * SAMPLE_RATE : b * SAMPLE_RATE] for a, b in slices], axis=0).T
    rt12_ex = np.concatenate([rt12[a * SAMPLE_RATE : b * SAMPLE_RATE] for a, b in slices], axis=0).T
    rt6_ex = np.concatenate([rt6[a * SAMPLE_RATE : b * SAMPLE_RATE] for a, b in slices], axis=0).T
    return {
        "12kbps": (torch.from_numpy(rt12_ex.copy()), torch.from_numpy(ref_ex.copy())),
        "6kbps": (torch.from_numpy(rt6_ex.copy()), torch.from_numpy(ref_ex.copy())),
    }


@torch.inference_mode()
def quick_val(model: torch.nn.Module, val_data: dict, loss_fn: StereoMultiResStftLoss, device: torch.device, is_flow: bool) -> dict:
    model.eval()
    out = {}
    for rate, (in_2n, gt_2n) in val_data.items():
        if is_flow:
            pred = model.enhance_chunked(in_2n, steps=2, seed=42)
        else:
            pred = model.enhance_chunked(in_2n, seed=42)
        p_t = pred.unsqueeze(0).to(device)
        g_t = gt_2n.unsqueeze(0).to(device)
        ls = loss_fn(p_t, g_t)
        # Compute simple full-band SNR on CPU float64 (MPS doesn't support float64)
        ref_e = float(torch.sum(gt_2n.double() ** 2))
        err_e = float(torch.sum((pred.double() - gt_2n.double()) ** 2))
        snr = 10.0 * math.log10(max(ref_e, 1e-30) / max(err_e, 1e-30))
        out[rate] = {
            "snr_db": round(snr, 3),
            "log_mid": round(float(ls["log_mid"]), 4),
            "log_side": round(float(ls["log_side"]), 4),
            "stereo_ratio": round(float(ls["stereo_ratio"]), 4),
            "band_e_mid": round(float(ls["band_e_mid"]), 4),
            "band_e_side": round(float(ls["band_e_side"]), 4),
            "score": round(float(ls["log_mid"] + 1.5 * ls["log_side"] + 1.0 * ls["stereo_ratio"] + 0.8 * ls["band_e_mid"]), 4),
        }
    return out


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def save_fp16_safetensors(model: torch.nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().to(torch.float16) for k, v in model.net.state_dict().items()}
    save_file(sd, str(path))


def train_gan(ds: InMemoryPairDataset, val_data: dict, steps: int, batch_size: int, device: torch.device) -> dict:
    print(f"\n================ TRAINING MODEL A: 1-STEP GAN POST-NET ({steps} steps, B={batch_size}) ================", flush=True)
    model = EcdcGanPostNet().to(device)
    ema = copy.deepcopy(model).eval()
    disc = MultiResStereoDiscriminator().to(device)
    loss_fn = StereoMultiResStftLoss().to(device)
    print(f"Generator: {count_params(model):,} params ({count_params(model)*2/1e6:.2f} MB FP16) | Disc: {count_params(disc):,} params", flush=True)

    opt_g = torch.optim.AdamW(model.parameters(), lr=3.5e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1.5e-4, betas=(0.5, 0.9), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=steps, eta_min=2e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=steps, eta_min=1e-5)

    adv_start = min(350, steps // 4)
    adv_ramp = 200
    best_score = 1e9
    history = []
    t_start = time.monotonic()

    # Baseline val before step 1
    v0 = quick_val(ema, val_data, loss_fn, device, is_flow=False)
    print(f"[GAN step    0] val 12k: SNR={v0['12kbps']['snr_db']:.2f} logM={v0['12kbps']['log_mid']:.3f} logS={v0['12kbps']['log_side']:.3f} sm={v0['12kbps']['stereo_ratio']:.3f} | 6k: logS={v0['6kbps']['log_side']:.3f} sm={v0['6kbps']['stereo_ratio']:.3f}", flush=True)

    running = {"g": 0.0, "d": 0.0, "lm": 0.0, "ls": 0.0, "sm": 0.0, "adv": 0.0, "n": 0}
    last_d_loss = 1.0

    for step in range(1, steps + 1):
        model.train()
        disc.train()
        x, gt = ds.sample_batch(batch_size, device)

        # Forward generator in bfloat16 autocast (STFT/iSTFT stay fp32 inside CubicSpectralTransform)
        norm_x, gain = rms_normalize(x)
        norm_gt = gt * gain
        y_spec = model.spec.encode(norm_x)
        gt_spec = model.spec.encode(norm_gt)

        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            pred_spec = model.forward_spec(y_spec, seed=None)
        pred_spec_f = pred_spec.float()
        pred_norm_wav = model.spec.decode(pred_spec_f, length=x.shape[-1])
        pred_wav = pred_norm_wav / gain

        # 1. Discriminator update (after warmup, guarded so D doesn't crush G)
        use_adv = step > adv_start
        d_loss_val = 0.0
        if use_adv:
            if last_d_loss > 0.15 or (step % 2 == 0):
                opt_d.zero_grad(set_to_none=True)
                # Run spectral_norm discriminator in fp32 (MPS lacks float/bf16 div kernel for spectral_norm)
                rl, _ = disc(norm_gt.float())
                fl, _ = disc(pred_norm_wav.detach().float())
                d_loss = discriminator_hinge_loss(rl, fl)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
                opt_d.step()
                d_loss_val = float(d_loss.detach())
                last_d_loss = d_loss_val
            sched_d.step()

        # 2. Generator update
        opt_g.zero_grad(set_to_none=True)
        m4 = model.mask4
        # Active-band complex cubic-STFT L1 (2.5x weight on Side!)
        c_w = torch.tensor([1.0, 1.0, 2.5, 2.5], device=device).view(1, 4, 1, 1) * m4
        spec_l1 = (torch.abs(pred_spec_f - gt_spec) * c_w).sum() / (c_w.sum() * x.shape[0] * y_spec.shape[-1] + 1e-6)

        ls = loss_fn(pred_norm_wav, norm_gt)
        g_loss = (
            2.0 * spec_l1
            + 0.5 * ls["sc_mid"]
            + 0.7 * ls["sc_side"]
            + 1.0 * ls["log_mid"]
            + 1.8 * ls["log_side"]
            + 0.8 * ls["log_lr"]
            + 0.8 * ls["band_e_mid"]
            + 1.2 * ls["band_e_side"]
            + 1.5 * ls["stereo_ratio"]
        )

        adv_val = 0.0
        if use_adv:
            ramp_w = min(1.0, (step - adv_start) / float(adv_ramp))
            _, rf = disc(norm_gt.float())
            fl, ff = disc(pred_norm_wav.float())
            adv_l, fm_l = generator_hinge_fm_loss(rf, fl, ff)
            g_loss = g_loss + ramp_w * (0.12 * adv_l + 2.0 * fm_l)
            adv_val = float(adv_l.detach())

        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_g.step()
        sched_g.step()
        update_ema(ema, model, decay=0.992 if step > 100 else 0.95)

        running["g"] += float(g_loss.detach())
        running["d"] += d_loss_val
        running["lm"] += float(ls["log_mid"].detach())
        running["ls"] += float(ls["log_side"].detach())
        running["sm"] += float(ls["stereo_ratio"].detach())
        running["adv"] += adv_val
        running["n"] += 1

        if step % 150 == 0 or step == steps:
            n = running["n"]
            dt = time.monotonic() - t_start
            print(
                f"[GAN step {step:4d}/{steps}] {dt:5.0f}s ({dt/step*1000:.0f}ms/st) | "
                f"G={running['g']/n:.3f} D={running['d']/n:.3f} logM={running['lm']/n:.3f} logS={running['ls']/n:.3f} sm={running['sm']/n:.3f}",
                flush=True,
            )
            running = {"g": 0.0, "d": 0.0, "lm": 0.0, "ls": 0.0, "sm": 0.0, "adv": 0.0, "n": 0}

        if step % 300 == 0 or step == steps:
            v = quick_val(ema, val_data, loss_fn, device, is_flow=False)
            sc = 0.5 * (v["12kbps"]["score"] + v["6kbps"]["score"])
            history.append({"step": step, "val": v, "combined_score": round(sc, 4)})
            print(
                f"  -> VAL@{step:4d} | 12k: SNR={v['12kbps']['snr_db']:.2f} logM={v['12kbps']['log_mid']:.3f} logS={v['12kbps']['log_side']:.3f} sm={v['12kbps']['stereo_ratio']:.3f} | "
                f"6k: SNR={v['6kbps']['snr_db']:.2f} logS={v['6kbps']['log_side']:.3f} sm={v['6kbps']['stereo_ratio']:.3f} (comb={sc:.3f})",
                flush=True,
            )
            if sc < best_score:
                best_score = sc
                save_fp16_safetensors(ema, CKPT_DIR / "ecdc_gan_best.safetensors")

    save_fp16_safetensors(ema, CKPT_DIR / "ecdc_gan_final.safetensors")
    elapsed = time.monotonic() - t_start
    print(f"GAN DONE in {elapsed/60:.1f} min | best_score={best_score:.4f}", flush=True)
    return {"model": "gan", "params": count_params(model), "steps": steps, "train_seconds": round(elapsed, 1), "best_score": best_score, "history": history}


def train_flow(ds: InMemoryPairDataset, val_data: dict, steps: int, batch_size: int, device: torch.device) -> dict:
    print(f"\n================ TRAINING MODEL B: 2-STEP FLOW POST-NET ({steps} steps, B={batch_size}) ================", flush=True)
    model = EcdcFlowPostNet().to(device)
    ema = copy.deepcopy(model).eval()
    loss_fn = StereoMultiResStftLoss().to(device)
    print(f"Flow Net: {count_params(model):,} params ({count_params(model)*2/1e6:.2f} MB FP16)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    best_score = 1e9
    history = []
    t_start = time.monotonic()

    v0 = quick_val(ema, val_data, loss_fn, device, is_flow=True)
    print(f"[FLOW step   0] val 12k: SNR={v0['12kbps']['snr_db']:.2f} logM={v0['12kbps']['log_mid']:.3f} logS={v0['12kbps']['log_side']:.3f} sm={v0['12kbps']['stereo_ratio']:.3f} | 6k: logS={v0['6kbps']['log_side']:.3f} sm={v0['6kbps']['stereo_ratio']:.3f}", flush=True)

    running = {"tot": 0.0, "vel": 0.0, "lm": 0.0, "ls": 0.0, "sm": 0.0, "n": 0}

    for step in range(1, steps + 1):
        model.train()
        x, gt = ds.sample_batch(batch_size, device)
        norm_x, gain = rms_normalize(x)
        norm_gt = gt * gain
        y_spec = model.spec.encode(norm_x)
        gt_spec = model.spec.encode(norm_gt)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            x1_hat, x1_masked, v_pred, v_target, t = model.training_step_spec(y_spec, gt_spec)

        x1_hat_f = x1_hat.float()
        m4 = model.mask4
        c_w = torch.tensor([1.0, 1.0, 2.5, 2.5], device=device).view(1, 4, 1, 1) * m4
        denom = c_w.sum() * x.shape[0] * y_spec.shape[-1] + 1e-6

        # Velocity matching (clamped smooth L1 for crisp rectified-flow trajectories) + clean x1 complex L1
        vel_l = (F.smooth_l1_loss(v_pred.float(), v_target.float(), beta=0.25, reduction="none") * c_w).sum() / denom
        x1_l1 = (torch.abs(x1_hat_f - x1_masked.float()) * c_w).sum() / denom

        # Perceptual Stereo & Multi-Res STFT guidance on predicted clean x1 (weighted by mean(t) so high-t gets sharp!)
        pred_norm_wav = model.spec.decode(x1_hat_f, length=x.shape[-1])
        ls = loss_fn(pred_norm_wav, norm_gt)
        t_w = float(t.mean().item()) * 0.8 + 0.2

        loss = (
            2.5 * vel_l
            + 2.0 * x1_l1
            + t_w * (
                0.5 * ls["sc_mid"]
                + 0.7 * ls["sc_side"]
                + 0.9 * ls["log_mid"]
                + 1.6 * ls["log_side"]
                + 0.7 * ls["log_lr"]
                + 0.8 * ls["band_e_mid"]
                + 1.2 * ls["band_e_side"]
                + 1.5 * ls["stereo_ratio"]
            )
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        update_ema(ema, model, decay=0.992 if step > 100 else 0.95)

        running["tot"] += float(loss.detach())
        running["vel"] += float(vel_l.detach())
        running["lm"] += float(ls["log_mid"].detach())
        running["ls"] += float(ls["log_side"].detach())
        running["sm"] += float(ls["stereo_ratio"].detach())
        running["n"] += 1

        if step % 150 == 0 or step == steps:
            n = running["n"]
            dt = time.monotonic() - t_start
            print(
                f"[FLOW step {step:4d}/{steps}] {dt:5.0f}s ({dt/step*1000:.0f}ms/st) | "
                f"L={running['tot']/n:.3f} vel={running['vel']/n:.3f} logM={running['lm']/n:.3f} logS={running['ls']/n:.3f} sm={running['sm']/n:.3f}",
                flush=True,
            )
            running = {"tot": 0.0, "vel": 0.0, "lm": 0.0, "ls": 0.0, "sm": 0.0, "n": 0}

        if step % 300 == 0 or step == steps:
            v = quick_val(ema, val_data, loss_fn, device, is_flow=True)
            sc = 0.5 * (v["12kbps"]["score"] + v["6kbps"]["score"])
            history.append({"step": step, "val": v, "combined_score": round(sc, 4)})
            print(
                f"  -> VAL@{step:4d} | 12k: SNR={v['12kbps']['snr_db']:.2f} logM={v['12kbps']['log_mid']:.3f} logS={v['12kbps']['log_side']:.3f} sm={v['12kbps']['stereo_ratio']:.3f} | "
                f"6k: SNR={v['6kbps']['snr_db']:.2f} logS={v['6kbps']['log_side']:.3f} sm={v['6kbps']['stereo_ratio']:.3f} (comb={sc:.3f})",
                flush=True,
            )
            if sc < best_score:
                best_score = sc
                save_fp16_safetensors(ema, CKPT_DIR / "ecdc_flow_best.safetensors")

    save_fp16_safetensors(ema, CKPT_DIR / "ecdc_flow_final.safetensors")
    elapsed = time.monotonic() - t_start
    print(f"FLOW DONE in {elapsed/60:.1f} min | best_score={best_score:.4f}", flush=True)
    return {"model": "flow", "params": count_params(model), "steps": steps, "train_seconds": round(elapsed, 1), "best_score": best_score, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["gan", "flow", "both"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    ds = InMemoryPairDataset(MANIFEST, crop_samples=96_000)
    val_data = load_holdout_excerpts(device)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    log = {}
    if args.which in ("gan", "both"):
        log["gan"] = train_gan(ds, val_data, args.steps, args.batch_size, device)
    if args.which in ("flow", "both"):
        log["flow"] = train_flow(ds, val_data, args.steps, args.batch_size, device)
    (CKPT_DIR / f"train_log_{args.which}.json").write_text(json.dumps(log, indent=2) + "\n")
    print("TRAINING COMPLETE ->", CKPT_DIR, flush=True)


if __name__ == "__main__":
    main()
