#!/usr/bin/env python3
"""Train EcdcCarrierNet v2 (5.58 MB FP16, 1-step, 27x RT, mathematically click-free!).

Losses:
  - Multi-resolution Stereo STFT (512/128, 1024/256, 2048/512) Mid/Side/L/R + 5-band energy + S/M ratio
  - Direct Band-Averaged Stereo IACC matching (4-8 kHz & 8-16 kHz)
  - Fine Short-Hop Temporal Flux Loss (n_fft=256/hop=64, n_fft=128/hop=32)
  - Gentle Gain-Mask Temporal Smoothness Regularization
  - 3-scale Mid/Side PatchGAN Discriminator (kicks in gently at step 250 for silky studio air!)

Zero-leakage validation every 250 steps on strictly held-out WESTSIDE_V2 (12k & 6k),
tracking logM, logS, stereo_ratio, IACC, hop93 (dB), and 512-cycle max/min directly!
"""
from __future__ import annotations

import copy
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from scipy import signal

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from carrier_net import EcdcCarrierNet
from model import SAMPLE_RATE, SQRT2_INV, count_params
from losses import (
    StereoMultiResStftLoss,
    MultiResStereoDiscriminator,
    discriminator_hinge_loss,
    generator_hinge_fm_loss,
)
from train_v2 import ShortHopModulationLoss, measure_hop93_db
from train_shootout import InMemoryPairDataset, load_holdout_excerpts, MANIFEST, CKPT_DIR


class StereoIaccLoss(nn.Module):
    """Matches per-band Inter-Aural Cross-Correlation (IACC) on 4-8 kHz and 8-16 kHz."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("win", torch.hann_window(2048))
        freqs = torch.fft.rfftfreq(2048, 1.0 / SAMPLE_RATE)
        m_4_8 = ((freqs >= 4000.0) & (freqs < 8000.0)).float()
        m_8_16 = ((freqs >= 8000.0) & (freqs < 16000.0)).float()
        self.register_buffer("band_masks", torch.stack([m_4_8, m_8_16], dim=0))  # [2, 1025]

    def _band_iacc(self, wav: torch.Tensor) -> torch.Tensor:
        B = wav.shape[0]
        st = torch.cat([wav[:, 0].float(), wav[:, 1].float()], dim=0)
        z = torch.stft(st, 2048, 512, 2048, self.win, center=True, pad_mode="reflect", return_complex=True)
        zL, zR = z.split(B, dim=0)
        cross = (zL.real * zR.real + zL.imag * zR.imag).mean(dim=-1)  # [B, 1025]
        pL = (zL.real.pow(2) + zL.imag.pow(2)).mean(dim=-1)
        pR = (zR.real.pow(2) + zR.imag.pow(2)).mean(dim=-1)
        bm = self.band_masks.T  # [1025, 2]
        c_b = cross @ bm
        l_b = (pL @ bm).clamp(min=1e-10)
        r_b = (pR @ bm).clamp(min=1e-10)
        return c_b / torch.sqrt(l_b * r_b)

    def forward(self, pred_wav: torch.Tensor, gt_wav: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._band_iacc(pred_wav), self._band_iacc(gt_wav))


def measure_cycle512_ratio(pred_2n: np.ndarray, ec_2n: np.ndarray) -> float:
    diff = torch.from_numpy(pred_2n - ec_2n)
    side = (diff[0] - diff[1]) * SQRT2_INV
    Zf = torch.stft(side, 128, 32, 128, torch.hann_window(128), center=True, return_complex=True)
    et = Zf[6:].abs().pow(2).mean(dim=0).numpy()
    nh = len(et) // 16
    if nh < 4:
        return 1.0
    pp = et[: nh * 16].reshape(nh, 16).mean(axis=0)
    return float(pp.max() / max(pp.min(), 1e-12))


def main() -> None:
    steps = 1000
    batch_size = 4
    crop_samples = 65_536  # 1.365s (~1x EnCodec chunk, 5x temporal receptive field, fast MPS!)
    gan_start = 250

    random.seed(20261224)
    np.random.seed(20261224)
    torch.manual_seed(20261224)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ds = InMemoryPairDataset(MANIFEST, crop_samples=crop_samples)
    val_data = load_holdout_excerpts(device)

    model = EcdcCarrierNet().to(device)
    ema = copy.deepcopy(model).eval()
    disc = MultiResStereoDiscriminator().to(device)

    loss_fn = StereoMultiResStftLoss().to(device)
    short_loss_fn = ShortHopModulationLoss().to(device)
    iacc_loss_fn = StereoIaccLoss().to(device)

    print(
        f"=== TRAINING EcdcCarrierNet v2 ({count_params(model):,} params = {count_params(model)*2/1e6:.2f} MB FP16) | "
        f"Disc ({count_params(disc):,} params) ===",
        flush=True,
    )

    opt_g = torch.optim.AdamW(model.parameters(), lr=4.0e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2.0e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=steps, eta_min=2e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=steps, eta_min=2e-5)

    best_score = 1e9
    t_start = time.monotonic()
    running = {"G": 0.0, "D": 0.0, "lm": 0.0, "ls": 0.0, "sm": 0.0, "iacc": 0.0, "sh": 0.0, "n": 0}

    for step in range(1, steps + 1):
        model.train()
        x, gt = ds.sample_batch(batch_size, device)

        # Forward Generator
        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            pred, gains = model.forward_wav_with_gains(x, seed=None)
        pred_f = pred.float()

        # 1. Update Discriminator (in fp32 for MPS spectral_norm stability)
        d_loss_val = 0.0
        if step >= gan_start:
            disc.train()
            opt_d.zero_grad(set_to_none=True)
            real_logits, _ = disc(gt.float())
            fake_logits, _ = disc(pred_f.detach())
            d_loss = discriminator_hinge_loss(real_logits, fake_logits)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()
            sched_d.step()
            d_loss_val = float(d_loss.detach())

        # 2. Update Generator
        opt_g.zero_grad(set_to_none=True)
        ls = loss_fn(pred_f, gt.float())
        sh_l = short_loss_fn(pred_f, gt.float())
        iacc_l = iacc_loss_fn(pred_f, gt.float())

        # Temporal & frequency smoothness on real gain maps (eliminates pumping/chatter!)
        g_smooth_t = torch.mean(torch.abs(gains[:, :, :, 1:] - gains[:, :, :, :-1]))
        g_smooth_f = torch.mean(torch.abs(gains[:, :, 1:, :] - gains[:, :, :-1, :]))

        g_loss = (
            0.6 * ls["sc_mid"]
            + 0.8 * ls["sc_side"]
            + 1.0 * ls["log_mid"]
            + 1.6 * ls["log_side"]
            + 0.7 * ls["log_lr"]
            + 0.9 * ls["band_e_mid"]
            + 1.3 * ls["band_e_side"]
            + 1.6 * ls["stereo_ratio"]
            + 2.0 * iacc_l
            + 0.35 * sh_l
            + 0.25 * g_smooth_t
            + 0.15 * g_smooth_f
        )

        if step >= gan_start:
            disc.eval()
            for p in disc.parameters():
                p.requires_grad_(False)
            _, real_feats = disc(gt.float())
            fake_logits, fake_feats = disc(pred_f)
            adv_l, fm_l = generator_hinge_fm_loss(real_feats, fake_logits, fake_feats)
            for p in disc.parameters():
                p.requires_grad_(True)
            gan_ramp = min(1.0, (step - gan_start) / 150.0)
            g_loss = g_loss + gan_ramp * (0.04 * adv_l + 0.6 * fm_l)

        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_g.step()
        sched_g.step()

        with torch.no_grad():
            dec = 0.990 if step > 100 else 0.95
            for ep, p in zip(ema.parameters(), model.parameters()):
                ep.data.mul_(dec).add_(p.data, alpha=1.0 - dec)

        running["G"] += float(g_loss.detach())
        running["D"] += d_loss_val
        running["lm"] += float(ls["log_mid"].detach())
        running["ls"] += float(ls["log_side"].detach())
        running["sm"] += float(ls["stereo_ratio"].detach())
        running["iacc"] += float(iacc_l.detach())
        running["sh"] += float(sh_l.detach())
        running["n"] += 1

        if step % 100 == 0 or step == steps:
            n = running["n"]
            dt = time.monotonic() - t_start
            print(
                f"[CARRIER {step:4d}/{steps}] {dt:5.0f}s ({dt/step*1000:.0f}ms/st) | "
                f"G={running['G']/n:.3f} D={running['D']/n:.3f} logM={running['lm']/n:.3f} logS={running['ls']/n:.3f} "
                f"sm={running['sm']/n:.3f} iacc={running['iacc']/n:.3f} sh={running['sh']/n:.3f}",
                flush=True,
            )
            running = {"G": 0.0, "D": 0.0, "lm": 0.0, "ls": 0.0, "sm": 0.0, "iacc": 0.0, "sh": 0.0, "n": 0}

        if step % 250 == 0 or step == steps:
            ema.eval()
            sc_list = []
            msg_parts = []
            for rate in ("12kbps", "6kbps"):
                in_2n, gt_2n = val_data[rate]
                pred_v = ema.enhance_chunked(in_2n, seed=42)
                ls_v = loss_fn(pred_v.unsqueeze(0).to(device), gt_2n.unsqueeze(0).to(device))
                iacc_v = float(iacc_loss_fn(pred_v.unsqueeze(0).to(device), gt_2n.unsqueeze(0).to(device)))
                hop93 = measure_hop93_db(pred_v.numpy(), in_2n.numpy())
                c512 = measure_cycle512_ratio(pred_v.numpy(), in_2n.numpy())
                sc = float(ls_v["log_mid"] + 1.5 * ls_v["log_side"] + 1.0 * ls_v["stereo_ratio"] + 0.8 * ls_v["band_e_mid"] + 1.5 * iacc_v)
                sc_list.append(sc)
                msg_parts.append(
                    f"{rate}: logM={float(ls_v['log_mid']):.3f} logS={float(ls_v['log_side']):.3f} "
                    f"sm={float(ls_v['stereo_ratio']):.3f} iacc={iacc_v:.3f} hop93={hop93:+.1f}dB c512={c512:.2f}x"
                )
            comb = 0.5 * sum(sc_list)
            print(f"  -> VAL@{step:4d} | {' | '.join(msg_parts)} (comb={comb:.3f})", flush=True)
            if comb < best_score:
                best_score = comb
                sd = {k: v.detach().cpu().to(torch.float16) for k, v in ema.net.state_dict().items()}
                save_file(sd, str(CKPT_DIR / "ecdc_carrier_v2_best.safetensors"))

    sd = {k: v.detach().cpu().to(torch.float16) for k, v in ema.net.state_dict().items()}
    save_file(sd, str(CKPT_DIR / "ecdc_carrier_v2_final.safetensors"))
    print(f"CARRIER-V2 DONE in {(time.monotonic()-t_start)/60:.1f} min | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
