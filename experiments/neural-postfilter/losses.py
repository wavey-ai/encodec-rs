"""Psychoacoustic, Stereo-Width, Multi-Resolution STFT, and PatchGAN Discriminator losses.

Specifically targets EnCodec's measured failure modes:
  1. 4-16 kHz stereo Side collapse (-16 to -23 dB Side/Mid loss)
  2. 4-16 kHz RVQ glassy/metallic timbre & spectral tilt
  3. 16-20 kHz air recovery without 20-24 kHz ultrasonic noise
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from model import SAMPLE_RATE, N_FREQ, SQRT2_INV

LOSS_BANDS = [
    (1_500, 4_000),
    (4_000, 8_000),
    (8_000, 12_000),
    (12_000, 16_000),
    (16_000, 20_000),
]


class StereoMultiResStftLoss(nn.Module):
    """Multi-resolution STFT + explicit Mid/Side + 5-band Energy & Stereo-Ratio loss."""

    def __init__(self) -> None:
        super().__init__()
        self.ffts = [(512, 128), (1024, 256), (2048, 512)]
        for n_fft, _ in self.ffts:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft))

        freqs = torch.fft.rfftfreq(2048, 1.0 / SAMPLE_RATE)
        # Emphasize 2-20 kHz in STFT loss (0-2 kHz is already passed through)
        f_w = torch.ones_like(freqs)
        f_w[(freqs >= 2000) & (freqs <= 20000)] = 2.0
        f_w[freqs > 20500] = 0.25
        self.register_buffer("f_weight_2048", f_w.view(1, -1, 1))

        band_masks = []
        for lo, hi in LOSS_BANDS:
            band_masks.append(((freqs >= lo) & (freqs < hi)).float())
        self.register_buffer("band_masks", torch.stack(band_masks, dim=0))  # [5, 1025]

    def _stft_mag(self, x: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
        # x: [B, N] float32
        win = getattr(self, f"win_{n_fft}")
        z = torch.stft(
            x.float(), n_fft=n_fft, hop_length=hop, win_length=n_fft,
            window=win, center=True, pad_mode="reflect", return_complex=True,
        )
        return torch.sqrt(z.real.pow(2) + z.imag.pow(2) + 1e-10)

    def forward(self, pred_wav: torch.Tensor, gt_wav: torch.Tensor) -> dict[str, torch.Tensor]:
        # pred_wav, gt_wav: [B, 2, N] — batch all 8 mono streams into ONE stft per FFT size!
        B = pred_wav.shape[0]
        pL, pR = pred_wav[:, 0], pred_wav[:, 1]
        gL, gR = gt_wav[:, 0], gt_wav[:, 1]
        pM = (pL + pR) * SQRT2_INV
        pS = (pL - pR) * SQRT2_INV
        gM = (gL + gR) * SQRT2_INV
        gS = (gL - gR) * SQRT2_INV

        stacked = torch.cat([pM, pS, pL, pR, gM, gS, gL, gR], dim=0)  # [8*B, N]

        sc_mid, log_mid = 0.0, 0.0
        sc_side, log_side = 0.0, 0.0
        log_lr = 0.0

        for n_fft, hop in self.ffts:
            mags = self._stft_mag(stacked, n_fft, hop)  # [8*B, F, T]
            mpM, mpS, mpL, mpR, mgM, mgS, mgL, mgR = mags.split(B, dim=0)

            sc_mid = sc_mid + torch.norm(mgM - mpM, p="fro", dim=(-2, -1)).mean() / (
                torch.norm(mgM, p="fro", dim=(-2, -1)).mean() + 1e-6
            )
            sc_side = sc_side + torch.norm(mgS - mpS, p="fro", dim=(-2, -1)).mean() / (
                torch.norm(mgS, p="fro", dim=(-2, -1)).mean() + 1e-6
            )
            log_mid = log_mid + F.l1_loss(torch.log(mpM + 1e-5), torch.log(mgM + 1e-5))
            log_side = log_side + F.l1_loss(torch.log(mpS + 1e-5), torch.log(mgS + 1e-5))
            log_lr = log_lr + 0.5 * (
                F.l1_loss(torch.log(mpL + 1e-5), torch.log(mgL + 1e-5))
                + F.l1_loss(torch.log(mpR + 1e-5), torch.log(mgR + 1e-5))
            )

            if n_fft == 2048:
                pM_pow = mpM.pow(2).mean(dim=-1)
                gM_pow = mgM.pow(2).mean(dim=-1)
                pS_pow = mpS.pow(2).mean(dim=-1)
                gS_pow = mgS.pow(2).mean(dim=-1)
                bm = self.band_masks
                pM_b = (pM_pow @ bm.T) + 1e-10
                gM_b = (gM_pow @ bm.T) + 1e-10
                pS_b = (pS_pow @ bm.T) + 1e-10
                gS_b = (gS_pow @ bm.T) + 1e-10

                band_e_mid = F.l1_loss(torch.log(pM_b), torch.log(gM_b))
                band_e_side = F.l1_loss(torch.log(pS_b), torch.log(gS_b))
                p_sm = torch.log(pS_b) - torch.log(pM_b)
                g_sm = torch.log(gS_b) - torch.log(gM_b)
                stereo_ratio = F.l1_loss(p_sm, g_sm)

        n_sc = float(len(self.ffts))
        return {
            "sc_mid": sc_mid / n_sc,
            "sc_side": sc_side / n_sc,
            "log_mid": log_mid / n_sc,
            "log_side": log_side / n_sc,
            "log_lr": log_lr / n_sc,
            "band_e_mid": band_e_mid,
            "band_e_side": band_e_side,
            "stereo_ratio": stereo_ratio,
        }


class SingleScaleSpecDiscriminator(nn.Module):
    """2D Conv PatchGAN operating on Mid + Side log-magnitude spectrograms (2-20.5 kHz)."""

    def __init__(self, n_fft: int, hop: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", torch.hann_window(n_fft))
        freqs = torch.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
        idx = torch.where((freqs >= 1500.0) & (freqs <= 20500.0))[0]
        self.f_lo = int(idx[0].item())
        self.f_hi = int(idx[-1].item()) + 1

        # Input: 2 channels [log(|M|), log(|S|)]
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(2, 32, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2))),
            spectral_norm(nn.Conv2d(32, 64, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1))),
            spectral_norm(nn.Conv2d(64, 128, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1))),
            spectral_norm(nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1))),
            spectral_norm(nn.Conv2d(128, 1, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))),
        ])

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B = wav.shape[0]
        L, R = wav[:, 0].float(), wav[:, 1].float()
        M = (L + R) * SQRT2_INV
        S = (L - R) * SQRT2_INV
        z = torch.stft(
            torch.cat([M, S], dim=0),
            n_fft=self.n_fft, hop_length=self.hop, win_length=self.n_fft,
            window=self.window, center=True, pad_mode="reflect", return_complex=True,
        )
        mag = torch.log(torch.sqrt(z.real.pow(2) + z.imag.pow(2) + 1e-10) + 1e-5)[:, self.f_lo:self.f_hi, :]
        mM, mS = mag.split(B, dim=0)
        x = torch.stack([mM, mS], dim=1)

        feats = []
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i < len(self.convs) - 1:
                x = F.leaky_relu(x, 0.2)
                feats.append(x)
        return x, feats


class MultiResStereoDiscriminator(nn.Module):
    """3-scale Mid/Side Spectral PatchGAN Discriminator (~650k params, fast on MPS)."""

    def __init__(self) -> None:
        super().__init__()
        self.discs = nn.ModuleList([
            SingleScaleSpecDiscriminator(512, 128),
            SingleScaleSpecDiscriminator(1024, 256),
            SingleScaleSpecDiscriminator(2048, 512),
        ])

    def forward(self, wav: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        logits, feats = [], []
        for d in self.discs:
            l, f = d(wav)
            logits.append(l)
            feats.append(f)
        return logits, feats


def discriminator_hinge_loss(real_logits: list[torch.Tensor], fake_logits: list[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for rl, fl in zip(real_logits, fake_logits):
        loss = loss + torch.mean(F.relu(1.0 - rl)) + torch.mean(F.relu(1.0 + fl))
    return loss / len(real_logits)


def generator_hinge_fm_loss(
    real_feats: list[list[torch.Tensor]],
    fake_logits: list[torch.Tensor],
    fake_feats: list[list[torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    adv = 0.0
    fm = 0.0
    for fl in fake_logits:
        adv = adv + torch.mean(-fl)
    adv = adv / len(fake_logits)

    n_layers = 0
    for rf_list, ff_list in zip(real_feats, fake_feats):
        for rf, ff in zip(rf_list, ff_list):
            fm = fm + F.l1_loss(ff, rf.detach())
            n_layers += 1
    fm = fm / max(n_layers, 1)
    return adv, fm
