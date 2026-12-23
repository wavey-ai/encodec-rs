"""Tiny client-ready (~3.5M param, ~7 MB FP16) EnCodec M/S Cubic-STFT restoration models.

Two head-to-head architectures sharing the exact same ~3.5M-param backbone and
hard spectral safety guards (0-3 kHz Mid pass-through + >20.5 kHz ultrasonic rolloff):
  1. EcdcGanPostNet  : 1-step deterministic + envelope-gated HF excitation post-net
  2. EcdcFlowPostNet : 2-step conditional flow-matching post-net
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 48_000
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = 2048
N_FREQ_FULL = N_FFT // 2 + 1  # 1025
N_FREQ = 1024  # 0 .. 23,976 Hz (power-of-2 for clean Conv2d strides)
SQRT2_INV = 1.0 / math.sqrt(2.0)


def rms_normalize(wav: torch.Tensor, target_rms: float = 0.1, eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    rms = torch.sqrt(torch.mean(wav.float() ** 2, dim=(-2, -1), keepdim=True)).clamp(min=eps)
    gain = target_rms / rms
    return wav * gain, gain


def build_freq_masks(
    n_freq: int = N_FREQ,
    sr: int = SAMPLE_RATE,
    mid_lo: tuple[float, float] = (3200.0, 4200.0),
    side_lo: tuple[float, float] = (2000.0, 3200.0),
    hi_cut: tuple[float, float] = (19500.0, 20500.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return [1, 4, F, 1] active residual mask and [1, 1, F, 1] ultrasonic taper.

    - Mid (ch 0,1): 0 below 3.0 kHz (100% preserves EnCodec bass/vocal/snare punch),
      ramps 3.0->4.0 kHz, active 4.0->19.5 kHz, tapers 19.5->20.5 kHz to 0.
    - Side (ch 2,3): 0 below 1.0 kHz (mono-clean sub-bass), ramps 1.0->2.0 kHz,
      active 2.0->19.5 kHz, tapers 19.5->20.5 kHz to 0.
    """
    freqs = torch.linspace(0.0, sr / 2.0, n_freq + 1)[:n_freq]

    def ramp_up(f, f0, f1):
        u = ((f - f0) / max(f1 - f0, 1.0)).clamp(0.0, 1.0)
        return 0.5 * (1.0 - torch.cos(math.pi * u))

    def ramp_down(f, f0, f1):
        u = ((f - f0) / max(f1 - f0, 1.0)).clamp(0.0, 1.0)
        return 0.5 * (1.0 + torch.cos(math.pi * u))

    w_hi = ramp_down(freqs, hi_cut[0], hi_cut[1])
    w_mid = ramp_up(freqs, mid_lo[0], mid_lo[1]) * w_hi
    w_side = ramp_up(freqs, side_lo[0], side_lo[1]) * w_hi

    mask4 = torch.stack([w_mid, w_mid, w_side, w_side], dim=0).view(1, 4, n_freq, 1)
    # 2-channel sinusoidal frequency positional encoding so Conv2d knows exact Hz
    fnorm = freqs / (sr / 2.0)
    fpos = torch.stack([torch.sin(math.pi * fnorm), torch.cos(math.pi * fnorm)], dim=0).view(1, 2, n_freq, 1)
    return mask4, w_hi.view(1, 1, n_freq, 1), fpos


class CubicSpectralTransform(nn.Module):
    """Exact-invertible 48 kHz stereo Mid/Side c=1/3 compressed complex STFT."""

    def __init__(self, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH, eps: float = 1e-7) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.eps = eps
        self.register_buffer("window", torch.hann_window(n_fft))

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """[B, 2, N] -> [B, 4, 1024, T] float32 (M_r, M_i, S_r, S_i)."""
        wav_f = wav.float()
        B, C, N = wav_f.shape
        mid = (wav_f[:, 0] + wav_f[:, 1]) * SQRT2_INV
        side = (wav_f[:, 0] - wav_f[:, 1]) * SQRT2_INV
        ms = torch.stack([mid, side], dim=1).reshape(B * 2, N)
        # Note: torch.stft on MPS works cleanly on float32
        stft = torch.stft(
            ms,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        stft = stft[:, :N_FREQ, :].view(B, 2, N_FREQ, -1)
        mag = torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-14)
        z_c = stft * (mag + self.eps).pow(-2.0 / 3.0)
        return torch.stack([z_c[:, 0].real, z_c[:, 0].imag, z_c[:, 1].real, z_c[:, 1].imag], dim=1)

    def decode(self, spec: torch.Tensor, length: int | None = None) -> torch.Tensor:
        """[B, 4, 1024, T] -> [B, 2, N] float32."""
        spec_f = spec.float().clamp(-12.0, 12.0)
        B, _, _, T = spec_f.shape
        zm_r, zm_i, zs_r, zs_i = spec_f[:, 0], spec_f[:, 1], spec_f[:, 2], spec_f[:, 3]
        ms_m_sq = zm_r.pow(2) + zm_i.pow(2)
        ms_s_sq = zs_r.pow(2) + zs_i.pow(2)
        zm = torch.complex(zm_r * ms_m_sq, zm_i * ms_m_sq)
        zs = torch.complex(zs_r * ms_s_sq, zs_i * ms_s_sq)
        stft = torch.stack([zm, zs], dim=1)
        nyq = torch.zeros(B, 2, 1, T, device=spec_f.device, dtype=stft.dtype)
        stft_full = torch.cat([stft, nyq], dim=2).reshape(B * 2, N_FREQ_FULL, T)
        ms = torch.istft(
            stft_full,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            length=length,
        ).view(B, 2, -1)
        left = (ms[:, 0] + ms[:, 1]) * SQRT2_INV
        right = (ms[:, 0] - ms[:, 1]) * SQRT2_INV
        return torch.stack([left, right], dim=1)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, t_dim: int | None = None, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.t_proj = nn.Linear(t_dim, out_ch * 2) if t_dim is not None else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h)
        if self.t_proj is not None and t_emb is not None:
            scale, shift = self.t_proj(F.silu(t_emb)).chunk(2, dim=-1)
            h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class DualPathBottleneckBlock(nn.Module):
    """Frequency Self-Attention (L=32) + Multi-Scale Temporal Depthwise Conv + FFN.

    Linear O(T) in time, global harmonic mixing across all 32 frequency bands,
    100% WebGPU/MLX/ONNX native ops (no RoPE, no quadratic time attention).
    """

    def __init__(self, dim: int = 192, num_heads: int = 4, dilation: int = 1, t_dim: int | None = None) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # 1. Cross-frequency attention (across F=32 bands per time frame)
        self.f_norm = nn.LayerNorm(dim)
        self.f_qkv = nn.Linear(dim, dim * 3)
        self.f_out = nn.Linear(dim, dim)

        # 2. Temporal depthwise-separable conv (across time T per freq band)
        self.t_norm = nn.GroupNorm(8, dim)
        self.t_dw = nn.Conv2d(dim, dim, kernel_size=(3, 7), padding=(1, 3 * dilation), dilation=(1, dilation), groups=dim)
        self.t_pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.t_pw2 = nn.Conv2d(dim, dim, kernel_size=1)

        # Optional FiLM conditioning for Flow Matching timestep t
        self.t_film = nn.Linear(t_dim, dim * 2) if t_dim is not None else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, D, F=32, T]
        B, D, F_b, T = x.shape

        # Frequency self-attention: reshape to [B*T, F, D]
        xf = x.permute(0, 3, 2, 1).reshape(B * T, F_b, D)
        h = self.f_norm(xf)
        q, k, v = self.f_qkv(h).chunk(3, dim=-1)
        q = q.view(B * T, F_b, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B * T, F_b, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B * T, F_b, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B * T, F_b, D)
        xf = xf + self.f_out(attn)
        x = xf.reshape(B, T, F_b, D).permute(0, 3, 2, 1)

        # Temporal depthwise conv + gated pointwise FFN
        h2 = self.t_norm(x)
        if self.t_film is not None and t_emb is not None:
            sc, sh = self.t_film(F.silu(t_emb)).chunk(2, dim=-1)
            h2 = h2 * (1.0 + sc[:, :, None, None]) + sh[:, :, None, None]
        h2 = self.t_dw(h2)
        a, b = self.t_pw1(h2).chunk(2, dim=1)
        h2 = self.t_pw2(a * F.silu(b))
        return x + h2


class TinyMsStftUNet(nn.Module):
    """~3.8M-param lossless freq_pack=4 2D Conv U-Net + Dual-Path Frequency-Time Bottleneck.

    Losslessly packs 4 adjacent FFT bins (93.75 Hz/group) into channels at the stem
    (F: 1024 -> 256) and unpacks back to 1024 bins at the head — 4x faster on Metal/WebGPU
    with zero downsampling loss and higher capacity in the harmonic/stereo bottleneck.
    """

    def __init__(
        self,
        in_channels: int,
        freq_pack: int = 4,
        c1: int = 64,
        c2: int = 128,
        bot_dim: int = 224,
        bot_depth: int = 4,
        use_timestep: bool = False,
        predict_gate: bool = True,
    ) -> None:
        super().__init__()
        self.freq_pack = freq_pack
        t_dim = 128 if use_timestep else None
        self.t_embedder = TimestepEmbedder(t_dim) if use_timestep else None
        self.predict_gate = predict_gate

        # Stem at packed F=256 (1024 // 4)
        self.stem = nn.Conv2d(in_channels * freq_pack, c1, kernel_size=3, padding=1)
        self.enc1 = ResBlock2D(c1, c1, t_dim=t_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=(4, 3), stride=(4, 1), padding=(0, 1))  # 256 -> 64

        self.enc2 = ResBlock2D(c2, c2, t_dim=t_dim)
        self.down2 = nn.Conv2d(c2, bot_dim, kernel_size=(2, 3), stride=(2, 1), padding=(0, 1))  # 64 -> 32

        self.freq_pos = nn.Parameter(torch.randn(1, bot_dim, 32, 1) * 0.02)
        dilations = [1, 2, 4, 1][:bot_depth]
        self.blocks = nn.ModuleList(
            [DualPathBottleneckBlock(bot_dim, num_heads=4, dilation=d, t_dim=t_dim) for d in dilations]
        )

        self.up2 = nn.Conv2d(bot_dim, c2, kernel_size=3, padding=1)
        self.dec2 = ResBlock2D(c2 * 2, c2, t_dim=t_dim)

        self.up1 = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
        self.dec1 = ResBlock2D(c1 * 2, c1, t_dim=t_dim)

        self.head_norm = nn.GroupNorm(8, c1)
        self.head_delta = nn.Conv2d(c1, 4 * freq_pack, kernel_size=3, padding=1)
        self.head_gate = nn.Conv2d(c1, 2 * freq_pack, kernel_size=3, padding=1) if predict_gate else None

        # Near-zero init on output head so step 0 starts cleanly at EnCodec identity!
        nn.init.zeros_(self.head_delta.weight)
        nn.init.zeros_(self.head_delta.bias)
        if self.head_gate is not None:
            nn.init.zeros_(self.head_gate.weight)
            nn.init.constant_(self.head_gate.bias, 2.0)  # sigmoid(2.0) ~= 0.88

    def forward(self, inp: torch.Tensor, t: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, C, F_b, T = inp.shape
        p = self.freq_pack
        # Lossless sub-band pack: [B, C, 1024, T] -> [B, C*p, 256, T]
        x = inp.view(B, C, F_b // p, p, T).permute(0, 1, 3, 2, 4).reshape(B, C * p, F_b // p, T)
        t_emb = self.t_embedder(t) if (self.t_embedder is not None and t is not None) else None

        s1 = self.enc1(self.stem(x), t_emb)
        s2 = self.enc2(self.down1(s1), t_emb)
        b = self.down2(s2) + self.freq_pos

        for blk in self.blocks:
            b = blk(b, t_emb)

        u2 = self.up2(F.interpolate(b, scale_factor=(2, 1), mode="nearest"))
        d2 = self.dec2(torch.cat([u2, s2], dim=1), t_emb)

        u1 = self.up1(F.interpolate(d2, scale_factor=(4, 1), mode="nearest"))
        d1 = self.dec1(torch.cat([u1, s1], dim=1), t_emb)

        h = F.silu(self.head_norm(d1))
        delta_p = self.head_delta(h)  # [B, 4*p, 256, T]
        delta = delta_p.view(B, 4, p, F_b // p, T).permute(0, 1, 3, 2, 4).reshape(B, 4, F_b, T)
        if self.head_gate is not None:
            gate_p = torch.sigmoid(self.head_gate(h))  # [B, 2*p, 256, T]
            gate = gate_p.view(B, 2, p, F_b // p, T).permute(0, 1, 3, 2, 4).reshape(B, 2, F_b, T)
        else:
            gate = None
        return delta, gate


class EcdcGanPostNet(nn.Module):
    """Model A: 1-step deterministic + envelope-gated stochastic HF excitation post-net (~3.45M params)."""

    def __init__(self) -> None:
        super().__init__()
        self.spec = CubicSpectralTransform()
        mask4, w_hi, fpos = build_freq_masks()
        self.register_buffer("mask4", mask4)
        self.register_buffer("w_hi", w_hi)
        self.register_buffer("fpos", fpos)
        # Input channels: 4 (y) + 2 (envelope-gated HF/side excitation z) + 2 (freq sin/cos pos) = 8
        self.net = TinyMsStftUNet(in_channels=8, use_timestep=False, predict_gate=True)

    def _make_excitation(self, y: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        """Frame-energy-gated stochastic phase seed for 1-step stereo air & HF shimmer."""
        B, _, F_b, T = y.shape
        # Local broadband frame energy from Mid [0..16 kHz] -> silent frames get exact 0 excitation!
        mid_mag = torch.sqrt(y[:, 0].pow(2) + y[:, 1].pow(2) + 1e-10)
        frame_env = mid_mag[:, 16:680, :].mean(dim=1, keepdim=True).unsqueeze(1)  # [B, 1, 1, T]
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            z = torch.randn((B, 2, F_b, T), generator=gen, dtype=torch.float32).to(y.device, dtype=y.dtype)
        else:
            z = torch.randn((B, 2, F_b, T), device=y.device, dtype=y.dtype)
        # Apply only where Side/Mid restoration is active (zero below 1 kHz & above 20.5 kHz)
        active = self.mask4[:, 2:4, :, :].to(y.dtype)  # [1, 2, F, 1]
        return z * frame_env.to(y.dtype) * active * 0.25

    def forward_spec(self, y: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        B, _, _, T = y.shape
        z = self._make_excitation(y, seed=seed)
        fpos = self.fpos.to(y.dtype).expand(B, -1, -1, T)
        delta, gate = self.net(torch.cat([y, z, fpos], dim=1))
        g4 = torch.stack([gate[:, 0], gate[:, 0], gate[:, 1], gate[:, 1]], dim=1)
        m4 = self.mask4.to(y.dtype)
        # Outside mask4: out == y identically (0-3 kHz Mid & 0-1 kHz Side 100% preserved!)
        # Inside mask4: out = g4 * y + delta (can attenuate metallic RVQ + synthesize stereo/HF!)
        out = y * (1.0 - m4) + m4 * (g4 * y + delta)
        # Keep ultrasonic >20.5 kHz cleanly quiet (no +13 dB HF explosion)
        w_hi = self.w_hi.to(y.dtype)
        out = out * w_hi + y * (1.0 - w_hi)
        return out

    def forward_wav(self, wav: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        norm_wav, gain = rms_normalize(wav)
        y = self.spec.encode(norm_wav)
        pred_spec = self.forward_spec(y, seed=seed)
        out_wav = self.spec.decode(pred_spec, length=wav.shape[-1])
        return out_wav / gain

    @torch.inference_mode()
    def enhance_chunked(self, wav_2n: torch.Tensor, chunk_seconds: float = 2.6667, overlap: float = 0.25, seed: int = 42) -> torch.Tensor:
        """Enhance [2, N] float32 audio with Hann overlap-add (chunk-aligned to 2x EnCodec 1.333s)."""
        return _enhance_overlap_add(self, wav_2n, chunk_seconds=chunk_seconds, overlap=overlap, seed=seed)


class EcdcFlowPostNet(nn.Module):
    """Model B: 2-step EnCodec-trained Conditional Flow Matching post-net (~3.55M params).

    Prior-shifted rectified flow operating strictly inside mask4 (0-3 kHz Mid & >20.5 kHz protected):
      x_0 = y + mask4 * sigma_env * eps
      x_t = (1 - t) * x_0 + t * x_1
      v_target = x_1 - x_0
    """

    def __init__(self) -> None:
        super().__init__()
        self.spec = CubicSpectralTransform()
        mask4, w_hi, fpos = build_freq_masks()
        self.register_buffer("mask4", mask4)
        self.register_buffer("w_hi", w_hi)
        self.register_buffer("fpos", fpos)
        # Prior sigma envelope: slightly higher on Side (stereo synthesis!) & 16-20 kHz air
        freqs = torch.linspace(0.0, SAMPLE_RATE / 2.0, N_FREQ + 1)[:N_FREQ]
        frac = (freqs / (SAMPLE_RATE / 2.0)).clamp(0.0, 1.0)
        sig_m = 0.14 + 0.08 * frac  # 0.14 -> 0.22 across active Mid
        sig_s = 0.22 + 0.06 * frac  # 0.22 -> 0.28 across active Side
        sigma4 = torch.stack([sig_m, sig_m, sig_s, sig_s], dim=0).view(1, 4, N_FREQ, 1) * mask4
        self.register_buffer("sigma4", sigma4)
        # Input channels: 4 (x_t) + 4 (y) + 2 (fpos) = 10
        self.net = TinyMsStftUNet(in_channels=10, use_timestep=True, predict_gate=False)

    def predict_x1(self, x_t: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict clean x1 directly (x1-prediction parameterization gives rock-solid 2-step Euler!)."""
        B, _, _, T = y.shape
        fpos = self.fpos.to(y.dtype).expand(B, -1, -1, T)
        delta, _ = self.net(torch.cat([x_t, y, fpos], dim=1), t=t)
        m4 = self.mask4.to(y.dtype)
        x1_hat = y + m4 * delta
        w_hi = self.w_hi.to(y.dtype)
        return x1_hat * w_hi + y * (1.0 - w_hi)

    def _prior_noise(self, y: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        B, _, F_b, T = y.shape
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            eps = torch.randn((B, 4, F_b, T), generator=gen, dtype=torch.float32).to(y.device, dtype=y.dtype)
        else:
            eps = torch.randn_like(y)
        mid_mag = torch.sqrt(y[:, 0].pow(2) + y[:, 1].pow(2) + 1e-10)
        frame_env = (mid_mag[:, 16:680, :].mean(dim=1, keepdim=True).unsqueeze(1) * 4.0).clamp(0.0, 1.0)
        return self.sigma4.to(y.dtype) * eps * frame_env.to(y.dtype)

    def training_step_spec(self, y: torch.Tensor, x1_gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (x1_hat, x1_masked, v_pred, v_target, t) with matched prior envelope."""
        B = y.shape[0]
        t = torch.sigmoid(torch.randn(B, device=y.device, dtype=torch.float32) * 0.9 - 0.3).clamp(0.02, 0.95)
        x0 = y + self._prior_noise(y, seed=None)
        m4 = self.mask4.to(y.dtype)
        x1_masked = y * (1.0 - m4) + m4 * x1_gt
        t_view = t.view(B, 1, 1, 1).to(y.dtype)
        x_t = (1.0 - t_view) * x0 + t_view * x1_masked
        x1_hat = self.predict_x1(x_t, y, t)
        v_target = x1_masked - x0
        v_pred = (x1_hat - x_t) / (1.0 - t_view).clamp(min=0.05)
        return x1_hat, x1_masked, v_pred, v_target, t

    @torch.inference_mode()
    def sample_spec(self, y: torch.Tensor, steps: int = 2, seed: int = 42) -> torch.Tensor:
        B = y.shape[0]
        x = y + self._prior_noise(y, seed=seed)
        dt = 1.0 / steps
        for i in range(steps):
            t_val = i / steps
            t = torch.full((B,), t_val, device=y.device, dtype=torch.float32)
            x1_hat = self.predict_x1(x, y, t)
            if i == steps - 1:
                x = x1_hat
            else:
                v = (x1_hat - x) / max(1.0 - t_val, 1e-4)
                x = x + dt * v
        return x

    def forward_wav(self, wav: torch.Tensor, steps: int = 2, seed: int = 42) -> torch.Tensor:
        norm_wav, gain = rms_normalize(wav)
        y = self.spec.encode(norm_wav)
        pred_spec = self.sample_spec(y, steps=steps, seed=seed)
        out_wav = self.spec.decode(pred_spec, length=wav.shape[-1])
        return out_wav / gain

    @torch.inference_mode()
    def enhance_chunked(self, wav_2n: torch.Tensor, steps: int = 2, chunk_seconds: float = 2.6667, overlap: float = 0.25, seed: int = 42) -> torch.Tensor:
        return _enhance_overlap_add(self, wav_2n, chunk_seconds=chunk_seconds, overlap=overlap, seed=seed, steps=steps)


@torch.inference_mode()
def _enhance_overlap_add(
    model: nn.Module,
    wav_2n: torch.Tensor,
    chunk_seconds: float = 2.6667,
    overlap: float = 0.25,
    seed: int = 42,
    steps: int | None = None,
) -> torch.Tensor:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    use_amp = device.type in ("cuda", "mps") and dtype != torch.float32

    wav = wav_2n.float().cpu()
    N = wav.shape[1]
    chunk_frames = max(64, int(round(chunk_seconds * SAMPLE_RATE / HOP_LENGTH)))
    chunk_len = (chunk_frames - 1) * HOP_LENGTH
    hop = max(HOP_LENGTH * 8, int(chunk_len * (1.0 - overlap)))

    out = torch.zeros((2, N), dtype=torch.float64)
    w_sum = torch.zeros((1, N), dtype=torch.float64)
    fade = int(chunk_len - hop)
    win = torch.ones(chunk_len, dtype=torch.float64)
    if fade > 0:
        ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, fade, dtype=torch.float64)))
        win[:fade] = ramp
        win[-fade:] = ramp.flip(0)

    pos = 0
    idx = 0
    while pos < N:
        end = min(N, pos + chunk_len)
        seg = wav[:, pos:end]
        orig_l = seg.shape[1]
        if orig_l < chunk_len:
            seg = F.pad(seg.unsqueeze(0), (0, chunk_len - orig_l), mode="constant", value=0.0).squeeze(0)
        x = seg.unsqueeze(0).to(device)
        with torch.amp.autocast(device.type, dtype=dtype, enabled=use_amp):
            if steps is not None:
                y = model.forward_wav(x, steps=steps, seed=seed + idx)
            else:
                y = model.forward_wav(x, seed=seed + idx)
        y_cpu = y[0, :, :orig_l].float().cpu().double()
        w_seg = win[:orig_l].clone()
        if pos == 0:
            w_seg[:fade] = 1.0
        if end == N:
            w_seg[-min(fade, orig_l):] = 1.0
        out[:, pos:end] += y_cpu * w_seg.unsqueeze(0)
        w_sum[:, pos:end] += w_seg.unsqueeze(0)
        if end == N:
            break
        pos += hop
        idx += 1

    return (out / w_sum.clamp(min=1e-8)).float()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
