"""Standalone objective, psychoacoustic, and STFT-hop modulation metrics for 48 kHz stereo audio.

Pure numpy / scipy / pyloudnorm / torch helpers with zero external codec or MP3 library dependencies.
"""
from __future__ import annotations

import math

import numpy as np
import pyloudnorm as pyln
import torch
from scipy import signal

SAMPLE_RATE = 48_000
BLOCK_SAMPLES = SAMPLE_RATE * 24
SQRT2_INV = 1.0 / math.sqrt(2.0)

BANDS_HZ = [
    (0, 4_000),
    (4_000, 8_000),
    (8_000, 12_000),
    (12_000, 16_000),
    (16_000, 20_000),
    (20_000, 24_000),
]

BARK_EDGES = [
    20, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480,
    1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700,
    9500, 12000, 15500, 20000, 24000,
]

REGIONS = [
    ("0-4 kHz (core)", 20, 4000),
    ("4-8 kHz (pres)", 4000, 8000),
    ("8-16 kHz (air)", 8000, 16000),
    ("16-22 kHz (top)", 16000, 22000),
]


def ratio_db(num: float, den: float, eps: float = 1e-30) -> float:
    return 10.0 * math.log10(max(num, eps) / max(den, eps))


def a_weight_db(f_hz: np.ndarray) -> np.ndarray:
    f = np.maximum(f_hz, 1.0)
    f2 = f * f
    num = (12194.0 ** 2) * (f2 ** 2)
    den = (
        (f2 + 20.6 ** 2)
        * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
        * (f2 + 12194.0 ** 2)
    )
    ra = num / np.maximum(den, 1e-30)
    return 20.0 * np.log10(np.maximum(ra, 1e-12)) + 2.0


def mel_filterbank(n_fft: int, n_mels: int = 128, fmin: float = 20.0, fmax: float = 22000.0) -> np.ndarray:
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        dn = (hi - freqs) / max(hi - mid, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
    row_sum = np.maximum(fb.sum(axis=1, keepdims=True), 1e-12)
    return fb / row_sum


def compute_metrics(ref: np.ndarray, cand: np.ndarray, ref_lufs: float, meter: pyln.Meter) -> dict:
    """Full-track waveform, 6-band STFT, LUFS, and stereo side/mid metrics."""
    n = min(ref.shape[0], cand.shape[0])
    ref = ref[:n]
    cand = cand[:n]

    ref_e = np.zeros(2, dtype=np.float64)
    cand_e = np.zeros(2, dtype=np.float64)
    cross = np.zeros(2, dtype=np.float64)
    err_e = np.zeros(2, dtype=np.float64)
    max_abs_err = 0.0
    for s in range(0, n, BLOCK_SAMPLES):
        e = min(n, s + BLOCK_SAMPLES)
        r = ref[s:e].astype(np.float64)
        c = cand[s:e].astype(np.float64)
        d = c - r
        ref_e += np.sum(r * r, axis=0)
        cand_e += np.sum(c * c, axis=0)
        cross += np.sum(r * c, axis=0)
        err_e += np.sum(d * d, axis=0)
        max_abs_err = max(max_abs_err, float(np.max(np.abs(d))))

    tot_ref_e = float(np.sum(ref_e))
    tot_cand_e = float(np.sum(cand_e))
    tot_cross = float(np.sum(cross))
    tot_err_e = float(np.sum(err_e))
    snr_db = ratio_db(tot_ref_e, tot_err_e)
    alpha = tot_cross / max(tot_ref_e, 1e-30)
    proj_e = alpha * alpha * tot_ref_e
    sisdr_err = max(tot_cand_e - proj_e, 1e-30)
    sisdr_db = ratio_db(proj_e, sisdr_err)

    win_n = min(n, SAMPLE_RATE * 60)
    s0 = max(0, (n - win_n) // 2)
    dec = 8
    rm = ref[s0 : s0 + win_n : dec].mean(axis=1).astype(np.float64)
    cm = cand[s0 : s0 + win_n : dec].mean(axis=1).astype(np.float64)
    rm -= rm.mean()
    cm -= cm.mean()
    corr = signal.correlate(cm, rm, mode="full", method="fft")
    lags = signal.correlation_lags(cm.size, rm.size, mode="full")
    mask = np.abs(lags) <= math.ceil(2048 / dec)
    best_lag = int(lags[mask][int(np.argmax(corr[mask]))]) * dec

    w = int(0.020 * SAMPLE_RATE)
    h = w // 2
    segs = []
    floor = 10.0 ** (-70.0 / 10.0)
    for s in range(0, n - w + 1, h):
        r = ref[s : s + w].astype(np.float64)
        p_sig = float(np.mean(r * r))
        if p_sig < floor:
            continue
        d = cand[s : s + w].astype(np.float64) - r
        p_err = float(np.mean(d * d))
        segs.append(np.clip(ratio_db(p_sig, p_err), -10.0, 35.0))
    seg_arr = np.asarray(segs, dtype=np.float64)

    n_fft = 2048
    hop = 512
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
    band_masks = [
        (freqs >= lo) & (freqs < hi if hi < SAMPLE_RATE // 2 else freqs <= hi)
        for lo, hi in BANDS_HZ
    ]
    sq_log_diff = 0.0
    spec_err = 0.0
    spec_ref = 0.0
    total_bins = 0
    band_acc = [{"sig": 0.0, "err": 0.0, "cand": 0.0, "log_err": 0.0, "cnt": 0} for _ in BANDS_HZ]
    ms_ref_m, ms_ref_s = 0.0, 0.0
    ms_cand_m, ms_cand_s = 0.0, 0.0

    for s in range(0, n, BLOCK_SAMPLES):
        e = min(n, s + BLOCK_SAMPLES)
        if e - s < n_fft:
            continue
        r_blk = ref[s:e]
        c_blk = cand[s:e]
        rm_b = 0.5 * (r_blk[:, 0].astype(np.float64) + r_blk[:, 1].astype(np.float64))
        rs_b = 0.5 * (r_blk[:, 0].astype(np.float64) - r_blk[:, 1].astype(np.float64))
        cm_b = 0.5 * (c_blk[:, 0].astype(np.float64) + c_blk[:, 1].astype(np.float64))
        cs_b = 0.5 * (c_blk[:, 0].astype(np.float64) - c_blk[:, 1].astype(np.float64))
        ms_ref_m += float(np.sum(rm_b * rm_b))
        ms_ref_s += float(np.sum(rs_b * rs_b))
        ms_cand_m += float(np.sum(cm_b * cm_b))
        ms_cand_s += float(np.sum(cs_b * cs_b))

        _, _, r_stft = signal.stft(r_blk, fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft, boundary=None, padded=False, axis=0)
        _, _, c_stft = signal.stft(c_blk, fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft, boundary=None, padded=False, axis=0)
        r_mag = np.abs(r_stft).astype(np.float64)
        c_mag = np.abs(c_stft).astype(np.float64)
        r_db = 20.0 * np.log10(np.maximum(r_mag, 1e-7))
        c_db = 20.0 * np.log10(np.maximum(c_mag, 1e-7))
        diff_db = c_db - r_db
        sq_log_diff += float(np.sum(diff_db * diff_db))
        d_mag = c_mag - r_mag
        spec_err += float(np.sum(d_mag * d_mag))
        spec_ref += float(np.sum(r_mag * r_mag))
        total_bins += diff_db.size

        for bi, bmask in enumerate(band_masks):
            rs_m = r_stft[bmask]
            cs_m = c_stft[bmask]
            es_m = cs_m - rs_m
            band_acc[bi]["sig"] += float(np.sum(rs_m.real.astype(np.float64) ** 2 + rs_m.imag.astype(np.float64) ** 2))
            band_acc[bi]["cand"] += float(np.sum(cs_m.real.astype(np.float64) ** 2 + cs_m.imag.astype(np.float64) ** 2))
            band_acc[bi]["err"] += float(np.sum(es_m.real.astype(np.float64) ** 2 + es_m.imag.astype(np.float64) ** 2))
            db_b = diff_db[bmask]
            band_acc[bi]["log_err"] += float(np.sum(db_b * db_b))
            band_acc[bi]["cnt"] += db_b.size

    lsd_db = math.sqrt(sq_log_diff / max(total_bins, 1))
    spec_conv = math.sqrt(spec_err / max(spec_ref, 1e-30))

    bands = []
    for (lo, hi), acc in zip(BANDS_HZ, band_acc):
        bands.append({
            "band": f"{lo // 1000}-{hi // 1000} kHz",
            "snr_db": round(ratio_db(acc["sig"], acc["err"]), 3),
            "lsd_db": round(math.sqrt(acc["log_err"] / max(acc["cnt"], 1)), 3),
            "energy_delta_db": round(ratio_db(acc["cand"], acc["sig"]), 3),
        })

    cand_lufs = float(meter.integrated_loudness(cand))
    peak_dbfs = 20.0 * math.log10(max(float(np.max(np.abs(cand))), 1e-12))
    ref_sm_db = ratio_db(ms_ref_s, ms_ref_m)
    cand_sm_db = ratio_db(ms_cand_s, ms_cand_m)

    return {
        "snr_db": round(snr_db, 3),
        "sisdr_db": round(sisdr_db, 3),
        "seg_snr_mean_db": round(float(np.mean(seg_arr)), 3),
        "lsd_db": round(lsd_db, 3),
        "spectral_convergence": round(spec_conv, 5),
        "lufs": round(cand_lufs, 3),
        "lufs_delta": round(cand_lufs - ref_lufs, 3),
        "peak_dbfs": round(peak_dbfs, 3),
        "side_to_mid_delta_db": round(cand_sm_db - ref_sm_db, 3),
        "best_lag_samples": best_lag,
        "max_abs_error": round(max_abs_err, 5),
        "bands": bands,
    }


def analyze_candidate(ref: np.ndarray, cand: np.ndarray, fb_mel: np.ndarray) -> dict:
    """Multi-resolution STFT, Log-Mel, Bark RMS, IACC, Side/Mid, flatness, and flux metrics."""
    n = min(ref.shape[0], cand.shape[0])
    ref = ref[:n]
    cand = cand[:n]

    mr_sc, mr_log = [], []
    for n_fft, hop in [(512, 128), (1024, 256), (2048, 512)]:
        sc_err, sc_ref = 0.0, 0.0
        l1_log, cnt_log = 0.0, 0
        for s in range(0, n, BLOCK_SAMPLES):
            e = min(n, s + BLOCK_SAMPLES)
            if e - s < n_fft:
                continue
            _, _, zr = signal.stft(ref[s:e], fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False, axis=0)
            _, _, zc = signal.stft(cand[s:e], fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False, axis=0)
            mr = np.abs(zr).astype(np.float64)
            mc = np.abs(zc).astype(np.float64)
            d = mc - mr
            sc_err += float(np.sum(d * d))
            sc_ref += float(np.sum(mr * mr))
            l1_log += float(np.sum(np.abs(np.log(np.maximum(mc, 1e-7)) - np.log(np.maximum(mr, 1e-7)))))
            cnt_log += mr.size
        mr_sc.append(math.sqrt(sc_err / max(sc_ref, 1e-30)))
        mr_log.append(l1_log / max(cnt_log, 1))

    n_fft = 2048
    hop = 512
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
    aw_lin = 10.0 ** (a_weight_db(freqs) / 20.0)
    aw_w = aw_lin / np.mean(aw_lin)

    bark_masks = [(freqs >= BARK_EDGES[i]) & (freqs < BARK_EDGES[i + 1]) for i in range(len(BARK_EDGES) - 1)]
    bark_sq_err = np.zeros(len(bark_masks), dtype=np.float64)
    bark_frames = 0
    mel_l1_sum, mel_cnt = 0.0, 0
    aw_lsd_sq, aw_weight_sum = 0.0, 0.0

    reg_acc = {}
    for name, lo, hi in REGIONS:
        reg_acc[name] = {
            "mask": (freqs >= lo) & (freqs < hi),
            "r_ll": 0.0, "r_rr": 0.0, "r_lr_re": 0.0,
            "c_ll": 0.0, "c_rr": 0.0, "c_lr_re": 0.0,
            "r_mid": 0.0, "r_side": 0.0, "c_mid": 0.0, "c_side": 0.0,
            "r_flat_sum": 0.0, "c_flat_sum": 0.0, "flat_n": 0,
            "r_flux_sum": 0.0, "c_flux_sum": 0.0, "flux_n": 0,
        }

    env_r_list, env_c_list = [], []

    for s in range(0, n, BLOCK_SAMPLES):
        e = min(n, s + BLOCK_SAMPLES)
        if e - s < n_fft:
            continue
        rb = ref[s:e]
        cb = cand[s:e]
        _, _, zr = signal.stft(rb, fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False, axis=0)
        _, _, zc = signal.stft(cb, fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False, axis=0)
        pr = zr.real.astype(np.float64) ** 2 + zr.imag.astype(np.float64) ** 2
        pc = zc.real.astype(np.float64) ** 2 + zc.imag.astype(np.float64) ** 2
        mr = np.sqrt(pr)
        mc = np.sqrt(pc)

        diff_db = 20.0 * np.log10(np.maximum(mc, 1e-7)) - 20.0 * np.log10(np.maximum(mr, 1e-7))
        aw_lsd_sq += float(np.sum((diff_db ** 2) * aw_w[:, None, None]))
        aw_weight_sum += float(np.sum(aw_w) * diff_db.shape[1] * diff_db.shape[2])

        pr_mono = 0.5 * (pr[:, 0, :] + pr[:, 1, :])
        pc_mono = 0.5 * (pc[:, 0, :] + pc[:, 1, :])
        mel_r = 10.0 * np.log10(np.maximum(fb_mel @ pr_mono, 1e-12))
        mel_c = 10.0 * np.log10(np.maximum(fb_mel @ pc_mono, 1e-12))
        mel_l1_sum += float(np.sum(np.abs(mel_c - mel_r)))
        mel_cnt += mel_r.size

        for bi, bmask in enumerate(bark_masks):
            if not np.any(bmask):
                continue
            br = 10.0 * np.log10(np.maximum(np.mean(pr_mono[bmask], axis=0), 1e-12))
            bc = 10.0 * np.log10(np.maximum(np.mean(pc_mono[bmask], axis=0), 1e-12))
            bark_sq_err[bi] += float(np.sum((bc - br) ** 2))
        bark_frames += pr_mono.shape[1]

        for name, acc in reg_acc.items():
            m = acc["mask"]
            rL, rR = zr[m, 0, :], zr[m, 1, :]
            cL, cR = zc[m, 0, :], zc[m, 1, :]
            acc["r_ll"] += float(np.sum(rL.real ** 2 + rL.imag ** 2))
            acc["r_rr"] += float(np.sum(rR.real ** 2 + rR.imag ** 2))
            acc["r_lr_re"] += float(np.sum(rL.real * rR.real + rL.imag * rR.imag))
            acc["c_ll"] += float(np.sum(cL.real ** 2 + cL.imag ** 2))
            acc["c_rr"] += float(np.sum(cR.real ** 2 + cR.imag ** 2))
            acc["c_lr_re"] += float(np.sum(cL.real * cR.real + cL.imag * cR.imag))

            rM, rS = 0.5 * (rL + rR), 0.5 * (rL - rR)
            cM, cS = 0.5 * (cL + cR), 0.5 * (cL - cR)
            acc["r_mid"] += float(np.sum(rM.real ** 2 + rM.imag ** 2))
            acc["r_side"] += float(np.sum(rS.real ** 2 + rS.imag ** 2))
            acc["c_mid"] += float(np.sum(cM.real ** 2 + cM.imag ** 2))
            acc["c_side"] += float(np.sum(cS.real ** 2 + cS.imag ** 2))

            pr_b = np.maximum(pr_mono[m], 1e-14)
            pc_b = np.maximum(pc_mono[m], 1e-14)
            active = np.mean(pr_b, axis=0) > 1e-10
            if np.any(active):
                r_geo = np.exp(np.mean(np.log(pr_b[:, active]), axis=0))
                r_ari = np.mean(pr_b[:, active], axis=0)
                c_geo = np.exp(np.mean(np.log(pc_b[:, active]), axis=0))
                c_ari = np.mean(pc_b[:, active], axis=0)
                acc["r_flat_sum"] += float(np.sum(r_geo / np.maximum(r_ari, 1e-14)))
                acc["c_flat_sum"] += float(np.sum(c_geo / np.maximum(c_ari, 1e-14)))
                acc["flat_n"] += int(np.sum(active))

            mr_b = 0.5 * (mr[m, 0, :] + mr[m, 1, :])
            mc_b = 0.5 * (mc[m, 0, :] + mc[m, 1, :])
            r_norm = mr_b / np.maximum(np.linalg.norm(mr_b, axis=0, keepdims=True), 1e-9)
            c_norm = mc_b / np.maximum(np.linalg.norm(mc_b, axis=0, keepdims=True), 1e-9)
            acc["r_flux_sum"] += float(np.sum(np.linalg.norm(np.diff(r_norm, axis=1), axis=0)))
            acc["c_flux_sum"] += float(np.sum(np.linalg.norm(np.diff(c_norm, axis=1), axis=0)))
            acc["flux_n"] += mr_b.shape[1] - 1

        step = 480
        trim = ((e - s) // step) * step
        rm_e = np.sqrt(np.mean((0.5 * (rb[:trim, 0] + rb[:trim, 1])).reshape(-1, step).astype(np.float64) ** 2, axis=1))
        cm_e = np.sqrt(np.mean((0.5 * (cb[:trim, 0] + cb[:trim, 1])).reshape(-1, step).astype(np.float64) ** 2, axis=1))
        env_r_list.append(rm_e)
        env_c_list.append(cm_e)

    env_r = np.concatenate(env_r_list)
    env_c = np.concatenate(env_c_list)
    dr = np.maximum(np.diff(env_r), 0.0)
    dc = np.maximum(np.diff(env_c), 0.0)
    onset_corr = float(np.corrcoef(dr, dc)[0, 1])
    env_db_err = float(np.sqrt(np.mean((20.0 * np.log10(np.maximum(env_c, 1e-6)) - 20.0 * np.log10(np.maximum(env_r, 1e-6))) ** 2)))

    bark_rms_db = np.sqrt(bark_sq_err / max(bark_frames, 1))
    bark_low = float(np.mean(bark_rms_db[:21]))
    bark_hf = float(np.mean(bark_rms_db[21:]))
    bark_all = float(np.mean(bark_rms_db))

    regions_out = {}
    for name, acc in reg_acc.items():
        r_iacc = acc["r_lr_re"] / max(math.sqrt(acc["r_ll"] * acc["r_rr"]), 1e-30)
        c_iacc = acc["c_lr_re"] / max(math.sqrt(acc["c_ll"] * acc["c_rr"]), 1e-30)
        r_sm = 10.0 * math.log10(max(acc["r_side"], 1e-30) / max(acc["r_mid"], 1e-30))
        c_sm = 10.0 * math.log10(max(acc["c_side"], 1e-30) / max(acc["c_mid"], 1e-30))
        r_flat = acc["r_flat_sum"] / max(acc["flat_n"], 1)
        c_flat = acc["c_flat_sum"] / max(acc["flat_n"], 1)
        r_flux = acc["r_flux_sum"] / max(acc["flux_n"], 1)
        c_flux = acc["c_flux_sum"] / max(acc["flux_n"], 1)
        regions_out[name] = {
            "ref_iacc": round(r_iacc, 4),
            "cand_iacc": round(c_iacc, 4),
            "iacc_delta": round(c_iacc - r_iacc, 4),
            "side_mid_delta_db": round(c_sm - r_sm, 3),
            "ref_flatness": round(r_flat, 4),
            "cand_flatness": round(c_flat, 4),
            "flatness_ratio": round(c_flat / max(r_flat, 1e-9), 3),
            "flux_ratio": round(c_flux / max(r_flux, 1e-9), 3),
        }

    return {
        "mr_stft_sc": round(float(np.mean(mr_sc)), 5),
        "mr_stft_log_l1": round(float(np.mean(mr_log)), 4),
        "log_mel_l1_db": round(mel_l1_sum / max(mel_cnt, 1), 3),
        "a_weighted_lsd_db": round(math.sqrt(aw_lsd_sq / max(aw_weight_sum, 1e-30)), 3),
        "bark_rms_all_db": round(bark_all, 3),
        "bark_rms_low_db": round(bark_low, 3),
        "bark_rms_hf_db": round(bark_hf, 3),
        "onset_attack_corr": round(onset_corr, 4),
        "env_10ms_rms_db": round(env_db_err, 3),
        "regions": regions_out,
    }


def analyze_click_forensics(cand: np.ndarray, ec: np.ndarray) -> dict:
    """Measure 93.75 Hz / 187.5 Hz hop-rate modulation, E(k%4) comb, dPhi(k%4), and 512-cycle pulsing."""
    diff = cand - ec
    sos = signal.butter(4, 2000, btype="high", fs=SAMPLE_RATE, output="sos")
    hf = signal.sosfiltfilt(sos, diff, axis=0)
    env = np.sqrt(np.mean(hf ** 2, axis=1))
    ds = signal.decimate(env, 16)
    ds -= ds.mean()
    f, p = signal.welch(ds, fs=SAMPLE_RATE / 16, nperseg=min(4096, len(ds)))

    def peak_db(fc: float) -> float:
        m = (f >= fc - 2.0) & (f <= fc + 2.0)
        bg = (f >= fc - 15.0) & (f <= fc + 15.0) & (~m)
        return float(10.0 * np.log10(np.max(p[m]) / max(np.median(p[bg]), 1e-30)))

    s0, s1 = 38 * SAMPLE_RATE, min(diff.shape[0], 48 * SAMPLE_RATE)
    seg = torch.from_numpy(diff[s0:s1].T.copy())
    side = (seg[0] - seg[1]) * SQRT2_INV
    win = torch.hann_window(2048)
    Z = torch.stft(side, 2048, 512, 2048, win, center=True, return_complex=True)[172:680]
    mag = Z.abs()
    e4 = [float(mag[r::4].pow(2).mean()) for r in range(4)]
    e4_norm = [round(v / (sum(e4) / 4.0 + 1e-12), 2) for v in e4]
    prod = Z[:, 1:] * Z[:, :-1].conj()
    dphi = [round(float(torch.angle((prod[r::4] / (prod[r::4].abs() + 1e-12)).mean()) * 180.0 / math.pi), 1) for r in range(4)]

    Zf = torch.stft(side, 128, 32, 128, torch.hann_window(128), center=True, return_complex=True)
    et = Zf[6:].abs().pow(2).mean(dim=0).numpy()
    nh = len(et) // 16
    pp = et[: nh * 16].reshape(nh, 16).mean(axis=0)
    c512 = float(pp.max() / max(pp.min(), 1e-12))

    return {
        "hop93_db": round(peak_db(93.75), 2),
        "hop187_db": round(peak_db(187.5), 2),
        "hop281_db": round(peak_db(281.25), 2),
        "e_mod4": e4_norm,
        "dphi_mod4": dphi,
        "cycle512_max_min": round(c512, 3),
    }
