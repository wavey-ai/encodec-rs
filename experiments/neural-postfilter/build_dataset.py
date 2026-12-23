#!/usr/bin/env python3
"""Generate exact encodec-rs 12 kbps & 6 kbps round-trip training pairs in parallel.

Strictly excludes ALL Westside tracks (zero leakage for held-out WESTSIDE_V2 eval).
Saves float32 WAV pairs under target/experiments/neural-postfilter/dataset/ alongside manifest.json.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ENCODEC_ROOT = Path(__file__).resolve().parents[2]
LORI_ROOT = Path(os.environ.get("AUDIO_CORPUS_ROOT", str(ENCODEC_ROOT.parent / "lori-asha")))
WASM_SCRIPT = ENCODEC_ROOT / "scripts/wasm-encode-fixture.mjs"
BUNDLES = {
    "12kbps": ENCODEC_ROOT / "dist/wasm-fixed-bundles/bundles/encodec_48khz_12kbps_1333ms",
    "6kbps": ENCODEC_ROOT / "dist/wasm-fixed-bundles/bundles/encodec_48khz_6kbps_1333ms",
}
OUT_ROOT = Path(os.environ.get("POSTFILTER_WORK_DIR", str(ENCODEC_ROOT / "target/experiments/neural-postfilter"))) / "dataset"

# 14 clean, deduplicated 48 kHz / 24-bit stereo non-Westside mixes + masters (7 songs x 2 versions)
TRAIN_SOURCES = [
    ("01_1976_mix", LORI_ROOT / "confirmation-mixes/1976_MIX 4 CONFIRMATION_130323.wav"),
    ("02_1976_mstr", LORI_ROOT / "bg-masters/06 1976 (Mix 4) (BG MSTR) 4824.wav"),
    ("03_after_dark_mix", LORI_ROOT / "confirmation-mixes/AFTER DARK_MIX 4 CONFIRMATION_130323.wav"),
    ("04_after_dark_mstr", LORI_ROOT / "bg-masters/07 After Dark (Mix 4) (BG MSTR) 4824.wav"),
    ("05_as_it_seems_mix", LORI_ROOT / "confirmation-mixes/AS IT SEEMS_MIX 4 CONFIRMATION_130323.wav"),
    ("06_as_it_seems_mstr", LORI_ROOT / "bg-masters/05 As It Seems (Mix 4) (BG MSTR) 4824.wav"),
    ("07_i_want_her_mix", LORI_ROOT / "confirmation-mixes/I WANT HER_MIX 4 CONFIRMATION_130323.wav"),
    ("08_i_want_her_mstr", LORI_ROOT / "bg-masters/04 I Want Her (Mix 4) (BG MSTR) 4824.wav"),
    ("09_pray4me_mix", LORI_ROOT / "confirmation-mixes/PRAY 4 ME_MIX 4 CONFIRMATION_130323.wav"),
    ("10_pray4me_mstr", LORI_ROOT / "bg-masters/02 Pray 4 Me (Mix 4) (BG MSTR) 4824.wav"),
    ("11_sugar_free_mix", LORI_ROOT / "confirmation-mixes/SUGAR FREE_MIX 4 CONFIRMATION_130323.wav"),
    ("12_sugar_free_mstr", LORI_ROOT / "bg-masters/03 Sugar Free (Mix 4) (BG MSTR) 4824.wav"),
    ("13_light_mix", LORI_ROOT / "confirmation-mixes/THERE IS A LIGHT THAT NEVER GOES OUT_MIX 4 CONFIRMATION_130323.wav"),
    ("14_light_mstr", LORI_ROOT / "bg-masters/08 There Is A Light That Never Goes Out (Mix 4) (BG MSTR) 4824.wav"),
]


def process_one(track_id: str, src_path: Path, rate: str) -> dict:
    assert "westside" not in src_path.name.lower(), f"Leakage guard tripped on {src_path}"
    bundle = BUNDLES[rate]
    ecdc_dir = OUT_ROOT / "ecdc" / rate
    wav_dir = OUT_ROOT / "decoded" / rate
    ecdc_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    ecdc_out = ecdc_dir / f"{track_id}.ecdc"
    wav_out = wav_dir / f"{track_id}.wav"

    t0 = time.monotonic()
    if not wav_out.exists() or wav_out.stat().st_size < 1_000_000:
        subprocess.run(
            [
                "node", str(WASM_SCRIPT), "encode",
                "--encodec-wasm-root", str(ENCODEC_ROOT.parent),
                "--bundle", str(bundle),
                "--custom-encoder-root", str(bundle / "encoder"),
                "--custom-encoder-kernel-module", str(bundle / "encoder/encodec-encoder-relaxed.mjs"),
                "--progress-every", "999",
                str(src_path), str(ecdc_out),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "node", str(WASM_SCRIPT), "decode",
                "--encodec-wasm-root", str(ENCODEC_ROOT.parent),
                "--bundle", str(bundle),
                "--custom-decoder-root", str(bundle / "decoder"),
                "--custom-kernel-module", str(bundle / "decoder/encodec-convtranspose-relaxed.mjs"),
                "--float-wav",
                "--progress-every", "999",
                str(ecdc_out), str(wav_out),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    elapsed = time.monotonic() - t0
    rec = {
        "id": track_id,
        "rate": rate,
        "source": str(src_path),
        "ecdc": str(ecdc_out),
        "decoded": str(wav_out),
        "ecdc_bytes": ecdc_out.stat().st_size if ecdc_out.exists() else 0,
        "elapsed_s": round(elapsed, 2),
    }
    print(f"[done] {rate:6s} {track_id:20s} ({elapsed:5.1f}s)", flush=True)
    return rec


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    jobs = [(tid, p, rate) for rate in ("12kbps", "6kbps") for tid, p in TRAIN_SOURCES]
    t_all = time.monotonic()
    records = []
    # 4 P-cores on M4 (no CPU oversubscription)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(process_one, tid, p, rate) for tid, p, rate in jobs]
        for fut in as_completed(futs):
            records.append(fut.result())
    records.sort(key=lambda r: (r["rate"], r["id"]))
    manifest = {
        "created_at": time.time(),
        "total_wall_s": round(time.monotonic() - t_all, 2),
        "holdout": [
            str(LORI_ROOT / "confirmation-mixes/WESTSIDE_V2_MIX 4 CONFIRMATION_140323.wav"),
            str(LORI_ROOT / "confirmation-mixes/WESTSIDE_MIX 4 CONFIRMATION_130323.wav"),
            str(LORI_ROOT / "bg-masters/01 Westside (Mix 4) (BG MSTR) 4824.wav"),
        ],
        "pairs": records,
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nALL {len(records)} PAIRS READY in {manifest['total_wall_s']:.1f}s -> {OUT_ROOT / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
