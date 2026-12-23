#!/usr/bin/env node
// Sample-accurate, frame-aligned real-time A/B web player modelled directly on wavey.baby's Mastering Deck.
// Uses pure-JS 24-bit WAV decoding (zero Safari decodeAudioData hangs), single shared 48 kHz AudioContext clock,
// 0-sample-drift parallel voices, click-free 5 ms crossfade, exact LUFS level-matching,
// Compare Original (O) toggle, and Monitor Matrix (Stereo / Side Only / HF > 8 kHz / Mid / Mono).
import { createServer } from 'node:http';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const PORT = Number(process.env.PORT || 4848);
const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const WORK_DIR = process.env.POSTFILTER_WORK_DIR || join(REPO_ROOT, 'target/experiments/neural-postfilter');
const SRC_WAV = process.env.HOLDOUT_SRC || join(REPO_ROOT, '../lori-asha/confirmation-mixes/WESTSIDE_V2_MIX 4 CONFIRMATION_140323.wav');

const TRACKS = {
  '12k': [
    {
      id: 'orig', key: '1', label: 'Original', sub: '48 kHz Lossless',
      file: SRC_WAV, lufs: -13.814,
      meta: '48 kHz / 24-bit master · 0.00 dB S/M · IACC 0.805',
    },
    {
      id: 'ec12', key: '2', label: 'EnCodec 12k', sub: '10.67 kbps',
      file: join(WORK_DIR, 'holdout/westside_v2_12kbps_roundtrip.wav'), lufs: -14.174,
      meta: 'Baseline · 4–8k S/M −22.7 dB · 8–16k −15.8 dB · Bark 2.02 / 3.48',
    },
    {
      id: 'gan12', key: '3', label: 'v1 GAN', sub: '6.1 MB · +14.3 dB click',
      file: join(WORK_DIR, 'outputs/03_westside_v2_12k_our_gan_best.wav'), lufs: -13.948,
      meta: 'v1 complex STFT · 4–8k −3.4 dB · 8–16k −3.8 dB · hop93 +14.3 dB (2.26×)',
    },
    {
      id: 'flow12', key: '4', label: 'v1 Flow', sub: '6.8 MB · +22.2 dB click',
      file: join(WORK_DIR, 'outputs/03_westside_v2_12k_our_flow_best.wav'), lufs: -14.041,
      meta: 'v1 complex STFT · 4–8k −2.8 dB · 8–16k −0.9 dB · hop93 +22.2 dB (10.22×)',
    },
    {
      id: 'carrier12', key: '5', label: 'v2 CarrierNet', sub: '5.6 MB · 18.2× RT · +0.3 dB hop93',
      file: join(WORK_DIR, 'outputs/04_westside_v2_12k_our_carrier_v2.wav'), lufs: -13.998,
      meta: 'v2 Time-Domain Carrier · LogMel 2.57 · 16–20k LSD 9.66 · hop93 +0.3 dB (1.10×)',
    },
  ],
  '6k': [
    {
      id: 'orig6', key: '1', label: 'Original', sub: '48 kHz Lossless',
      file: SRC_WAV, lufs: -13.814,
      meta: '48 kHz / 24-bit master · 0.00 dB S/M · IACC 0.805',
    },
    {
      id: 'ec6', key: '2', label: 'EnCodec 6k', sub: '5.18 kbps',
      file: join(WORK_DIR, 'holdout/westside_v2_6kbps_roundtrip.wav'), lufs: -14.335,
      meta: 'Baseline · 4–8k S/M −23.2 dB · 8–16k −16.3 dB · Bark 2.54 / 3.69',
    },
    {
      id: 'gan6', key: '3', label: 'v1 GAN', sub: '6.1 MB · v1',
      file: join(WORK_DIR, 'outputs/03_westside_v2_6k_our_gan_best.wav'), lufs: -14.160,
      meta: 'v1 complex STFT · 4–8k −4.2 dB · 8–16k −4.3 dB · Bark 2.56 / 3.56',
    },
    {
      id: 'flow6', key: '4', label: 'v1 Flow', sub: '6.8 MB · v1',
      file: join(WORK_DIR, 'outputs/03_westside_v2_6k_our_flow_best.wav'), lufs: -14.225,
      meta: 'v1 complex STFT · 4–8k −3.8 dB · 8–16k −1.8 dB · Bark 2.50 / 3.53',
    },
    {
      id: 'carrier6', key: '5', label: 'v2 CarrierNet', sub: '5.6 MB · 19.2× RT · +0.9 dB hop93',
      file: join(WORK_DIR, 'outputs/04_westside_v2_6k_our_carrier_v2.wav'), lufs: -14.178,
      meta: 'v2 Time-Domain Carrier · LogMel 2.94 · 16–20k LSD 9.84 · hop93 +0.9 dB (1.07×)',
    },
  ],
};

const FILE_MAP = new Map();
for (const group of Object.values(TRACKS)) {
  for (const t of group) {
    if (!existsSync(t.file)) throw new Error(`Missing WAV: ${t.file}`);
    FILE_MAP.set(t.id, t.file);
  }
}

const CLIENT_TRACKS = Object.fromEntries(
  Object.entries(TRACKS).map(([k, list]) => [
    k,
    list.map(({ file, ...rest }) => ({ ...rest, url: `/audio/${rest.id}.wav` })),
  ])
);

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>wavey · EnCodec Restore A/B</title>
<style>
  :root {
    --bg: #111216;
    --panel: #171920;
    --panel-hi: #1f222b;
    --border: #262a35;
    --ink: #f3f4f8;
    --muted: #8c93a5;
    --accent: #ff2e83;
    --green: #2ee59d;
    --cyan: #56ccf2;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .wrap {
    max-width: 920px;
    margin: 0 auto;
    padding: 26px 20px 60px;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    margin-bottom: 18px;
    flex-wrap: wrap;
  }
  .title-block h1 {
    margin: 0;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .title-block .sub {
    font-size: 12.5px;
    color: var(--muted);
    margin-top: 3px;
  }
  .seg {
    display: inline-flex;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 3px;
    gap: 2px;
  }
  .seg button {
    background: transparent;
    color: var(--muted);
    border: 0;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: 0.1s;
  }
  .seg button:hover { color: var(--ink); }
  .seg button.active { background: var(--accent); color: #fff; }
  .seg.mon button.active { background: var(--cyan); color: #091016; }

  /* Pure black theatre audio screen matching wavey.baby */
  .theatre {
    background: #000000;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px 14px;
    margin-bottom: 14px;
  }
  .theatre-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 10px;
    flex-wrap: wrap;
  }
  .active-readout {
    display: flex;
    align-items: center;
    gap: 9px;
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 10px var(--accent);
  }
  .dot.orig {
    background: var(--green);
    box-shadow: 0 0 10px var(--green);
  }
  .active-title {
    font-size: 15px;
    font-weight: 700;
  }
  .active-sub {
    font-family: "SF Mono", ui-monospace, Menlo, monospace;
    font-size: 11.5px;
    color: var(--muted);
  }
  .clock {
    font-family: "SF Mono", ui-monospace, Menlo, monospace;
    font-size: 13px;
    color: var(--muted);
  }
  .clock b { color: var(--ink); }
  .canvas-stack {
    position: relative;
  }
  canvas#osc {
    width: 100%;
    height: 58px;
    display: block;
    margin-bottom: 6px;
  }
  canvas#wave {
    width: 100%;
    height: 92px;
    display: block;
    cursor: pointer;
    border-radius: 6px;
  }
  .hover-tip {
    position: absolute;
    bottom: 96px;
    transform: translateX(-50%);
    background: #1a1d26;
    border: 1px solid #353b4d;
    color: var(--ink);
    font-family: "SF Mono", ui-monospace, Menlo, monospace;
    font-size: 11px;
    padding: 2px 6px;
    border-radius: 5px;
    pointer-events: none;
    display: none;
  }
  .theatre-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 10px;
    gap: 12px;
    flex-wrap: wrap;
    font-family: "SF Mono", ui-monospace, Menlo, monospace;
    font-size: 11.5px;
    color: var(--muted);
  }
  .live-meters { display: flex; gap: 14px; }
  .live-meters b { color: var(--green); }

  /* Version selector strip (like wavey.baby mastering cut pills) */
  .cuts-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 14px;
  }
  @media (max-width: 700px) {
    .cuts-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .cut-btn {
    background: var(--panel);
    border: 1.5px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    color: var(--ink);
    text-align: left;
    cursor: pointer;
    transition: 0.1s;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .cut-btn:hover { background: var(--panel-hi); border-color: #3a4052; }
  .cut-btn.active {
    border-color: var(--accent);
    background: rgba(255, 46, 131, 0.12);
  }
  .cut-btn.orig-active {
    border-color: var(--green);
    background: rgba(46, 229, 157, 0.10);
  }
  .cut-btn.loading { opacity: 0.5; }
  .cut-btn.featured { grid-column: 1 / -1; border-color: rgba(86, 204, 242, 0.45); }
  .cut-btn.featured.active { border-color: var(--accent); }
  .cut-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }
  .cut-name {
    font-size: 13.5px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .kbd {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 19px;
    height: 19px;
    border-radius: 5px;
    font-family: "SF Mono", ui-monospace, Menlo, monospace;
    font-size: 10.5px;
    font-weight: 700;
    background: #101218;
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .cut-btn.active .kbd { background: var(--accent); border-color: var(--accent); color: #fff; }
  .cut-btn.orig-active .kbd { background: var(--green); border-color: var(--green); color: #09130e; }
  .cut-sub {
    font-family: "SF Mono", ui-monospace, Menlo, monospace;
    font-size: 11px;
    color: var(--muted);
  }

  /* Unified aligned transport + monitor bar */
  .bar {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }
  button.ctrl {
    background: var(--panel);
    color: var(--ink);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 13px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: 0.1s;
  }
  button.ctrl:hover { background: var(--panel-hi); border-color: #3d4457; }
  button.ctrl.play {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
    min-width: 92px;
  }
  button.ctrl.ab {
    border-color: rgba(46, 229, 157, 0.45);
    color: var(--green);
  }
  button.ctrl.ab.active {
    background: var(--green);
    border-color: var(--green);
    color: #08140e;
  }
  button.ctrl.on {
    border-color: var(--green);
    color: var(--green);
    background: rgba(46, 229, 157, 0.08);
  }
  .spacer { flex: 1; }
  .cues {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-bottom: 14px;
  }
  .cue {
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .cue:hover { color: var(--ink); border-color: #3b4254; }
  .cue b { color: var(--cyan); font-family: "SF Mono", ui-monospace, Menlo, monospace; margin-right: 5px; }

  .foot-note {
    font-size: 12px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    border-top: 1px solid var(--border);
    padding-top: 12px;
  }
  .foot-note b { color: var(--ink); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title-block">
      <h1>WESTSIDE_V2 · Frame-Aligned Codec A/B</h1>
      <div class="sub">Sample-locked 48 kHz Web Audio · keys <b>1–5</b> switch cuts · <b>O</b> toggle Original · <b>Space</b> play/pause</div>
    </div>
    <div class="seg" id="rateSeg">
      <button class="active" data-rate="12k">12 kbps</button>
      <button data-rate="6k">6 kbps</button>
    </div>
  </header>

  <div class="theatre">
    <div class="theatre-head">
      <div class="active-readout">
        <span class="dot" id="nowDot"></span>
        <span class="active-title" id="nowName">Loading…</span>
        <span class="active-sub" id="nowSub"></span>
      </div>
      <div class="clock"><b id="curTime">1:11.0</b> / <span id="totTime">3:12.9</span></div>
    </div>
    <div class="canvas-stack">
      <canvas id="osc"></canvas>
      <canvas id="wave"></canvas>
      <div class="hover-tip" id="hoverTip">0:00</div>
    </div>
    <div class="theatre-foot">
      <div id="nowMeta">Decoding 48 kHz / 24-bit PCM buffers…</div>
      <div class="live-meters">
        <span>HF&gt;8k: <b id="mHf">—</b></span>
        <span>4–18k Side/Mid: <b id="mSm">—</b></span>
      </div>
    </div>
  </div>

  <div class="cuts-row" id="cutsRow"></div>

  <div class="bar">
    <button class="ctrl play" id="playBtn" disabled>Loading…</button>
    <button class="ctrl ab" id="origToggle" title="Instant A/B against lossless Original (key: O)">Original (O)</button>
    <button class="ctrl on" id="matchBtn" title="Exact integrated LUFS match to -14.5 LUFS (key: M)">Volume Match</button>
    <button class="ctrl" id="loopBtn" title="Loop 8s window from cue (key: L)">Loop 8s</button>
    <button class="ctrl" id="blindBtn" title="Shuffle & hide labels">Blind</button>
    <span class="spacer"></span>
    <div class="seg mon" id="monSeg" title="Audit stereo collapse with Side Only or HF shimmer with HF > 8 kHz">
      <button class="active" data-mon="stereo">Stereo</button>
      <button data-mon="side">Side Only</button>
      <button data-mon="hf8k">HF &gt; 8k</button>
      <button data-mon="mid">Mid</button>
      <button data-mon="mono">Mono</button>
    </div>
  </div>

  <div class="cues">
    <button class="cue" data-sec="0"><b>0:00</b>Intro</button>
    <button class="cue" data-sec="38"><b>0:38</b>Sparse Verse</button>
    <button class="cue" data-sec="71"><b>1:11</b>Chorus (cymbals &amp; stereo)</button>
    <button class="cue" data-sec="100"><b>1:40</b>Vocal Belt</button>
    <button class="cue" data-sec="159"><b>2:39</b>Final Climax</button>
    <span class="spacer"></span>
    <button class="cue" id="backBtn"><b>−5s</b></button>
    <button class="cue" id="fwdBtn"><b>+5s</b></button>
  </div>

  <div class="foot-note">
    <div id="loadStatus">Decoding 12 kbps set…</div>
    <div>Tip: flip <b>2 (EnCodec) ↔ 4 (v1 Flow) ↔ 5 (v2 CarrierNet) ↔ O (Original)</b> — or switch to <b>Side Only</b> / <b>HF &gt; 8k</b>.</div>
  </div>
</div>

<script>
const TRACKS = ${JSON.stringify(CLIENT_TRACKS)};
const TARGET_LUFS = -14.5;

// Pure-JS 16/24/32-bit PCM & float WAV decoder (matches wavey.baby master-sync-audio.js;
// never stalls or fails on 24-bit WAVs in Safari even before AudioContext starts).
function decodeWavToAudioBuffer(ctx, arrayBuffer) {
  if (arrayBuffer.byteLength < 44) return null;
  const view = new DataView(arrayBuffer);
  if (view.getUint32(0, false) !== 0x52494646 || view.getUint32(8, false) !== 0x57415645) return null;
  let pos = 12, audioFormat = 0, channels = 0, sampleRate = 0, bitsPerSample = 0, dataOffset = 0, dataBytes = 0;
  while (pos + 8 <= arrayBuffer.byteLength) {
    const chunkId = view.getUint32(pos, false);
    const chunkSize = view.getUint32(pos + 4, true);
    pos += 8;
    if (pos > arrayBuffer.byteLength) break;
    if (chunkId === 0x666d7420 && chunkSize >= 16) {
      audioFormat = view.getUint16(pos, true);
      channels = view.getUint16(pos + 2, true);
      sampleRate = view.getUint32(pos + 4, true);
      bitsPerSample = view.getUint16(pos + 14, true);
      if (audioFormat === 0xfffe && chunkSize >= 40) audioFormat = view.getUint16(pos + 24, true);
    } else if (chunkId === 0x64617461) {
      dataOffset = pos;
      dataBytes = Math.min(chunkSize, arrayBuffer.byteLength - pos);
      break;
    }
    pos += chunkSize + (chunkSize & 1);
  }
  if (!dataOffset || !dataBytes || !channels || !sampleRate || !bitsPerSample) return null;
  const bps = bitsPerSample >> 3;
  const stride = channels * bps;
  const frames = Math.floor(dataBytes / stride);
  const buf = ctx.createBuffer(channels, frames, sampleRate);
  const ch = [];
  for (let c = 0; c < channels; c++) ch.push(buf.getChannelData(c));
  const bytes = new Uint8Array(arrayBuffer, dataOffset, frames * stride);

  if (audioFormat === 1 && bitsPerSample === 24 && channels === 2) {
    const scale = 1 / 8388608;
    const L = ch[0], R = ch[1];
    for (let i = 0, p = 0; i < frames; i++, p += 6) {
      let s0 = bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16);
      if (s0 & 0x800000) s0 |= ~0xffffff;
      L[i] = s0 * scale;
      let s1 = bytes[p + 3] | (bytes[p + 4] << 8) | (bytes[p + 5] << 16);
      if (s1 & 0x800000) s1 |= ~0xffffff;
      R[i] = s1 * scale;
    }
    return buf;
  }
  if (audioFormat === 3 && bitsPerSample === 32 && channels === 2 && (dataOffset & 3) === 0) {
    const f32 = new Float32Array(arrayBuffer, dataOffset, frames * 2);
    const L = ch[0], R = ch[1];
    for (let i = 0, j = 0; i < frames; i++, j += 2) { L[i] = f32[j]; R[i] = f32[j + 1]; }
    return buf;
  }
  return null;
}

let ctx = null;
let rate = '12k';
let selectedIdx = 1;   // EnCodec baseline
let abOriginal = false; // Instant Original (O) override
let monMode = 'stereo'; // stereo | side | hf8k | mid | mono
let playing = false;
let matchLufs = true;
let loop8s = false;
let loopStart = 71;
let blindMode = false;
let blindOrder = [0, 1, 2, 3, 4];

const buffers = new Map();
const peaksCache = new Map();
let activeNodes = [];
let startCtxTime = 0;
let startOffset = 71.0;
let duration = 192.936;

// Monitor bus nodes
let busIn = null;
let monGains = null;
let analyserTime = null, analyserM = null, analyserS = null;

const $ = (id) => document.getElementById(id);
const waveCanvas = $('wave'), wctx = waveCanvas.getContext('2d');
const oscCanvas = $('osc'), octx = oscCanvas.getContext('2d');
const hoverTip = $('hoverTip');

function ensureCtx() {
  if (ctx) return ctx;
  ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 48000 });
  busIn = ctx.createGain();

  // Monitor matrix: stereo, side-only (L-R), mid-only (L+R), mono, and HF > 8 kHz (4th-order HPF)
  const split = ctx.createChannelSplitter(2);
  busIn.connect(split);

  // 1. Stereo direct
  const gStereo = ctx.createGain();
  busIn.connect(gStereo);
  gStereo.connect(ctx.destination);

  // 2. Mid / Mono: 0.5*(L+R) to both L & R
  const midNode = ctx.createGain(); midNode.gain.value = 0.5;
  split.connect(midNode, 0); split.connect(midNode, 1);
  const gMid = ctx.createGain(); gMid.gain.value = 0;
  const midMerge = ctx.createChannelMerger(2);
  midNode.connect(gMid);
  gMid.connect(midMerge, 0, 0); gMid.connect(midMerge, 0, 1);
  midMerge.connect(ctx.destination);

  // 3. Side Only: 0.5*(L-R) to L, -0.5*(L-R) to R (preserves exact stereo side listening!)
  const invR = ctx.createGain(); invR.gain.value = -1;
  const sideNode = ctx.createGain(); sideNode.gain.value = 0.5;
  split.connect(sideNode, 0);
  split.connect(invR, 1); invR.connect(sideNode);
  const gSide = ctx.createGain(); gSide.gain.value = 0;
  const sideInv = ctx.createGain(); sideInv.gain.value = -1;
  const sideMerge = ctx.createChannelMerger(2);
  sideNode.connect(gSide);
  gSide.connect(sideMerge, 0, 0);
  gSide.connect(sideInv); sideInv.connect(sideMerge, 0, 1);
  sideMerge.connect(ctx.destination);

  // 4. HF > 8 kHz (cascaded highpass biquads)
  const hp1 = ctx.createBiquadFilter(); hp1.type = 'highpass'; hp1.frequency.value = 8000; hp1.Q.value = 0.707;
  const hp2 = ctx.createBiquadFilter(); hp2.type = 'highpass'; hp2.frequency.value = 8000; hp2.Q.value = 0.707;
  const gHf = ctx.createGain(); gHf.gain.value = 0;
  busIn.connect(hp1); hp1.connect(hp2); hp2.connect(gHf); gHf.connect(ctx.destination);

  monGains = { stereo: gStereo, mid: gMid, side: gSide, hf8k: gHf };

  // Analysers tapped from busIn (pre-monitor-filter so meters always show true signal)
  analyserTime = ctx.createAnalyser(); analyserTime.fftSize = 1024;
  analyserM = ctx.createAnalyser(); analyserM.fftSize = 2048; analyserM.smoothingTimeConstant = 0.72;
  analyserS = ctx.createAnalyser(); analyserS.fftSize = 2048; analyserS.smoothingTimeConstant = 0.72;
  busIn.connect(analyserTime);
  midNode.connect(analyserM);
  sideNode.connect(analyserS);

  applyMonitorMatrix();
  return ctx;
}

function applyMonitorMatrix() {
  if (!monGains || !ctx) return;
  const t = ctx.currentTime;
  monGains.stereo.gain.setTargetAtTime(monMode === 'stereo' ? 1 : 0, t, 0.004);
  monGains.mid.gain.setTargetAtTime(monMode === 'mid' || monMode === 'mono' ? 1 : 0, t, 0.004);
  // +6 dB makeup on Side Only & HF>8k so quiet air/side details are effortless to hear!
  monGains.side.gain.setTargetAtTime(monMode === 'side' ? 2.0 : 0, t, 0.004);
  monGains.hf8k.gain.setTargetAtTime(monMode === 'hf8k' ? 2.5 : 0, t, 0.004);
}

function getList() { return TRACKS[rate]; }
function getDisplayOrder() { return blindMode ? blindOrder : getList().map((_, i) => i); }
function activeIdx() { return abOriginal ? 0 : selectedIdx; }
function lufsGain(t) { return matchLufs ? Math.pow(10, (TARGET_LUFS - t.lufs) / 20) : 1.0; }
function fmtTime(sec) {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return m + ':' + (r < 10 ? '0' : '') + r.toFixed(1);
}

function currentPos() {
  if (!playing || !ctx) return startOffset;
  let pos = startOffset + (ctx.currentTime - startCtxTime);
  if (loop8s) {
    const end = Math.min(duration, loopStart + 8.0);
    if (pos >= end) pos = loopStart + ((pos - loopStart) % Math.max(0.1, end - loopStart));
  }
  return Math.min(duration, Math.max(0, pos));
}

function stopNodes() {
  for (const n of activeNodes) {
    try { n.source.stop(); } catch {}
    try { n.source.disconnect(); n.gain.disconnect(); } catch {}
  }
  activeNodes = [];
}

function startPlayback(offsetSec) {
  const c = ensureCtx();
  if (c.state === 'suspended') c.resume();
  stopNodes();
  const list = getList();
  if (!list.every((t) => buffers.has(t.id))) return;

  const off = Math.max(0, Math.min(duration - 0.05, offsetSec));
  const t0 = c.currentTime + 0.025;
  startCtxTime = t0;
  startOffset = off;
  const cur = activeIdx();

  activeNodes = list.map((t, idx) => {
    const src = c.createBufferSource();
    src.buffer = buffers.get(t.id);
    if (loop8s) {
      src.loop = true;
      src.loopStart = loopStart;
      src.loopEnd = Math.min(src.buffer.duration, loopStart + 8.0);
    }
    const g = c.createGain();
    g.gain.setValueAtTime(idx === cur ? lufsGain(t) : 0.0, t0);
    src.connect(g);
    g.connect(busIn);
    src.start(t0, off);
    return { source: src, gain: g, track: t };
  });

  if (!loop8s && activeNodes[0]) {
    activeNodes[0].source.onended = () => {
      if (playing && currentPos() >= duration - 0.15) {
        playing = false;
        startOffset = 0;
        stopNodes();
        updateUI();
      }
    };
  }
  playing = true;
  updateUI();
}

function pausePlayback() {
  if (!playing) return;
  startOffset = currentPos();
  playing = false;
  stopNodes();
  updateUI();
}

function applyVoiceGains() {
  if (!playing || !ctx || !activeNodes.length) return;
  const now = ctx.currentTime;
  const ramp = 0.005;
  const cur = activeIdx();
  activeNodes.forEach((n, i) => {
    const target = i === cur ? lufsGain(n.track) : 0.0;
    n.gain.gain.cancelScheduledValues(now);
    n.gain.gain.setValueAtTime(n.gain.gain.value, now);
    n.gain.gain.linearRampToValueAtTime(target, now + ramp);
  });
}

function selectCut(idx) {
  selectedIdx = idx;
  abOriginal = false;
  applyVoiceGains();
  updateUI();
}

function toggleOriginal() {
  abOriginal = !abOriginal;
  applyVoiceGains();
  updateUI();
}

function seekTo(sec) {
  const clamped = Math.max(0, Math.min(duration - 0.05, sec));
  if (loop8s) loopStart = clamped;
  startOffset = clamped;
  if (playing) startPlayback(clamped);
  else drawCanvases();
}

function computePeaks(buf) {
  const nBins = 480;
  const ch0 = buf.getChannelData(0);
  const ch1 = buf.numberOfChannels > 1 ? buf.getChannelData(1) : ch0;
  const step = Math.floor(ch0.length / nBins);
  const out = new Float32Array(nBins);
  for (let i = 0; i < nBins; i++) {
    let mx = 0;
    const base = i * step;
    for (let j = 0; j < step; j += 8) {
      const v = Math.max(Math.abs(ch0[base + j]), Math.abs(ch1[base + j]));
      if (v > mx) mx = v;
    }
    out[i] = mx;
  }
  return out;
}

async function loadGroup(r) {
  const c = ensureCtx();
  const list = TRACKS[r];
  let done = 0;
  const refresh = () => {
    $('loadStatus').textContent = done === list.length
      ? \`\${list.length}/\${list.length} sample-aligned 48 kHz WAVs ready (\${r.toUpperCase()} set)\`
      : \`Decoding \${r.toUpperCase()} set: \${done}/\${list.length}…\`;
    updateUI();
  };
  refresh();

  await Promise.all(list.map(async (t) => {
    if (!buffers.has(t.id)) {
      const resp = await fetch(t.url);
      const ab = await resp.arrayBuffer();
      const decoded = decodeWavToAudioBuffer(c, ab) || await c.decodeAudioData(ab);
      buffers.set(t.id, decoded);
      if (t.id.startsWith('orig')) {
        duration = decoded.duration;
        $('totTime').textContent = fmtTime(duration);
        peaksCache.set('orig', computePeaks(decoded));
      }
    }
    done++;
    refresh();
  }));
}

function updateUI() {
  const list = getList();
  const cur = activeIdx();
  const t = list[cur];
  const ready = list.every((x) => buffers.has(x.id));
  const letters = ['A', 'B', 'C', 'D', 'E'];
  const slot = getDisplayOrder().indexOf(cur);

  $('nowDot').classList.toggle('orig', cur === 0 && !blindMode);
  if (blindMode) {
    $('nowName').textContent = \`Blind Candidate \${letters[slot]}\`;
    $('nowSub').textContent = abOriginal ? '(Original override)' : '';
    $('nowMeta').textContent = 'Blind mode active · keys 1–5 to compare · toggle Blind OFF to reveal';
  } else {
    $('nowName').textContent = t.label;
    $('nowSub').textContent = t.sub;
    const gDb = matchLufs ? (TARGET_LUFS - t.lufs) : 0;
    const gTxt = matchLufs ? \` · \${gDb >= 0 ? '+' : ''}\${gDb.toFixed(2)} dB LUFS match\` : ' · raw level';
    $('nowMeta').textContent = t.meta + gTxt;
  }

  $('playBtn').disabled = !ready;
  $('playBtn').textContent = !ready ? 'Loading…' : (playing ? 'Pause' : 'Play');
  $('origToggle').classList.toggle('active', abOriginal);
  $('matchBtn').classList.toggle('on', matchLufs);
  $('loopBtn').classList.toggle('on', loop8s);
  $('blindBtn').classList.toggle('on', blindMode);

  const row = $('cutsRow');
  row.innerHTML = '';
  getDisplayOrder().forEach((realIdx, dispIdx) => {
    const item = list[realIdx];
    const isLoaded = buffers.has(item.id);
    const isAct = realIdx === cur;
    const btn = document.createElement('button');
    btn.className = 'cut-btn'
      + (!blindMode && realIdx === 4 ? ' featured' : '')
      + (isAct ? (realIdx === 0 && !blindMode ? ' orig-active' : ' active') : '')
      + (!isLoaded ? ' loading' : '');
    btn.innerHTML = blindMode
      ? \`<div class="cut-top"><span class="cut-name"><span class="kbd">\${dispIdx + 1}</span>Candidate \${letters[dispIdx]}</span></div><span class="cut-sub">\${isLoaded ? 'Ready' : 'Loading…'}</span>\`
      : \`<div class="cut-top"><span class="cut-name"><span class="kbd">\${dispIdx + 1}</span>\${item.label}</span></div><span class="cut-sub">\${item.sub}</span>\`;
    btn.onclick = () => selectCut(realIdx);
    row.appendChild(btn);
  });
}

function drawCanvases() {
  const dpr = window.devicePixelRatio || 1;
  const pos = currentPos();
  const frac = duration > 0 ? pos / duration : 0;
  const isOrig = activeIdx() === 0 && !blindMode;
  const accent = isOrig ? '#2ee59d' : '#ff2e83';

  // 1. Live oscilloscope
  const oW = oscCanvas.clientWidth, oH = oscCanvas.clientHeight;
  if (oscCanvas.width !== Math.round(oW * dpr) || oscCanvas.height !== Math.round(oH * dpr)) {
    oscCanvas.width = Math.round(oW * dpr);
    oscCanvas.height = Math.round(oH * dpr);
  }
  octx.save();
  octx.scale(dpr, dpr);
  octx.fillStyle = '#000000';
  octx.fillRect(0, 0, oW, oH);
  octx.strokeStyle = '#1b1f29';
  octx.beginPath(); octx.moveTo(0, oH / 2); octx.lineTo(oW, oH / 2); octx.stroke();

  if (playing && analyserTime) {
    const td = new Float32Array(analyserTime.fftSize);
    analyserTime.getFloatTimeDomainData(td);
    octx.strokeStyle = monMode === 'side' || monMode === 'hf8k' ? '#56ccf2' : accent;
    octx.lineWidth = 1.4;
    octx.beginPath();
    const step = td.length / oW;
    for (let x = 0; x < oW; x++) {
      const v = td[Math.floor(x * step)] || 0;
      const y = oH / 2 - v * (oH * 0.44);
      if (x === 0) octx.moveTo(x, y); else octx.lineTo(x, y);
    }
    octx.stroke();
  }
  octx.restore();

  // 2. Waveform overview
  const W = waveCanvas.clientWidth, H = waveCanvas.clientHeight;
  if (waveCanvas.width !== Math.round(W * dpr) || waveCanvas.height !== Math.round(H * dpr)) {
    waveCanvas.width = Math.round(W * dpr);
    waveCanvas.height = Math.round(H * dpr);
  }
  wctx.save();
  wctx.scale(dpr, dpr);
  wctx.fillStyle = '#000000';
  wctx.fillRect(0, 0, W, H);

  if (loop8s && duration > 0) {
    const x0 = (loopStart / duration) * W;
    const x1 = (Math.min(duration, loopStart + 8.0) / duration) * W;
    wctx.fillStyle = 'rgba(46, 229, 157, 0.14)';
    wctx.fillRect(x0, 0, Math.max(2, x1 - x0), H);
  }
  for (const s of [38, 71, 100, 159]) {
    wctx.fillStyle = 'rgba(86, 204, 242, 0.25)';
    wctx.fillRect((s / duration) * W, 0, 1, H);
  }
  const peaks = peaksCache.get('orig');
  if (peaks) {
    const bw = W / peaks.length, mid = H / 2;
    for (let i = 0; i < peaks.length; i++) {
      const h = Math.max(2, peaks[i] * H * 0.88);
      wctx.fillStyle = (i / peaks.length) <= frac ? accent : '#2d3242';
      wctx.fillRect(i * bw, mid - h / 2, Math.max(1, bw - 0.7), h);
    }
  }
  wctx.fillStyle = '#ffffff';
  wctx.fillRect(frac * W - 0.75, 0, 1.5, H);
  wctx.restore();

  $('curTime').textContent = fmtTime(pos);

  // Live meters
  if (playing && analyserM && analyserS) {
    const fM = new Float32Array(analyserM.frequencyBinCount);
    const fS = new Float32Array(analyserS.frequencyBinCount);
    analyserM.getFloatFrequencyData(fM);
    analyserS.getFloatFrequencyData(fS);
    const nyq = ctx.sampleRate / 2;
    const b4 = Math.floor((4000 / nyq) * fM.length);
    const b8 = Math.floor((8000 / nyq) * fM.length);
    const b18 = Math.floor((18000 / nyq) * fM.length);
    let mP = 0, sP = 0, hfP = 0, totP = 0;
    for (let i = 2; i < b18; i++) {
      const mp = Math.pow(10, fM[i] / 10), sp = Math.pow(10, fS[i] / 10);
      totP += mp + sp;
      if (i >= b4) { mP += mp; sP += sp; }
      if (i >= b8) hfP += mp + sp;
    }
    const smDb = 10 * Math.log10(Math.max(sP, 1e-15) / Math.max(mP, 1e-15));
    const hfDb = 10 * Math.log10(Math.max(hfP, 1e-15) / Math.max(totP, 1e-15));
    $('mSm').textContent = (smDb >= 0 ? '+' : '') + smDb.toFixed(1) + ' dB';
    $('mHf').textContent = hfDb.toFixed(1) + ' dB';
  }
}

function tick() { drawCanvases(); requestAnimationFrame(tick); }

waveCanvas.addEventListener('click', (e) => {
  const rect = waveCanvas.getBoundingClientRect();
  seekTo(Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) * duration);
});
waveCanvas.addEventListener('mousemove', (e) => {
  const rect = waveCanvas.getBoundingClientRect();
  const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
  hoverTip.style.display = 'block';
  hoverTip.style.left = x + 'px';
  hoverTip.textContent = fmtTime((x / rect.width) * duration);
});
waveCanvas.addEventListener('mouseleave', () => { hoverTip.style.display = 'none'; });

$('playBtn').onclick = () => playing ? pausePlayback() : startPlayback(startOffset);
$('origToggle').onclick = toggleOriginal;
$('matchBtn').onclick = () => { matchLufs = !matchLufs; applyVoiceGains(); updateUI(); };
$('loopBtn').onclick = () => {
  loop8s = !loop8s;
  if (loop8s) loopStart = currentPos();
  updateUI();
  if (playing) startPlayback(currentPos());
};
$('blindBtn').onclick = () => {
  blindMode = !blindMode;
  if (blindMode) blindOrder = getList().map((_, i) => i).sort(() => Math.random() - 0.5);
  updateUI();
};
$('backBtn').onclick = () => seekTo(currentPos() - 5);
$('fwdBtn').onclick = () => seekTo(currentPos() + 5);

document.querySelectorAll('.cue[data-sec]').forEach((b) => {
  b.onclick = () => {
    const s = Number(b.dataset.sec);
    loopStart = s;
    seekTo(s);
    if (!playing && getList().every((t) => buffers.has(t.id))) startPlayback(s);
  };
});

document.querySelectorAll('#rateSeg button').forEach((btn) => {
  btn.onclick = async () => {
    const nr = btn.dataset.rate;
    if (nr === rate) return;
    const wasPlaying = playing;
    const pos = currentPos();
    pausePlayback();
    rate = nr;
    document.querySelectorAll('#rateSeg button').forEach((b) => b.classList.toggle('active', b.dataset.rate === rate));
    await loadGroup(rate);
    if (wasPlaying) startPlayback(pos);
  };
});

document.querySelectorAll('#monSeg button').forEach((btn) => {
  btn.onclick = () => {
    monMode = btn.dataset.mon;
    document.querySelectorAll('#monSeg button').forEach((b) => b.classList.toggle('active', b.dataset.mon === monMode));
    applyMonitorMatrix();
  };
});

window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  if (e.code === 'Space') {
    e.preventDefault();
    if (!$('playBtn').disabled) playing ? pausePlayback() : startPlayback(startOffset);
  } else if (e.key >= '1' && e.key <= '5') {
    const realIdx = getDisplayOrder()[Number(e.key) - 1];
    if (realIdx !== undefined) selectCut(realIdx);
  } else if (e.key.toLowerCase() === 'o') {
    toggleOriginal();
  } else if (e.key.toLowerCase() === 'm') {
    $('matchBtn').click();
  } else if (e.key.toLowerCase() === 'l') {
    $('loopBtn').click();
  } else if (e.code === 'ArrowLeft') {
    seekTo(currentPos() - 5);
  } else if (e.code === 'ArrowRight') {
    seekTo(currentPos() + 5);
  }
});

updateUI();
loadGroup('12k');
tick();
</script>
</body>
</html>`;

const server = createServer((req, res) => {
  const url = (req.url || '/').split('?')[0];
  if (url === '/' || url === '/index.html') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
    res.end(HTML);
    return;
  }
  if (url.startsWith('/audio/') && url.endsWith('.wav')) {
    const id = url.slice('/audio/'.length, -'.wav'.length);
    const fp = FILE_MAP.get(id);
    if (fp && existsSync(fp)) {
      const st = statSync(fp);
      res.writeHead(200, {
        'Content-Type': 'audio/wav',
        'Content-Length': st.size,
        'Cache-Control': 'public, max-age=3600',
      });
      createReadStream(fp).pipe(res);
      return;
    }
  }
  res.writeHead(404);
  res.end('Not found');
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`A/B deck running at http://127.0.0.1:${PORT}`);
});
