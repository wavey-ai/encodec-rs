#!/usr/bin/env node
// Local HTTP server for the sample-accurate 48 kHz Web Audio A/B UI (ui/index.html).
// Serves any available WAV outputs from POSTFILTER_WORK_DIR (or runs cleanly in drag-and-drop mode).
//
// Usage:
//   node experiments/neural-postfilter/ab_player.mjs [--port 4848] [--work-dir <dir>] [--src <wav>]
import { createServer } from 'node:http';
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

function argValue(flag, fallback) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 && process.argv[idx + 1] ? process.argv[idx + 1] : fallback;
}

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, '../..');
const PORT = Number(argValue('--port', process.env.PORT || '4848'));
const WORK_DIR = resolve(argValue('--work-dir', process.env.POSTFILTER_WORK_DIR || join(REPO_ROOT, 'target/experiments/neural-postfilter')));
const SRC_WAV = resolve(argValue('--src', process.env.HOLDOUT_SRC || join(REPO_ROOT, '../lori-asha/confirmation-mixes/WESTSIDE_V2_MIX 4 CONFIRMATION_140323.wav')));
const UI_HTML = join(HERE, 'ui/index.html');

const CANDIDATE_TRACKS = {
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

function scanAvailableTracks() {
  const fileMap = new Map();
  const clientTracks = {};
  for (const [rate, list] of Object.entries(CANDIDATE_TRACKS)) {
    const present = list.filter((t) => existsSync(t.file));
    // Only expose a server rate group if at least 2 tracks are present to A/B
    clientTracks[rate] = present.length >= 2
      ? present.map(({ file, ...rest }, idx) => {
          fileMap.set(rest.id, file);
          return { ...rest, key: String(idx + 1), url: `/audio/${rest.id}.wav` };
        })
      : [];
  }
  return { fileMap, clientTracks };
}

const server = createServer((req, res) => {
  const url = (req.url || '/').split('?')[0];
  if (url === '/' || url === '/index.html') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
    res.end(readFileSync(UI_HTML, 'utf8'));
    return;
  }
  if (url === '/api/tracks') {
    const { clientTracks } = scanAvailableTracks();
    res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
    res.end(JSON.stringify(clientTracks));
    return;
  }
  if (url.startsWith('/audio/') && url.endsWith('.wav')) {
    const { fileMap } = scanAvailableTracks();
    const id = url.slice('/audio/'.length, -'.wav'.length);
    const fp = fileMap.get(id);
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
  const { clientTracks } = scanAvailableTracks();
  const n12 = clientTracks['12k'].length;
  const n6 = clientTracks['6k'].length;
  console.log(`A/B UI running at http://127.0.0.1:${PORT} (found ${n12} 12k / ${n6} 6k WAVs; drag-and-drop always enabled)`);
});
