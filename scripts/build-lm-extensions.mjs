#!/usr/bin/env node
// Builds the acv=5 LM extension (`lm_extension_acv5.bin`) for every bundle in
// a wasm-fixed-bundles tree and records it in each bundle.json and manifest.
//
// usage:
//   cargo build --release --features "ecdc native-kernel"
//   node scripts/build-lm-extensions.mjs --float-weights <ELMW0001 file> \
//     [--dist dist/wasm-fixed-bundles] [--cli target/release/encodec-rs]
//
// The float weights are the unquantised LM the q8 file was made from. Every
// profile shares one trunk, so the 12 kbps float file serves all of them; the
// builder refuses a float file that does not requantise to the bundle's q8
// weights. The file used for the committed extensions has SHA-256
// 72217bb0a698507b599cc065b27ce781f73eb101082b3c84c81c2c03988c443d.
//
// Changing anything below changes the bytes of the extension, and with them
// the `lmh` of every acv=5 file: files written with the old extension stop
// decoding. Treat a change here as a new bitstream version.

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const EXTENSION = "lm_extension_acv5.bin";
// The RVQ table every profile's table is a prefix of.
const RVQ_BUNDLE = "encodec_48khz_24kbps_1333ms";
const SAME_FRAME_DIM = 64;
const BASIS_CODEBOOKS = 8;
// Same-frame strengths for codebooks 1..15, fitted on six album tracks with
// the real runtime (two more tracks held out). Codebooks 1..7 come from the
// 12 kbps fit, 8..15 from the 24 kbps fit. One list serves every profile so
// that a lower profile's term is a prefix of a higher one's.
const STRENGTHS = [
  -0.3792, -0.6201, -0.8286, -0.9488, -0.9947, -1.0642, -1.0689,
  -1.3093, -1.3349, -1.3212, -1.3053, -1.3352, -1.296, -1.2836, -1.25,
];

const repoRoot = path.resolve(fileURLToPath(new URL("..", import.meta.url)));
const options = parseArgs(process.argv.slice(2));
const distRoot = path.resolve(options.dist ?? path.join(repoRoot, "dist/wasm-fixed-bundles"));
const cli = path.resolve(options.cli ?? path.join(repoRoot, "target/release/encodec-rs"));
if (!options["float-weights"]) {
  fail("--float-weights <ELMW0001 file> is required");
}
const floatWeights = path.resolve(options["float-weights"]);
for (const file of [cli, floatWeights]) {
  if (!existsSync(file)) fail(`${file} does not exist`);
}

const topManifestPath = path.join(distRoot, "manifest.json");
const topManifest = readJson(topManifestPath);
const reports = [];

for (const summary of topManifest.bundles) {
  const bundleRoot = path.join(distRoot, "bundles", summary.name);
  const report = JSON.parse(
    execFileSync(
      cli,
      [
        "build-lm-extension",
        "--bundle", bundleRoot,
        "--float-weights", floatWeights,
        "--rvq-bundle", path.join(distRoot, "bundles", RVQ_BUNDLE),
        "--same-frame-dim", String(SAME_FRAME_DIM),
        "--basis-codebooks", String(BASIS_CODEBOOKS),
        `--strengths=${STRENGTHS.join(",")}`,
        "--output", EXTENSION,
      ],
      { encoding: "utf8" },
    ),
  );

  // bundle.json: the CLI added `lm_extension_weight_model`; list the asset.
  const bundlePath = path.join(bundleRoot, "bundle.json");
  const bundle = readJson(bundlePath);
  if (bundle.bitneedle_player_assets) {
    bundle.bitneedle_player_assets = insertAfter(
      bundle.bitneedle_player_assets,
      bundle.lm_quant_weight_model,
      EXTENSION,
      { split: false },
    );
  }
  writeJson(bundlePath, bundle);

  // Bundle manifest: name the extension and refresh the two changed hashes.
  const manifestPath = path.join(bundleRoot, "manifest.json");
  let manifest = readJson(manifestPath);
  manifest = insertAfter(manifest, "lmWeights", "lmExtension", EXTENSION);
  manifest.assets = insertAfter(
    manifest.assets,
    manifest.lmWeights,
    EXTENSION,
    assetHash(path.join(bundleRoot, EXTENSION)),
  );
  manifest.assets["bundle.json"] = assetHash(bundlePath);
  writeJson(manifestPath, manifest);

  Object.assign(summary, insertAfter(summary, "lmWeights", "lmExtension", EXTENSION));
  reports.push({
    name: summary.name,
    bytes: report.bytes,
    sha256: report.sha256,
    codebooks: report.codebooks,
    requantizationMismatches: report.requantizationMismatches,
    largestResidual: report.largestResidual,
    subspaceEnergy: report.subspaceEnergy,
  });
}

topManifest.bundles = topManifest.bundles.map((summary) =>
  insertAfter(summary, "lmWeights", "lmExtension", EXTENSION),
);
writeJson(topManifestPath, topManifest);
console.log(JSON.stringify({ distRoot, extension: EXTENSION, bundles: reports }, null, 2));

// Returns a copy of `object` with `key: value` placed right after `anchor`
// (or replaced in place when the key already exists).
function insertAfter(object, anchor, key, value) {
  if (!(anchor in object)) fail(`cannot place ${key}: ${anchor} is missing`);
  const result = {};
  for (const [name, existing] of Object.entries(object)) {
    if (name === key) continue;
    result[name] = existing;
    if (name === anchor) result[key] = value;
  }
  return result;
}

function assetHash(file) {
  const bytes = readFileSync(file);
  return {
    bytes: bytes.byteLength,
    sha256: createHash("sha256").update(bytes).digest("hex"),
  };
}

function readJson(file) {
  return JSON.parse(readFileSync(file, "utf8"));
}

function writeJson(file, value) {
  writeFileSync(file, `${JSON.stringify(value, null, 2)}\n`);
}

function parseArgs(args) {
  const parsed = {};
  for (let index = 0; index < args.length; index += 2) {
    const name = args[index];
    if (!name.startsWith("--") || index + 1 >= args.length) {
      fail(`unexpected argument ${name}`);
    }
    parsed[name.slice(2)] = args[index + 1];
  }
  return parsed;
}

function fail(message) {
  process.stderr.write(`${message}\n`);
  process.exit(2);
}
