#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT="${OUT:-${ROOT}/dist/wasm-fixed-bundles}"
BINDGEN_TARGET="${BINDGEN_TARGET:-web}"
RUST_WASM_TARGET="${RUST_WASM_TARGET:-wasm32-unknown-unknown}"
RUST_WASM_TARGET_FEATURES="${RUST_WASM_TARGET_FEATURES:-+simd128}"

cd "$ROOT"

version="$(
  awk '
    /^name = "wasm-bindgen"$/ { found = 1; next }
    found && /^version = / { gsub(/[",]/, "", $3); print $3; exit }
  ' Cargo.lock
)"
if [[ -z "$version" ]]; then
  echo "wasm-bindgen version not found in Cargo.lock" >&2
  exit 1
fi

installed_version=""
if command -v wasm-bindgen >/dev/null 2>&1; then
  installed_version="$(wasm-bindgen --version | awk '{print $2}')"
fi
if [[ "$installed_version" != "$version" ]]; then
  echo "wasm-bindgen version mismatch: installed='${installed_version:-none}', Cargo.lock='$version'" >&2
  exit 1
fi

WASM_RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=${RUST_WASM_TARGET_FEATURES}"
RUSTFLAGS="$WASM_RUSTFLAGS" cargo build \
  --lib \
  --features wasm,ecdc \
  --target "$RUST_WASM_TARGET" \
  --release

wasm_path="$ROOT/target/${RUST_WASM_TARGET}/release/encodec_rs.wasm"
if [[ ! -f "$wasm_path" ]]; then
  echo "missing wasm output: $wasm_path" >&2
  exit 1
fi

rm -rf "$ROOT/pkg" "$OUT/pkg"
mkdir -p "$ROOT/pkg" "$OUT/pkg"

wasm-bindgen "$wasm_path" \
  --target "$BINDGEN_TARGET" \
  --out-dir "$ROOT/pkg"

cp "$ROOT/scripts/wasm-pkg-package.json" "$ROOT/pkg/package.json"
cp -R "$ROOT/pkg/." "$OUT/pkg/"

for file in \
  encodec-ecdc-runtime.js \
  browser-neural-runtime.js \
  custom-encoder-runtime.js \
  custom-decoder-runtime.js \
  webgpu-kernel-runtime.js \
  webgpu-encoder-runtime.js \
  webgpu-decoder-runtime.js \
  webgpu-ecdc-decoder-runtime.js
do
  cp "$ROOT/browser-runtime/$file" "$OUT/$file"
done

echo "Refreshed $OUT/pkg and browser runtime scripts from $(basename "$wasm_path")"
