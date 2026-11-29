/* tslint:disable */
/* eslint-disable */

/**
 * Assembles the encoder's model windows from a stream of decoded PCM.
 *
 * The encode-side mirror of `decode_ecdc_model_windows`. It owns the fixed
 * context geometry — how far before an owned span a window starts, how many
 * samples each window owns, and the planar channel layout the bundle kernel
 * reads — so the caller only moves PCM. A window is planar
 * `[channel][sample]`, exactly what `normalize_audio_planar_to_nhwc` expects.
 *
 * Handing the kernel interleaved samples is silent: the codes still shape up
 * and the header still carries the right length, the encoder just describes
 * the wrong audio. Keeping the layout here makes that impossible to get wrong
 * on the JavaScript side.
 */
export class ProgrammeWindowCursor {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Absolute frames of PCM pushed so far.
     */
    frameCount(): number;
    constructor(channels: number, model_samples: number, owned_samples: number);
    /**
     * Appends interleaved signed 16-bit PCM, converted and laid down at the
     * model's channel count. Mono is duplicated rather than refused, the same
     * rule the rest of the app uses.
     */
    pushS16(pcm: Int16Array, source_channels: number): void;
    /**
     * The absolute frame a window's context reaches to. Pump until the source
     * has this many frames before asking for `index`.
     */
    requiredEndFrame(index: number): number;
    /**
     * The planar model window for `index`, or nothing once the programme is
     * behind it. Drops the PCM the next window no longer needs.
     */
    takeWindow(index: number): Float32Array | undefined;
}

export class QuantizedLmChunkDecoder {
    free(): void;
    [Symbol.dispose](): void;
    bitstream_version(): number;
    lmWindowFrameLength(): number;
    /**
     * `bitstream_version` is the `acv` of the stream header the chunk came
     * from. Omitted, it is `acv=2`. `acv=5` needs `extension`, the bundle's
     * LM extension file.
     */
    constructor(bundle_json: string, weights: Uint8Array, payload: Uint8Array, bitstream_version?: number | null, extension?: Uint8Array | null);
    pull(): Uint16Array;
    pullAll(frame_length: number): Uint16Array;
    scale(): number;
}

export class QuantizedLmChunkEncoder {
    free(): void;
    [Symbol.dispose](): void;
    bitstream_version(): number;
    finish(): Uint8Array;
    finishPadded(frame_length: number): Uint8Array;
    lmWindowFrameLength(): number;
    /**
     * `bitstream_version` selects the entropy rules and must match the `acv`
     * of the header this chunk is written under. Omitted, it is `acv=2`.
     * `acv=5` needs `extension`, the bundle's LM extension file.
     */
    constructor(bundle_json: string, weights: Uint8Array, scale: number, bitstream_version?: number | null, extension?: Uint8Array | null);
    push(codes: Uint16Array): void;
}

/**
 * Encodes a full-rate chunk and its codebook-prefix chunk with one retained
 * q8 weight set and two exact LM states.
 */
export class QuantizedLmPairedChunkEncoder {
    free(): void;
    [Symbol.dispose](): void;
    finish(): any;
    lmWindowFrameLength(): number;
    constructor(primary_bundle_json: string, derived_bundle_json: string, primary_weights: Uint8Array, derived_weights: Uint8Array, scale: number, bitstream_version?: number | null, primary_extension?: Uint8Array | null, derived_extension?: Uint8Array | null);
    push(codes: Uint16Array): void;
    /**
     * Accepts the frame encoder's codebook-major tensor and feeds every LM
     * timestep in Rust. JavaScript should not own the codec's tensor layout.
     */
    pushFrameCodes(codes: Uint16Array, frame_length: number): void;
}

/**
 * Reusable quantized LM session that parses weights (and optional `acv=5`
 * extension) once and reuses all internal scratch allocations across chunks.
 *
 * Using one session per track eliminates copying and re-parsing 10–12 MB of
 * static LM weights across the JS/WASM boundary on every chunk.
 */
export class QuantizedLmSession {
    free(): void;
    [Symbol.dispose](): void;
    bitstream_version(): number;
    /**
     * Entropy-decodes one chunk payload into `[codebooks, frame_length]` codes
     * (returned directly as a `Uint16Array`). Call [`lastScale`] afterward for
     * the chunk's scale.
     */
    decodeChunkCodes(payload: Uint8Array, frame_length: number): Uint16Array;
    /**
     * Entropy-codes one frame `[codebooks, meta.frame_length]` as a framed
     * CRC-32 ECDC chunk, resetting LM state without re-parsing weights.
     */
    encodeChunk(scale: number, codes: Uint16Array, frame_length: number): Uint8Array;
    lastScale(): number;
    lmWindowFrameLength(): number;
    constructor(bundle_json: string, weights: Uint8Array, bitstream_version?: number | null, extension?: Uint8Array | null);
}

/**
 * Streaming overlap-add and guard crop for record decode.
 *
 * The decode-side counterpart of [`ProgrammeWindowCursor`]: the caller pushes
 * decoded model windows, silent gap windows, and cached spans, and takes back
 * only the owned PCM that can no longer change. All seam mathematics lives
 * here, so the player cannot disagree with the encoder about the geometry.
 */
export class SeamCursor {
    free(): void;
    [Symbol.dispose](): void;
    addCachedRange(start_frame: number, end_frame: number, interleaved: Int16Array): boolean;
    addDecodedFrame(frame_index: number, window: Float32Array): void;
    addSilentFrame(frame_index: number): void;
    emitAfterBatch(next_frame_index: number): SeamEmit;
    flush(): SeamEmit;
    constructor(channels: number, model_samples: number, owned_samples: number, audio_length: number, frame_count: number, retain_full: boolean);
    resultPcm(): Int16Array;
    retainsFullPcm(): boolean;
}

/**
 * The owned PCM a [`SeamCursor`] just made final, ready for JavaScript.
 *
 * Segments are triples `(chunkIndex, startFrame, endFrame)`; the PCM is
 * planar and concatenated per segment, so a segment's channel `c` samples are
 * at `pcm[offset + c * (end - start) ..],` with the offset advanced by
 * `channels * (end - start)` after each segment.
 */
export class SeamEmit {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    takePcm(): Int16Array;
    takeSegments(): Uint32Array;
}

export function bundleMetadata(bundle_json: string): any;

export function ecdcMetadata(payload: Uint8Array): any;

export function ecdcOverlapAdd(bundle_json: string, audio_length: number, decoded_frames: Float32Array): Float32Array;

export function ecdcOverlapAddForMetadata(bundle_json: string, metadata_json: string, decoded_frames: Float32Array): Float32Array;

export function fixedEcdcBundleName(bandwidth_kbps: any, chunk_ms: any): string;

/**
 * Selects an explicitly supported codebook variant without changing the
 * established bitrate-only selector. In particular, `(12, 7, 1333)`
 * resolves the 10.5 kbps raw seven-codebook prefix bundle.
 */
export function fixedEcdcBundleNameWithCodebooks(bandwidth_kbps: any, num_codebooks: number, chunk_ms: any): string;

export function initPanicHook(): void;

export function lmEcdcChunk(payload: Uint8Array): Uint8Array;

/**
 * Entropy-codes one frame as an `acv=2` chunk.
 */
export function lmEcdcChunkFromFrame(bundle_json: string, weights: Uint8Array, scale: number, codes: Uint16Array, frame_length: number): Uint8Array;

/**
 * Entropy-codes one frame as a chunk of the given entropy version, which
 * must be the `acv` of the header the chunk is written under. `acv=5` needs
 * `extension`, the bundle's LM extension file.
 */
export function lmEcdcChunkFromFrameWithBitstreamVersion(bundle_json: string, weights: Uint8Array, scale: number, codes: Uint16Array, frame_length: number, bitstream_version: number, extension?: Uint8Array | null): Uint8Array;

/**
 * Splits a stream into its chunks. Without `versioned`, only `acv=2` streams
 * are accepted, so a caller that builds chunk decoders without a version
 * fails loudly instead of decoding wrong codes. A caller that passes
 * `metadata.acv` to each `QuantizedLmChunkDecoder` sets `versioned` to true.
 */
export function lmEcdcDecodeChunks(bundle_json: string, payload: Uint8Array, versioned?: boolean | null): any;

export function lmEcdcFixedHeaderForWeights(bundle_json: string, audio_length: number, bitstream_version: number, weights: Uint8Array): Uint8Array;

export function lmEcdcHeaderForWeights(bundle_json: string, audio_length: number, bitstream_version: number, weights: Uint8Array): Uint8Array;

export function stableHashHex(bytes: Uint8Array): string;

/**
 * Applies triangle-weighted overlap-add to decoded PCM windows.
 *
 * This function is explicit and PCM-only. Fixed-context ECDC decoding never
 * invokes it implicitly.
 */
export function triangleOverlapAddPlanarFrames(decoded_windows: Float32Array, window_count: number, channels: number, window_samples: number, stride: number): Float32Array;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_programmewindowcursor_free: (a: number, b: number) => void;
    readonly __wbg_quantizedlmchunkdecoder_free: (a: number, b: number) => void;
    readonly __wbg_quantizedlmchunkencoder_free: (a: number, b: number) => void;
    readonly __wbg_quantizedlmpairedchunkencoder_free: (a: number, b: number) => void;
    readonly __wbg_quantizedlmsession_free: (a: number, b: number) => void;
    readonly __wbg_seamcursor_free: (a: number, b: number) => void;
    readonly __wbg_seamemit_free: (a: number, b: number) => void;
    readonly bundleMetadata: (a: number, b: number) => [number, number, number];
    readonly ecdcMetadata: (a: number, b: number) => [number, number, number];
    readonly ecdcOverlapAdd: (a: number, b: number, c: number, d: number, e: number) => [number, number, number, number];
    readonly ecdcOverlapAddForMetadata: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly fixedEcdcBundleName: (a: any, b: any) => [number, number, number, number];
    readonly fixedEcdcBundleNameWithCodebooks: (a: any, b: number, c: any) => [number, number, number, number];
    readonly lmEcdcChunk: (a: number, b: number) => [number, number, number, number];
    readonly lmEcdcChunkFromFrame: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number, number];
    readonly lmEcdcChunkFromFrameWithBitstreamVersion: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number, number, number];
    readonly lmEcdcDecodeChunks: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly lmEcdcFixedHeaderForWeights: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly lmEcdcHeaderForWeights: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly programmewindowcursor_frameCount: (a: number) => number;
    readonly programmewindowcursor_new: (a: number, b: number, c: number) => [number, number, number];
    readonly programmewindowcursor_pushS16: (a: number, b: number, c: number, d: number) => [number, number];
    readonly programmewindowcursor_requiredEndFrame: (a: number, b: number) => number;
    readonly programmewindowcursor_takeWindow: (a: number, b: number) => [number, number];
    readonly quantizedlmchunkdecoder_bitstream_version: (a: number) => number;
    readonly quantizedlmchunkdecoder_lmWindowFrameLength: (a: number) => number;
    readonly quantizedlmchunkdecoder_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number];
    readonly quantizedlmchunkdecoder_pull: (a: number) => [number, number, number, number];
    readonly quantizedlmchunkdecoder_pullAll: (a: number, b: number) => [number, number, number, number];
    readonly quantizedlmchunkdecoder_scale: (a: number) => number;
    readonly quantizedlmchunkencoder_bitstream_version: (a: number) => number;
    readonly quantizedlmchunkencoder_finish: (a: number) => [number, number];
    readonly quantizedlmchunkencoder_finishPadded: (a: number, b: number) => [number, number, number, number];
    readonly quantizedlmchunkencoder_lmWindowFrameLength: (a: number) => number;
    readonly quantizedlmchunkencoder_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly quantizedlmchunkencoder_push: (a: number, b: number, c: number) => [number, number];
    readonly quantizedlmpairedchunkencoder_finish: (a: number) => [number, number, number];
    readonly quantizedlmpairedchunkencoder_lmWindowFrameLength: (a: number) => number;
    readonly quantizedlmpairedchunkencoder_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number) => [number, number, number];
    readonly quantizedlmpairedchunkencoder_push: (a: number, b: number, c: number) => [number, number];
    readonly quantizedlmpairedchunkencoder_pushFrameCodes: (a: number, b: number, c: number, d: number) => [number, number];
    readonly quantizedlmsession_bitstream_version: (a: number) => number;
    readonly quantizedlmsession_decodeChunkCodes: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly quantizedlmsession_encodeChunk: (a: number, b: number, c: number, d: number, e: number) => [number, number, number, number];
    readonly quantizedlmsession_lastScale: (a: number) => number;
    readonly quantizedlmsession_lmWindowFrameLength: (a: number) => number;
    readonly quantizedlmsession_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly seamemit_takePcm: (a: number) => [number, number];
    readonly seamemit_takeSegments: (a: number) => [number, number];
    readonly stableHashHex: (a: number, b: number) => [number, number];
    readonly triangleOverlapAddPlanarFrames: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly wasmseamcursor_addCachedRange: (a: number, b: number, c: number, d: number, e: number) => number;
    readonly wasmseamcursor_addDecodedFrame: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasmseamcursor_addSilentFrame: (a: number, b: number) => [number, number];
    readonly wasmseamcursor_emitAfterBatch: (a: number, b: number) => number;
    readonly wasmseamcursor_flush: (a: number) => number;
    readonly wasmseamcursor_new: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly wasmseamcursor_resultPcm: (a: number) => [number, number];
    readonly wasmseamcursor_retainsFullPcm: (a: number) => number;
    readonly initPanicHook: () => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
