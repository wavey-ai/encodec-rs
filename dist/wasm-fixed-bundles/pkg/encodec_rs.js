/* @ts-self-types="./encodec_rs.d.ts" */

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
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ProgrammeWindowCursorFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_programmewindowcursor_free(ptr, 0);
    }
    /**
     * Absolute frames of PCM pushed so far.
     * @returns {number}
     */
    frameCount() {
        const ret = wasm.programmewindowcursor_frameCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {number} channels
     * @param {number} model_samples
     * @param {number} owned_samples
     */
    constructor(channels, model_samples, owned_samples) {
        const ret = wasm.programmewindowcursor_new(channels, model_samples, owned_samples);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        ProgrammeWindowCursorFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Appends interleaved signed 16-bit PCM, converted and laid down at the
     * model's channel count. Mono is duplicated rather than refused, the same
     * rule the rest of the app uses.
     * @param {Int16Array} pcm
     * @param {number} source_channels
     */
    pushS16(pcm, source_channels) {
        const ptr0 = passArray16ToWasm0(pcm, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.programmewindowcursor_pushS16(this.__wbg_ptr, ptr0, len0, source_channels);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * The absolute frame a window's context reaches to. Pump until the source
     * has this many frames before asking for `index`.
     * @param {number} index
     * @returns {number}
     */
    requiredEndFrame(index) {
        const ret = wasm.programmewindowcursor_requiredEndFrame(this.__wbg_ptr, index);
        return ret >>> 0;
    }
    /**
     * The planar model window for `index`, or nothing once the programme is
     * behind it. Drops the PCM the next window no longer needs.
     * @param {number} index
     * @returns {Float32Array | undefined}
     */
    takeWindow(index) {
        const ret = wasm.programmewindowcursor_takeWindow(this.__wbg_ptr, index);
        let v1;
        if (ret[0] !== 0) {
            v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        }
        return v1;
    }
}
if (Symbol.dispose) ProgrammeWindowCursor.prototype[Symbol.dispose] = ProgrammeWindowCursor.prototype.free;

export class QuantizedLmChunkDecoder {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        QuantizedLmChunkDecoderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_quantizedlmchunkdecoder_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    bitstream_version() {
        const ret = wasm.quantizedlmchunkdecoder_bitstream_version(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    lmWindowFrameLength() {
        const ret = wasm.quantizedlmchunkdecoder_lmWindowFrameLength(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * `bitstream_version` is the `acv` of the stream header the chunk came
     * from. Omitted, it is `acv=2`. `acv=5` needs `extension`, the bundle's
     * LM extension file.
     * @param {string} bundle_json
     * @param {Uint8Array} weights
     * @param {Uint8Array} payload
     * @param {number | null} [bitstream_version]
     * @param {Uint8Array | null} [extension]
     */
    constructor(bundle_json, weights, payload, bitstream_version, extension) {
        const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray8ToWasm0(weights, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArray8ToWasm0(payload, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        var ptr3 = isLikeNone(extension) ? 0 : passArray8ToWasm0(extension, wasm.__wbindgen_malloc);
        var len3 = WASM_VECTOR_LEN;
        const ret = wasm.quantizedlmchunkdecoder_new(ptr0, len0, ptr1, len1, ptr2, len2, isLikeNone(bitstream_version) ? 0xFFFFFF : bitstream_version, ptr3, len3);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        QuantizedLmChunkDecoderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @returns {Uint16Array}
     */
    pull() {
        const ret = wasm.quantizedlmchunkdecoder_pull(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU16FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 2, 2);
        return v1;
    }
    /**
     * @param {number} frame_length
     * @returns {Uint16Array}
     */
    pullAll(frame_length) {
        const ret = wasm.quantizedlmchunkdecoder_pullAll(this.__wbg_ptr, frame_length);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU16FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 2, 2);
        return v1;
    }
    /**
     * @returns {number}
     */
    scale() {
        const ret = wasm.quantizedlmchunkdecoder_scale(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) QuantizedLmChunkDecoder.prototype[Symbol.dispose] = QuantizedLmChunkDecoder.prototype.free;

export class QuantizedLmChunkEncoder {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        QuantizedLmChunkEncoderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_quantizedlmchunkencoder_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    bitstream_version() {
        const ret = wasm.quantizedlmchunkencoder_bitstream_version(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {Uint8Array}
     */
    finish() {
        const ret = wasm.quantizedlmchunkencoder_finish(this.__wbg_ptr);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @param {number} frame_length
     * @returns {Uint8Array}
     */
    finishPadded(frame_length) {
        const ret = wasm.quantizedlmchunkencoder_finishPadded(this.__wbg_ptr, frame_length);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @returns {number}
     */
    lmWindowFrameLength() {
        const ret = wasm.quantizedlmchunkencoder_lmWindowFrameLength(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * `bitstream_version` selects the entropy rules and must match the `acv`
     * of the header this chunk is written under. Omitted, it is `acv=2`.
     * `acv=5` needs `extension`, the bundle's LM extension file.
     * @param {string} bundle_json
     * @param {Uint8Array} weights
     * @param {number} scale
     * @param {number | null} [bitstream_version]
     * @param {Uint8Array | null} [extension]
     */
    constructor(bundle_json, weights, scale, bitstream_version, extension) {
        const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray8ToWasm0(weights, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        var ptr2 = isLikeNone(extension) ? 0 : passArray8ToWasm0(extension, wasm.__wbindgen_malloc);
        var len2 = WASM_VECTOR_LEN;
        const ret = wasm.quantizedlmchunkencoder_new(ptr0, len0, ptr1, len1, scale, isLikeNone(bitstream_version) ? 0xFFFFFF : bitstream_version, ptr2, len2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        QuantizedLmChunkEncoderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @param {Uint16Array} codes
     */
    push(codes) {
        const ptr0 = passArray16ToWasm0(codes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.quantizedlmchunkencoder_push(this.__wbg_ptr, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
}
if (Symbol.dispose) QuantizedLmChunkEncoder.prototype[Symbol.dispose] = QuantizedLmChunkEncoder.prototype.free;

/**
 * Encodes a full-rate chunk and its codebook-prefix chunk with one retained
 * q8 weight set and two exact LM states.
 */
export class QuantizedLmPairedChunkEncoder {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        QuantizedLmPairedChunkEncoderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_quantizedlmpairedchunkencoder_free(ptr, 0);
    }
    /**
     * @returns {any}
     */
    finish() {
        const ret = wasm.quantizedlmpairedchunkencoder_finish(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @returns {number}
     */
    lmWindowFrameLength() {
        const ret = wasm.quantizedlmpairedchunkencoder_lmWindowFrameLength(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {string} primary_bundle_json
     * @param {string} derived_bundle_json
     * @param {Uint8Array} primary_weights
     * @param {Uint8Array} derived_weights
     * @param {number} scale
     * @param {number | null} [bitstream_version]
     * @param {Uint8Array | null} [primary_extension]
     * @param {Uint8Array | null} [derived_extension]
     */
    constructor(primary_bundle_json, derived_bundle_json, primary_weights, derived_weights, scale, bitstream_version, primary_extension, derived_extension) {
        const ptr0 = passStringToWasm0(primary_bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(derived_bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArray8ToWasm0(primary_weights, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passArray8ToWasm0(derived_weights, wasm.__wbindgen_malloc);
        const len3 = WASM_VECTOR_LEN;
        var ptr4 = isLikeNone(primary_extension) ? 0 : passArray8ToWasm0(primary_extension, wasm.__wbindgen_malloc);
        var len4 = WASM_VECTOR_LEN;
        var ptr5 = isLikeNone(derived_extension) ? 0 : passArray8ToWasm0(derived_extension, wasm.__wbindgen_malloc);
        var len5 = WASM_VECTOR_LEN;
        const ret = wasm.quantizedlmpairedchunkencoder_new(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, scale, isLikeNone(bitstream_version) ? 0xFFFFFF : bitstream_version, ptr4, len4, ptr5, len5);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        QuantizedLmPairedChunkEncoderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @param {Uint16Array} codes
     */
    push(codes) {
        const ptr0 = passArray16ToWasm0(codes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.quantizedlmpairedchunkencoder_push(this.__wbg_ptr, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Accepts the frame encoder's codebook-major tensor and feeds every LM
     * timestep in Rust. JavaScript should not own the codec's tensor layout.
     * @param {Uint16Array} codes
     * @param {number} frame_length
     */
    pushFrameCodes(codes, frame_length) {
        const ptr0 = passArray16ToWasm0(codes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.quantizedlmpairedchunkencoder_pushFrameCodes(this.__wbg_ptr, ptr0, len0, frame_length);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
}
if (Symbol.dispose) QuantizedLmPairedChunkEncoder.prototype[Symbol.dispose] = QuantizedLmPairedChunkEncoder.prototype.free;

/**
 * Reusable quantized LM session that parses weights (and optional `acv=5`
 * extension) once and reuses all internal scratch allocations across chunks.
 *
 * Using one session per track eliminates copying and re-parsing 10–12 MB of
 * static LM weights across the JS/WASM boundary on every chunk.
 */
export class QuantizedLmSession {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        QuantizedLmSessionFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_quantizedlmsession_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    bitstream_version() {
        const ret = wasm.quantizedlmsession_bitstream_version(this.__wbg_ptr);
        return ret;
    }
    /**
     * Entropy-decodes one chunk payload into `[codebooks, frame_length]` codes
     * (returned directly as a `Uint16Array`). Call [`lastScale`] afterward for
     * the chunk's scale.
     * @param {Uint8Array} payload
     * @param {number} frame_length
     * @returns {Uint16Array}
     */
    decodeChunkCodes(payload, frame_length) {
        const ptr0 = passArray8ToWasm0(payload, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.quantizedlmsession_decodeChunkCodes(this.__wbg_ptr, ptr0, len0, frame_length);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayU16FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 2, 2);
        return v2;
    }
    /**
     * Entropy-codes one frame `[codebooks, meta.frame_length]` as a framed
     * CRC-32 ECDC chunk, resetting LM state without re-parsing weights.
     * @param {number} scale
     * @param {Uint16Array} codes
     * @param {number} frame_length
     * @returns {Uint8Array}
     */
    encodeChunk(scale, codes, frame_length) {
        const ptr0 = passArray16ToWasm0(codes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.quantizedlmsession_encodeChunk(this.__wbg_ptr, scale, ptr0, len0, frame_length);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v2;
    }
    /**
     * @returns {number}
     */
    lastScale() {
        const ret = wasm.quantizedlmsession_lastScale(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    lmWindowFrameLength() {
        const ret = wasm.quantizedlmsession_lmWindowFrameLength(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {string} bundle_json
     * @param {Uint8Array} weights
     * @param {number | null} [bitstream_version]
     * @param {Uint8Array | null} [extension]
     */
    constructor(bundle_json, weights, bitstream_version, extension) {
        const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray8ToWasm0(weights, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        var ptr2 = isLikeNone(extension) ? 0 : passArray8ToWasm0(extension, wasm.__wbindgen_malloc);
        var len2 = WASM_VECTOR_LEN;
        const ret = wasm.quantizedlmsession_new(ptr0, len0, ptr1, len1, isLikeNone(bitstream_version) ? 0xFFFFFF : bitstream_version, ptr2, len2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        QuantizedLmSessionFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) QuantizedLmSession.prototype[Symbol.dispose] = QuantizedLmSession.prototype.free;

/**
 * Streaming overlap-add and guard crop for record decode.
 *
 * The decode-side counterpart of [`ProgrammeWindowCursor`]: the caller pushes
 * decoded model windows, silent gap windows, and cached spans, and takes back
 * only the owned PCM that can no longer change. All seam mathematics lives
 * here, so the player cannot disagree with the encoder about the geometry.
 */
export class SeamCursor {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        SeamCursorFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_seamcursor_free(ptr, 0);
    }
    /**
     * @param {number} start_frame
     * @param {number} end_frame
     * @param {Int16Array} interleaved
     * @returns {boolean}
     */
    addCachedRange(start_frame, end_frame, interleaved) {
        const ptr0 = passArray16ToWasm0(interleaved, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmseamcursor_addCachedRange(this.__wbg_ptr, start_frame, end_frame, ptr0, len0);
        return ret !== 0;
    }
    /**
     * @param {number} frame_index
     * @param {Float32Array} window
     */
    addDecodedFrame(frame_index, window) {
        const ptr0 = passArrayF32ToWasm0(window, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmseamcursor_addDecodedFrame(this.__wbg_ptr, frame_index, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @param {number} frame_index
     */
    addSilentFrame(frame_index) {
        const ret = wasm.wasmseamcursor_addSilentFrame(this.__wbg_ptr, frame_index);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @param {number} next_frame_index
     * @returns {SeamEmit}
     */
    emitAfterBatch(next_frame_index) {
        const ret = wasm.wasmseamcursor_emitAfterBatch(this.__wbg_ptr, next_frame_index);
        return SeamEmit.__wrap(ret);
    }
    /**
     * @returns {SeamEmit}
     */
    flush() {
        const ret = wasm.wasmseamcursor_flush(this.__wbg_ptr);
        return SeamEmit.__wrap(ret);
    }
    /**
     * @param {number} channels
     * @param {number} model_samples
     * @param {number} owned_samples
     * @param {number} audio_length
     * @param {number} frame_count
     * @param {boolean} retain_full
     */
    constructor(channels, model_samples, owned_samples, audio_length, frame_count, retain_full) {
        const ret = wasm.wasmseamcursor_new(channels, model_samples, owned_samples, audio_length, frame_count, retain_full);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        SeamCursorFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @returns {Int16Array}
     */
    resultPcm() {
        const ret = wasm.wasmseamcursor_resultPcm(this.__wbg_ptr);
        var v1 = getArrayI16FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 2, 2);
        return v1;
    }
    /**
     * @returns {boolean}
     */
    retainsFullPcm() {
        const ret = wasm.wasmseamcursor_retainsFullPcm(this.__wbg_ptr);
        return ret !== 0;
    }
}
if (Symbol.dispose) SeamCursor.prototype[Symbol.dispose] = SeamCursor.prototype.free;

/**
 * The owned PCM a [`SeamCursor`] just made final, ready for JavaScript.
 *
 * Segments are triples `(chunkIndex, startFrame, endFrame)`; the PCM is
 * planar and concatenated per segment, so a segment's channel `c` samples are
 * at `pcm[offset + c * (end - start) ..],` with the offset advanced by
 * `channels * (end - start)` after each segment.
 */
export class SeamEmit {
    static __wrap(ptr) {
        const obj = Object.create(SeamEmit.prototype);
        obj.__wbg_ptr = ptr;
        SeamEmitFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        SeamEmitFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_seamemit_free(ptr, 0);
    }
    /**
     * @returns {Int16Array}
     */
    takePcm() {
        const ret = wasm.seamemit_takePcm(this.__wbg_ptr);
        var v1 = getArrayI16FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 2, 2);
        return v1;
    }
    /**
     * @returns {Uint32Array}
     */
    takeSegments() {
        const ret = wasm.seamemit_takeSegments(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
}
if (Symbol.dispose) SeamEmit.prototype[Symbol.dispose] = SeamEmit.prototype.free;

/**
 * @param {string} bundle_json
 * @returns {any}
 */
export function bundleMetadata(bundle_json) {
    const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.bundleMetadata(ptr0, len0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * @param {Uint8Array} payload
 * @returns {any}
 */
export function ecdcMetadata(payload) {
    const ptr0 = passArray8ToWasm0(payload, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.ecdcMetadata(ptr0, len0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * @param {string} bundle_json
 * @param {number} audio_length
 * @param {Float32Array} decoded_frames
 * @returns {Float32Array}
 */
export function ecdcOverlapAdd(bundle_json, audio_length, decoded_frames) {
    const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ptr1 = passArrayF32ToWasm0(decoded_frames, wasm.__wbindgen_malloc);
    const len1 = WASM_VECTOR_LEN;
    const ret = wasm.ecdcOverlapAdd(ptr0, len0, audio_length, ptr1, len1);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v3 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
    return v3;
}

/**
 * @param {string} bundle_json
 * @param {string} metadata_json
 * @param {Float32Array} decoded_frames
 * @returns {Float32Array}
 */
export function ecdcOverlapAddForMetadata(bundle_json, metadata_json, decoded_frames) {
    const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ptr1 = passStringToWasm0(metadata_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len1 = WASM_VECTOR_LEN;
    const ptr2 = passArrayF32ToWasm0(decoded_frames, wasm.__wbindgen_malloc);
    const len2 = WASM_VECTOR_LEN;
    const ret = wasm.ecdcOverlapAddForMetadata(ptr0, len0, ptr1, len1, ptr2, len2);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v4 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
    return v4;
}

/**
 * @param {any} bandwidth_kbps
 * @param {any} chunk_ms
 * @returns {string}
 */
export function fixedEcdcBundleName(bandwidth_kbps, chunk_ms) {
    let deferred2_0;
    let deferred2_1;
    try {
        const ret = wasm.fixedEcdcBundleName(bandwidth_kbps, chunk_ms);
        var ptr1 = ret[0];
        var len1 = ret[1];
        if (ret[3]) {
            ptr1 = 0; len1 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred2_0 = ptr1;
        deferred2_1 = len1;
        return getStringFromWasm0(ptr1, len1);
    } finally {
        wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
    }
}

/**
 * Selects an explicitly supported codebook variant without changing the
 * established bitrate-only selector. In particular, `(12, 7, 1333)`
 * resolves the 10.5 kbps raw seven-codebook prefix bundle.
 * @param {any} bandwidth_kbps
 * @param {number} num_codebooks
 * @param {any} chunk_ms
 * @returns {string}
 */
export function fixedEcdcBundleNameWithCodebooks(bandwidth_kbps, num_codebooks, chunk_ms) {
    let deferred2_0;
    let deferred2_1;
    try {
        const ret = wasm.fixedEcdcBundleNameWithCodebooks(bandwidth_kbps, num_codebooks, chunk_ms);
        var ptr1 = ret[0];
        var len1 = ret[1];
        if (ret[3]) {
            ptr1 = 0; len1 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred2_0 = ptr1;
        deferred2_1 = len1;
        return getStringFromWasm0(ptr1, len1);
    } finally {
        wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
    }
}

export function initPanicHook() {
    wasm.initPanicHook();
}

/**
 * @param {Uint8Array} payload
 * @returns {Uint8Array}
 */
export function lmEcdcChunk(payload) {
    const ptr0 = passArray8ToWasm0(payload, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.lmEcdcChunk(ptr0, len0);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v2 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v2;
}

/**
 * Entropy-codes one frame as an `acv=2` chunk.
 * @param {string} bundle_json
 * @param {Uint8Array} weights
 * @param {number} scale
 * @param {Uint16Array} codes
 * @param {number} frame_length
 * @returns {Uint8Array}
 */
export function lmEcdcChunkFromFrame(bundle_json, weights, scale, codes, frame_length) {
    const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ptr1 = passArray8ToWasm0(weights, wasm.__wbindgen_malloc);
    const len1 = WASM_VECTOR_LEN;
    const ptr2 = passArray16ToWasm0(codes, wasm.__wbindgen_malloc);
    const len2 = WASM_VECTOR_LEN;
    const ret = wasm.lmEcdcChunkFromFrame(ptr0, len0, ptr1, len1, scale, ptr2, len2, frame_length);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v4 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v4;
}

/**
 * Entropy-codes one frame as a chunk of the given entropy version, which
 * must be the `acv` of the header the chunk is written under. `acv=5` needs
 * `extension`, the bundle's LM extension file.
 * @param {string} bundle_json
 * @param {Uint8Array} weights
 * @param {number} scale
 * @param {Uint16Array} codes
 * @param {number} frame_length
 * @param {number} bitstream_version
 * @param {Uint8Array | null} [extension]
 * @returns {Uint8Array}
 */
export function lmEcdcChunkFromFrameWithBitstreamVersion(bundle_json, weights, scale, codes, frame_length, bitstream_version, extension) {
    const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ptr1 = passArray8ToWasm0(weights, wasm.__wbindgen_malloc);
    const len1 = WASM_VECTOR_LEN;
    const ptr2 = passArray16ToWasm0(codes, wasm.__wbindgen_malloc);
    const len2 = WASM_VECTOR_LEN;
    var ptr3 = isLikeNone(extension) ? 0 : passArray8ToWasm0(extension, wasm.__wbindgen_malloc);
    var len3 = WASM_VECTOR_LEN;
    const ret = wasm.lmEcdcChunkFromFrameWithBitstreamVersion(ptr0, len0, ptr1, len1, scale, ptr2, len2, frame_length, bitstream_version, ptr3, len3);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v5 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v5;
}

/**
 * Splits a stream into its chunks. Without `versioned`, only `acv=2` streams
 * are accepted, so a caller that builds chunk decoders without a version
 * fails loudly instead of decoding wrong codes. A caller that passes
 * `metadata.acv` to each `QuantizedLmChunkDecoder` sets `versioned` to true.
 * @param {string} bundle_json
 * @param {Uint8Array} payload
 * @param {boolean | null} [versioned]
 * @returns {any}
 */
export function lmEcdcDecodeChunks(bundle_json, payload, versioned) {
    const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ptr1 = passArray8ToWasm0(payload, wasm.__wbindgen_malloc);
    const len1 = WASM_VECTOR_LEN;
    const ret = wasm.lmEcdcDecodeChunks(ptr0, len0, ptr1, len1, isLikeNone(versioned) ? 0xFFFFFF : versioned ? 1 : 0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * @param {string} bundle_json
 * @param {number} audio_length
 * @param {number} bitstream_version
 * @param {Uint8Array} weights
 * @returns {Uint8Array}
 */
export function lmEcdcFixedHeaderForWeights(bundle_json, audio_length, bitstream_version, weights) {
    const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ptr1 = passArray8ToWasm0(weights, wasm.__wbindgen_malloc);
    const len1 = WASM_VECTOR_LEN;
    const ret = wasm.lmEcdcFixedHeaderForWeights(ptr0, len0, audio_length, bitstream_version, ptr1, len1);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v3 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v3;
}

/**
 * @param {string} bundle_json
 * @param {number} audio_length
 * @param {number} bitstream_version
 * @param {Uint8Array} weights
 * @returns {Uint8Array}
 */
export function lmEcdcHeaderForWeights(bundle_json, audio_length, bitstream_version, weights) {
    const ptr0 = passStringToWasm0(bundle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ptr1 = passArray8ToWasm0(weights, wasm.__wbindgen_malloc);
    const len1 = WASM_VECTOR_LEN;
    const ret = wasm.lmEcdcHeaderForWeights(ptr0, len0, audio_length, bitstream_version, ptr1, len1);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v3 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v3;
}

/**
 * @param {Uint8Array} bytes
 * @returns {string}
 */
export function stableHashHex(bytes) {
    let deferred2_0;
    let deferred2_1;
    try {
        const ptr0 = passArray8ToWasm0(bytes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.stableHashHex(ptr0, len0);
        deferred2_0 = ret[0];
        deferred2_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
    }
}

/**
 * Applies triangle-weighted overlap-add to decoded PCM windows.
 *
 * This function is explicit and PCM-only. Fixed-context ECDC decoding never
 * invokes it implicitly.
 * @param {Float32Array} decoded_windows
 * @param {number} window_count
 * @param {number} channels
 * @param {number} window_samples
 * @param {number} stride
 * @returns {Float32Array}
 */
export function triangleOverlapAddPlanarFrames(decoded_windows, window_count, channels, window_samples, stride) {
    const ptr0 = passArrayF32ToWasm0(decoded_windows, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.triangleOverlapAddPlanarFrames(ptr0, len0, window_count, channels, window_samples, stride);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v2 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
    return v2;
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Error_bce6d499ff0a4aff: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_String_8564e559799eccda: function(arg0, arg1) {
            const ret = String(arg1);
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32(arg0 + 4 * 1, len1, true);
            getDataViewMemory0().setInt32(arg0 + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_is_null_2042690d351e14f0: function(arg0) {
            const ret = arg0 === null;
            return ret;
        },
        __wbg___wbindgen_is_string_dde0fd9020db4434: function(arg0) {
            const ret = typeof(arg0) === 'string';
            return ret;
        },
        __wbg___wbindgen_is_undefined_35bb9f4c7fd651d5: function(arg0) {
            const ret = arg0 === undefined;
            return ret;
        },
        __wbg___wbindgen_number_get_f73a1244370fcc2c: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'number' ? obj : undefined;
            getDataViewMemory0().setFloat64(arg0 + 8 * 1, isLikeNone(ret) ? 0 : ret, true);
            getDataViewMemory0().setInt32(arg0 + 4 * 0, !isLikeNone(ret), true);
        },
        __wbg___wbindgen_throw_9c31b086c2b26051: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg_error_a6fa202b58aa1cd3: function(arg0, arg1) {
            let deferred0_0;
            let deferred0_1;
            try {
                deferred0_0 = arg0;
                deferred0_1 = arg1;
                console.error(getStringFromWasm0(arg0, arg1));
            } finally {
                wasm.__wbindgen_free(deferred0_0, deferred0_1, 1);
            }
        },
        __wbg_new_02d162bc6cf02f60: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_new_070df68d66325372: function() {
            const ret = new Map();
            return ret;
        },
        __wbg_new_227d7c05414eb861: function() {
            const ret = new Error();
            return ret;
        },
        __wbg_new_310879b66b6e95e1: function() {
            const ret = new Array();
            return ret;
        },
        __wbg_set_6be42768c690e380: function(arg0, arg1, arg2) {
            arg0[arg1] = arg2;
        },
        __wbg_set_78ea6a19f4818587: function(arg0, arg1, arg2) {
            arg0[arg1 >>> 0] = arg2;
        },
        __wbg_set_facb7a5914e0fa39: function(arg0, arg1, arg2) {
            const ret = arg0.set(arg1, arg2);
            return ret;
        },
        __wbg_stack_3b0d974bbf31e44f: function(arg0, arg1) {
            const ret = arg1.stack;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32(arg0 + 4 * 1, len1, true);
            getDataViewMemory0().setInt32(arg0 + 4 * 0, ptr1, true);
        },
        __wbindgen_cast_0000000000000001: function(arg0) {
            // Cast intrinsic for `F64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_cast_0000000000000002: function(arg0) {
            // Cast intrinsic for `I64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_cast_0000000000000003: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_cast_0000000000000004: function(arg0) {
            // Cast intrinsic for `U64 -> Externref`.
            const ret = BigInt.asUintN(64, arg0);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            const offset = table.grow(4);
            table.set(0, undefined);
            table.set(offset + 0, undefined);
            table.set(offset + 1, null);
            table.set(offset + 2, true);
            table.set(offset + 3, false);
        },
    };
    return {
        __proto__: null,
        "./encodec_rs_bg.js": import0,
    };
}

const ProgrammeWindowCursorFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_programmewindowcursor_free(ptr, 1));
const QuantizedLmChunkDecoderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_quantizedlmchunkdecoder_free(ptr, 1));
const QuantizedLmChunkEncoderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_quantizedlmchunkencoder_free(ptr, 1));
const QuantizedLmPairedChunkEncoderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_quantizedlmpairedchunkencoder_free(ptr, 1));
const QuantizedLmSessionFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_quantizedlmsession_free(ptr, 1));
const SeamEmitFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_seamemit_free(ptr, 1));
const SeamCursorFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_seamcursor_free(ptr, 1));

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayI16FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getInt16ArrayMemory0().subarray(ptr / 2, ptr / 2 + len);
}

function getArrayU16FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint16ArrayMemory0().subarray(ptr / 2, ptr / 2 + len);
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

let cachedInt16ArrayMemory0 = null;
function getInt16ArrayMemory0() {
    if (cachedInt16ArrayMemory0 === null || cachedInt16ArrayMemory0.byteLength === 0) {
        cachedInt16ArrayMemory0 = new Int16Array(wasm.memory.buffer);
    }
    return cachedInt16ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    return decodeText(ptr >>> 0, len);
}

let cachedUint16ArrayMemory0 = null;
function getUint16ArrayMemory0() {
    if (cachedUint16ArrayMemory0 === null || cachedUint16ArrayMemory0.byteLength === 0) {
        cachedUint16ArrayMemory0 = new Uint16Array(wasm.memory.buffer);
    }
    return cachedUint16ArrayMemory0;
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function passArray16ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 2, 2) >>> 0;
    getUint16ArrayMemory0().set(arg, ptr / 2);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(ptr, len) {
    numBytesDecoded += len;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
        cachedTextDecoder.decode();
        numBytesDecoded = len;
    }
    return cachedTextDecoder.decode(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedDataViewMemory0 = null;
    cachedFloat32ArrayMemory0 = null;
    cachedInt16ArrayMemory0 = null;
    cachedUint16ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = module.ok && expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;


    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('encodec_rs_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
