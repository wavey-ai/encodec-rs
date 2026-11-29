#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*EncodecRsMlxEncodeFrameFn)(
    void *user_data,
    const float *audio,
    size_t batch,
    size_t channels,
    size_t samples,
    long long *codes_out,
    size_t codes_len,
    float *scales_out,
    size_t scales_len
);

typedef int (*EncodecRsMlxDecodeFrameFn)(
    void *user_data,
    const long long *codes,
    size_t batch,
    size_t codebooks,
    size_t frames,
    const float *scales,
    size_t scales_len,
    float *audio_out,
    size_t audio_len
);

typedef int (*EncodecRsMlxEncodeLatentsFn)(
    void *user_data,
    const float *audio,
    size_t batch,
    size_t channels,
    size_t samples,
    float *latents_out,
    size_t latents_len,
    float *scales_out,
    size_t scales_len
);

typedef struct EncodecRsMlxFrameCallbacks {
    void *user_data;
    EncodecRsMlxEncodeFrameFn encode_frame;
    EncodecRsMlxDecodeFrameFn decode_frame;
} EncodecRsMlxFrameCallbacks;

typedef struct EncodecRsMlxByteResult {
    bool ok;
    unsigned char *ptr;
    size_t len;
    char *error;
} EncodecRsMlxByteResult;

typedef struct EncodecRsMlxDualByteResult {
    bool ok;
    unsigned char *primary_ptr;
    size_t primary_len;
    unsigned char *derived_ptr;
    size_t derived_len;
    char *error;
} EncodecRsMlxDualByteResult;

typedef struct EncodecRsMlxAudioResult {
    bool ok;
    float *ptr;
    size_t len;
    size_t channels;
    size_t samples;
    char *error;
} EncodecRsMlxAudioResult;

EncodecRsMlxByteResult encodec_rs_mlx_encode_ecdc(
    const char *bundle_dir,
    const float *audio,
    size_t channels,
    size_t samples,
    bool use_lm,
    size_t frame_batch_size,
    bool chunk_crc,
    double chunk_ms,
    bool has_chunk_ms,
    EncodecRsMlxFrameCallbacks callbacks
);

EncodecRsMlxByteResult encodec_rs_mlx_encode_ecdc_interleaved(
    const char *bundle_dir,
    const float *audio,
    size_t channels,
    size_t samples,
    bool use_lm,
    size_t frame_batch_size,
    bool chunk_crc,
    double chunk_ms,
    bool has_chunk_ms,
    EncodecRsMlxFrameCallbacks callbacks
);

EncodecRsMlxByteResult encodec_rs_mlx_encode_ecdc_rdo_interleaved(
    const char *bundle_dir,
    const float *audio,
    size_t channels,
    size_t samples,
    size_t frame_batch_size,
    float rdo_lambda,
    size_t rvq_beam,
    const float *rvq_embeddings,
    size_t rvq_embeddings_len,
    const float *rvq_norms,
    size_t rvq_norms_len,
    size_t rvq_dim,
    void *user_data,
    EncodecRsMlxEncodeLatentsFn encode_latents
);

EncodecRsMlxDualByteResult encodec_rs_mlx_encode_ecdc_interleaved_dual(
    const char *primary_bundle_dir,
    const char *derived_bundle_dir,
    const float *audio,
    size_t channels,
    size_t samples,
    bool use_lm,
    size_t frame_batch_size,
    bool chunk_crc,
    double chunk_ms,
    bool has_chunk_ms,
    EncodecRsMlxFrameCallbacks callbacks
);

EncodecRsMlxByteResult encodec_rs_mlx_encode_ecdc_stream_to_path(
    const char *bundle_dir,
    const float *audio,
    size_t channels,
    size_t samples,
    bool use_lm,
    size_t frame_batch_size,
    bool chunk_crc,
    double chunk_ms,
    bool has_chunk_ms,
    const char *output_path,
    const char *progress_path,
    EncodecRsMlxFrameCallbacks callbacks
);

EncodecRsMlxByteResult encodec_rs_mlx_encode_ecdc_interleaved_stream_to_path(
    const char *bundle_dir,
    const float *audio,
    size_t channels,
    size_t samples,
    bool use_lm,
    size_t frame_batch_size,
    bool chunk_crc,
    double chunk_ms,
    bool has_chunk_ms,
    const char *output_path,
    const char *progress_path,
    EncodecRsMlxFrameCallbacks callbacks
);

EncodecRsMlxAudioResult encodec_rs_mlx_decode_ecdc(
    const char *bundle_dir,
    const unsigned char *payload,
    size_t payload_len,
    size_t frame_batch_size,
    EncodecRsMlxFrameCallbacks callbacks
);

EncodecRsMlxAudioResult encodec_rs_mlx_decode_ecdc_interleaved(
    const char *bundle_dir,
    const unsigned char *payload,
    size_t payload_len,
    size_t frame_batch_size,
    EncodecRsMlxFrameCallbacks callbacks
);

EncodecRsMlxByteResult encodec_rs_mlx_decode_ecdc_planar_f32le_to_path(
    const char *bundle_dir,
    const unsigned char *payload,
    size_t payload_len,
    size_t frame_batch_size,
    const char *output_path,
    const char *progress_path,
    EncodecRsMlxFrameCallbacks callbacks
);

// Entropy coding version (`acv`) written by every later encode call in this
// process: 2 (default) or 5 (about 6% smaller, same audio). Version 5 needs
// the bundle's LM extension file (`lm_extension_weight_model` in bundle.json);
// encoding or decoding it with a bundle that has none fails with an error.
// Returns false and changes nothing for an unsupported version. Decoding
// follows each stream's header and needs no setting.
bool encodec_rs_mlx_set_encode_bitstream_version(uint8_t bitstream_version);
uint8_t encodec_rs_mlx_encode_bitstream_version(void);

void encodec_rs_mlx_free_string(char *value);
void encodec_rs_mlx_free_bytes(unsigned char *ptr, size_t len);
void encodec_rs_mlx_free_audio(float *ptr, size_t len);

#ifdef __cplusplus
}
#endif
