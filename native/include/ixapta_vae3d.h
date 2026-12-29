/* C ABI of the wavefront causal 3D VAE decoder. Arrays are (C, T, H, W) float32. Callers set size. */
#pragma once

#include <stdint.h>

#define IXAPTA_VAE3D_ABI_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

enum {
	IXAPTA_OK, IXAPTA_ABI_VERSION, IXAPTA_STRUCT_SIZE, IXAPTA_NULL_POINTER, IXAPTA_BUFFER_SIZE, IXAPTA_TILE_GEOMETRY, IXAPTA_CHUNK_ORDER,
	IXAPTA_CHUNK_EXTENT, IXAPTA_PROGRAM, IXAPTA_BACKEND_UNAVAILABLE, IXAPTA_OUT_OF_MEMORY,
	IXAPTA_STATE, /* not planned, or a chunk failed midway */
	IXAPTA_INTERNAL
};
enum { IXAPTA_HOST_REFERENCE, IXAPTA_CUDA, IXAPTA_MODEL }; /* MODEL only plans and tracks memory */

/* Codes follow the member order of the decoder enums. */
enum { IXAPTA_CONV, IXAPTA_NORM, IXAPTA_ACT, IXAPTA_ATTENTION, IXAPTA_EXPAND, IXAPTA_TIME_EXPAND, IXAPTA_OPEN, IXAPTA_CLOSE };
enum { IXAPTA_REPLICATE, IXAPTA_SHUFFLE_THW, IXAPTA_SHUFFLE_TWH, IXAPTA_FACTOR_MAJOR, IXAPTA_INTERLEAVE, IXAPTA_SHUFFLE_REPEAT };
enum { IXAPTA_IDENTITY, IXAPTA_PROJECT, IXAPTA_SHORTCUT_EXPAND };
enum { IXAPTA_CAUSAL_ZERO, IXAPTA_CAUSAL_REPLICATE, IXAPTA_SYMMETRIC, IXAPTA_SINGLE_FRAME };
enum { IXAPTA_PAD_ZERO, IXAPTA_PAD_REFLECT, IXAPTA_PAD_EDGE };
enum { IXAPTA_CHANNEL_RMS, IXAPTA_PIXEL_RMS, IXAPTA_GROUP, IXAPTA_GROUP_CONDITIONED };
enum { IXAPTA_NO_ATTENTION, IXAPTA_FRAME_ATTENTION, IXAPTA_VOLUME_ATTENTION };
enum { IXAPTA_DROP_LEADING, IXAPTA_ODD_LENGTH_DROP, IXAPTA_KEEP_ALL };
enum { IXAPTA_FP32, IXAPTA_BF16 };
enum { IXAPTA_LINE_BUFFERS, IXAPTA_RINGS, IXAPTA_BARRIERS, IXAPTA_WEIGHTS, IXAPTA_OUTPUT_STAGING, IXAPTA_PINNED_HOST, IXAPTA_CATEGORIES };

typedef struct {
	int32_t kind, c_in, c_out, kernel_t, kernel_s, factor_t, factor_s, layout, shortcut;
	int32_t halo_rows; /* CONV, TIME_EXPAND: rows read on each side. OPEN: rows its branch waits. */
} ixapta_vae3d_op;

typedef struct {
	uint32_t size, version;
	const ixapta_vae3d_op *ops;
	const float *weights; /* flat, in op order; must outlive the handle. MODEL ignores it. */
	uint64_t weight_count;
	int32_t op_count, latent_channels, temporal_padding, spatial_padding, norm_kind, attention;
	int32_t first_frame_rule, norm_groups;
} ixapta_vae3d_program;

typedef struct {
	uint32_t size;
	int32_t dtype, frames, height, width;
	int32_t band_rows, tile_width; /* rows a segment takes per step; columns per dispatch */
	int32_t segment_stages, threads; /* stages streamed before retaining a full volume */
	int64_t retain_bytes; /* above it, retained volumes are pinned host memory and weights stream */
} ixapta_vae3d_geometry;

/* Group statistics and volume attention span one chunk, so their profiles need the reference's chunks. */
typedef struct {
	uint32_t size;
	int32_t index, frames;
	const float *latent;
	float *output;
	uint64_t latent_count, output_capacity;
} ixapta_vae3d_chunk;

typedef struct {
	uint32_t size;
	int32_t backend;
	int64_t bytes[IXAPTA_CATEGORIES]; /* device items at the device peak; pinned host at its own peak */
} ixapta_vae3d_memory;

typedef struct ixapta_vae3d_handle ixapta_vae3d_handle;

int32_t ixapta_vae3d_abi_version(void);
int32_t ixapta_vae3d_struct_size(int32_t which); /* in declaration order */
int32_t ixapta_vae3d_create(const ixapta_vae3d_program *program, int32_t backend, ixapta_vae3d_handle **out);
int32_t ixapta_vae3d_plan(ixapta_vae3d_handle *handle, const ixapta_vae3d_geometry *geometry);
int32_t ixapta_vae3d_decode_chunk(ixapta_vae3d_handle *handle, const ixapta_vae3d_chunk *chunk);
/* The (c_in, kernel_t - 1, H, W) cache_x of a causal op: padding, then length real frames. */
int32_t ixapta_vae3d_ring_export(ixapta_vae3d_handle *handle, int32_t op_index, float *frames, uint64_t capacity,
			int32_t *length);
int32_t ixapta_vae3d_memory_query(ixapta_vae3d_handle *handle, ixapta_vae3d_memory *memory);
int32_t ixapta_vae3d_destroy(ixapta_vae3d_handle *handle);

#ifdef __cplusplus
}
#endif
