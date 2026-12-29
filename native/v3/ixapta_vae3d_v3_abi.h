// C ABI of the wavefront VAE decode kernels. Tensors are contiguous and channel-last: [T, H, W, C].
// Each launcher enqueues one kernel and returns an IxiV3Status without synchronizing.
#pragma once

#include <cuda_runtime.h>

#define IXAPTA_VAE3D_V3_ABI_VERSION 3

enum IxiV3Status : int {
	IXAPTA_V3_OK,
	IXAPTA_V3_NULL_PTR,
	IXAPTA_V3_BAD_SHAPE,
	IXAPTA_V3_UNSUPPORTED_CHANNELS,
	IXAPTA_V3_UNSUPPORTED_DTYPE,
	IXAPTA_V3_INVALID_MODE,
	IXAPTA_V3_INVALID_GROUPS,
	IXAPTA_V3_CUDA_ERROR,
	IXAPTA_V3_NOT_IN_TIER,  // left out of this audit build
};

enum IxiV3DType : int { IXAPTA_V3_BF16 = 1, IXAPTA_V3_FP32 = 2 };

namespace ixapta_vae3d_v3 {
// Steps run in this order. SKIP writes x_out. RING prepends two history frames and updates the ring.
enum Step : int { BIAS = 1, RES = 2, SKIP = 4, NORM = 8, SILU = 16, RING = 32 };
constexpr int kPackSteps[] = {  // by mode
	BIAS | NORM | SILU | RING,  // 0
	BIAS | RES | SKIP | NORM | SILU | RING,  // 1
	BIAS | SKIP | NORM | SILU | RING,  // 2
	BIAS | RES | SKIP | NORM,  // 3
	RES | SKIP | NORM | SILU | RING,  // 4
	BIAS | RES | RING,  // 5
	BIAS | RES | NORM | SILU | RING,  // 6
	RING,  // 7
	BIAS | RES | SKIP,  // 8
	SKIP | NORM | SILU | RING,  // 9
};
}  // namespace ixapta_vae3d_v3

// Input size, and the H_out x W_out window at (y0, x0) to emit. The unshuffle2x2 launchers read a folded
// convolution output [T, H_in, W_in, 4 * C], and their window lies in the upsampled image.
struct IxiV3Strip {
	int T, H_in, W_in, H_out, W_out, y0, x0;
};

// Planar video [3, T, H, W], and where the first emitted pixel goes.
struct IxiV3Target {
	int T, H, W, t0, y0, x0;
};

// Lanes per pixel, each holding 3 or 4 vectors of 8 channels. 0: unsupported.
constexpr int ixapta_v3_lanes(int C) {
	return C == 96 || C == 128 ? 4 : C == 192 || C == 256 ? 8 : C == 384 || C == 512 ? 16 : C == 1024 ? 32 : 0;
}

extern "C" {
int ixapta_v3_abi_version();

// gamma is already multiplied by sqrt(C). x_out may alias res if nothing is cropped, and out in modes without RING.
int ixapta_v3_pack_launch(
	int dtype, int mode, int C, const void* y, const float* cbias, const void* res, void* x_out, const float* gamma,
	void* ring, void* out, IxiV3Strip s, cudaStream_t stream);
int ixapta_v3_unshuffle2x2_pack_launch(
	int dtype, int C, const void* f_in, const float* cbias, void* x_out, const float* gamma, void* ring, void* out,
	IxiV3Strip s, cudaStream_t stream);
int ixapta_v3_unshuffle2x2_bias_launch(
	int dtype, int C, const void* f_in, const float* cbias, void* out, IxiV3Strip s, cudaStream_t stream);
// [T, H, W, 2 * C] -> [2 * T, H, W, C]. cbias has 2 * C entries.
int ixapta_v3_time_unshuffle_bias_launch(
	int dtype, int C, const void* src, const float* cbias, void* out, IxiV3Strip s, cudaStream_t stream);
int ixapta_v3_causal_pack_crop_launch(
	int dtype, int C, const void* x, void* ring, void* out, IxiV3Strip s, cudaStream_t stream);
// Three-channel src, clamped to [-1, 1]. NaN passes through.
int ixapta_v3_clamp_bias_crop_scatter_launch(
	int dtype, const void* src, const float* cbias, void* dst, IxiV3Strip s, IxiV3Target target, cudaStream_t stream);

// stats: 2 * groups + 1 doubles (sums, sums of squares, elements per group), zeroed before the first strip.
// The windows of pass 1 must be disjoint, without halo rows. Pass 2 starts once every strip is counted.
int ixapta_v3_groupnorm_pass1_stats_launch(
	int dtype, int C, int groups, const void* x, double* stats, IxiV3Strip s, cudaStream_t stream);
// ring may be null, which leaves the history out.
int ixapta_v3_groupnorm_pass2_apply_pack_launch(
	int dtype, int C, int groups, const void* x, const double* stats, const float* gamma, const float* beta, float eps,
	int do_silu, void* ring, void* out, IxiV3Strip s, cudaStream_t stream);
}
