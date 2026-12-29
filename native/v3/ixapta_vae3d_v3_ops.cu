// Launchers of the wavefront VAE decode kernels.
#include "ixapta_vae3d_v3_kernels.cuh"

#include <climits>
#include <utility>

#ifndef IXAPTA_VAE3D_V3_COMPILE_TIER
#define IXAPTA_VAE3D_V3_COMPILE_TIER 0  // 0: every production kernel. 1: only mode 1 of the BF16 pack family.
#endif

namespace ixapta_vae3d_v3 {

constexpr int kChannels[] = {96, 128, 192, 256, 384, 512, 1024};
constexpr int kModes = sizeof(kPackSteps) / sizeof(int), kRingOnly = 7;

// Untyped pointer that converts to what the kernel expects.
struct Raw {
	const void* p;
	template <typename E> operator E*() const { return static_cast<E*>(const_cast<void*>(p)); }
};

template <typename... P>
bool any_null(P... pointers) { return ((pointers == nullptr) || ...); }

bool fits(int64_t start, int64_t size, int64_t limit) { return start >= 0 && size > 0 && start + size <= limit; }

// Blocks that cover the product of sizes, or 0 when that is not positive or too large.
template <typename... I>
int block_count(int per_block, I... sizes) {
	const int64_t limit = int64_t{INT_MAX} * per_block;
	int64_t n = 1;
	const bool ok = ((sizes > 0 && n <= limit / sizes && (n *= sizes)) && ...);
	return ok ? int((n + per_block - 1) / per_block) : 0;
}

template <bool FOLDED = false>
bool window_fits(const Strip& s) {
	const int64_t pad = FOLDED, scale = 1 + pad;
	return s.T > 0 && fits(s.y0, s.H_out, scale * (s.H_in - pad)) && fits(s.x0, s.W_out, scale * (s.W_in - pad));
}

// Memory elements per pixel: BF16 moves 8 channels at a time. 0: unsupported.
int vectors(int dtype, int C) { return dtype != IXAPTA_V3_BF16 ? C : C % 8 == 0 ? C / 8 : 0; }

int finish() { return cudaGetLastError() == cudaSuccess ? IXAPTA_V3_OK : IXAPTA_V3_CUDA_ERROR; }

// One thread per item, 256 per block.
template <typename Bf16Elem = uint4, typename F>
int launch_items(bool missing, int dtype, int cv, bool shape_ok, int blocks, F launch) {
	if (missing) return IXAPTA_V3_NULL_PTR;
	if (cv <= 0) return IXAPTA_V3_UNSUPPORTED_CHANNELS;
	if (!shape_ok || blocks == 0) return IXAPTA_V3_BAD_SHAPE;
	if (dtype == IXAPTA_V3_BF16) launch.template operator()<Bf16Elem>();
	else if (dtype == IXAPTA_V3_FP32) launch.template operator()<float>();
	else return IXAPTA_V3_UNSUPPORTED_DTYPE;
	return finish();
}

// Each I stands for one pair of channel count and mode.
template <bool FOLDED, int... I>
int launch_bf16(
	int channels, int mode, const PackArgs<uint4>& p, const Strip& s, cudaStream_t stream,
	std::integer_sequence<int, I...>) {
	int status = IXAPTA_V3_NOT_IN_TIER;
	const auto run = [&]<int C, int MODE>() {
		constexpr int L = ixapta_v3_lanes(C);
		const int blocks = block_count(256 / L, s.H_out, s.W_out);
		if constexpr (FOLDED && MODE == 2) {
			ixapta_unshuffle2x2_pack_bf16_kernel<C, L><<<blocks, 256, 0, stream>>>(p, s);
			status = finish();
		} else if constexpr (!FOLDED && (IXAPTA_VAE3D_V3_COMPILE_TIER ? MODE == 1 : MODE != kRingOnly)) {
			ixapta_pack_bf16_kernel<C, L, kPackSteps[MODE]><<<blocks, 256, 0, stream>>>(p, s);
			status = finish();
		}
	};
	((channels == kChannels[I / kModes] && mode == I % kModes
		? run.template operator()<kChannels[I / kModes], I % kModes>() : void()), ...);
	return status;
}

template <bool FOLDED>
int launch_pack(
	int dtype, int mode, int C, const void* y, const float* cbias, const void* res, void* x_out, const float* gamma,
	void* ring, void* out, const Strip& s, cudaStream_t stream) {
	const int S = kPackSteps[mode], blocks = block_count(4, s.H_out, s.W_out);
	if (ixapta_v3_lanes(C) == 0) return IXAPTA_V3_UNSUPPORTED_CHANNELS;
	const bool missing = (S & BIAS && !cbias) || (S & RES && !res) || (S & SKIP && !x_out) || (S & NORM && !gamma);
	if (missing || (S & RING && !ring) || any_null(y, out)) return IXAPTA_V3_NULL_PTR;
	const bool cropped = s.H_in != s.H_out || s.W_in != s.W_out, in_place = S & RES && S & SKIP && res == x_out;
	if (!window_fits<FOLDED>(s) || blocks == 0 || (cropped && in_place)) return IXAPTA_V3_BAD_SHAPE;
	const auto args = [&]<typename E>(E) {
		return PackArgs<E>{Raw{y}, cbias, Raw{res}, Raw{x_out}, gamma, Raw{ring}, Raw{out}};
	};
	if (dtype == IXAPTA_V3_BF16)
		return launch_bf16<FOLDED>(C, mode, args(uint4{}), s, stream, std::make_integer_sequence<int, 7 * kModes>{});
	if (dtype != IXAPTA_V3_FP32) return IXAPTA_V3_UNSUPPORTED_DTYPE;
	ixapta_pack_fp32_kernel<FOLDED><<<blocks, 128, 0, stream>>>(args(0.0f), s, C, S);
	return finish();
}

}  // namespace ixapta_vae3d_v3

using namespace ixapta_vae3d_v3;

int ixapta_v3_abi_version() { return IXAPTA_VAE3D_V3_ABI_VERSION; }

int ixapta_v3_pack_launch(
	int dtype, int mode, int C, const void* y, const float* cbias, const void* res, void* x_out, const float* gamma,
	void* ring, void* out, Strip s, cudaStream_t stream) {
	if (mode < 0 || mode >= kModes) return IXAPTA_V3_INVALID_MODE;
	if (mode == kRingOnly) return ixapta_v3_causal_pack_crop_launch(dtype, C, y, ring, out, s, stream);
	return launch_pack<false>(dtype, mode, C, y, cbias, res, x_out, gamma, ring, out, s, stream);
}

int ixapta_v3_unshuffle2x2_pack_launch(
	int dtype, int C, const void* f_in, const float* cbias, void* x_out, const float* gamma, void* ring, void* out,
	Strip s, cudaStream_t stream) {
	return launch_pack<true>(dtype, 2, C, f_in, cbias, nullptr, x_out, gamma, ring, out, s, stream);
}

int ixapta_v3_unshuffle2x2_bias_launch(
	int dtype, int C, const void* f_in, const float* cbias, void* out, Strip s, cudaStream_t stream) {
	const int cv = vectors(dtype, C), blocks = block_count(256, s.T, s.H_out, s.W_out, cv);
	return launch_items(any_null(f_in, cbias, out), dtype, cv, window_fits<true>(s), blocks, [&]<typename E>() {
		ixapta_unshuffle2x2_bias_only_kernel<E><<<blocks, 256, 0, stream>>>(Raw{f_in}, cbias, Raw{out}, s, cv);
	});
}

int ixapta_v3_time_unshuffle_bias_launch(
	int dtype, int C, const void* src, const float* cbias, void* out, Strip s, cudaStream_t stream) {
	const int cv = vectors(dtype, C), blocks = block_count(256, 2, s.T, s.H_out, s.W_out, cv);
	return launch_items(any_null(src, cbias, out), dtype, cv, window_fits(s), blocks, [&]<typename E>() {
		fused_time_unshuffle_bias_kernel<E><<<blocks, 256, 0, stream>>>(Raw{src}, cbias, Raw{out}, s, cv);
	});
}

int ixapta_v3_causal_pack_crop_launch(
	int dtype, int C, const void* x, void* ring, void* out, Strip s, cudaStream_t stream) {
	const int cv = vectors(dtype, C), blocks = block_count(256, s.H_out, s.W_out, cv);
	return launch_items(any_null(x, ring, out), dtype, cv, window_fits(s), blocks, [&]<typename E>() {
		causal_pack_crop_kernel<E><<<blocks, 256, 0, stream>>>(Raw{x}, Raw{ring}, Raw{out}, s, cv);
	});
}

int ixapta_v3_clamp_bias_crop_scatter_launch(
	int dtype, const void* src, const float* cbias, void* dst, Strip s, IxiV3Target d, cudaStream_t stream) {
	const bool ok = window_fits(s) && fits(d.t0, s.T, d.T) && fits(d.y0, s.H_out, d.H) && fits(d.x0, s.W_out, d.W);
	const int blocks = block_count(256, s.T, s.H_out, s.W_out);
	return launch_items<__nv_bfloat16>(any_null(src, cbias, dst), dtype, 3, ok, blocks, [&]<typename E>() {
		clamp_bias_crop_scatter_kernel<E><<<blocks, 256, 0, stream>>>(Raw{src}, cbias, Raw{dst}, s, d);
	});
}

int ixapta_v3_groupnorm_pass1_stats_launch(
	int dtype, int C, int groups, const void* x, double* stats, Strip s, cudaStream_t stream) {
	if (groups < 1 || C % groups != 0) return IXAPTA_V3_INVALID_GROUPS;
	const int runs = block_count(kGroupRun, s.T, s.H_out, s.W_out), blocks = block_count(256, runs, groups);
	return launch_items<__nv_bfloat16>(any_null(x, stats), dtype, C, window_fits(s), blocks, [&]<typename E>() {
		ixapta_groupnorm_pass1_stats_kernel<E><<<blocks, 256, 0, stream>>>(Raw{x}, stats, s, C, groups);
	});
}

int ixapta_v3_groupnorm_pass2_apply_pack_launch(
	int dtype, int C, int groups, const void* x, const double* stats, const float* gamma, const float* beta, float eps,
	int do_silu, void* ring, void* out, Strip s, cudaStream_t stream) {
	if (groups < 1 || C % groups != 0) return IXAPTA_V3_INVALID_GROUPS;
	const int cv = vectors(dtype, C), blocks = block_count(256, s.H_out, s.W_out, cv);
	return launch_items(any_null(x, stats, gamma, beta, out), dtype, cv, window_fits(s), blocks, [&]<typename E>() {
		ixapta_groupnorm_pass2_apply_pack_kernel<E><<<blocks, 256, 0, stream>>>(
			Raw{x}, stats, gamma, beta, Raw{ring}, Raw{out}, s, cv, groups, eps, do_silu);
	});
}

#ifdef IXAPTA_VAE3D_V3_TORCH_EXT
#include "ixapta_vae3d_v3_torch_ext.inl"
#endif
