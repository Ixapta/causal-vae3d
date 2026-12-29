// Device kernels of the wavefront VAE decode engine.
#pragma once

#include <cuda_bf16.h>

#include <cstdint>

#include "ixapta_vae3d_v3_abi.h"

#define IXAPTA_DEV __device__ __forceinline__

namespace ixapta_vae3d_v3 {

using Strip = IxiV3Strip;
template <typename E> using In = const E* __restrict__;
template <typename E> using Out = E* __restrict__;

IXAPTA_DEV float silu_f32(float x) { return x / (1.0f + expf(-x)); }

IXAPTA_DEV float rn_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Channels per memory element, and conversion to and from FP32.
template <typename E> struct Elem {
	static constexpr int N = 1;
	IXAPTA_DEV static void load(E e, float* f) { *f = float(e); }
	IXAPTA_DEV static E store(const float* f) { return E(*f); }
};
template <> struct Elem<__nv_bfloat16> {  // PyTorch builds disable the implicit conversions
	static constexpr int N = 1;
	IXAPTA_DEV static void load(__nv_bfloat16 e, float* f) { *f = __bfloat162float(e); }
	IXAPTA_DEV static __nv_bfloat16 store(const float* f) { return __float2bfloat16_rn(*f); }
};
template <> struct Elem<uint4> {
	static constexpr int N = 8;
	IXAPTA_DEV static void load(const uint4& e, float* f) {
		for (int i = 0; i < 4; ++i) {
			const float2 pair = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&e)[i]);
			f[2 * i] = pair.x;
			f[2 * i + 1] = pair.y;
		}
	}
	IXAPTA_DEV static uint4 store(const float* f) {
		uint4 e;
		for (int i = 0; i < 4; ++i)
			reinterpret_cast<__nv_bfloat162*>(&e)[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
		return e;
	}
};

template <typename E>
IXAPTA_DEV E add_bias(const E& e, const float* cbias) {
	float a[Elem<E>::N];
	Elem<E>::load(e, a);
	for (int i = 0; i < Elem<E>::N; ++i) a[i] += cbias[i];
	return Elem<E>::store(a);
}

IXAPTA_DEV int64_t thread_index() { return int64_t{blockIdx.x} * blockDim.x + threadIdx.x; }

IXAPTA_DEV int64_t window(const Strip& s) { return int64_t{s.H_out} * s.W_out; }

// Element offsets of one output pixel of n elements. on is false past the end of the window.
struct Site {
	int64_t frame_in, base_in, frame_out, base_out;
	bool on;
};
template <bool FOLDED>
IXAPTA_DEV Site locate(const Strip& s, int64_t pix, int64_t n) {
	const int64_t oy = pix / s.W_out + s.y0, ox = pix % s.W_out + s.x0;
	const int64_t in = int64_t{s.H_in} * s.W_in, out = window(s);
	if constexpr (FOLDED) {
		const int64_t phase = ((oy & 1) << 1) | (ox & 1), fy = (oy + 1) >> 1, fx = (ox + 1) >> 1;
		return {in * 4 * n, ((fy * s.W_in + fx) * 4 + phase) * n, out * n, pix * n, pix < out};
	}
	return {in * n, (oy * s.W_in + ox) * n, out * n, pix * n, pix < out};
}

// Emit the two history frames first. A single new frame also shifts the history.
template <typename E>
IXAPTA_DEV void pop_ring(E* ring, E* out, int64_t frame, int64_t at, int T) {
	const E prev0 = ring[at], prev1 = ring[frame + at];
	out[at] = prev0;
	out[frame + at] = prev1;
	if (T == 1) ring[at] = prev1;
}

// Keep the last two frames as the next history.
template <typename E>
IXAPTA_DEV void push_ring(E* ring, int64_t frame, int64_t at, const E& v, int t, int T) {
	if (t >= T - 2) ring[(t - (T - 2)) * frame + at] = v;
}

// The mask names only the L lanes of this pixel, because idle lanes have returned.
template <int L>
IXAPTA_DEV float inv_norm(float ss) {
	const unsigned mask = (0xffffffffu >> (32 - L)) << (threadIdx.x & (32 - L));
	for (int o = 1; o < L; o <<= 1) ss += __shfl_xor_sync(mask, ss, o);
	return 1.0f / fmaxf(sqrtf(ss), 1e-12f);
}

template <typename E>
struct PackArgs {
	const E* y;
	const float* cbias;
	const E* res;
	E* x_out;
	const float* gamma;
	E *ring, *out;
};

// One lane of one pixel, rounded like separate BF16 operators. Each of the L lanes owns K vectors of 8 channels.
template <int C_VAL, int L, int STEPS, bool FOLDED>
IXAPTA_DEV void pack_lane_bf16(const PackArgs<uint4>& p, const Strip& s) {
	using V = Elem<uint4>;
	constexpr int K = C_VAL / 8 / L;
	static_assert(K * L * 8 == C_VAL && K <= 4);
	constexpr bool HOIST = K < 4;  // K = 4 has no registers left for bias and gamma
	const Site at = locate<FOLDED>(s, thread_index() / L, C_VAL / 8);
	if (!at.on) return;
	const int lane = threadIdx.x & (L - 1);
	const int64_t slot = at.base_out + lane;
	const float *cbias = p.cbias + lane * 8, *gamma = p.gamma + lane * 8;
	float cb[K][8], gs[K][8];
	for (int k = 0; k < K; ++k) {
		for (int i = 0; i < 8; ++i) {
			if constexpr (HOIST && (STEPS & BIAS)) cb[k][i] = cbias[k * L * 8 + i];
			if constexpr (HOIST && (STEPS & NORM)) gs[k][i] = gamma[k * L * 8 + i];
		}
		if constexpr (STEPS & RING) pop_ring(p.ring, p.out, at.frame_out, slot + k * L, s.T);
	}
	for (int t = 0; t < s.T; ++t) {
		const int64_t from = t * at.frame_in + at.base_in + lane, skip = t * at.frame_out + slot;
		const int64_t to = skip + (STEPS & RING ? 2 * at.frame_out : 0);
		uint4 v[K];
		float ss = 0.0f, a[8], b[8];
		for (int k = 0; k < K; ++k) {
			V::load(p.y[from + k * L], a);
			if constexpr (STEPS & RES) V::load(p.res[from + k * L], b);
			for (int i = 0; i < 8; ++i) {
				if constexpr (STEPS & BIAS) a[i] = rn_bf16(a[i] + (HOIST ? cb[k][i] : cbias[k * L * 8 + i]));
				if constexpr (STEPS & RES) a[i] = rn_bf16(a[i] + b[i]);
				ss += a[i] * a[i];
			}
			v[k] = V::store(a);
			if constexpr (STEPS & SKIP) p.x_out[skip + k * L] = v[k];
		}
		float inv_den = 1.0f;
		if constexpr (STEPS & NORM) inv_den = inv_norm<L>(ss);
		for (int k = 0; k < K; ++k) {
			if constexpr (STEPS & NORM) {
				V::load(v[k], a);
				for (int i = 0; i < 8; ++i) {
					a[i] = rn_bf16(a[i] * inv_den) * (HOIST ? gs[k][i] : gamma[k * L * 8 + i]);
					if constexpr (STEPS & SILU) a[i] = silu_f32(rn_bf16(a[i]));
				}
				v[k] = V::store(a);
			}
			p.out[to + k * L] = v[k];
			if constexpr (STEPS & RING) push_ring(p.ring, at.frame_out, slot + k * L, v[k], t, s.T);
		}
	}
}

template <int C_VAL, int L, int STEPS>
__global__ void __maxnreg__(128) ixapta_pack_bf16_kernel(PackArgs<uint4> p, Strip s) {
	pack_lane_bf16<C_VAL, L, STEPS, false>(p, s);
}

// Exact 2x2 unshuffle of a folded convolution and strip crop, fused with the steps of pack mode 2.
template <int C_VAL, int L>
__global__ void __maxnreg__(128) ixapta_unshuffle2x2_pack_bf16_kernel(PackArgs<uint4> p, Strip s) {
	pack_lane_bf16<C_VAL, L, kPackSteps[2], true>(p, s);
}

// FP32 reference of pack_lane_bf16: one warp per pixel.
template <bool FOLDED>
__global__ void __launch_bounds__(128) ixapta_pack_fp32_kernel(PackArgs<float> p, Strip s, int C, int steps) {
	const Site at = locate<FOLDED>(s, thread_index() / 32, C);
	if (!at.on) return;
	const int lane = threadIdx.x & 31;
	for (int c = lane; (steps & RING) && c < C; c += 32) pop_ring(p.ring, p.out, at.frame_out, at.base_out + c, s.T);
	for (int t = 0; t < s.T; ++t) {
		const int64_t from = t * at.frame_in + at.base_in, skip = t * at.frame_out + at.base_out;
		const int64_t to = skip + (steps & RING ? 2 * at.frame_out : 0);
		float ss = 0.0f;
		for (int c = lane; c < C; c += 32) {
			float v = p.y[from + c];
			if (steps & BIAS) v += p.cbias[c];
			if (steps & RES) v += p.res[from + c];
			if (steps & SKIP) p.x_out[skip + c] = v;
			p.out[to + c] = v;  // read back below, as x_out may alias res
			ss += v * v;
		}
		const float inv_den = inv_norm<32>(ss);
		for (int c = lane; c < C; c += 32) {
			float v = p.out[to + c];
			if (steps & NORM) v = v * inv_den * p.gamma[c];
			if (steps & SILU) v = silu_f32(v);
			p.out[to + c] = v;
			if (steps & RING) push_ring(p.ring, at.frame_out, at.base_out + c, v, t, s.T);
		}
	}
}

// From here on, each thread handles one output element or pixel. A pixel has cv elements.
// Each input frame yields SPLIT output frames.
template <int SPLIT, typename E>
IXAPTA_DEV void bias_item(const E* src, const float* cbias, E* out, const Strip& s, int64_t cv) {
	const int64_t idx = thread_index(), HW = window(s), frame = idx / cv / HW, e = idx % cv + frame % SPLIT * cv;
	if (frame >= int64_t{SPLIT} * s.T) return;
	const Site at = locate<SPLIT == 1>(s, idx / cv % HW, SPLIT * cv);
	out[idx] = add_bias(src[frame / SPLIT * at.frame_in + at.base_in + e], cbias + e * Elem<E>::N);
}

template <typename E>
__global__ void ixapta_unshuffle2x2_bias_only_kernel(In<E> f_in, In<float> cbias, Out<E> out, Strip s, int cv) {
	bias_item<1, E>(f_in, cbias, out, s, cv);
}

template <typename E>
__global__ void fused_time_unshuffle_bias_kernel(In<E> src, In<float> cbias, Out<E> out, Strip s, int cv) {
	bias_item<2, E>(src, cbias, out, s, cv);
}

template <typename E>
__global__ void causal_pack_crop_kernel(In<E> x, Out<E> ring, Out<E> out, Strip s, int cv) {
	const int64_t idx = thread_index();
	const Site at = locate<false>(s, idx / cv, cv);
	if (!at.on) return;
	pop_ring(ring, out, at.frame_out, idx, s.T);
	for (int t = 0; t < s.T; ++t) {
		const E v = x[t * at.frame_in + at.base_in + idx % cv];
		out[(t + 2) * at.frame_out + idx] = v;
		push_ring(ring, at.frame_out, idx, v, t, s.T);
	}
}

template <typename E>
__global__ void clamp_bias_crop_scatter_kernel(In<E> src, In<float> cbias, Out<E> dst, Strip s, IxiV3Target d) {
	const int64_t idx = thread_index(), HW = window(s), t = idx / HW, pix = idx % HW;
	if (t >= s.T) return;
	const Site at = locate<false>(s, pix, 3);
	const int64_t to = ((d.t0 + t) * d.H + d.y0 + pix / s.W_out) * d.W + d.x0 + pix % s.W_out;
	for (int c = 0; c < 3; ++c) {
		float v;
		Elem<E>::load(add_bias(src[t * at.frame_in + at.base_in + c], cbias + c), &v);
		v = v < -1.0f ? -1.0f : v > 1.0f ? 1.0f : v;  // both comparisons are false for NaN
		dst[int64_t{c} * d.T * d.H * d.W + to] = Elem<E>::store(&v);
	}
}

// GroupNorm pass 1: add a strip to the shared FP64 statistics. Each thread sums one group over a run of pixels.
inline constexpr int kGroupRun = 128;
template <typename E>
__global__ void ixapta_groupnorm_pass1_stats_kernel(In<E> x, double* stats, Strip s, int C, int groups) {
	const int64_t idx = thread_index(), g = idx % groups, first = idx / groups * kGroupRun;
	const int64_t HW = window(s), pixels = s.T * HW;
	const int size = C / groups;
	if (first >= pixels) return;
	double sum = 0.0, square = 0.0;
	for (int64_t pix = first; pix < first + kGroupRun && pix < pixels; ++pix) {
		const Site at = locate<false>(s, pix % HW, C);
		for (int c = 0; c < size; ++c) {
			float v;
			Elem<E>::load(x[pix / HW * at.frame_in + at.base_in + g * size + c], &v);
			sum += v;
			square += double(v) * v;
		}
	}
	atomicAdd(stats + g, sum);
	atomicAdd(stats + groups + g, square);
	if (idx == 0) atomicAdd(stats + 2 * groups, double(pixels) * size);
}

// GroupNorm pass 2: every strip uses the same finished statistics, so no seam can appear.
template <typename E>
__global__ void ixapta_groupnorm_pass2_apply_pack_kernel(
	In<E> x, In<double> stats, In<float> gamma, In<float> beta, Out<E> ring, Out<E> out, Strip s, int cv, int groups,
	float eps, bool do_silu) {
	constexpr int N = Elem<E>::N;
	const int64_t idx = thread_index();
	const Site at = locate<false>(s, idx / cv, cv);
	if (!at.on) return;
	const int c0 = int(idx % cv) * N, size = cv * N / groups;
	const double inv_count = 1.0 / stats[2 * groups];
	float mean[N], scale[N], shift[N];
	for (int i = 0; i < N; ++i) {
		const int g = (c0 + i) / size;
		const double m = stats[g] * inv_count, var = stats[groups + g] * inv_count - m * m;
		mean[i] = float(m);
		scale[i] = gamma[c0 + i] / sqrtf(float(var < 0.0 ? 0.0 : var) + eps);
		shift[i] = beta[c0 + i];
	}
	if (ring) pop_ring(ring, out, at.frame_out, idx, s.T);
	for (int t = 0; t < s.T; ++t) {
		float a[N];
		Elem<E>::load(x[t * at.frame_in + at.base_in + idx % cv], a);
		for (int i = 0; i < N; ++i) {
			a[i] = (a[i] - mean[i]) * scale[i] + shift[i];
			if (do_silu) a[i] = silu_f32(a[i]);
		}
		const E v = Elem<E>::store(a);
		out[(t + (ring ? 2 : 0)) * at.frame_out + idx] = v;
		if (ring) push_ring(ring, at.frame_out, idx, v, t, s.T);
	}
}

}  // namespace ixapta_vae3d_v3
