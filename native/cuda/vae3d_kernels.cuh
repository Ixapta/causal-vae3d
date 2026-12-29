// Kernels shared by both backends. Accumulation order never depends on tiling.
#pragma once

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../include/ixapta_vae3d.h"

#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

namespace ixi {

using i64 = int64_t;

enum Format { F32, BF16, BF16_AS_F32 };  // the last stores rounded float32

HD uint32_t to_bf16(float v) {
	uint32_t bits;
	memcpy(&bits, &v, 4);
	return v != v ? 0x7FC0u : (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
}
HD float from_bf16(uint32_t half) {
	uint32_t bits = half << 16;
	float v;
	memcpy(&v, &bits, 4);
	return v;
}

// numpy's float32 exp, bit for bit.
HD float exp_f32(float x) {
	if (x > 88.7228394f) return INFINITY;
	if (x < -103.972084f) return 0.0f;
	float n = rintf(x * 1.44269504f);
	float r = fmaf(n, -1.42860677e-6f, fmaf(n, -6.93145752e-1f, x));
	float p = fmaf(5.08276253e-4f, r, 6.75789699e-3f);
	p = fmaf(fmaf(p, r, 5.11451208e-2f), r, 2.47361543e-1f);
	p = fmaf(fmaf(p, r, 7.25766461e-1f), r, 1.0f);
	float q = fmaf(2.15950938e-2f, r, -2.74233539e-1f);
	return ldexpf(p / fmaf(q, r, 1.0f), int(n));
}

struct Cell { i64 c, t, r, x; };

struct Grid {
	i64 channels, frames, row, rows, col, cols;
	HD i64 size() const { return channels * frames * rows * cols; }
	HD Cell cell(i64 i) const {
		i64 line = i / cols, plane = line / rows;
		return {plane / frames, plane % frames, row + line % rows, col + i % cols};
	}
};

template <class Kernel>
struct Each {
	Grid grid;
	Kernel kernel;
	HD void operator()(i64 i) const { kernel(grid.cell(i)); }
};

// A (C, T, rows, W) window; logical row r lives in slot (r - base) % rows.
struct View {
	void* data;
	int format;
	i64 frames, rows, width, base = 0;
	HD i64 stride() const { return frames * rows * width; }
	HD i64 at(Cell s) const { return ((s.c * frames + s.t) * rows + (s.r - base) % rows) * width + s.x; }
	HD float load(i64 i) const {
		return format == BF16 ? from_bf16(((uint16_t*)data)[i]) : ((float*)data)[i];
	}
	HD void store(i64 i, float v) const {
		if (format == BF16) ((uint16_t*)data)[i] = uint16_t(to_bf16(v));
		else ((float*)data)[i] = format == F32 ? v : from_bf16(to_bf16(v));
	}
};

struct Filter {
	View weights;
	i64 taps, bias;
	i64 c_in, kt, ks;
	// One 1x1x1 output; `at` addresses the input's first channel.
	HD float point(i64 o, View in, i64 at) const {
		float sum = weights.load(bias + o);
		for (i64 c = 0; c < c_in; ++c) sum += weights.load(taps + o * c_in + c) * in.load(at + c * in.stride());
		return sum;
	}
};

HD i64 pad(i64 i, i64 n, int mode) {  // reach is one sample; -1 means zero
	if (i >= 0 && i < n) return i;
	if (mode == IXAPTA_PAD_ZERO) return -1;
	i64 inset = mode == IXAPTA_PAD_REFLECT && n > 1 ? 1 : 0;
	return i < 0 ? inset : n - 1 - inset;
}

// A convolution's input with cache_x (or padding) logically prepended.
struct Joined {
	View in, ring;
	i64 slots, frames, bypass, height;
	int held, temporal, spatial;
	HD const View* locate(i64 t, i64 r, i64 x, i64* at) const {  // null: zero padding
		r = pad(r, height, spatial);
		x = pad(x, in.width, spatial);
		bool before = t < slots, past = before && held;
		if (r < 0 || x < 0 || (before && !held && temporal == IXAPTA_CAUSAL_ZERO)) return nullptr;
		if (!past) t = bypass + (before ? 0 : t - slots < frames ? t - slots : frames - 1);
		const View* view = past ? &ring : &in;
		*at = view->at({0, t, r, x});
		return view;
	}
};

struct ConvKernel : Filter {  // bypassed TIME_EXPAND frames are copied
	Joined in;
	View out;
	i64 channels, factor;
	HD void operator()(Cell s) const {
		i64 f = s.t - in.bypass;
		if (f < 0) return out.store(out.at(s), in.in.load(in.in.at(s)));
		i64 o = f % factor * channels + s.c, half = ks / 2, area = ks * ks;
		float sum = weights.load(bias + o);
		for (i64 tap = 0, at = 0; tap < kt * area; ++tap) {
			i64 y = s.r + tap % area / ks - half, x = s.x + tap % ks - half;
			const View* view = in.locate(f / factor + tap / area, y, x, &at);
			i64 first = taps + o * c_in * kt * area + tap;
			if (!view) continue;
			for (i64 c = 0, stride = view->stride(); c < c_in; ++c)
				sum += weights.load(first + c * kt * area) * view->load(at + c * stride);
		}
		out.store(out.at(s), sum);
	}
};

struct ShiftKernel {  // moves rows into cache_x
	Joined in;
	HD void operator()(Cell s) const {
		for (i64 slot = 0, at = 0; slot < in.slots; ++slot) {
			const View* view = in.locate(in.frames + slot, s.r, s.x, &at);
			in.ring.store(in.ring.at({s.c, slot, s.r, s.x}), view ? view->load(at + s.c * view->stride()) : 0.0f);
		}
	}
};

struct Gather {
	View in;
	int layout;
	i64 ft, fs, c_in, c_out, drop;
	HD i64 channel(i64 c, i64 i, i64 j, i64 k) const {
		i64 sub = (i * fs + j) * fs + k, cells = ft * fs * fs;
		switch (layout) {
			case IXAPTA_SHUFFLE_THW: return c * cells + sub;
			case IXAPTA_SHUFFLE_TWH: return c * cells + (i * fs + k) * fs + j;
			case IXAPTA_FACTOR_MAJOR: return sub * c_out + c;
			case IXAPTA_INTERLEAVE: return (c * cells + sub) * c_in / (c_out * cells);
			case IXAPTA_SHUFFLE_REPEAT: return c % (c_in / cells) * cells + sub;
			default: return c;
		}
	}
	HD float sample(Cell s) const {
		i64 t = s.t + drop;
		return in.load(in.at({channel(s.c, t % ft, s.r % fs, s.x % fs), t / ft, s.r / fs, s.x / fs}));
	}
};

enum Merge { COPY, ADD, ADD_PROJECTION };

struct GatherKernel {
	Gather from;
	Filter filter;
	Merge merge;
	View out;
	HD void operator()(Cell s) const {
		i64 at = out.at(s);
		float v = merge == ADD_PROJECTION ? filter.point(s.c, from.in, from.in.at({0, s.t, s.r, s.x})) : from.sample(s);
		out.store(at, merge == COPY ? v : out.load(at) + v);
	}
};

struct ActKernel {
	View out;
	HD void operator()(Cell s) const {
		float v = out.load(out.at(s));
		out.store(out.at(s), v / (1.0f + exp_f32(-v)));
	}
};

struct RmsKernel {
	View out, gamma;
	i64 channels;
	float root;  // sqrt(channels); 0 selects the pixel norm
	HD void operator()(Cell s) const {
		i64 at = out.at(s), stride = out.stride();
		float sum = 0;
		for (i64 c = 0; c < channels; ++c) {
			float v = out.load(at + c * stride);
			sum += v * v;
		}
		float norm = root > 0.0f ? fmaxf(sqrtf(sum), 1e-12f) : sqrtf(sum / float(channels) + 1e-8f);
		for (i64 c = 0; c < channels; ++c) {
			float unit = out.load(at + c * stride) / norm;
			out.store(at + c * stride, root > 0.0f ? unit * (root * gamma.load(c)) : unit);
		}
	}
};

struct PlaneKernel {
	View in;
	double* sums;
	i64 planes;
	HD void operator()(i64 i) const {
		double sum = 0, square = 0;
		for (i64 k = 0, area = in.rows * in.width; k < area; ++k) {
			double v = in.load(i * area + k);
			sum += v;
			square += v * v;
		}
		sums[i] = sum;
		sums[planes + i] = square;
	}
};

struct Groups {
	double* stats;  // mean and variance per group, then the plane sums
	i64 count, width;
};

struct FoldKernel : Groups {
	i64 planes, frames, area;
	HD void operator()(i64 i) const {
		const double* sums = stats + 2 * count + i * width * frames;
		double sum = 0, square = 0;
		for (i64 n = 0; n < width * frames; ++n) {
			sum += sums[n];
			square += sums[planes + n];
		}
		double samples = double(width * frames * area), mean = sum / samples;
		stats[i] = mean;
		stats[count + i] = fmax(square / samples - mean * mean, 0.0);
	}
};

struct GroupKernel : Groups {
	View in, out;
	Filter affine;  // gamma at taps, beta at bias
	View latent;
	Filter scale, shift;
	i64 lone, ratio;
	int conditioned;
	HD void operator()(Cell s) const {
		i64 group = s.c / width;
		double v = in.load(in.at(s));
		float unit = float((v - stats[group]) / sqrt(stats[count + group] + 1e-6));
		float y = unit * affine.weights.load(affine.taps + s.c) + affine.weights.load(affine.bias + s.c);
		if (conditioned) {
			i64 t = s.t < lone ? s.t : lone + (s.t - lone) / ratio;
			i64 at = latent.at({0, t, s.r * latent.rows / in.rows, s.x * latent.width / in.width});
			y = y * scale.point(s.c, latent, at) + shift.point(s.c, latent, at);
		}
		out.store(out.at(s), y);
	}
};

struct PointKernel : Filter {  // 1x1x1 projection of the window at `from`; from.c is an output channel
	View in, out;
	Cell from, to;
	HD void operator()(Cell s) const {
		out.store(out.at({to.c + s.c, to.t + s.t, to.r + s.r, to.x + s.x}),
						point(from.c + s.c, in, in.at({0, from.t + s.t, from.r + s.r, from.x + s.x})));
	}
};

struct ProductKernel {  // out[i][j] = scale * sum over n of a[i][n] * b[j][n]
	float *a, *b, *out;
	i64 a_row, a_step, b_row, b_step, out_row, cols, length;
	float scale;
	HD void operator()(i64 at) const {
		i64 i = at / cols, j = at % cols;
		float sum = 0;
		for (i64 n = 0; n < length; ++n) sum += a[i * a_row + n * a_step] * b[j * b_row + n * b_step];
		out[i * out_row + j] = sum * scale;
	}
};

struct SoftmaxKernel {
	float* scores;
	i64 stride, visible;
	HD void operator()(i64 i) const {
		float *row = scores + i * stride, peak = row[0], sum = 0;
		for (i64 n = 1; n < visible; ++n) peak = fmaxf(peak, row[n]);
		for (i64 n = 0; n < visible; ++n) sum += row[n] = exp_f32(row[n] - peak);
		for (i64 n = 0; n < visible; ++n) row[n] /= sum;
	}
};

}
