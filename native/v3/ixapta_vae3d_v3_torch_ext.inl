// torch bindings: each fills out, the rows from y0 on, on the current stream
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace {
using Ten = const at::Tensor&;
using Opt = const std::optional<at::Tensor>&;

template <typename P = float>
P* ptr(Opt t, int64_t n, at::ScalarType type = at::kFloat) {
	if (!t) return nullptr;
	TORCH_CHECK(t->is_cuda() && t->is_contiguous() && t->scalar_type() == type && t->numel() == n,
		"need ", n, " contiguous CUDA ", type, ", got ", t->toString(), t->sizes());
	return static_cast<P*>(t->data_ptr());
}

struct Op : Strip {
	Op(Ten x, Ten out, int folds = 1, int y0 = 0) : C(out.size(-1)), type(x.scalar_type()) {
		TORCH_CHECK(type == at::kBFloat16 || type == at::kFloat, "unsupported ", type);
		TORCH_CHECK(x.dim() == 4 && out.dim() == 4 && x.size(3) == int64_t(folds) * C, "bad shapes ", x.sizes(), out.sizes());
		Strip::operator=({int(x.size(0)), int(x.size(1)), int(x.size(2)), int(out.size(1)), int(out.size(2)), y0, 0});
		in = ptr<void>(x, x.numel(), type);
	}
	void* frames(Opt t, int n) const { return ptr<void>(t, int64_t(n) * H_out * W_out * C, type); }
	void operator=(int status) const { TORCH_CHECK(status == IXAPTA_V3_OK, "IxiV3Status ", status); }

	int C;
	at::ScalarType type;
	void* in;
	int dtype = type == at::kFloat ? IXAPTA_V3_FP32 : IXAPTA_V3_BF16;
	cudaStream_t q = c10::cuda::getCurrentCUDAStream();
};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
	m.def("ixapta_pack", [](int mode, Ten y, Opt bias, Opt res, Opt x_out, Opt gamma, Opt ring, Ten out, int y0) {
		Op o(y, out, 1, y0);
		o = ixapta_v3_pack_launch(o.dtype, mode, o.C, o.in, ptr(bias, o.C), ptr<void>(res, y.numel(), o.type),
			o.frames(x_out, o.T), ptr(gamma, o.C), o.frames(ring, 2), o.frames(out, o.T + (ring ? 2 : 0)), o, o.q);
	});
	m.def("ixapta_unshuffle2x2_pack", [](Ten f, Ten bias, Ten x_out, Ten gamma, Ten ring, Ten out, int y0) {
		Op o(f, out, 4, y0);
		o = ixapta_v3_unshuffle2x2_pack_launch(o.dtype, o.C, o.in, ptr(bias, o.C), o.frames(x_out, o.T), ptr(gamma, o.C),
			o.frames(ring, 2), o.frames(out, o.T + 2), o, o.q);
	});
	m.def("ixapta_unshuffle2x2_bias_only", [](Ten f, Ten bias, Ten out, int y0) {
		Op o(f, out, 4, y0);
		o = ixapta_v3_unshuffle2x2_bias_launch(o.dtype, o.C, o.in, ptr(bias, o.C), o.frames(out, o.T), o, o.q);
	});
	m.def("fused_time_unshuffle_bias", [](Ten x, Ten bias, Ten out) {
		Op o(x, out, 2);
		o = ixapta_v3_time_unshuffle_bias_launch(o.dtype, o.C, o.in, ptr(bias, 2 * o.C), o.frames(out, 2 * o.T), o, o.q);
	});
	m.def("causal_pack_crop", [](Ten x, Ten ring, Ten out, int y0) {
		Op o(x, out, 1, y0);
		o = ixapta_v3_causal_pack_crop_launch(o.dtype, o.C, o.in, o.frames(ring, 2), o.frames(out, o.T + 2), o, o.q);
	});
	// Writes the out_h x out_w window at (y0, x0) of src to (dst_t0, dst_y0, dst_x0) of [3, T, H, W] or [1, 3, T, H, W].
	// Without a size, the window reaches to the end of out.
	m.def("clamp_bias_crop_scatter", [](Ten src, Ten bias, Ten out, int y0, int x0, int out_h, int out_w,
			int dst_t0, int dst_y0, int dst_x0) {
		TORCH_CHECK(out.dim() == 4 || (out.dim() == 5 && out.size(0) == 1), "bad out ", out.sizes());
		const at::Tensor dst = out.dim() == 5 ? out.squeeze(0) : out;
		TORCH_CHECK(src.dim() == 4 && src.size(3) == 3 && dst.dim() == 4 && dst.size(0) == 3,
			"bad shapes ", src.sizes(), out.sizes());
		const at::ScalarType type = src.scalar_type();
		TORCH_CHECK(type == at::kBFloat16 || type == at::kFloat, "unsupported ", type);
		const int dT = int(dst.size(1)), dH = int(dst.size(2)), dW = int(dst.size(3));
		const int sH = out_h > 0 ? out_h : dH - dst_y0, sW = out_w > 0 ? out_w : dW - dst_x0;
		const Strip s{int(src.size(0)), int(src.size(1)), int(src.size(2)), sH, sW, y0, x0};
		const IxiV3Target target{dT, dH, dW, dst_t0, dst_y0, dst_x0};
		const int status = ixapta_v3_clamp_bias_crop_scatter_launch(type == at::kFloat ? IXAPTA_V3_FP32 : IXAPTA_V3_BF16,
			ptr<void>(src, src.numel(), type), ptr(bias, 3), ptr<void>(dst, dst.numel(), type), s, target,
			c10::cuda::getCurrentCUDAStream());
		TORCH_CHECK(status == IXAPTA_V3_OK, "IxiV3Status ", status);
	}, py::arg("src"), py::arg("bias"), py::arg("out"), py::arg("y0") = 0, py::arg("x0") = 0, py::arg("out_h") = -1,
		py::arg("out_w") = -1, py::arg("dst_t0") = 0, py::arg("dst_y0") = 0, py::arg("dst_x0") = 0);
	m.def("groupnorm_pass1_stats", [](Ten x, Ten stats) {
		Op o(x, x);
		const int n = stats.numel() | 1;
		o = ixapta_v3_groupnorm_pass1_stats_launch(o.dtype, o.C, n / 2, o.in, ptr<double>(stats, n, at::kDouble), o, o.q);
	});
	m.def("groupnorm_pass2_apply_pack", [](Ten x, Ten stats, Ten gamma, Ten beta, float eps, bool silu, Opt ring, Ten out) {
		Op o(x, out);
		const int n = stats.numel() | 1;
		o = ixapta_v3_groupnorm_pass2_apply_pack_launch(o.dtype, o.C, n / 2, o.in, ptr<double>(stats, n, at::kDouble),
			ptr(gamma, o.C), ptr(beta, o.C), eps, silu, o.frames(ring, 2), o.frames(out, o.T + (ring ? 2 : 0)), o, o.q);
	});
}
