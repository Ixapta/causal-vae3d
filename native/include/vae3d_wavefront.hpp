// Plan, cache_x rings and wavefront schedule. A stage is an op that owns an input buffer; the ops after it run
// in place on its output rows. Stages stream through line buffers, but a segment's first retains all its input.
#pragma once

#include <algorithm>
#include <memory>
#include <vector>

#include "../cuda/vae3d_kernels.cuh"

namespace ixi {

using std::max, std::min, std::vector;
using Op = ixapta_vae3d_op;
using Geometry = ixapta_vae3d_geometry;

struct Bound { i64 value, low, high; };

inline void require(bool ok, int status) {
	if (!ok) throw status;
}
inline void within(int status, std::initializer_list<Bound> bounds) {
	for (const Bound& b : bounds) require(b.value >= b.low && b.value <= b.high, status);
}

struct Program : ixapta_vae3d_program {
	vector<Op> list;
	bool barrier(Op op) const {
		return op.kind == IXAPTA_ATTENTION || (op.kind == IXAPTA_NORM && norm_kind >= IXAPTA_GROUP);
	}
	bool stage(Op op) const {
		return op.kind == IXAPTA_CONV || op.kind == IXAPTA_EXPAND || op.kind == IXAPTA_TIME_EXPAND || barrier(op);
	}
	bool causal() const { return temporal_padding <= IXAPTA_CAUSAL_REPLICATE; }
	i64 params(Op op) const {
		i64 in = op.c_in, taps = op.kernel_t * op.kernel_s * op.kernel_s;
		if (op.kind == IXAPTA_CONV || op.kind == IXAPTA_TIME_EXPAND) return op.c_out * op.factor_t * (in * taps + 1);
		if (op.kind == IXAPTA_ATTENTION) return 4 * in * (in + 1);
		if (op.kind == IXAPTA_CLOSE && op.shortcut == IXAPTA_PROJECT) return op.c_out * (in + 1);
		if (barrier(op)) return 2 * in * (norm_kind == IXAPTA_GROUP ? 1 : latent_channels + 2);
		return op.kind == IXAPTA_NORM && norm_kind == IXAPTA_CHANNEL_RMS ? in : 0;
	}
	i64 validate() const {  // returns the weight count
		constexpr i64 kWide = 1 << 14;
		within(IXAPTA_PROGRAM, {{latent_channels, 1, kWide}, {norm_groups, 1, kWide}});
		i64 width = latent_channels, total = 0;
		vector<i64> branches;
		for (Op op : list) {
			within(IXAPTA_PROGRAM, {{op.kind, 0, IXAPTA_CLOSE}, {op.c_in, 1, kWide}, {op.c_out, 1, kWide}, {op.kernel_t, 1, 3},
					{op.kernel_s, 1, 3}, {op.factor_t, 1, 8}, {op.factor_s, 1, 8}, {op.halo_rows, 0, kWide}});
			bool conv = op.kind == IXAPTA_CONV, time = op.kind == IXAPTA_TIME_EXPAND, close = op.kind == IXAPTA_CLOSE;
			bool project = close && op.shortcut == IXAPTA_PROJECT, gathers = op.kind == IXAPTA_EXPAND || (close && !project);
			i64 fs = op.factor_s, cells = op.factor_t * fs * fs;
			bool ok = conv || time ? op.halo_rows == op.kernel_s / 2 : op.kernel_t == 1;
			ok &= (cells == 1 || gathers || (time && cells <= 2)) && (conv || gathers || project || op.c_in == op.c_out);
			ok &= !barrier(op) || op.kind == IXAPTA_ATTENTION || op.c_in % norm_groups == 0;
			i64 whole = op.layout == IXAPTA_SHUFFLE_REPEAT ? cells : op.c_out * cells;
			ok &= !gathers || op.layout == IXAPTA_INTERLEAVE || (op.layout ? whole : op.c_out) <= op.c_in;
			if (op.kind == IXAPTA_OPEN) branches.push_back(width);
			ok &= !close || (!branches.empty() && op.c_out == width);
			require(ok && op.c_in == (close ? branches.back() : width), IXAPTA_PROGRAM);
			if (close) branches.pop_back();
			width = op.c_out;
			total += params(op);
		}
		require(branches.empty() && stage(list[0]), IXAPTA_PROGRAM);
		return total;
	}
};

struct Tracker {  // requested bytes of every live buffer
	i64 live[IXAPTA_CATEGORIES]{}, peak[IXAPTA_CATEGORIES]{}, device = 0, device_peak = 0;
	void add(int item, i64 bytes) {
		live[item] += bytes;
		if (item == IXAPTA_PINNED_HOST) peak[item] = max(peak[item], live[item]);
		else device += bytes;
		if (device > device_peak) device_peak = device, std::copy(live, live + IXAPTA_PINNED_HOST, peak);
	}
};

struct EngineBase {
	Tracker tracker;
	bool failed = false;
	virtual ~EngineBase() = default;
	virtual void decode(const ixapta_vae3d_chunk& chunk) = 0;
	virtual int export_ring(int op, float* frames, uint64_t capacity) = 0;
};

template <class Exec>
class Engine final : public EngineBase {
	using Block = std::shared_ptr<void>;
	struct Shape { i64 c, t, h, w; };
	struct Stage {
		size_t op;
		int seg;
		i64 scale, band, done, retired, length;  // rows emitted, rows moved to the ring, its real frames
		View in, ring;
	};
	struct Buffer { int item; i64 bytes; int from, to; void** slot; Block block; };
	Program p;
	Geometry g;
	Exec exec;
	int format;
	i64 element;
	bool streamed;  // weights are uploaded per segment
	vector<Stage> stages;
	vector<size_t> owner, partner;  // stage of each op; OPEN of each CLOSE
	vector<View> weights, skips;
	vector<Shape> shapes;
	vector<Block> fixed;
	vector<Buffer> buffers;
	View output{};
	void *stats = nullptr, *attention = nullptr;
	i64 keyed_frame = -1, next_frame = 0;
	int next_chunk = 0;
	Block claim(int item, i64 bytes) {
		bool pinned = item == IXAPTA_PINNED_HOST;
		void* data = exec.allocate(pinned, bytes);
		tracker.add(item, bytes);
		return {data, [=, this](void* old) { exec.release(pinned, old), tracker.add(item, -bytes); }};
	}
	void* keep(int item, i64 bytes) { return fixed.emplace_back(claim(item, bytes)).get(); }
	void transfer(void* data, i64 count, const float* in, float* out = nullptr) {  // uploads `in` or fills `out`
		vector<char> staging(count * element);
		View view{staging.data(), format, 1, 1, count};
		if (out) exec.copy(view.data, data, count * element);
		for (i64 i = 0; i < count; ++i) out ? void(out[i] = view.load(i)) : view.store(i, in[i]);
		if (in && count) exec.copy(data, view.data, count * element);
	}
	void upload_weights(int seg) {  // all when negative
		const float* from = p.weights;
		for (size_t i = 0; i < owner.size(); from += p.params(p.list[i++]))
			if (seg < 0 || stages[owner[i]].seg == seg) transfer(weights[i].data, p.params(p.list[i]), from);
	}
	template <class Kernel>
	void each(Grid grid, Kernel kernel) { exec.run(grid.size(), Each<Kernel>{grid, kernel}); }
	void hold(int item, i64 bytes, int from, int to, void** slot) {
		if (bytes) buffers.push_back({item, bytes, from, to, slot, nullptr});
	}
	// A window of rows, or a full volume: host-staged when over budget.
	void hold(View& view, bool window, Shape s, i64 rows, int from, int to) {
		view = {nullptr, format, s.t, window ? min(rows, s.h) : s.h, s.w};
		i64 bytes = s.c * view.stride() * element;
		int retained = bytes <= g.retain_bytes ? IXAPTA_BARRIERS : IXAPTA_PINNED_HOST;
		hold(window ? IXAPTA_LINE_BUFFERS : retained, bytes, from, to, &view.data);
	}
	i64 drop(i64 factor, i64 frames) const {  // leading frames an expansion removes
		bool odd = p.first_frame_rule == IXAPTA_ODD_LENGTH_DROP && frames % 2 == 1;
		return odd || (p.first_frame_rule == IXAPTA_DROP_LEADING && next_chunk == 0) ? factor - 1 : 0;
	}
	Shape expanded(Op op, Shape s) const {
		return {op.c_out, s.t * op.factor_t - drop(op.factor_t, s.t), s.h * op.factor_s, s.w * op.factor_s};
	}
	void trace(i64 frames) {
		shapes = {{p.latent_channels, frames, g.height, g.width}};
		for (Op op : p.list) shapes.push_back(op.kind == IXAPTA_CLOSE ? shapes.back() : expanded(op, shapes.back()));
	}
	i64 window(Shape in) const { return p.attention == IXAPTA_VOLUME_ATTENTION ? in.t : 1; }
	void plan_chunk() {
		int last = stages.back().seg;
		buffers.clear();
		for (size_t i = 0; i < stages.size(); ++i) {
			Stage& s = stages[i];
			Op op = p.list[s.op];
			Shape in = shapes[s.op];
			bool head = i == 0 || stages[i - 1].seg != s.seg;
			s.band = min(head ? g.band_rows : stages[i - 1].band * stages[i - 1].scale, in.h);
			s.done = s.retired = 0;
			if (i == 0) hold(s.in, true, in, in.h, 0, last);  // also conditions norms
			else hold(s.in, !head, in, s.band + 2 * op.halo_rows, s.seg - head, s.seg);
			i64 tokens = window(in) * in.h * in.w, batch = min<i64>(g.tile_width, in.w);
			if (op.kind == IXAPTA_NORM)
				hold(IXAPTA_BARRIERS, 16 * (p.norm_groups + in.c * in.t), s.seg, s.seg, &stats);
			if (op.kind == IXAPTA_ATTENTION)
				hold(IXAPTA_BARRIERS, 4 * (2 * in.c * tokens + batch * (tokens + 2 * in.c)), s.seg, s.seg, &attention);
		}
		for (size_t i = 0; i < owner.size(); ++i) {
			Op op = p.list[i];
			int seg = stages[owner[i]].seg;
			if (streamed) hold(IXAPTA_WEIGHTS, p.params(op) * element, seg, seg, &weights[i].data);
			if (op.kind != IXAPTA_CLOSE) continue;
			Shape in = shapes[partner[i]], out = shapes[i], want = expanded(op, in);
			require(want.t == out.t && want.h == out.h && want.w == out.w, IXAPTA_PROGRAM);
			const Stage& open = stages[owner[partner[i]]];
			hold(skips[partner[i]], open.seg == seg, in, open.band * open.scale + p.list[partner[i]].halo_rows,
					 open.seg, seg);
		}
		Shape out = shapes.back();
		output = {nullptr, format == BF16 ? BF16_AS_F32 : F32, out.t, stages.back().band * stages.back().scale, out.w};
		hold(IXAPTA_OUTPUT_STAGING, 4 * out.c * output.stride(), last, last, &output.data);
	}
	Filter filter(size_t op, i64 offset, i64 c_in, i64 c_out, i64 kt = 1, i64 ks = 1) const {
		return {weights[op], offset, offset + c_in * c_out * kt * ks * ks, c_in, kt, ks};
	}
	Gather gather(Op op, View in) const {
		return {in, op.layout, op.factor_t, op.factor_s, op.c_in, op.c_out, drop(op.factor_t, in.frames)};
	}
	Joined joined(const Stage& s) const {
		Op op = p.list[s.op];
		Shape in = shapes[s.op];
		i64 bypass = op.kind == IXAPTA_TIME_EXPAND ? drop(op.factor_t, in.t) : 0;
		i64 slots = p.causal() ? op.kernel_t - 1 : op.kernel_t / 2;
		return {s.in, s.ring, slots, in.t - bypass, bypass, in.h, s.length > 0,
				p.temporal_padding, p.spatial_padding};
	}
	void attend(const Stage& s, Grid grid, View out) {
		Shape in = shapes[s.op];
		i64 c = in.c, span = window(in), plane = in.h * in.w, tokens = span * plane, n = grid.cols;
		Filter qkv = filter(s.op, 0, c, 3 * c), proj = filter(s.op, 3 * c * (c + 1), c, c);
		float *kv = (float*)attention, *q = kv + 2 * c * tokens, *mixed = q + n * c, *scores = mixed + n * c;
		float scale = pow(c, -0.5);
		Grid queries{c, 1, 0, 1, 0, n};
		for (i64 t = 0; t < in.t; ++t) {
			i64 base = t / span * span;
			if (keyed_frame != base)
				each({2 * c, span, 0, in.h, 0, in.w}, PointKernel{qkv, s.in, {kv, F32, span, in.h, in.w}, {c, base, 0, 0}, {}});
			keyed_frame = base;
			i64 visible = (t - base + 1) * plane;
			for (i64 r = grid.row; r < grid.row + grid.rows; ++r) {
				Cell here{0, t, r, grid.col};
				each(queries, PointKernel{qkv, s.in, {q, F32, 1, 1, n}, here, {}});
				exec.run(n * visible, ProductKernel{q, kv, scores, 1, n, 1, tokens, tokens, visible, c, scale});
				exec.run(n, SoftmaxKernel{scores, tokens, visible});
				exec.run(c * n, ProductKernel{kv + c * tokens, scores, mixed, tokens, 1, tokens, 1, n, n, visible, 1.0f});
				each(queries, PointKernel{proj, {mixed, F32, 1, 1, n}, out, {}, here});
			}
		}
	}
	void normalize(const Stage& s, Grid grid, View out) {
		Shape in = shapes[s.op], z = shapes[0];
		bool conditioned = p.norm_kind == IXAPTA_GROUP_CONDITIONED;
		i64 c = in.c, planes = c * in.t, lone = drop(2, in.t);
		Groups groups{(double*)stats, p.norm_groups, c / p.norm_groups};
		if (grid.row == 0 && grid.col == 0) {
			exec.run(planes, PlaneKernel{s.in, groups.stats + 2 * groups.count, planes});
			exec.run(groups.count, FoldKernel{groups, planes, in.t, in.h * in.w});
		}
		each(grid, GroupKernel{groups, s.in, out, filter(s.op, conditioned ? 2 * c * (z.c + 1) : 0, 1, c), stages[0].in,
				filter(s.op, 0, z.c, c), filter(s.op, c * (z.c + 1), z.c, c), lone,
				max<i64>((in.t - lone) / max<i64>(z.t - lone, 1), 1), conditioned});
	}
	void produce(const Stage& s, Grid grid, View out) {
		Op op = p.list[s.op];
		if (op.kind == IXAPTA_ATTENTION) return attend(s, grid, out);
		if (op.kind == IXAPTA_NORM) return normalize(s, grid, out);
		if (op.kind == IXAPTA_EXPAND) return each(grid, GatherKernel{gather(op, s.in), {}, COPY, out});
		Filter taps = filter(s.op, 0, op.c_in, op.c_out * op.factor_t, op.kernel_t, op.kernel_s);
		each(grid, ConvKernel{taps, joined(s), out, op.c_out, op.factor_t});
	}
	void in_place(size_t i, Grid grid, View out) {
		Op op = p.list[i];
		if (op.kind == IXAPTA_ACT) return each(grid, ActKernel{out});
		if (op.kind == IXAPTA_OPEN) return each(grid, GatherKernel{gather(op, out), {}, COPY, skips[i]});
		if (op.kind == IXAPTA_NORM) {
			grid.channels = 1;
			float root = p.norm_kind == IXAPTA_CHANNEL_RMS ? pow(op.c_in, 0.5) : 0;
			return each(grid, RmsKernel{out, weights[i], op.c_in, root});
		}
		const View& branch = skips[partner[i]];
		const Stage& open = stages[owner[partner[i]]];  // halo_rows must have kept these rows
		require(open.done * open.scale - branch.rows <= grid.row / op.factor_s, IXAPTA_PROGRAM);
		Merge merge = op.shortcut == IXAPTA_PROJECT ? ADD_PROJECTION : ADD;
		each(grid, GatherKernel{gather(op, branch), filter(i, 0, op.c_in, op.c_out), merge, out});
	}
	// Given input rows [0, available), emit each band they determine through the segment.
	void advance(size_t index, i64 available, float* sink) {
		Stage& s = stages[index];
		Shape in = shapes[s.op], out = shapes[s.op + 1];
		i64 halo = p.list[s.op].halo_rows, limit = available == in.h ? in.h : available - halo, line = 4 * out.w;
		bool last = index + 1 == stages.size();
		const View& target = last ? output : stages[index + 1].in;
		while (s.done < limit) {
			i64 row = s.done * s.scale, rows = min(s.band, limit - s.done);
			output.base = row;
			for (i64 x = 0; x < out.w; x += g.tile_width) {
				Grid tile{out.c, out.t, row, rows * s.scale, x, min<i64>(g.tile_width, out.w - x)};
				produce(s, tile, target);
				for (size_t i = s.op; ++i < owner.size() && owner[i] == index;) in_place(i, tile, target);
			}
			s.done += rows;
			i64 until = s.done == in.h ? in.h : s.done - halo;
			if (s.ring.data && joined(s).frames > 0 && until > s.retired) {
				each({in.c, 1, s.retired, until - s.retired, 0, in.w}, ShiftKernel{joined(s)});
				s.retired = until;
			}
			if (last)
				exec.copy(sink + row * out.w, output.data, rows * s.scale * line, out.c * out.t, out.h * line, output.rows * line);
			else if (stages[index + 1].seg == s.seg) advance(index + 1, s.done * s.scale, sink);
		}
	}

 public:
	Engine(const Program& program, const Geometry& geometry)
			: p(program), g(geometry), exec(g), format(g.dtype),
				element(format == BF16 ? 2 : 4), streamed(i64(p.weight_count) * element > g.retain_bytes) {
		constexpr i64 kLong = 1 << 12;
		within(IXAPTA_TILE_GEOMETRY, {{g.frames, 1, p.temporal_padding == IXAPTA_SINGLE_FRAME ? 1 : kLong},
				{g.height, 1, kLong}, {g.width, 1, kLong}, {g.segment_stages, 1, kLong}, {g.threads, 1, 256},
				{g.dtype, 0, IXAPTA_BF16}, {g.band_rows, 1, g.height}, {g.retain_bytes, 0, INT64_MAX}});
		trace(g.frames);
		within(IXAPTA_TILE_GEOMETRY, {{g.tile_width, 1, shapes.back().w}});
		size_t n = p.list.size();
		weights.resize(n), skips.resize(n), partner.resize(n);
		vector<size_t> open;
		int seg = -1, count = 0;
		for (size_t i = 0; i < n; ++i) {
			Op op = p.list[i];
			if (p.stage(op)) {
				if (seg < 0 || p.barrier(op) || count == g.segment_stages) ++seg, count = 0;
				++count;
				stages.push_back({i, seg, op.kind == IXAPTA_EXPAND ? op.factor_s : 1, 0, 0, 0, 0, {}, {}});
			}
			owner.push_back(stages.size() - 1);
			if (op.kind == IXAPTA_OPEN) open.push_back(i);
			if (op.kind == IXAPTA_CLOSE) partner[i] = open.back(), open.pop_back();
			weights[i].format = format;
			if (!streamed && p.params(op)) weights[i].data = keep(IXAPTA_WEIGHTS, p.params(op) * element);
			if (op.kernel_t == 1 || !p.causal()) continue;
			View& ring = stages.back().ring = {nullptr, format, op.kernel_t - 1, shapes[i].h, shapes[i].w};
			i64 bytes = op.c_in * ring.stride() * element;
			ring.data = keep(IXAPTA_RINGS, bytes);
			if (Exec::kComputes) exec.copy(ring.data, vector<char>(bytes).data(), bytes);
		}
		if (Exec::kComputes && !streamed) upload_weights(-1);
	}
	void decode(const ixapta_vae3d_chunk& chunk) override {
		require(chunk.index == next_chunk && next_frame < g.frames, IXAPTA_CHUNK_ORDER);
		i64 frames = chunk.frames;
		within(IXAPTA_CHUNK_EXTENT, {{frames, 1, g.frames - next_frame}});
		trace(frames);
		Shape out = shapes.back();
		require(chunk.latent_count == uint64_t(frames * p.latent_channels * g.height * g.width), IXAPTA_BUFFER_SIZE);
		require(chunk.output_capacity >= uint64_t(out.c * out.t * out.h * out.w), IXAPTA_BUFFER_SIZE);
		failed = true;
		plan_chunk();
		for (size_t head = 0; head < stages.size(); ++head) {
			int seg = stages[head].seg;
			if (head && stages[head - 1].seg == seg) continue;
			for (Buffer& b : buffers)
				if (b.from == seg) b.block = claim(b.item, b.bytes), *b.slot = b.block.get();
			if (Exec::kComputes) {
				if (head == 0) transfer(stages[0].in.data, chunk.latent_count, chunk.latent);
				if (streamed) upload_weights(seg);
				keyed_frame = -1;
				advance(head, shapes[stages[head].op].h, chunk.output);
			}
			for (Buffer& b : buffers)
				if (b.to == seg) b.block.reset();
		}
		for (Stage& s : stages) s.length = min(s.ring.frames, s.length + joined(s).frames);
		next_frame += frames;
		++next_chunk;
		failed = false;
	}
	int export_ring(int op, float* frames, uint64_t capacity) override {
		require(size_t(op) < owner.size() && stages[owner[op]].ring.data, IXAPTA_PROGRAM);
		const Stage& s = stages[owner[op]];
		i64 count = p.list[s.op].c_in * s.ring.stride();
		require(capacity >= uint64_t(count), IXAPTA_BUFFER_SIZE);
		transfer(s.ring.data, count, nullptr, frames);
		return int(s.length);
	}
};

using EnginePtr = std::unique_ptr<EngineBase>;
using Factory = EnginePtr(const Program&, const Geometry&);
extern Factory *const host_engine, *const cuda_engine, *const model_engine;
template <class Exec>
EnginePtr make_engine(const Program& p, const Geometry& g) {
	return std::make_unique<Engine<Exec>>(p, g);
}
bool cuda_available();

}
