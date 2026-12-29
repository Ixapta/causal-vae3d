// Deterministic CPU reference. Build with -ffp-contract=off.
#include <cstdlib>
#include <new>
#include <thread>

#include "../include/vae3d_wavefront.hpp"

namespace ixi {

// Without Computes, the MODEL backend: real schedule and tracking, no memory or work.
template <bool Computes>
struct HostExec {
	static constexpr bool kComputes = Computes;
	i64 threads;
	explicit HostExec(const Geometry& g) : threads(g.threads) {}
	void* allocate(bool, i64 bytes) const {
		void* data = Computes ? std::malloc(size_t(bytes)) : nullptr;
		if (Computes && !data) throw std::bad_alloc();
		return data;
	}
	void release(bool, void* data) const { std::free(data); }
	void copy(void* to, const void* from, i64 bytes, i64 rows = 1, i64 to_pitch = 0, i64 from_pitch = 0) const {
		for (i64 i = 0; i < rows; ++i) memcpy((char*)to + i * to_pitch, (const char*)from + i * from_pitch, size_t(bytes));
	}
	template <class Kernel>
	void run(i64 count, Kernel kernel) const {
		auto share = [&](i64 begin, i64 end) {
			for (i64 i = begin; i < end; ++i) kernel(i);
		};
		i64 workers = min(threads, count / 256 + 1);
		vector<std::jthread> pool;
		for (i64 w = 1; w < workers; ++w) pool.emplace_back(share, count * w / workers, count * (w + 1) / workers);
		share(0, count / workers);
	}
};

Factory *const host_engine = make_engine<HostExec<true>>, *const model_engine = make_engine<HostExec<false>>;

}
