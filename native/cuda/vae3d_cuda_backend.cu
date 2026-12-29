// CUDA backend: one stream; kernels read mapped pinned buffers. Tier-1 tests do not compile this file.
#include <cuda_runtime.h>

#include <new>

#include "../include/vae3d_wavefront.hpp"

namespace ixi {

constexpr int kBlock = 256;

template <class Kernel>
__global__ void launch(i64 count, Kernel kernel) {
	i64 i = i64(blockIdx.x) * kBlock + threadIdx.x;
	if (i < count) kernel(i);
}

inline void check(cudaError_t error) {
	if (error == cudaErrorMemoryAllocation) throw std::bad_alloc();
	require(error == cudaSuccess, IXAPTA_INTERNAL);
}

struct CudaExec {
	static constexpr bool kComputes = true;
	cudaStream_t stream = nullptr;
	explicit CudaExec(const Geometry&) { check(cudaStreamCreate(&stream)); }
	CudaExec(const CudaExec&) = delete;
	~CudaExec() { cudaStreamDestroy(stream); }
	void* allocate(bool pinned, i64 bytes) {
		void* data = nullptr;
		check(pinned ? cudaHostAlloc(&data, bytes, cudaHostAllocMapped) : cudaMalloc(&data, bytes));
		return data;
	}
	void release(bool pinned, void* data) {  // runs in destructors: never throws
		cudaStreamSynchronize(stream);
		pinned ? cudaFreeHost(data) : cudaFree(data);
	}
	void copy(void* to, const void* from, i64 bytes, i64 rows = 1, i64 to_pitch = 0, i64 from_pitch = 0) {
		check(cudaStreamSynchronize(stream));
		check(rows == 1 ? cudaMemcpy(to, from, bytes, cudaMemcpyDefault)  // no pitch limit
						: cudaMemcpy2D(to, to_pitch, from, from_pitch, bytes, rows, cudaMemcpyDefault));
	}
	template <class Kernel>
	void run(i64 count, Kernel kernel) {
		launch<Kernel><<<unsigned((count + kBlock - 1) / kBlock), kBlock, 0, stream>>>(count, kernel);
		check(cudaGetLastError());
	}
};

Factory *const cuda_engine = make_engine<CudaExec>;

bool cuda_available() {
	int devices = 0;
	return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

}
