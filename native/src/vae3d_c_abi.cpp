// C ABI: argument checks, dispatch, and the exception barrier.
#include <new>

#include "../include/vae3d_wavefront.hpp"

using namespace ixi;

struct ixapta_vae3d_handle {
	Program program;
	int32_t backend;
	EnginePtr engine;
};

static int32_t guarded(auto body) noexcept {
	try {
		body();
		return IXAPTA_OK;
	} catch (int32_t status) {
		return status;
	} catch (const std::bad_alloc&) {
		return IXAPTA_OUT_OF_MEMORY;
	} catch (...) {
		return IXAPTA_INTERNAL;
	}
}

static void given(bool ok) { require(ok, IXAPTA_NULL_POINTER); }

static void sized(const auto* value) {
	given(value);
	require(value->size == sizeof *value, IXAPTA_STRUCT_SIZE);
}

using Handle = ixapta_vae3d_handle;
static EngineBase& ready(Handle* handle) {
	given(handle);
	require(handle->engine && !handle->engine->failed, IXAPTA_STATE);
	return *handle->engine;
}

#ifndef IXAPTA_WITH_CUDA
Factory *const ixi::cuda_engine = nullptr;
bool ixi::cuda_available() { return false; }
#endif

int32_t ixapta_vae3d_abi_version(void) { return IXAPTA_VAE3D_ABI_VERSION; }

int32_t ixapta_vae3d_struct_size(int32_t which) {
	constexpr size_t sizes[] = {sizeof(Op), sizeof(ixapta_vae3d_program), sizeof(Geometry), sizeof(ixapta_vae3d_chunk),
			sizeof(ixapta_vae3d_memory)};
	return size_t(which) < 5 ? int32_t(sizes[which]) : 0;
}

int32_t ixapta_vae3d_create(const ixapta_vae3d_program* program, int32_t backend, Handle** out) {
	return guarded([&] {
		given(program && out);
		*out = nullptr;
		require(program->version == IXAPTA_VAE3D_ABI_VERSION, IXAPTA_ABI_VERSION);
		sized(program);
		given(program->ops);
		within(IXAPTA_PROGRAM, {{program->op_count, 1, 1 << 14}});
		within(IXAPTA_BACKEND_UNAVAILABLE, {{backend, 0, IXAPTA_MODEL}, {backend == IXAPTA_CUDA, 0, cuda_available()}});
		Program copy{*program, {program->ops, program->ops + program->op_count}};
		uint64_t count = copy.validate();
		given(backend == IXAPTA_MODEL || program->weights || !count);
		require(backend == IXAPTA_MODEL || program->weight_count == count, IXAPTA_BUFFER_SIZE);
		copy.weight_count = count;
		*out = new Handle{std::move(copy), backend, nullptr};
	});
}

int32_t ixapta_vae3d_plan(Handle* handle, const Geometry* geometry) {
	return guarded([&] {
		given(handle);
		sized(geometry);
		handle->engine.reset();
		Factory* const make[] = {host_engine, cuda_engine, model_engine};
		handle->engine = make[handle->backend](handle->program, *geometry);
	});
}

int32_t ixapta_vae3d_decode_chunk(Handle* handle, const ixapta_vae3d_chunk* chunk) {
	return guarded([&] {
		EngineBase& engine = ready(handle);
		sized(chunk);
		given(chunk->latent && chunk->output);
		engine.decode(*chunk);
	});
}

int32_t ixapta_vae3d_ring_export(Handle* handle, int32_t op, float* frames, uint64_t capacity, int32_t* length) {
	return guarded([&] {
		given(frames && length);
		*length = ready(handle).export_ring(op, frames, capacity);
	});
}

int32_t ixapta_vae3d_memory_query(Handle* handle, ixapta_vae3d_memory* memory) {
	return guarded([&] {
		const Tracker& tracker = ready(handle).tracker;
		sized(memory);
		memory->backend = handle->backend;
		std::copy(tracker.peak, tracker.peak + IXAPTA_CATEGORIES, memory->bytes);
	});
}

int32_t ixapta_vae3d_destroy(Handle* handle) {
	return guarded([&] { delete handle; });
}
