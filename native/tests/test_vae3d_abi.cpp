// C ABI rejections and one decode, on CUDA if given an argument.
#include <cstdio>
#include <vector>

#include "../include/ixapta_vae3d.h"

static int failures = 0;
#define EXPECT(call, want) \
	if (int got = call; got != want) ++failures, std::printf("%s is %d, not %s\n", #call, got, #want)
#define EDITED(call, base, edit, want) \
	{ auto edited = base; edited.edit; EXPECT(call(&edited), want); }

int main(int argc, char**) {
	int backend = argc > 1 ? IXAPTA_CUDA : IXAPTA_HOST_REFERENCE;
	ixapta_vae3d_op op{IXAPTA_CONV, 2, 3, 3, 3, 1, 1, IXAPTA_REPLICATE, IXAPTA_IDENTITY, 1};
	std::vector<float> weights(3 * (2 * 27 + 1), 0.5f), latent(2 * 4 * 4, 1.0f), output(3 * 4 * 4), ring(2 * 2 * 4 * 4);
	ixapta_vae3d_program program{sizeof program, IXAPTA_VAE3D_ABI_VERSION, &op, weights.data(), weights.size(), 1, 2,
			IXAPTA_CAUSAL_ZERO, IXAPTA_PAD_ZERO, IXAPTA_CHANNEL_RMS, IXAPTA_NO_ATTENTION, IXAPTA_KEEP_ALL, 1};
	ixapta_vae3d_geometry geometry{sizeof geometry, IXAPTA_FP32, 2, 4, 4, 1, 4, 1, 1, 0};
	ixapta_vae3d_chunk chunk{sizeof chunk, 0, 1, latent.data(), output.data(), latent.size(), output.size()};
	int32_t length = 0;
	ixapta_vae3d_handle* handle = nullptr;
	auto create = [&](const ixapta_vae3d_program* p) { return ixapta_vae3d_create(p, backend, &handle); };
	auto plan = [&](const ixapta_vae3d_geometry* g) { return ixapta_vae3d_plan(handle, g); };
	auto decode = [&](const ixapta_vae3d_chunk* c) { return ixapta_vae3d_decode_chunk(handle, c); };

	EDITED(create, program, version++, IXAPTA_ABI_VERSION);
	EDITED(create, program, size--, IXAPTA_STRUCT_SIZE);
	EDITED(create, program, weights = nullptr, IXAPTA_NULL_POINTER);
	EDITED(create, program, weight_count--, IXAPTA_BUFFER_SIZE);
	EDITED(create, program, latent_channels++, IXAPTA_PROGRAM);
	EXPECT(create(nullptr), IXAPTA_NULL_POINTER);
	EXPECT(ixapta_vae3d_create(&program, 7, &handle), IXAPTA_BACKEND_UNAVAILABLE);
	EXPECT(create(&program), IXAPTA_OK);
	EXPECT(decode(&chunk), IXAPTA_STATE);
	EDITED(plan, geometry, size++, IXAPTA_STRUCT_SIZE);
	EDITED(plan, geometry, band_rows = 0, IXAPTA_TILE_GEOMETRY);
	EDITED(plan, geometry, tile_width = 5, IXAPTA_TILE_GEOMETRY);
	EXPECT(plan(&geometry), IXAPTA_OK);
	EDITED(decode, chunk, output = nullptr, IXAPTA_NULL_POINTER);
	EDITED(decode, chunk, output_capacity--, IXAPTA_BUFFER_SIZE);
	EDITED(decode, chunk, index = 1, IXAPTA_CHUNK_ORDER);
	EDITED(decode, chunk, frames = 3, IXAPTA_CHUNK_EXTENT);
	EXPECT(decode(&chunk), IXAPTA_OK);
	EXPECT(output[5] == 0.5f + 18 * 0.5f, 1);  // bias, one real frame of 18 taps
	EXPECT(decode(&chunk), IXAPTA_CHUNK_ORDER);
	EXPECT(ixapta_vae3d_ring_export(handle, 0, ring.data(), ring.size() - 1, &length), IXAPTA_BUFFER_SIZE);
	EXPECT(ixapta_vae3d_ring_export(handle, 0, ring.data(), ring.size(), &length), IXAPTA_OK);
	EXPECT(length, 1);
	EXPECT(ixapta_vae3d_destroy(handle), IXAPTA_OK);
	return failures != 0;
}
