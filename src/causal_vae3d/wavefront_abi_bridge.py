"""ctypes bridge to the native wavefront engine, and its memory ledger."""

import ctypes
from collections.abc import Mapping, Sequence
from ctypes import byref, c_int32, c_int64, c_uint32, c_uint64, c_void_p, sizeof
from dataclasses import replace
from enum import IntEnum, StrEnum
from functools import cache
from math import prod
from pathlib import Path
from typing import NamedTuple

import numpy as np

from causal_vae3d.causal_decode_oracle import DecodeDType, DecodeResult, RingEntry, RingPhase, Weights
from causal_vae3d.decoder_profiles import (
    ChunkPhase, DecodeProgram, NormKind, Op, OpKind, kernel_shapes, trace_shapes,
)  # fmt: skip
from causal_vae3d.halo_geometry import Interval, Region, compute_halo_plan
from causal_vae3d.sota_bench_contract import Evidence, _call_peak

ABI_VERSION = 1
REDUCTION_TARGET = 8.0


class Backend(StrEnum):
    HOST_REFERENCE = "HOST_REFERENCE"
    CUDA = "CUDA"
    MODEL = "MODEL"


NativeStatus = IntEnum(
    "NativeStatus",
    "OK ABI_VERSION STRUCT_SIZE NULL_POINTER BUFFER_SIZE TILE_GEOMETRY CHUNK_ORDER CHUNK_EXTENT PROGRAM"
    " BACKEND_UNAVAILABLE OUT_OF_MEMORY STATE INTERNAL",
    start=0,
)


MemoryItem = StrEnum("MemoryItem", "LINE_BUFFERS RINGS BARRIERS WEIGHTS OUTPUT_STAGING PINNED_HOST")
Items = Mapping[MemoryItem, int]


class TileGeometry(NamedTuple):
    band_rows: int = 1
    tile_width: int = 16
    segment_stages: int = 4096
    threads: int = 1
    retain_bytes: int = 1 << 28


class MemoryLedger(NamedTuple):
    """Engine memory only; the caller's arrays are not counted."""

    items: Items
    geometry: TileGeometry
    untiled_bytes: int  # the full-volume baseline
    evidence: Evidence = Evidence.MODELED

    @property
    def reduction(self) -> float:
        return self.untiled_bytes / (sum(self.items.values()) - self.items[MemoryItem.PINNED_HOST])


class WavefrontOutcome(NamedTuple):
    """backend is the one that ran. Fields other than status are empty unless it is OK."""

    status: NativeStatus
    backend: Backend | None = None
    result: DecodeResult | None = None
    ring_history: tuple[tuple[RingEntry, ...], ...] = ()  # after each chunk
    items: Items | None = None


def _reach(program: DecodeProgram, ops: Sequence[Op]) -> int:
    """Input rows that ops read above an aligned output row, barriers aside."""
    kinds = {OpKind.TIME_EXPAND: OpKind.CONV}  # which the plan gives no spatial reach
    local = tuple(replace(op, kind=kinds.get(op.kind, op.kind)) for op in ops if op.kind is not OpKind.ATTENTION)
    row = 64 * prod(op.factor[1] for op in local if op.kind is OpKind.EXPAND)
    tile = Region(Interval(0, 1), Interval(row, row + 1), Interval(row, row + 1))
    pointwise = replace(program, ops=local, norm_kind=NormKind.PIXEL_RMS)
    return 64 - compute_halo_plan(pointwise, (1, 128, 128), tile).latent_region.y.lo


@cache
def halo_rows(program: DecodeProgram) -> tuple[int, ...]:
    """Per op, ixapta_vae3d_op.halo_rows."""
    rows, opened = [0] * len(program.ops), []
    for index, op in enumerate(program.ops):
        if op.kind in (OpKind.CONV, OpKind.TIME_EXPAND):
            rows[index] = _reach(program, (op,))
        if op.kind is OpKind.RESIDUAL_OPEN:
            opened.append(index)
        if op.kind is OpKind.RESIDUAL_CLOSE:
            first = opened.pop()
            rows[first] = _reach(program, program.ops[first + 1 : index])
    return tuple(rows)


def chunk_partition(program: DecodeProgram, frames: int) -> tuple[int, ...]:
    """One latent frame per chunk where that is exact, else the reference's chunks."""
    return (1,) * frames if program.streams_exactly else program.reference_partition(frames)


def plan_memory_ledger(
    program: DecodeProgram, extent: tuple[int, int, int], library_path: Path,
    dtype: DecodeDType = DecodeDType.BF16, geometry: TileGeometry | None = None,
) -> MemoryLedger:  # fmt: skip
    """Replay the engine's schedule and allocation tracking without allocating or computing.

    Without a geometry, return the least host-staged candidate reaching REDUCTION_TARGET, else the best.
    """
    latent = np.zeros((program.latent_channels, *extent), np.float32)
    weights = sum(prod(k) * k[-1] for op in program.ops for k in kernel_shapes(program, op).values())
    untiled = weights + _call_peak(program, extent, ChunkPhase.FIRST, stateful=False)
    width, budgets = min(128, trace_shapes(program, extent)[-1][3]), (1 << 31, 1 << 28)
    candidates = [TileGeometry(1, width, stages, 1, budget) for stages in (4096, 8, 2, 1) for budget in budgets]
    ledgers = []
    for candidate in [geometry] if geometry else candidates:
        outcome = decode_wavefront(program, latent, (), library_path, candidate, dtype, Backend.MODEL)
        if outcome.items is None:
            raise RuntimeError(f"planning failed: {outcome.status.name}")
        ledgers.append(MemoryLedger(outcome.items, candidate, untiled * (2 if dtype is DecodeDType.BF16 else 4)))
    return max(ledgers, key=lambda ledger: min(ledger.reduction, REDUCTION_TARGET))


def _struct(*fields: tuple[type, str]) -> type[ctypes.Structure]:
    pairs = [(name, kind) for kind, names in fields for name in names.split()]
    return type("_", (ctypes.Structure,), {"_fields_": pairs})


_TRAITS = "latent_channels temporal_padding spatial_padding norm_kind attention first_frame_rule norm_groups"
_OP, _PROGRAM, _GEOMETRY, _CHUNK, _MEMORY = STRUCTS = (
    _struct((c_int32, "kind c_in c_out kernel_t kernel_s factor_t factor_s layout shortcut halo_rows")),
    _struct((c_uint32, "size version"), (c_void_p, "ops weights"), (c_uint64, "count"), (c_int32, "ops_ " + _TRAITS)),
    _struct((c_uint32, "size"), (c_int32, "dtype t h w rows width stages threads"), (c_int64, "retain")),
    _struct((c_uint32, "size"), (c_int32, "index frames"), (c_void_p, "z out"), (c_uint64, "z_count capacity")),
    _struct((c_uint32, "size"), (c_int32, "backend"), (c_int64 * len(MemoryItem), "bytes")),
)


def abi_status(library: ctypes.CDLL) -> NativeStatus:
    if library.ixapta_vae3d_abi_version() != ABI_VERSION:
        return NativeStatus.ABI_VERSION
    sizes = [library.ixapta_vae3d_struct_size(index) for index in range(len(STRUCTS))]
    return NativeStatus.OK if sizes == [*map(sizeof, STRUCTS)] else NativeStatus.STRUCT_SIZE


def _code(value: StrEnum | int) -> int:
    return list(type(value)).index(value) if isinstance(value, StrEnum) else value


def _flat_weights(weights: Weights) -> np.ndarray:
    order = [f"{prefix}{name}" for prefix in ("", "scale_", "shift_", "qkv_", "proj_") for name in ("kernel", "bias")]
    arrays = [params[name].ravel() for params in weights for name in (*order, "gamma", "beta") if name in params]
    return np.concatenate([np.empty(0), *arrays]).astype(np.float32)


def decode_wavefront(
    program: DecodeProgram, latent: np.ndarray, weights: Weights, library_path: Path,
    geometry: TileGeometry = TileGeometry(), dtype: DecodeDType = DecodeDType.FP32,
    backend: Backend = Backend.HOST_REFERENCE,
) -> WavefrontOutcome:  # fmt: skip
    """Decode through the native ABI. Failures are typed statuses."""
    if not library_path.is_file():
        return WavefrontOutcome(NativeStatus.BACKEND_UNAVAILABLE)
    library = ctypes.CDLL(str(library_path))
    statuses, handle = [abi_status(library)], c_void_p()
    if statuses[-1] is not NativeStatus.OK:
        return WavefrontOutcome(statuses[-1])

    def call(name: str, *arguments: object) -> None:  # no-op after a failure
        if statuses[-1] is NativeStatus.OK:
            statuses.append(NativeStatus(getattr(library, f"ixapta_vae3d_{name}")(*arguments)))

    flat, extent = _flat_weights(weights), latent.shape[1:]
    ops = (_OP * len(program.ops))(*(
        (_code(op.kind), op.c_in, op.c_out, *op.kernel, *op.factor, _code(op.layout), _code(op.shortcut), halo)
        for op, halo in zip(program.ops, halo_rows(program), strict=True)
    ))  # fmt: skip
    traits = [_code(getattr(program, name)) for name in _TRAITS.split()]
    arrays = (ctypes.addressof(ops), flat.ctypes.data, flat.size, len(ops))
    header = _PROGRAM(sizeof(_PROGRAM), ABI_VERSION, *arrays, *traits)
    memory = _MEMORY(sizeof(_MEMORY))
    ring_shapes = [
        (index, (c, op.kernel[0] - 1, h, w))
        for index, (op, (c, _, h, w)) in enumerate(zip(program.ops, trace_shapes(program, extent), strict=False))
        if program.is_causal and op.kernel[0] > 1 and backend is not Backend.MODEL
    ]
    outputs, history, begin = [], [], 0
    call("create", byref(header), _code(backend), byref(handle))
    call("plan", handle, byref(_GEOMETRY(sizeof(_GEOMETRY), _code(dtype), *extent, *geometry)))
    for index, frames in enumerate(chunk_partition(program, extent[0])):
        piece = np.ascontiguousarray(latent[:, begin : begin + frames], dtype=np.float32)
        begin += frames
        phase = ChunkPhase.LATER if index else ChunkPhase.FIRST
        output = np.zeros(trace_shapes(program, (frames, *extent[1:]), phase)[-1], np.float32)
        arrays = (piece.ctypes.data, output.ctypes.data, piece.size, output.size)
        call("decode_chunk", handle, byref(_CHUNK(sizeof(_CHUNK), index, frames, *arrays)))
        outputs.append(output)
        rings = []
        for op_index, shape in ring_shapes:
            held, length = np.empty(shape, np.float32), c_int32()
            call("ring_export", handle, op_index, held.ctypes, c_uint64(held.size), byref(length))
            state = RingPhase.STREAMING if length.value else RingPhase.FIRST_FRAME_BYPASS
            rings.append(RingEntry(op_index, held, length.value, state))
        history.append(tuple(rings))
    call("memory_query", handle, byref(memory))
    library.ixapta_vae3d_destroy(handle)
    if statuses[-1] is not NativeStatus.OK:
        return WavefrontOutcome(statuses[-1])
    result = None if backend is Backend.MODEL else DecodeResult(np.concatenate(outputs, axis=1), dtype, history[-1])
    items = dict(zip(MemoryItem, memory.bytes, strict=True))
    return WavefrontOutcome(NativeStatus.OK, list(Backend)[memory.backend], result, tuple(history), items)
