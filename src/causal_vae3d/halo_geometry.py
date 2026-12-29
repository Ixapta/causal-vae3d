"""Backward halo planning and tile-independent normalization statistics.

compute_halo_plan walks a program from an output tile back to the latent, tracking the exact
integer interval each op must read. GroupNorm and global attention have unbounded support:
they become BARRIER nodes, and a plan containing one never reports a finite halo.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from functools import reduce
from itertools import pairwise, product

import numpy as np

from causal_vae3d.decoder_profiles import (
    GROUP_NORMS,
    AttentionPlacement,
    ChunkPhase,
    DecodeProgram,
    NormScope,
    Op,
    OpKind,
    Shape,
    TemporalPadding,
    leading_drop,
    trace_shapes,
)


@dataclass(frozen=True)
class Interval:
    """Half-open integer interval [lo, hi)."""

    lo: int
    hi: int

    def __post_init__(self) -> None:
        if not 0 <= self.lo < self.hi:
            raise ValueError(f"interval must satisfy 0 <= lo < hi, got [{self.lo}, {self.hi})")

    def widen(self, before: int, after: int, extent: int) -> Interval:
        """Grow by a kernel reach, clipped at the true volume edges where padding applies."""
        return Interval(max(0, self.lo - before), min(extent, self.hi + after))

    def source(self, factor: int, drop: int = 0) -> Interval:
        """Source samples of an expansion by factor whose first drop outputs were removed."""
        return Interval((self.lo + drop) // factor, (self.hi - 1 + drop) // factor + 1)

    def hull(self, other: Interval) -> Interval:
        return Interval(min(self.lo, other.lo), max(self.hi, other.hi))


@dataclass(frozen=True)
class Region:
    t: Interval
    y: Interval
    x: Interval

    @property
    def axes(self) -> tuple[Interval, Interval, Interval]:
        return (self.t, self.y, self.x)

    @property
    def slices(self) -> tuple[slice, slice, slice, slice]:
        return (slice(None), *(slice(axis.lo, axis.hi) for axis in self.axes))

    def hull(self, other: Region) -> Region:
        return Region(*(a.hull(b) for a, b in zip(self.axes, other.axes, strict=True)))


class NodeKind(StrEnum):
    LOCAL = "LOCAL"
    BARRIER = "BARRIER"


@dataclass(frozen=True)
class HaloNode:
    """output is what later ops read; input is what this op's (apply) pass reads.

    scope is the region a BARRIER must see in full; None for LOCAL nodes.
    """

    op_index: int
    op_kind: OpKind
    output: Region
    input: Region
    scope: Region | None

    @property
    def node_kind(self) -> NodeKind:
        return NodeKind.BARRIER if self.scope else NodeKind.LOCAL


@dataclass(frozen=True)
class Halo:
    """(before, after) extra latent samples per axis beyond those that map onto the tile."""

    t: tuple[int, int]
    y: tuple[int, int]
    x: tuple[int, int]


@dataclass(frozen=True)
class HaloPlan:
    nodes: tuple[HaloNode, ...]
    latent_region: Region  # latent read by the apply path, given barrier results
    latent_halo: Halo | None  # None when a BARRIER makes every finite halo inexact

    @property
    def barriers(self) -> tuple[HaloNode, ...]:
        return tuple(node for node in self.nodes if node.scope)


@dataclass(frozen=True)
class _Step:
    program: DecodeProgram
    latent_frames: int
    index: int
    op: Op
    before: Shape


def _conv(step: _Step, out: Region) -> Region:
    kt, ks = (size - 1 for size in step.op.kernel)
    _, frames, height, width = step.before
    symmetric = step.program.temporal_padding is TemporalPadding.SYMMETRIC_REPLICATE
    past, future = (kt // 2, kt // 2) if symmetric else (kt, 0)
    y, x = out.y.widen(ks // 2, ks // 2, height), out.x.widen(ks // 2, ks // 2, width)
    return Region(out.t.widen(past, future, frames), y, x)


def _expand(step: _Step, out: Region) -> Region:
    ft, fs = step.op.factor
    drop = leading_drop(step.program, ft, step.before[1], ChunkPhase.FIRST)
    return Region(out.t.source(ft, drop), out.y.source(fs), out.x.source(fs))


def _time_expand(step: _Step, out: Region) -> Region:
    """Frame 0 bypasses the convolution, whose zero history starts at frame 1."""
    source = _expand(step, out)
    first = max(min(1, source.t.lo), source.t.lo - step.op.kernel[0] + 1)
    return replace(source, t=Interval(first, source.t.hi))


_READS = {OpKind.CONV: _conv, OpKind.EXPAND: _expand, OpKind.TIME_EXPAND: _time_expand}


def _chunk_frames(step: _Step, out: Interval) -> Interval:
    """Hull of the reference decode chunks that out touches, at this op's frame rate."""
    edges = [0]
    for count in step.program.reference_partition(step.latent_frames):
        phase = ChunkPhase.LATER if edges[-1] else ChunkPhase.FIRST
        edges.append(edges[-1] + trace_shapes(step.program, (count, 1, 1), phase)[step.index][1])
    return reduce(Interval.hull, [Interval(a, b) for a, b in pairwise(edges) if a < out.hi and out.lo < b])


def _barrier_scope(step: _Step, out: Region) -> Region | None:
    program, (_, frames, height, width) = step.program, step.before
    if step.op.kind is OpKind.ATTENTION:
        causal = program.attention is AttentionPlacement.MID_BLOCK_CAUSAL_VOLUME
        t = Interval(0, out.t.hi) if causal else out.t
    elif step.op.kind is OpKind.NORM and program.norm_kind in GROUP_NORMS:
        t = {
            NormScope.FRAME: out.t,
            NormScope.DECODE_CHUNK: _chunk_frames(step, out.t),
            NormScope.FULL_VOLUME: Interval(0, frames),
        }[program.norm_scope]
    else:
        return None
    return Region(t, Interval(0, height), Interval(0, width))


def _walk_back(
    program: DecodeProgram, latent: tuple[int, int, int], tile: Region
) -> tuple[Region, tuple[HaloNode, ...]]:
    shapes = trace_shapes(program, latent)
    wanted = tile
    branches: list[Region] = []
    nodes: list[HaloNode] = []
    for index in reversed(range(len(program.ops))):
        op = program.ops[index]
        step = _Step(program, latent[0], index, op, shapes[index])
        scope = source = _barrier_scope(step, wanted)
        if op.kind is not OpKind.ATTENTION:
            source = _READS[op.kind](step, wanted) if op.kind in _READS else wanted
        if op.kind is OpKind.RESIDUAL_CLOSE:
            # Factor is (1, 1) unless the shortcut expands; frame parity, so leading_drop, is kept.
            branches.append(_expand(step, wanted))
        if op.kind is OpKind.RESIDUAL_OPEN:
            source = wanted.hull(branches.pop())
        nodes.append(HaloNode(index, op.kind, wanted, source, scope))
        wanted = source
    return wanted, tuple(reversed(nodes))


def compute_halo_plan(program: DecodeProgram, latent_extent: tuple[int, int, int], tile: Region) -> HaloPlan:
    """Plan the exact reads for one output tile; latent_extent is (T, H, W)."""
    output = trace_shapes(program, latent_extent)[-1][1:]
    if any(axis.hi > size for axis, size in zip(tile.axes, output, strict=True)):
        raise ValueError(f"tile {tile} exceeds output extent {output}")
    region, nodes = _walk_back(program, latent_extent, tile)
    expansions = (op for op in program.ops if op.kind in {OpKind.EXPAND, OpKind.TIME_EXPAND})
    resampling = replace(program, ops=tuple(replace(op, kernel=(1, 1)) for op in expansions))
    core, _ = _walk_back(resampling, latent_extent, tile)
    pairs = zip(core.axes, region.axes, strict=True)
    halo = Halo(*((inner.lo - outer.lo, outer.hi - inner.hi) for inner, outer in pairs))
    return HaloPlan(nodes, region, None if any(n.scope for n in nodes) else halo)


LATTICE = 4  # spatial block edge, anchored at volume coordinate 0; temporal blocks are one frame


@dataclass(frozen=True)
class GroupStatistics:
    """mean and var have shape (groups, frames), with frames == 1 for multi-frame scopes."""

    mean: np.ndarray
    var: np.ndarray


class CanonicalStatistics:
    """Group statistics accumulated from tiles in any order, bit-identical for every partition.

    Samples are summed per lattice block in raster order, then blocks strictly sequentially.
    Tile edges must lie on lattice lines or the volume edge, so no block is ever split.
    """

    def __init__(self, shape: Shape, groups: int, scope: NormScope) -> None:
        channels, frames, height, width = shape
        self._shape, self._groups, self._scope = shape, groups, scope
        # NaN marks blocks no tile has covered yet.
        self._blocks = np.full((2, channels, frames, -(-height // LATTICE), -(-width // LATTICE)), np.nan)

    def add_tile(self, region: Region, values: np.ndarray) -> None:
        channels, frames, height, width = values.shape
        if values.shape != (self._shape[0], *(axis.hi - axis.lo for axis in region.axes)):
            raise ValueError(f"tile shape {values.shape} does not match {region}")
        for axis, size in ((region.y, self._shape[2]), (region.x, self._shape[3])):
            if axis.lo % LATTICE or (axis.hi % LATTICE and axis.hi != size):
                raise ValueError(f"tile edge of {axis} is not on a lattice line")
        padded = np.pad(values.astype(np.float64), ((0, 0), (0, 0), (0, -height % LATTICE), (0, -width % LATTICE)))
        cells = padded.reshape(channels, frames, padded.shape[2] // LATTICE, LATTICE, -1, LATTICE)
        total = np.zeros((2, channels, frames, cells.shape[2], cells.shape[4]))
        for i, j in product(range(LATTICE), repeat=2):
            cell = cells[:, :, :, i, :, j]
            total += np.stack([cell, cell * cell])
        rows, cols = (slice(axis.lo // LATTICE, -(-axis.hi // LATTICE)) for axis in (region.y, region.x))
        self._blocks[:, :, region.t.lo : region.t.hi, rows, cols] = total

    def finalize(self) -> GroupStatistics:
        if np.isnan(self._blocks).any():
            raise ValueError("statistics are NaN or were requested before the whole scope was seen")
        channels, frames, height, width = self._shape
        slots = frames if self._scope is NormScope.FRAME else 1
        grouped = self._blocks.reshape(2, self._groups, channels // self._groups, slots, -1)
        flat = np.moveaxis(grouped, 3, 2).reshape(2, self._groups, slots, -1)
        total, squares = np.cumsum(flat, axis=-1)[..., -1]  # cumsum cannot reorder, unlike sum
        count = channels // self._groups * (frames // slots) * height * width
        mean = total / count
        return GroupStatistics(mean, np.maximum(squares / count - mean * mean, 0.0))


def canonical_group_statistics(values: np.ndarray, groups: int, scope: NormScope) -> GroupStatistics:
    statistics = CanonicalStatistics(values.shape, groups, scope)
    statistics.add_tile(Region(*(Interval(0, size) for size in values.shape[1:])), values)
    return statistics.finalize()
