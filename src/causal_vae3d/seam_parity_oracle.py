"""Parity verdicts between a reference decode and a candidate, with seam localization.

Thresholds are deliberately not parameters. Incomparable inputs yield a REJECTED_* report.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum

import numpy as np

from causal_vae3d.causal_decode_oracle import DecodeDType, DecodeResult, RingEntry, to_bf16

L_INF_LIMIT = {DecodeDType.FP32: 1e-5, DecodeDType.BF16: 1e-3}
COSINE_FLOOR = 0.999999
SEAM_BAND = 2  # samples on each side of a seam plane


class ParityStatus(StrEnum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    REJECTED_DTYPE_MISMATCH = "REJECTED_DTYPE_MISMATCH"
    REJECTED_EMPTY = "REJECTED_EMPTY"
    REJECTED_SHAPE_MISMATCH = "REJECTED_SHAPE_MISMATCH"
    REJECTED_NON_FINITE = "REJECTED_NON_FINITE"
    REJECTED_NOT_BF16 = "REJECTED_NOT_BF16"  # tagged BF16 but holds unrepresentable values


class Exactness(StrEnum):
    BIT_EXACT = "BIT_EXACT"
    WITHIN_TOLERANCE = "WITHIN_TOLERANCE"
    NON_EXACT = "NON_EXACT"


class Axis(IntEnum):  # dimension of a (C, T, H, W) array
    T = 1
    Y = 2
    X = 3


@dataclass(frozen=True)
class Seam:
    """The plane between samples coordinate - 1 and coordinate of an output axis."""

    axis: Axis
    coordinate: int


@dataclass(frozen=True)
class ParityMetrics:
    l_inf: float
    cosine: float
    rings_equal: bool
    exactness: Exactness
    seam_band_l_inf: tuple[tuple[Seam, float], ...]
    interior_l_inf: float
    sharpest_seam: Seam | None  # largest mean error jump over all planes; None without error

    @property
    def seams_clean(self) -> bool:
        """No declared seam shows more error than the interior."""
        return all(error <= self.interior_l_inf for _, error in self.seam_band_l_inf)


@dataclass(frozen=True)
class ParityReport:
    status: ParityStatus
    metrics: ParityMetrics | None  # None exactly when the comparison was rejected


def _rejections(reference: DecodeResult, candidate: DecodeResult) -> tuple[ParityStatus, ...]:
    a, b = reference.values, candidate.values
    tagged_bf16 = [r.values for r in (reference, candidate) if r.dtype is DecodeDType.BF16]
    checks = {
        ParityStatus.REJECTED_DTYPE_MISMATCH: reference.dtype is not candidate.dtype
        or not a.dtype == b.dtype == np.float32,
        ParityStatus.REJECTED_EMPTY: 0 in (a.size, b.size),
        ParityStatus.REJECTED_SHAPE_MISMATCH: a.shape != b.shape or a.ndim != 4,
        ParityStatus.REJECTED_NON_FINITE: not (np.isfinite(a).all() and np.isfinite(b).all()),
        ParityStatus.REJECTED_NOT_BF16: any(not np.array_equal(to_bf16(v), v) for v in tagged_bf16),
    }
    return tuple(status for status, violated in checks.items() if violated)


def rings_equal(a: Sequence[RingEntry], b: Sequence[RingEntry]) -> bool:
    """Exact cache_x equality, including which ops own a ring, fill length and phase."""
    return len(a) == len(b) and all(
        (x.op_index, x.length, x.phase) == (y.op_index, y.length, y.phase)
        and np.array_equal(x.frames, y.frames)
        for x, y in zip(a, b, strict=True)
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    scale = float(np.sqrt(np.sum(x * x)) * np.sqrt(np.sum(y * y)))
    if scale == 0.0:
        return float(np.array_equal(x, y))
    return min(1.0, float(np.sum(x * y)) / scale)


def _sharpest_seam(error: np.ndarray) -> Seam | None:
    jumps = [
        (float(jump), Seam(axis, coordinate))
        for axis in Axis
        for coordinate, jump in enumerate(
            np.abs(np.diff(error, axis=axis)).mean(axis=tuple({0, 1, 2, 3} - {axis})), start=1
        )
    ]
    peak, seam = max(jumps, key=lambda item: item[0], default=(0.0, None))
    return seam if peak > 0.0 else None


def _band_errors(magnitude: np.ndarray, seams: Sequence[Seam]) -> tuple[list[float], float]:
    interior = np.full(magnitude.shape, 1, dtype=np.bool_)
    bands = []
    for seam in seams:
        if not 0 < seam.coordinate < magnitude.shape[seam.axis]:
            raise ValueError(f"{seam} is not an interior plane of output shape {magnitude.shape}")
        window = slice(max(0, seam.coordinate - SEAM_BAND), seam.coordinate + SEAM_BAND)
        band = (slice(None),) * seam.axis + (window,)
        bands.append(float(magnitude[band].max()))
        interior[band] = 0
    return bands, float(magnitude.max(where=interior, initial=0.0))


def evaluate_parity(
    reference: DecodeResult, candidate: DecodeResult, seams: Sequence[Seam] = ()
) -> ParityReport:
    """Judge candidate against reference; seams declares the candidate's tile and chunk planes."""
    rejections = _rejections(reference, candidate)
    if rejections:
        return ParityReport(rejections[0], None)
    error = candidate.values.astype(np.float64) - reference.values
    magnitude = np.abs(error)
    l_inf, cosine = float(magnitude.max()), _cosine(reference.values, candidate.values)
    same_rings = rings_equal(reference.rings, candidate.rings)
    close = l_inf <= L_INF_LIMIT[reference.dtype] and cosine >= COSINE_FLOOR
    identical = reference.values.tobytes() == candidate.values.tobytes()
    inexact = Exactness.WITHIN_TOLERANCE if close else Exactness.NON_EXACT
    exactness = Exactness.BIT_EXACT if identical else inexact
    bands, interior = _band_errors(magnitude, seams)
    banded = tuple(zip(seams, bands, strict=True))
    metrics = ParityMetrics(l_inf, cosine, same_rings, exactness, banded, interior, _sharpest_seam(error))
    return ParityReport(ParityStatus.PASSED if close and same_rings else ParityStatus.FAILED, metrics)
