"""PCPE: nested Cartesian collocation coordinates, with tile-wise access."""

from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.ndimage import map_coordinates


def axis_spacing(axis):
    diff = np.diff(axis)
    if len(diff) == 0 or diff[0] <= 0 or not np.allclose(diff, diff[0], rtol=2e-4, atol=1e-10):
        raise ValueError("Expected a uniform ascending Cartesian axis with at least two points.")
    return float((axis[-1] - axis[0]) / (len(axis) - 1))


@dataclass(frozen=True)
class PCPE:
    starts: tuple
    anchor_shape: tuple
    anchor_spacing: tuple
    periodic: bool
    factors: tuple

    @classmethod
    def from_axes(cls, axes, periodic=False, target_spacing=None):
        spacing = tuple(axis_spacing(a) for a in axes)
        if target_spacing is not None and not (math.isfinite(target_spacing) and target_spacing > 0):
            raise ValueError("Target spacing must be positive and finite.")
        factors = tuple(
            max(1, math.ceil(step / target_spacing - 1e-12)) if target_spacing else 1
            for step in spacing
        )
        return cls(tuple(float(a[0]) for a in axes), tuple(map(len, axes)), spacing, periodic, factors)

    @property
    def shape(self):
        return tuple(n*f if self.periodic else (n-1)*f+1 for n, f in zip(self.anchor_shape, self.factors))

    @property
    def spacing(self):
        return tuple(d/f for d, f in zip(self.anchor_spacing, self.factors))

    def tiles(self, tile_shape):
        ranges = [range(0, n, k) for n, k in zip(self.shape, tile_shape)]
        return (
            tuple(slice(i, min(i+k, n)) for i, k, n in zip(starts, tile_shape, self.shape))
            for starts in product(*ranges)
        )

    def random_tile(self, tile_shape, rng):
        starts = (k*int(rng.integers((n+k-1)//k)) for n,k in zip(self.shape,tile_shape))
        return tuple(slice(i,min(i+k,n)) for i,k,n in zip(starts,tile_shape,self.shape))

    def tile_axes(self, tile):
        return tuple(
            a + d*np.arange(s.start,s.stop,dtype=np.float64)
            for a,d,s in zip(self.starts,self.spacing,tile)
        )

    def anchor_mask(self, tile):
        indices = np.ix_(*(np.arange(s.start,s.stop) for s in tile))
        return np.logical_and.reduce(np.broadcast_arrays(*(i % f == 0 for i,f in zip(indices,self.factors))))

    def fluid_mask(self, tile, mask):
        if mask is None:
            return np.ones(tuple(s.stop-s.start for s in tile), dtype=bool)
        # Use the nearest source grid node for an exported binary geometry mask.
        indices = [np.floor(np.arange(s.start,s.stop)/f+0.5).astype(int) for s,f in zip(tile,self.factors)]
        indices = [i % n if self.periodic else np.minimum(i,n-1) for i,n in zip(indices,self.anchor_shape)]
        return mask[np.ix_(*indices)]


@dataclass(frozen=True)
class GradedPCPE:
    """Periodic 2D HIT collocation points refined to a measured local length."""

    base: PCPE
    refinement: np.ndarray
    local_length: np.ndarray
    target_spacing: np.ndarray
    patch_side = 2

    def __post_init__(self):
        counts = self.refinement.reshape(-1, 2).prod(axis=1)
        object.__setattr__(self, "_cell_ends", np.cumsum(counts, dtype=np.int64))

    @classmethod
    def from_initial_vorticity(cls, base, vorticity, ratio):
        vorticity = np.asarray(vorticity, dtype=np.float64)
        if (len(base.shape) != 2 or not base.periodic or vorticity.shape != base.anchor_shape
                or not np.isfinite(vorticity).all()):
            raise ValueError("Graded PCPE requires the complete vorticity snapshot of a periodic 2D grid.")
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("The local PCPE scale sampling ratio must be positive and finite.")

        # Common magnitude scaling cancels in the length estimate.
        magnitude = np.max(np.abs(vorticity))
        vorticity = vorticity / (magnitude if magnitude else 1)
        derivatives = [
            (np.roll(vorticity, -1, axis) - np.roll(vorticity, 1, axis)) / (2 * step)
            for axis, step in enumerate(base.anchor_spacing)
        ]
        amplitude_sq = vorticity ** 2
        gradient_sq = derivatives[0] ** 2 + derivatives[1] ** 2
        if base.factors != (1, 1):
            # Interpolate the squared fields from observed nodes. Evaluate gradients
            # at the observed resolution before interpolating onto the base PCPE grid.
            indices = np.meshgrid(
                *(np.arange(n, dtype=np.float64) / factor for n, factor in zip(base.shape, base.factors)),
                indexing="ij",
            )
            amplitude_sq, gradient_sq = (
                map_coordinates(a, indices, order=1, mode="grid-wrap")
                for a in (amplitude_sq, gradient_sq)
            )

        nx, ny = base.shape
        side = cls.patch_side
        rows, cols = np.arange(0, nx, side), np.arange(0, ny, side)
        patch_counts = np.outer(np.minimum(side, nx - rows), np.minimum(side, ny - cols))

        def rms(squared):
            sums = np.add.reduceat(np.add.reduceat(squared, rows, axis=0), cols, axis=1)
            return np.sqrt(sums / patch_counts)

        amplitude, gradient = rms(amplitude_sq), rms(gradient_sq)
        measured = (amplitude > 0) & (gradient > 0)
        with np.errstate(over="ignore", divide="ignore"):
            length = np.divide(amplitude, gradient, out=np.full_like(amplitude, np.inf), where=measured)
            target = ratio * length
            # Tolerance avoids an extra subdivision at floating-point integer ties.
            factors = np.maximum(1, np.ceil(np.asarray(base.spacing) / target[..., None] - 1e-12))
        total = np.sum(patch_counts * factors[..., 0] * factors[..., 1])
        if not np.isfinite(total) or total >= np.iinfo(np.int64).max:
            raise ValueError("The local PCPE candidate count exceeds the supported integer range. Increase --lambda.")
        factors = factors.astype(np.int64)
        refinement = np.repeat(np.repeat(factors, side, axis=0), side, axis=1)[:nx, :ny]
        refinement.setflags(write=False)
        return cls(base, refinement, length, target)

    @staticmethod
    def factor_label(factors):
        mx, my = factors
        return f"{mx}x" if mx == my else f"{mx}x{my}"

    def cells_by_factor(self):
        factors, counts = np.unique(self.refinement.reshape(-1, 2), return_counts=True, axis=0)
        return {tuple(map(int, pair)): int(count) for pair, count in zip(factors, counts)}

    def archive_arrays(self):
        return dict(refinement_factors=self.refinement, local_length=self.local_length,
                    target_spacing=self.target_spacing, patch_shape=(self.patch_side,) * 2,
                    starts=self.base.starts, spacing=self.base.spacing,
                    anchor_shape=self.base.anchor_shape, factors=self.base.factors,
                    minimum_spacing=self.minimum_spacing)

    @property
    def minimum_spacing(self):
        """Smallest realized spacing over the local grids and coordinate directions."""
        max_factors = self.refinement.max(axis=(0, 1))
        return float(np.min(np.asarray(self.base.spacing) / max_factors))

    @property
    def candidate_count(self):
        return int(self._cell_ends[-1])

    def decode(self, ids):
        """Map candidate IDs to coordinates and the containing cell's subdivisions."""
        cells = np.searchsorted(self._cell_ends, ids, side="right")
        factors = self.refinement.reshape(-1, 2)[cells]
        offsets = ids - (self._cell_ends[cells] - factors.prod(axis=1))
        cell_indices = np.column_stack(np.unravel_index(cells, self.base.shape))
        local = np.column_stack(np.divmod(offsets, factors[:, 1])) / factors
        points = self.base.starts + (cell_indices + local) * self.base.spacing
        # The first point in each half-open cell is the unaltered base point.
        anchors = (offsets == 0) & (cell_indices % self.base.factors == 0).all(axis=1)
        return points, anchors, factors

    def sample(self, budget, rng):
        """Sample uniformly without replacement from the local collocation pool."""
        ids = rng.choice(self.candidate_count, min(budget, self.candidate_count), replace=False)
        return self.decode(ids)
