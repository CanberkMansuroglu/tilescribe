"""Grid tespiti paketi.

Önceki tek dosyalık `grid_detector` mantığı okunabilirlik için alt modüllere
ayrıldı; public API burada yeniden ihraç edilir, böylece dış çağıranlar
`from tilescribe.detect.grid import X` biçiminde erişmeye devam eder.

- base:      GridDetectionResult, candidate_cell_sizes (ortak)
- detector:  detect_grid, grid_reliability (kanıt tabanlı tespit)
- consensus: GridConsensus, compute_grid_consensus, grid_from_tile_size, ...
- frame:     detect_frame_grid, grid_occupied_count (sabit hücreli sheet)
- slice:     slice_grid, is_empty_tile, find_transparent_bands
"""

from __future__ import annotations

from .base import GridDetectionResult, candidate_cell_sizes
from .consensus import (
    GridConsensus,
    compute_grid_consensus,
    consensus_reliability,
    grid_from_tile_size,
)
from .detector import detect_grid, grid_reliability
from .frame import detect_frame_grid, grid_occupied_count
from .slice import find_transparent_bands, is_empty_tile, slice_grid

__all__ = [
    "GridDetectionResult",
    "candidate_cell_sizes",
    "GridConsensus",
    "compute_grid_consensus",
    "consensus_reliability",
    "grid_from_tile_size",
    "detect_grid",
    "grid_reliability",
    "detect_frame_grid",
    "grid_occupied_count",
    "find_transparent_bands",
    "is_empty_tile",
    "slice_grid",
]
