"""Blok dilimleme kararı — "gerçek grid mi, tek sprite mı?" domain mantığı.

Bir bloğu dilimlemek için POZİTİF kanıt şarttır. Bu karar (güvenilirlik kapısı
+ konsensüs kanalı seçimi) daha önce orkestratör içinde gömülüydü; buraya saf,
test edilebilir bir fonksiyon olarak taşındı. pipeline yalnızca sonucu kullanır.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tilescribe.config import GRID_RELIABILITY_FLOOR
from tilescribe.detect.grid import (
    GridConsensus,
    GridDetectionResult,
    consensus_reliability,
    grid_from_tile_size,
    grid_occupied_count,
    grid_reliability,
)


@dataclass
class GridDecision:
    """decide_block_grid çıktısı.

    grid:                dilimlemede kullanılacak grid (konsensüs benimsenmişse o).
    is_single:           True ise blok dilimlenmez, tek sprite olarak çıkarılır.
    consensus_channel:   konsensüs kanalının güvenilirlik katkısı (izlenebilirlik).
    consensus_uncertain: konsensüs bir boyut öneriyor ama boyuttan kesin değil.
    """

    grid: GridDetectionResult
    is_single: bool
    consensus_channel: float
    consensus_uncertain: bool


def decide_block_grid(
    pixels: np.ndarray,
    detected_grid: GridDetectionResult,
    bg_color,
    consensus: GridConsensus | None,
) -> GridDecision:
    """Bir blok için grid'i seç ve dilimlenip dilimlenmeyeceğine karar ver.

    Güvenilirlik üç kanalın en büyüğüdür: gutter kanıtı, gradyan-enerji oranı
    (grid_reliability içinde) ve global konsensüs kanalı. Eşiğin altındaki ya da
    net bölünmesi olmayan bloklar tek sprite sayılır.
    """
    grid = detected_grid

    # Sheet konsensüsü kesinse ve blok konsensüs boyutuna uyuyorsa, o grid'i
    # benimse (gutter'sız terrain adaları tek başına zayıf kanıt verir).
    consensus_channel = 0.0
    if consensus is not None and consensus.status == "ok" and consensus.decisive:
        cons_grid = grid_from_tile_size(pixels, consensus.tile_size)
        if cons_grid is not None:
            grid = cons_grid
            consensus_channel = consensus_reliability(grid, consensus)

    reliability = max(grid_reliability(pixels, grid, bg_color), consensus_channel)
    is_single = (
        grid.status != "ok"
        or grid.rows * grid.cols <= 1
        or grid_occupied_count(pixels, grid, bg_color) < 2
        or reliability < GRID_RELIABILITY_FLOOR
    )

    # Konsensüs belirsizse (uniform-blok) ve blok bu boyuta oturabiliyorsa,
    # tek-sprite yolunda ayrı statüyle işaretlenebilsin diye bilgiyi taşı.
    consensus_uncertain = (
        consensus is not None
        and consensus.status == "belirsiz"
        and grid_from_tile_size(pixels, consensus.tile_size) is not None
    )

    return GridDecision(
        grid=grid,
        is_single=is_single,
        consensus_channel=consensus_channel,
        consensus_uncertain=consensus_uncertain,
    )
