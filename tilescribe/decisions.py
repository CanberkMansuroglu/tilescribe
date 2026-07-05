"""Blok dilimleme kararı — "gerçek grid mi, tek sprite mı?" domain mantığı.

Bir bloğu dilimlemek için POZİTİF kanıt şarttır. Bu karar (güvenilirlik kapısı
+ konsensüs kanalı seçimi) daha önce orkestratör içinde gömülüydü; buraya saf,
test edilebilir bir fonksiyon olarak taşındı. pipeline yalnızca sonucu kullanır.

Karar mantığı `tilescribe.evidence` altyapısı üzerinden yürütülür: mevcut
sezgisel guard'lar (status/size/occupied) veto rolünde CROSS_CHECK kanıtları,
`grid_reliability` ve konsensüs kanalı CHANNEL kanıtları olur. `evaluate_chain`
mevcut `or`-tabanlı short-circuit + `max()` semantiğini bit-eşit üretir; tek
fark rapora tam izlenebilir kanıt listesinin de düşmesidir.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
from tilescribe.evidence import ChainVerdict, Evidence, EvidenceStage, evaluate_chain


@dataclass
class GridDecision:
    """decide_block_grid çıktısı.

    grid:                dilimlemede kullanılacak grid (konsensüs benimsenmişse o).
    is_single:           True ise blok dilimlenmez, tek sprite olarak çıkarılır.
    consensus_channel:   konsensüs kanalının güvenilirlik katkısı (izlenebilirlik).
    consensus_uncertain: konsensüs bir boyut öneriyor ama boyuttan kesin değil.
    verdict:             tam kanıt zinciri kararı (evidences, blocking_stage vb.).
                         Rapor tarafı bu alandan `evidences[]`'ı serialize eder;
                         eski çağıranlar yalnızca `is_single`'a bakmaya devam eder
                         (geriye uyumlu).
    """

    grid: GridDetectionResult
    is_single: bool
    consensus_channel: float
    consensus_uncertain: bool
    verdict: ChainVerdict = field(default_factory=lambda: ChainVerdict(False, 0.0))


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

    # Konsensüs benimseme: sheet konsensüsü kesinse ve blok konsensüs boyutuna
    # uyuyorsa, o grid'i benimse (gutter'sız terrain adaları tek başına zayıf
    # kanıt verir).
    consensus_channel = 0.0
    consensus_switched = False
    if consensus is not None and consensus.status == "ok" and consensus.decisive:
        cons_grid = grid_from_tile_size(pixels, consensus.tile_size)
        if cons_grid is not None:
            grid = cons_grid
            consensus_channel = consensus_reliability(grid, consensus)
            consensus_switched = True

    # Kanıtları topla — sıra kritik: veto'lar mevcut `or ...` short-circuit'in
    # sırasına birebir denk gelir (status → size → occupied), böylece davranış
    # bit-eşit korunur.
    occupied = grid_occupied_count(pixels, grid, bg_color)
    reliability_score = grid_reliability(pixels, grid, bg_color)

    evidences = [
        Evidence(
            stage=EvidenceStage.CROSS_CHECK,
            name="grid_status_ok",
            score=1.0 if grid.status == "ok" else 0.0,
            veto=True,
            veto_threshold=0.5,
            detail={"status": grid.status},
        ),
        Evidence(
            stage=EvidenceStage.CROSS_CHECK,
            name="grid_size_min",
            score=1.0 if grid.rows * grid.cols > 1 else 0.0,
            veto=True,
            veto_threshold=0.5,
            detail={"rows": grid.rows, "cols": grid.cols},
        ),
        Evidence(
            stage=EvidenceStage.CROSS_CHECK,
            name="occupied_cells_min",
            score=1.0 if occupied >= 2 else 0.0,
            veto=True,
            veto_threshold=0.5,
            detail={"occupied": int(occupied), "min": 2},
        ),
        Evidence(
            stage=EvidenceStage.CHANNEL,
            name="grid_reliability",
            score=float(reliability_score),
            detail={"source": "gutter+energy"},
        ),
        Evidence(
            stage=EvidenceStage.CHANNEL,
            name="consensus_channel",
            score=float(consensus_channel),
            detail={
                "used": consensus_switched,
                "tile_size": consensus.tile_size if consensus is not None else None,
                "status": consensus.status if consensus is not None else None,
            },
        ),
    ]

    verdict = evaluate_chain(evidences, floor=GRID_RELIABILITY_FLOOR)
    is_single = not verdict.allowed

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
        verdict=verdict,
    )
