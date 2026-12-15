"""Sheet-seviyesi global grid konsensüsü (Faz 1 Adım 1.3b).

Gutter'sız terrain adaları tek tek zayıf grid kanıtı verir (çim sürekli →
enerji sınırlarda toplanmaz, gutter yok). Ama tüm sheet'in adaları ortak bir
tile boyutunun (T) tam katlarıysa, bu "boyutsal konsensüs" başlı başına güçlü
bir kanıttır: üç bağımsız adanın şans eseri hem farklı boyutlarda hem hepsi
T'nin katı çıkması pratikte imkânsız.

Not: Ham GCD burada işe yaramaz — connected-component kırpması ada kenarından
1-2 px alır (192 yerine 190/191 çıkar), GCD anında 1'e çöker. Bu yüzden
toleranslı aday-boyut oylaması kullanılır (detect_grid'deki tol mantığıyla).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tilescribe.classify.patterns import match_pattern
from tilescribe.config import (
    CONSENSUS_FIT_THRESHOLD,
    CONSENSUS_MIN_ISLAND_DIM,
    CONSENSUS_MIN_ISLANDS,
    GRID_FROM_TILE_CONFIDENCE,
    MIN_TILE_DIM,
)

from .base import GridDetectionResult, candidate_cell_sizes


@dataclass
class GridConsensus:
    """Sheet genelinde ortak tile boyutu çıkarımı."""

    tile_size: int  # seçilen T (0 = konsensüs yok)
    fit_ratio: float  # T'ye uyan ada oranı (0-1)
    fit_count: int  # T'ye uyan ada sayısı
    total_islands: int  # değerlendirmeye alınan (gürültüsüz) ada sayısı
    decisive: bool  # tekil kazanan var mı (belirsizlik yok)
    pattern_confirmed: bool  # T ile dilimlenince bilinen kalıba oturan ada var mı
    status: str  # "ok" | "belirsiz" | "yok"


def _fits_tile(w: int, h: int, tile_size: int) -> tuple[bool, int, int]:
    """Ada (w,h) tile_size'ın tam katına tolerans içinde oturuyor mu?

    Tolerans tek yönlüdür: connected-component kırpması adayı yalnızca
    küçültür (192 → 190/191), büyütmez. Katın *üstündeki* boyut (ör. 207 =
    17*12 + 3) kanıt sayılmaz; iki yönlü ±tol küçük T'lerde (12px'te ±3 →
    12 kalıntının 7'si) neredeyse her ada boyutunu "uyuyor" gösteriyor ve
    dağınık atlaslarda sahte kesin konsensüs üretiyordu.

    Returns:
        (uyuyor_mu, cols, rows) — adayı kapsayan en küçük tam bölünme.
    """
    tol = max(3, tile_size // 8)
    cols = -(-w // tile_size)
    rows = -(-h // tile_size)
    if cols < 1 or rows < 1:
        return False, 0, 0
    if cols * tile_size - w > tol or rows * tile_size - h > tol:
        return False, 0, 0
    return True, cols, rows


def _pattern_confirms(islands: list[tuple[int, int]], tile_size: int) -> bool:
    """En az bir ada, T ile dilimlenince bilinen bir kalıp boyutuna oturuyor mu?

    Boyutsal (Tier 1) doğrulama: hücre sayısı bilinen bir kalıpla (3x3/4x4/7x7)
    eşleşiyorsa T seçimi bağımsız bir kanıtla desteklenir. Enerji sürekliliğinden
    etkilenmez çünkü yalnızca hücre sayısına bakar.
    """
    for w, h in islands:
        ok, cols, rows = _fits_tile(w, h, tile_size)
        if ok and match_pattern(rows, cols) is not None:
            return True
    return False


def compute_grid_consensus(
    islands: list[tuple[int, int]],
    sheet_w: int,
    sheet_h: int,
) -> GridConsensus:
    """Ada boyutlarından sheet-geneli ortak tile boyutunu çıkar.

    Karar sırası:
      1. Toleranslı aday-boyut oylaması → eşiği geçen T'ler.
      2. Tekil en yüksek uyum oranı varsa → kesin (decisive). Örn. karışık
         terrain sheet'te 64px'lik adalar T=128'i eler, T=64 tek başına 1.0 alır.
      3. Birden çok T eşit-max oran alıyorsa (uniform-blok belirsizliği) → Tier 1
         boyutsal pattern tie-break; kalıp doğrulayan en büyük T seçilir.
      4. Pattern da ayırt edemezse → status="belirsiz" (çağıran taraf dilimlemez,
         konsensus_belirsiz etiketler; enerji/metadata/Faz 3 devralabilir).
    """
    real = [
        (w, h)
        for (w, h) in islands
        if min(w, h) >= CONSENSUS_MIN_ISLAND_DIM
    ]
    total = len(real)
    if total < CONSENSUS_MIN_ISLANDS:
        return GridConsensus(0, 0.0, 0, total, False, False, "yok")

    scored: list[tuple[int, float, int]] = []  # (T, ratio, count)
    for tile_size in candidate_cell_sizes(sheet_w, sheet_h):
        if tile_size < MIN_TILE_DIM:
            continue
        count = sum(1 for (w, h) in real if _fits_tile(w, h, tile_size)[0])
        ratio = count / total
        if ratio >= CONSENSUS_FIT_THRESHOLD and count >= CONSENSUS_MIN_ISLANDS:
            scored.append((tile_size, ratio, count))

    if not scored:
        return GridConsensus(0, 0.0, 0, total, False, False, "yok")

    max_ratio = max(r for _, r, _ in scored)
    top = [(t, r, c) for (t, r, c) in scored if abs(r - max_ratio) < 1e-6]

    if len(top) == 1:
        t, r, c = top[0]
        return GridConsensus(t, r, c, total, True, _pattern_confirms(real, t), "ok")

    # Eşit-max konsensüs: Tier 1 boyutsal pattern tie-break.
    pattern_ts = [(t, r, c) for (t, r, c) in top if _pattern_confirms(real, t)]
    if pattern_ts:
        t, r, c = max(pattern_ts, key=lambda item: item[0])
        return GridConsensus(t, r, c, total, True, True, "ok")

    # Gerçekten belirsiz (ör. tümü uniform blok, kalıp da ayırt etmiyor).
    t, r, c = max(top, key=lambda item: item[0])
    return GridConsensus(t, r, c, total, False, False, "belirsiz")


def grid_from_tile_size(
    pixels: np.ndarray,
    tile_size: int,
) -> GridDetectionResult | None:
    """Verilen konsensüs T'siyle bloğa uygun grid kur (blok T'ye uymuyorsa None)."""
    h, w = pixels.shape[:2]
    ok, cols, rows = _fits_tile(w, h, tile_size)
    if not ok:
        return None
    return GridDetectionResult(
        tile_width=tile_size,
        tile_height=tile_size,
        padding=0,
        rows=rows,
        cols=cols,
        confidence=GRID_FROM_TILE_CONFIDENCE,
        status="ok",
    )


def consensus_reliability(
    grid: GridDetectionResult,
    consensus: GridConsensus | None,
) -> float:
    """Konsensüs kanalının güvenilirlik katkısı (grid_reliability'nin 3. kanalı).

    Binary değil, konsensüs gücüne orantılı: 8/8 ada uyuyorsa ~0.85, eşik
    sınırındaki 6/8 (%75) ise ~0.80 — kapının hemen üstü ama raporda ayrışır.
    Yalnızca kesin (decisive) konsensüste ve grid'in tile'ı T'ye eşitken sayılır.
    """
    if consensus is None or consensus.status != "ok" or not consensus.decisive:
        return 0.0
    if grid.tile_width != consensus.tile_size or grid.tile_height != consensus.tile_size:
        return 0.0
    base = 0.65 + 0.20 * consensus.fit_ratio  # 1.0→0.85, 0.75→0.80
    if consensus.pattern_confirmed:
        base = max(base, 0.85)
    return min(0.95, base)
