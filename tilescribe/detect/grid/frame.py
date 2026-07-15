"""Sabit hücreli frame/animasyon sheet'i tespiti (`detect_frame_grid`).

Gutter'la ayrılmış sabit boyutlu kareler (ör. Tiny Swords 128/192px) için
tüm-görsel grid çıkarımı. Kenar-kenara (gutter'sız) terrain tileset'lerinde
None döner ve çağıran taraf mevcut CC/grid mantığına düşer.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from tilescribe.config import (
    BOUNDARY_EMPTY_RATIO,
    FRAME_CONTAINMENT_THRESHOLD,
    MAX_CC_PER_FRAME_CELL,
    MAX_FRAME_CELLS,
    MIN_FRAME_CELL,
    MIN_TILE_DIM,
)
from tilescribe.image_utils import AUTO_DETECT, content_mask

from .base import GridDetectionResult, autocorr_period


def detect_frame_grid(pixels: np.ndarray, bg_color=AUTO_DETECT) -> GridDetectionResult | None:
    """Sabit hücreli frame/animasyon sheet'i için tüm-görsel grid tespiti.

    Bu paketlerde (ör. Tiny Swords) her animasyon karesi/objesi, şeffaf gutter'la
    ayrılmış sabit boyutlu (çoğunlukla 128/192px) bir hücrenin içinde ortalanır.
    `detect_grid` yalnızca 8-64px küçük tile boyutlarını denediği ve kareler arası
    şeffaf bant CC parçalamaya düşürdüğü için bu düzen kaçırılıyordu; sonuçta her
    siluet ayrı bir bloğa bölünüp minik çöp tile'lara doğranıyordu.

    Burada hücre adımı (pitch), içerik projeksiyonundaki düzenli boşluklardan
    çıkarılır. Terrain gibi kenar-kenara (gutter'sız) tileset'lerde büyük bağlı
    bölgeler hücre sınırlarını aştığı için None döner ve mevcut mantığa düşülür.

    Returns:
        Tüm görseli kapsayan GridDetectionResult (padding=0) veya uygun değilse None.
    """
    mask = content_mask(pixels, bg_color)
    if not mask.any():
        return None

    h, w = mask.shape
    x_candidates = _axis_candidates(mask.any(axis=0), w)
    y_candidates = _axis_candidates(mask.any(axis=1), h)

    # İçerik bileşenlerinin bounding box'larını bir kez çıkar (containment için).
    bboxes = _content_bboxes(mask)
    if not bboxes:
        return None

    # İnceden kabaya: gutter'a oturan en ince grid, her frame'i tek hücrede tutan
    # ilk (cols, rows) kombinasyonunda gerçek frame adımını verir.
    for cols, cell_w in x_candidates:
        for rows, cell_h in y_candidates:
            if rows * cols < 2:
                continue
            if cell_w < MIN_FRAME_CELL or cell_h < MIN_FRAME_CELL:
                continue
            containment = _frame_containment_ratio(bboxes, cell_h, cell_w)
            if containment < FRAME_CONTAINMENT_THRESHOLD:
                continue
            # Doluluk guard'ı: gerçek bir frame-grid'in en az 2 dolu hücresi olmalı
            # ve hücrelerin çoğu dolu olmalı. Tek bir obje büyük/uzun bir tuvalde
            # yüzdüğünde (ikon, tek bina) boş hücreler yüzünden sahte grid çıkıyordu.
            occupied = _occupied_cell_count(mask, rows, cols, cell_h, cell_w)
            if occupied < 2 or occupied * 2 < rows * cols:
                continue
            # Alt-grid guard'ı: hücre başına çok sayıda bileşen + hücre içinde ince
            # tekrar periyodu varsa bu bir frame değil, alt-grid'dir (ör. ekin
            # koleksiyonu 2x1'lik kaba hücrelere sıkışıyor). frame_grid'i reddet;
            # detect_grid/CC yolu ince yapıyı devralsın. Meşru animasyonlar (hücre
            # başına ~1 silüet, hücre içi alt-periyot yok) etkilenmez.
            if _cells_hold_subgrid(mask, bboxes, occupied, cell_h, cell_w):
                continue
            confidence = min(0.95, 0.5 + containment * 0.45)
            return GridDetectionResult(
                tile_width=cell_w,
                tile_height=cell_h,
                padding=0,
                rows=rows,
                cols=cols,
                confidence=confidence,
                status="ok",
            )

    return None


def _cells_hold_subgrid(
    mask: np.ndarray,
    bboxes: list[tuple[int, int, int, int]],
    occupied: int,
    cell_h: int,
    cell_w: int,
) -> bool:
    """Frame hücreleri tek silüet değil, ince bir alt-grid mi barındırıyor?

    İki koşul birlikte: (1) hücre başına ortalama bağımsız bileşen (CC) sayısı
    yüksek — koleksiyon işareti; (2) içerikte hücrenin en fazla yarısı kadar küçük
    bir tekrar periyodu var — kaba hücre kendi içinde daha ince bir grid'i saklıyor.
    İkisi de gerekli: Explosion (hücre başına ~1.5 CC, alt-periyot yok) korunur,
    ekin koleksiyonu (hücre başına ~16 CC, 16px alt-periyot) reddedilir.
    """
    if occupied <= 0:
        return False
    if len(bboxes) / occupied < MAX_CC_PER_FRAME_CELL:
        return False
    return _finer_period_exists(mask, cell_w, cell_h)


def _finer_period_exists(mask: np.ndarray, cell_w: int, cell_h: int) -> bool:
    """İçerik yoğunluğu projeksiyonunda hücrenin yarısından küçük bir periyot var mı?

    Kaba bir frame hücresinin içinde daha ince tekrar eden yapı (alt-grid) varsa,
    içerik-yoğunluğu profili o ince adımda kendini tekrarlar → otokorelasyon onu
    yakalar. Meşru animasyonda (her hücre tek silüet) böyle bir alt-periyot yoktur.
    """
    col_density = mask.sum(axis=0).astype(np.float64)
    row_density = mask.sum(axis=1).astype(np.float64)
    pc = autocorr_period(col_density)
    pr = autocorr_period(row_density)
    if pc and MIN_TILE_DIM <= pc <= cell_w // 2:
        return True
    if pr and MIN_TILE_DIM <= pr <= cell_h // 2:
        return True
    return False


def _occupied_cell_count(
    mask: np.ndarray, rows: int, cols: int, cell_h: int, cell_w: int, padding: int = 0
) -> int:
    """İçerik barındıran (boş olmayan) hücre sayısı."""
    period_x = cell_w + padding
    period_y = cell_h + padding
    count = 0
    for r in range(rows):
        for c in range(cols):
            y0, x0 = r * period_y, c * period_x
            if mask[y0 : y0 + cell_h, x0 : x0 + cell_w].any():
                count += 1
    return count


def grid_occupied_count(pixels: np.ndarray, grid: GridDetectionResult, bg_color=AUTO_DETECT) -> int:
    """Bir grid'in içerik barındıran hücre sayısı (tek-sprite guard'ı için)."""
    if grid.rows < 1 or grid.cols < 1:
        return 0
    mask = content_mask(pixels, bg_color)
    return _occupied_cell_count(
        mask, grid.rows, grid.cols, grid.tile_height, grid.tile_width, grid.padding
    )


def _axis_candidates(content_line: np.ndarray, total: int) -> list[tuple[int, int]]:
    """Bu eksende gutter'a oturan aday (hücre_sayısı, hücre_boyu) listesi.

    İç sınırlarının çoğu boş (şeffaf gutter) olan bölenler; inceden kabaya
    sıralı. Sonuna daima (1, total) "bu eksende bölme yok" seçeneği eklenir;
    böylece yatay/dikey şeritler (tek satır/sütun) de çözülür.
    """
    n_line = len(content_line)
    candidates: list[tuple[int, int]] = []
    for n in range(MAX_FRAME_CELLS, 1, -1):
        if total % n != 0:
            continue
        cell = total // n
        if cell < MIN_FRAME_CELL:
            continue
        empty_hits = 0
        for k in range(1, n):
            idx = k * cell
            left = bool(content_line[idx - 1]) if 0 < idx <= n_line else False
            here = bool(content_line[idx]) if idx < n_line else False
            if not left and not here:
                empty_hits += 1
        if (n - 1) and empty_hits / (n - 1) >= BOUNDARY_EMPTY_RATIO:
            candidates.append((n, cell))
    candidates.append((1, total))
    return candidates


def _content_bboxes(
    mask: np.ndarray,
    min_area: int = MIN_TILE_DIM * MIN_TILE_DIM,
) -> list[tuple[int, int, int, int]]:
    """İçerik connected component'lerinin (y0, y1, x0, x1) kutularını çıkar."""
    labeled, num = ndimage.label(mask)
    if num == 0:
        return []
    boxes: list[tuple[int, int, int, int]] = []
    for sl in ndimage.find_objects(labeled):
        if sl is None:
            continue
        ys, xs = sl
        y0, y1 = ys.start, ys.stop - 1
        x0, x1 = xs.start, xs.stop - 1
        if (y1 - y0 + 1) * (x1 - x0 + 1) < min_area:
            continue
        boxes.append((y0, y1, x0, x1))
    return boxes


def _frame_containment_ratio(
    bboxes: list[tuple[int, int, int, int]],
    cell_h: int,
    cell_w: int,
) -> float:
    """Bileşen kutularının tek bir hücre içinde kalma oranı (alan ağırlıklı).

    Kutu tamamen tek bir hücreye düşüyorsa "contained" sayılır. Gutter'lı frame
    sheet'lerinde ~1.0; kenar-kenara terrain tileset'inde büyük bağlı bölgeler
    hücre sınırlarını aştığı için düşük çıkar ve frame-grid yolu devreye girmez.
    """
    total_area = 0
    contained_area = 0
    for y0, y1, x0, x1 in bboxes:
        area = (y1 - y0 + 1) * (x1 - x0 + 1)
        total_area += area
        if (x0 // cell_w == x1 // cell_w) and (y0 // cell_h == y1 // cell_h):
            contained_area += area
    if total_area == 0:
        return 0.0
    return contained_area / total_area
