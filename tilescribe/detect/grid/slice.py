"""Grid'e göre dilimleme ve boşluk yardımcıları.

`slice_grid` tespit edilen grid'e göre tile'ları keser; `find_transparent_bands`
görseli bölen geniş boş bantları saptar; `is_empty_tile` boş tile'ı işaretler.
"""

from __future__ import annotations

import numpy as np

from tilescribe.image_utils import AUTO_DETECT, content_mask

from .base import GridDetectionResult


def find_transparent_bands(pixels: np.ndarray, min_gap: int = 4, bg_color=AUTO_DETECT) -> bool:
    """Görseli bölen yatay/dikey tam boş bant var mı? (şeffaf VEYA düz arka plan)

    Padding'li tileset'lerdeki 1px boşluklar min_gap altında kalır;
    bağımsız blok grupları arasındaki geniş boşluklar tespit edilir.
    """
    mask = content_mask(pixels, bg_color)
    h, w = mask.shape
    empty_rows = ~np.any(mask, axis=1)
    empty_cols = ~np.any(mask, axis=0)

    def _has_internal_run(empty: np.ndarray, size: int) -> bool:
        i = 0
        while i < size:
            if not empty[i]:
                i += 1
                continue
            j = i
            while j < size and empty[j]:
                j += 1
            run_len = j - i
            # Kenar boşluğu değil, ortada veya içeride anlamlı bant
            if run_len >= min_gap and i > 0 and j < size:
                return True
            i = j
        return False

    return _has_internal_run(empty_rows, h) or _has_internal_run(empty_cols, w)


def slice_grid(
    pixels: np.ndarray,
    grid: GridDetectionResult,
) -> list[tuple[int, int, np.ndarray]]:
    """Grid'e göre tile'ları kes.

    Returns:
        (row, col, tile_pixels) listesi; tamamen şeffaf tile'lar da dahil
    """
    if grid.status != "ok":
        return []

    period_x = grid.tile_width + grid.padding
    period_y = grid.tile_height + grid.padding

    # Blok, CC kırpması yüzünden grid boyutundan birkaç piksel küçük olabilir.
    # Tam grid boyutuna şeffaf dolguyla (simetrik) getir ki kenar tile'ları kaybolmasın.
    needed_w = (grid.cols - 1) * period_x + grid.tile_width
    needed_h = (grid.rows - 1) * period_y + grid.tile_height
    pixels = _pad_to_size(pixels, needed_w, needed_h)

    tiles: list[tuple[int, int, np.ndarray]] = []
    for row in range(grid.rows):
        for col in range(grid.cols):
            x0 = col * period_x
            y0 = row * period_y
            x1 = x0 + grid.tile_width
            y1 = y0 + grid.tile_height
            tile = pixels[y0:y1, x0:x1].copy()
            tiles.append((row, col, tile))

    return tiles


def _pad_to_size(pixels: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Görüntüyü hedef boyuta simetrik şeffaf dolguyla büyüt (küçültme yapmaz)."""
    h, w = pixels.shape[:2]
    if w >= target_w and h >= target_h:
        return pixels

    out_w = max(w, target_w)
    out_h = max(h, target_h)
    out = np.zeros((out_h, out_w, 4), dtype=pixels.dtype)
    off_x = (out_w - w) // 2
    off_y = (out_h - h) // 2
    out[off_y : off_y + h, off_x : off_x + w] = pixels
    return out


def is_empty_tile(tile_pixels: np.ndarray, bg_color=AUTO_DETECT) -> bool:
    """Tile tamamen boş mu? (şeffaf VEYA düz arka plan rengi)

    Tek tile'da otomatik tespit yanıltıcı olduğundan, sheet seviyesinde bulunan
    bg_color'ı geçmek önerilir.
    """
    return not bool(content_mask(tile_pixels, bg_color).any())
