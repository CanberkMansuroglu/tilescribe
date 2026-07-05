"""Grid tespiti — Faz 1 Adım 1.3.

Yaygın tile boyutlarını dener, padding/bleeding kanıtıyla doğrular.
16x16 hassasiyeti için boş satır/sütun taraması kritik. Boşluk tanımı
image_utils.content_mask ile paylaşılır (şeffaflık + düz opak arka plan).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from image_utils import AUTO_DETECT, MIN_TILE_DIM, content_mask, empty_lines_from_mask

# Pixel-art'ta yaygın tile boyutları (px). Minimum 8x8 kuralı gereği 8'den
# küçük boyut denenmez.
STANDARD_TILE_SIZES = (8, 12, 16, 24, 32, 48, 64)


@dataclass
class GridDetectionResult:
    """Bir blok için grid tespit sonucu."""

    tile_width: int
    tile_height: int
    padding: int  # tile'lar arası şeffaf boşluk (px)
    rows: int
    cols: int
    confidence: float  # 0-1
    status: str  # "ok" | "belirsiz_grid"


def detect_grid(pixels: np.ndarray, bg_color=AUTO_DETECT) -> GridDetectionResult:
    """Blok görüntüsünden grid parametrelerini tespit et.

    Args:
        pixels: RGBA numpy array (H x W x 4)
        bg_color: Sheet seviyesinde tespit edilmiş arka plan rengi. Blok bazında
            çağrılırken sheet rengini geçmek doğru sonuç verir (tek renk blokta
            otomatik tespit yanıltır).

    Returns:
        GridDetectionResult; confidence düşükse status="belirsiz_grid"
    """
    h, w = pixels.shape[:2]
    # Boşluk maskesi: şeffaflık + düz opak arka plan rengi (siyah tilemap zemini)
    mask = content_mask(pixels, bg_color)
    empty_rows, empty_cols = empty_lines_from_mask(mask)

    best: GridDetectionResult | None = None
    best_score = -1.0

    for tile_size in STANDARD_TILE_SIZES:
        # Minimum 8x8 kuralı: 8'den küçük tile denenmez
        if tile_size < MIN_TILE_DIM:
            continue
        for padding in (0, 1, 2):
            period = tile_size + padding
            if period <= 0:
                continue

            # Connected-component kırpması içeriğe göre birkaç piksel küçültebilir
            # (192 yerine 190 gibi). Bu yüzden tam bölünme yerine toleranslı eşleşme:
            # blok boyutu, en yakın tam grid boyutuna tolerans içinde mi?
            tol = max(3, tile_size // 8)
            cols = int(round((w + padding) / period))
            rows = int(round((h + padding) / period))
            if rows < 1 or cols < 1:
                continue
            expected_w = cols * period - padding
            expected_h = rows * period - padding
            if abs(expected_w - w) > tol or abs(expected_h - h) > tol:
                continue

            # Padding kanıtı: periyodik boş satır/sütun var mı?
            padding_score = _score_padding_evidence(
                empty_rows, empty_cols, tile_size, padding, rows, cols
            )
            divisibility_score = 1.0  # zaten tam bölünüyor

            # Kanıt 1: iç tile sınırları boş satır/sütuna (gutter) oturuyor mu?
            interior_evidence = _interior_gap_evidence(
                empty_rows, empty_cols, tile_size, padding, rows, cols
            )
            # Kanıt 2: iç sınırlarda gerçek görsel kopukluk (renk sıçraması) var mı?
            # Gutter yoksa bile, komşu hücreler farklıysa sınır gerçektir.
            edge_evidence = _boundary_edge_evidence(
                pixels, mask, tile_size, padding, rows, cols
            )

            # Yatay/dikey şerit görsellerde tek satır/sütun grid'ini tercih et
            aspect = w / max(h, 1)
            strip_bonus = 0.0
            if aspect >= 3 and rows == 1:
                strip_bonus = 0.15
            elif aspect <= 1 / 3 and cols == 1:
                strip_bonus = 0.15

            score = (
                padding_score * 0.4
                + divisibility_score * 0.2
                + interior_evidence * 0.25
                + edge_evidence * 0.3
                + strip_bonus
            )

            if score > best_score or (
                best is not None
                and abs(score - best_score) < 0.05
                and tile_size > best.tile_width
            ):
                best_score = score
                confidence = min(1.0, score)
                best = GridDetectionResult(
                    tile_width=tile_size,
                    tile_height=tile_size,
                    padding=padding,
                    rows=rows,
                    cols=cols,
                    confidence=confidence,
                    status="ok" if confidence >= 0.45 else "belirsiz_grid",
                )

    if best is None or best.confidence < 0.4:
        return GridDetectionResult(
            tile_width=0,
            tile_height=0,
            padding=0,
            rows=0,
            cols=0,
            confidence=0.2,
            status="belirsiz_grid",
        )

    return best


def _interior_gap_evidence(
    empty_rows: np.ndarray,
    empty_cols: np.ndarray,
    tile_size: int,
    padding: int,
    rows: int,
    cols: int,
) -> float:
    """İç tile sınırlarının boş satır/sütunlara denk gelme oranı.

    Tile'lar arasında (siyah/şeffaf) gutter olan sheet'lerde daha büyük ve
    doğru tile boyutu, sınırların gutter'lara oturmasıyla yüksek skor alır.
    Gutter yoksa 0 döner (nötr — ceza değil, bonus).
    """
    period = tile_size + padding
    hits = 0
    total = 0

    # Satır iç sınırları (son kenar hariç): r*period-1 civarındaki hat boş mu?
    for r in range(1, rows):
        boundary = r * period - 1  # padding'in başladığı ilk hat
        for idx in (boundary, r * period):
            if 0 <= idx < len(empty_rows):
                total += 1
                if empty_rows[idx]:
                    hits += 1
                break

    for c in range(1, cols):
        boundary = c * period - 1
        for idx in (boundary, c * period):
            if 0 <= idx < len(empty_cols):
                total += 1
                if empty_cols[idx]:
                    hits += 1
                break

    if total == 0:
        return 0.0
    return hits / total


def _boundary_edge_evidence(
    pixels: np.ndarray,
    mask: np.ndarray,
    tile_size: int,
    padding: int,
    rows: int,
    cols: int,
) -> float:
    """İç tile sınırlarında ortalama renk kopukluğu (0-1).

    Her iç sınırda, sınırın iki yanındaki içerik piksellerinin renk farkını ölçer.
    Farklı tile'lar arasında yüksek, aynı düz alan içinde düşük çıkar. Böylece
    "her sınır gerçek bir kenara denk geliyor" olan grid boyutu öne çıkar.
    """
    period = tile_size + padding
    h, w = pixels.shape[:2]
    rgb = pixels[:, :, :3].astype(np.float32)
    diffs: list[float] = []

    # Dikey iç sınırlar (sütunlar arası)
    for c in range(1, cols):
        x = c * period
        if 0 < x < w:
            valid = mask[:, x - 1] & mask[:, x]
            if valid.any():
                d = np.abs(rgb[:, x - 1, :][valid] - rgb[:, x, :][valid]).mean() / 255.0
                diffs.append(float(d))

    # Yatay iç sınırlar (satırlar arası)
    for r in range(1, rows):
        y = r * period
        if 0 < y < h:
            valid = mask[y - 1, :] & mask[y, :]
            if valid.any():
                d = np.abs(rgb[y - 1, :, :][valid] - rgb[y, :, :][valid]).mean() / 255.0
                diffs.append(float(d))

    if not diffs:
        return 0.0
    # Ortalama farkı 0-1'e sıkıştır; küçük farklar bile anlamlı olsun diye ölçekle
    return float(min(1.0, np.mean(diffs) * 4.0))


def _find_empty_lines(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tamamen şeffaf satır ve sütunları işaretle (yalnızca alpha; eski API)."""
    empty_rows = np.all(alpha == 0, axis=1)
    empty_cols = np.all(alpha == 0, axis=0)
    return empty_rows, empty_cols


def _score_padding_evidence(
    empty_rows: np.ndarray,
    empty_cols: np.ndarray,
    tile_size: int,
    padding: int,
    rows: int,
    cols: int,
) -> float:
    """Periyodik boş satır/sütunların beklenen konumda olup olmadığını puanla."""
    period = tile_size + padding
    score_parts: list[float] = []

    if padding > 0:
        # Tile'lar arası padding satır/sütunları tam şeffaf olmalı
        expected_empty_rows: list[int] = []
        for r in range(rows):
            boundary = (r + 1) * tile_size + r * padding
            if boundary < len(empty_rows):
                for p in range(padding):
                    idx = boundary + p
                    if idx < len(empty_rows):
                        expected_empty_rows.append(idx)

        if expected_empty_rows:
            hits = sum(1 for i in expected_empty_rows if empty_rows[i])
            score_parts.append(hits / len(expected_empty_rows))

        expected_empty_cols: list[int] = []
        for c in range(cols):
            boundary = (c + 1) * tile_size + c * padding
            if boundary < len(empty_cols):
                for p in range(padding):
                    idx = boundary + p
                    if idx < len(empty_cols):
                        expected_empty_cols.append(idx)

        if expected_empty_cols:
            hits = sum(1 for i in expected_empty_cols if empty_cols[i])
            score_parts.append(hits / len(expected_empty_cols))
    else:
        # Padding yoksa: iç tile sınırlarında tutarlılık (kenarlarda opaklık beklenir)
        score_parts.append(0.7)

    if not score_parts:
        return 0.5
    return sum(score_parts) / len(score_parts)


def _find_transparent_bands(pixels: np.ndarray, min_gap: int = 4, bg_color=AUTO_DETECT) -> bool:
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
