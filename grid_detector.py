"""Grid tespiti — Faz 1 Adım 1.3.

Yaygın tile boyutlarını dener, padding/bleeding kanıtıyla doğrular.
16x16 hassasiyeti için boş satır/sütun taraması kritik. Boşluk tanımı
image_utils.content_mask ile paylaşılır (şeffaflık + düz opak arka plan).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from image_utils import AUTO_DETECT, MIN_TILE_DIM, content_mask, empty_lines_from_mask

# Pixel-art'ta yaygın tile boyutları (px). Minimum 8x8 kuralı gereği 8'den
# küçük boyut denenmez.
STANDARD_TILE_SIZES = (8, 12, 16, 24, 32, 48, 64)

# Sabit hücreli frame/animasyon sheet'lerinde bir eksende beklenen en fazla
# hücre sayısı. Bundan fazlası büyük ihtimalle küçük-tile'lı bir tileset'tir;
# frame-grid yolu devreye girmez, mevcut grid/CC mantığına bırakılır.
_MAX_FRAME_CELLS = 64
# Bir hücrenin en küçük kenarı (px). Bundan küçük hücre "frame" sayılmaz.
_MIN_FRAME_CELL = 16
# İçerik bileşenlerinin tek hücre içinde kalma oranı için alt eşik. Gutter'lı
# frame sheet'lerde her siluet kendi hücresindedir; kenar-kenara terrain
# tileset'inde büyük bağlı bölgeler hücre sınırlarını aşar ve bu oran düşer.
_FRAME_CONTAINMENT_THRESHOLD = 0.9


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

    # Gradyan profilleri: doğru tile adımı, renk sıçramalarını (gradyan enerjisini)
    # tam hücre sınırlarında toplar. Ölçekten bağımsız ve yanlış pitch'i eler.
    col_grad = _axis_gradient_profile(pixels, mask, axis=1)
    row_grad = _axis_gradient_profile(pixels, mask, axis=0)

    best: GridDetectionResult | None = None
    best_score = -1.0
    best_energy = -1.0

    for tile_size in _candidate_cell_sizes(w, h):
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

            # Kanıt 3: gradyan enerjisinin hücre sınırlarında toplanma oranı.
            # Doğru pitch'te renk sıçramaları tam sınırlara denk gelir → yüksek;
            # yanlış pitch'te sınırlar hücre içine düşer → düşük. Zayıf renk
            # farklarında bile (edge_evidence yetersizken) doğru boyutu seçtirir.
            energy = _grid_energy_ratio(col_grad, row_grad, tile_size, padding, rows, cols)

            # Yatay/dikey şerit görsellerde tek satır/sütun grid'ini tercih et
            aspect = w / max(h, 1)
            strip_bonus = 0.0
            if aspect >= 3 and rows == 1:
                strip_bonus = 0.15
            elif aspect <= 1 / 3 and cols == 1:
                strip_bonus = 0.15

            score = (
                padding_score * 0.35
                + divisibility_score * 0.15
                + interior_evidence * 0.2
                + edge_evidence * 0.2
                + energy * 0.35
                + strip_bonus
            )

            # Eşitlikte gradyan enerjisi yüksek olanı (doğru pitch) tercih et —
            # "büyük tile'ı seç" eşitlik-bozucusu yanlış hizalı grid seçtiriyordu.
            if score > best_score or (
                best is not None
                and abs(score - best_score) < 0.05
                and energy > best_energy
            ):
                best_score = score
                best_energy = energy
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


def _axis_gradient_profile(pixels: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    """Bir eksende komşu piksel renk farkının içerik-ortalaması (1B profil).

    axis=1 → sütun profili (uzunluk W): x-1 ile x arası fark, içerik satırları
    üzerinden ortalanır. axis=0 → satır profili (uzunluk H). Grid sınırlarında
    renk sıçramaları bu profilde tepe yapar.
    """
    rgb = pixels[:, :, :3].astype(np.float32)
    if axis == 1:
        diff = np.abs(rgb[:, 1:, :] - rgb[:, :-1, :]).mean(axis=2)
        valid = mask[:, 1:] | mask[:, :-1]
        prof = np.zeros(pixels.shape[1], dtype=np.float32)
        count = valid.sum(axis=0)
        prof[1:] = np.where(count > 0, (diff * valid).sum(axis=0) / np.maximum(count, 1), 0.0)
    else:
        diff = np.abs(rgb[1:, :, :] - rgb[:-1, :, :]).mean(axis=2)
        valid = mask[1:, :] | mask[:-1, :]
        prof = np.zeros(pixels.shape[0], dtype=np.float32)
        count = valid.sum(axis=1)
        prof[1:] = np.where(count > 0, (diff * valid).sum(axis=1) / np.maximum(count, 1), 0.0)
    return prof


def _axis_energy_ratio(profile: np.ndarray, period: int, cells: int) -> float:
    """Gradyan enerjisinin (renk sıçramalarının) hücre sınırlarında toplanma oranı.

    Parça-sabit renkli gerçek bir grid'de tüm enerji sınırlardadır (→ ~1.0);
    tek sprite'ta gradyan her yere yayılır (→ düşük). Ölçek bağımsızdır.
    """
    length = len(profile)
    total = float(profile.sum()) + 1e-9
    if cells < 2:
        return 0.0
    boundary_energy = 0.0
    for k in range(1, cells):
        b = k * period
        if 0 < b < length:
            boundary_energy += float(profile[max(0, b - 1) : min(length, b + 2)].max())
    # Sınır başına en fazla tek tepe sayılır; toplam enerjiye oranla
    return min(1.0, boundary_energy / total)


def _grid_energy_ratio(
    col_grad: np.ndarray,
    row_grad: np.ndarray,
    tile_size: int,
    padding: int,
    rows: int,
    cols: int,
) -> float:
    """Grid'in bölünen eksenlerindeki sınır-enerji oranlarının ortalaması."""
    period = tile_size + padding
    parts: list[float] = []
    if cols > 1:
        parts.append(_axis_energy_ratio(col_grad, period, cols))
    if rows > 1:
        parts.append(_axis_energy_ratio(row_grad, period, rows))
    if not parts:
        return 0.0
    return sum(parts) / len(parts)


def grid_reliability(pixels: np.ndarray, grid: GridDetectionResult, bg_color=AUTO_DETECT) -> float:
    """Bir grid'in "gerçek grid" olma güvenilirliği (0-1).

    İki güvenilir sinyalin en büyüğü:
    - Düzenli şeffaf/bg gutter kanıtı (padding'li veya boşluklu tileset), VEYA
    - Gradyan enerjisinin hücre sınırlarında toplanması (parça-sabit tileset).

    Kenar-kenara tek sprite'lar (bina, ikon, buton) ve düzensiz görsellerde
    düşük çıkar → çağıran taraf bunları dilimlemeyip tek sprite olarak çıkarır.
    Not: gutter'sız terrain tileset'leri de düşük çıkar; bunlar metadata/isim
    ipucu olmadan güvenilir biçimde dilimlenemez (bilinçli, güvenli davranış).
    """
    if grid.status != "ok" or grid.rows * grid.cols < 2:
        return 0.0
    mask = content_mask(pixels, bg_color)
    empty_rows, empty_cols = empty_lines_from_mask(mask)
    gutter = _interior_gap_evidence(
        empty_rows, empty_cols, grid.tile_width, grid.padding, grid.rows, grid.cols
    )
    col_grad = _axis_gradient_profile(pixels, mask, axis=1)
    row_grad = _axis_gradient_profile(pixels, mask, axis=0)
    energy = _grid_energy_ratio(
        col_grad, row_grad, grid.tile_width, grid.padding, grid.rows, grid.cols
    )
    return max(gutter, energy)


def _candidate_cell_sizes(w: int, h: int) -> list[int]:
    """Denenecek kare hücre boyutları — ölçekten bağımsız.

    Sabit `STANDARD_TILE_SIZES` yalnızca pixel-art'a (≤64px) uygundu; yüksek
    çözünürlüklü sprite'larda gerçek tile 128/192/256px olabilir. Bu yüzden
    standart listeye ek olarak, görselin genişlik/yüksekliğini 2..64 hücreye
    tam bölen boyutlar da aday olur. Böylece hem 8px pixel-art hem büyük kareler
    tek mantıkla yakalanır.
    """
    sizes: set[int] = {s for s in STANDARD_TILE_SIZES if s >= MIN_TILE_DIM}
    for dim in (w, h):
        for n in range(2, _MAX_FRAME_CELLS + 1):
            if dim % n == 0:
                cell = dim // n
                if cell >= MIN_TILE_DIM:
                    sizes.add(cell)
    return sorted(sizes)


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
            if cell_w < _MIN_FRAME_CELL or cell_h < _MIN_FRAME_CELL:
                continue
            containment = _frame_containment_ratio(bboxes, cell_h, cell_w)
            if containment < _FRAME_CONTAINMENT_THRESHOLD:
                continue
            # Doluluk guard'ı: gerçek bir frame-grid'in en az 2 dolu hücresi olmalı
            # ve hücrelerin çoğu dolu olmalı. Tek bir obje büyük/uzun bir tuvalde
            # yüzdüğünde (ikon, tek bina) boş hücreler yüzünden sahte grid çıkıyordu.
            occupied = _occupied_cell_count(mask, rows, cols, cell_h, cell_w)
            if occupied < 2 or occupied * 2 < rows * cols:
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
    return _occupied_cell_count(mask, grid.rows, grid.cols, grid.tile_height, grid.tile_width, grid.padding)


# İç sınırların "gutter'a oturmuş" (boş) sayılması için gereken oran. Bazı
# frame'ler hücre kenarına değebileceğinden %100 aranmaz.
_BOUNDARY_EMPTY_RATIO = 0.9


def _axis_candidates(content_line: np.ndarray, total: int) -> list[tuple[int, int]]:
    """Bu eksende gutter'a oturan aday (hücre_sayısı, hücre_boyu) listesi.

    İç sınırlarının çoğu boş (şeffaf gutter) olan bölenler; inceden kabaya
    sıralı. Sonuna daima (1, total) "bu eksende bölme yok" seçeneği eklenir;
    böylece yatay/dikey şeritler (tek satır/sütun) de çözülür.
    """
    n_line = len(content_line)
    candidates: list[tuple[int, int]] = []
    for n in range(_MAX_FRAME_CELLS, 1, -1):
        if total % n != 0:
            continue
        cell = total // n
        if cell < _MIN_FRAME_CELL:
            continue
        empty_hits = 0
        for k in range(1, n):
            idx = k * cell
            left = bool(content_line[idx - 1]) if 0 < idx <= n_line else False
            here = bool(content_line[idx]) if idx < n_line else False
            if not left and not here:
                empty_hits += 1
        if (n - 1) and empty_hits / (n - 1) >= _BOUNDARY_EMPTY_RATIO:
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
