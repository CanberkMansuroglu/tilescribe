"""Ölçekten bağımsız, kanıt tabanlı grid tespiti (`detect_grid`) + güvenilirlik.

Yaygın/aday tile boyutlarını dener; her aday için padding, iç gutter, sınır renk
kopukluğu ve gradyan-enerji kanıtlarını puanlar. `grid_reliability` bir grid'in
"gerçek grid mi yoksa tek sprite mı" olduğunu bağımsızca ölçer.
"""

from __future__ import annotations

import numpy as np

from tilescribe.config import GRID_MIN_CONFIDENCE, GRID_OK_CONFIDENCE, MIN_TILE_DIM
from tilescribe.image_utils import AUTO_DETECT, content_mask, empty_lines_from_mask

from .base import GridDetectionResult, autocorr_period, candidate_cell_sizes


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

    # Otokorelasyon adayları: tam bölen olmayan (margin'li) gerçek boyutlar da
    # denensin diye profilin kendi periyodunu aday havuzuna ekle (bkz. base.autocorr_period).
    ac_col = autocorr_period(col_grad)
    ac_row = autocorr_period(row_grad)
    candidates = set(candidate_cell_sizes(w, h))
    for period in (ac_col, ac_row):
        if period >= MIN_TILE_DIM:
            candidates.add(period)

    best: GridDetectionResult | None = None
    best_score = -1.0
    best_energy = -1.0

    for tile_size in sorted(candidates):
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

            # Harmonik cezası: bu boyut gerçek tile'ın 2 (veya daha fazla) katı mı?
            # 2T pitch'inde HER sınır aynı zamanda T'nin de sınırıdır → enerji yine
            # sınırlara denk gelir ve 2T yanlışlıkla yüksek skor alır (klasik
            # harmonik takma-ad). Ara sınırlarda (T konumları, 2T'nin hücre içi)
            # da güçlü enerji varsa gerçek periyot daha incedir → boyutu cezalandır.
            subharm = _grid_subharmonic_ratio(col_grad, row_grad, tile_size, padding, rows, cols)

            # Otokorelasyon uyum bonusu: içerik bu periyotta ≥3 kez NET tekrar
            # ediyorsa (temel periyot), bu güçlü bir "gerçek grid" kanıtıdır ve
            # alt-harmonik (T/2) tuzağını kırar — 8px ile 16px eşit puana yakınken
            # autocorr 16px'i öne çıkarır (gutter'sız bağlı tileset'lerde kritik).
            autocorr_bonus = _autocorr_match_bonus(period, rows, cols, ac_col, ac_row)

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
                + autocorr_bonus
                - subharm * 0.4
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
                    status="ok" if confidence >= GRID_OK_CONFIDENCE else "belirsiz_grid",
                )

    if best is None or best.confidence < GRID_MIN_CONFIDENCE:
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


def _axis_subharmonic_ratio(profile: np.ndarray, period: int, cells: int) -> float:
    """Bir eksende ARA sınırların (hücre ortası) taşıdığı enerji oranı.

    period = 2T ise, T konumları (her hücrenin ortası) gerçek tile sınırlarıdır ve
    güçlü enerji taşır. Bu fonksiyon o ara konumlardaki tepe enerjisini toplam
    enerjiye oranlar. Doğru (temel) periyotta hücre ortası düz alandır → ~0;
    katlanmış periyotta yüksek → çağıran taraf boyutu cezalandırır.
    """
    if cells < 1 or period < 2 * MIN_TILE_DIM or period % 2 != 0:
        return 0.0
    length = len(profile)
    total = float(profile.sum()) + 1e-9
    half = period // 2
    mid_energy = 0.0
    hits = 0
    for k in range(cells):
        m = k * period + half  # hücre ortası (2T'nin böleceği ara sınır)
        if 0 < m < length:
            mid_energy += float(profile[max(0, m - 1) : min(length, m + 2)].max())
            hits += 1
    if hits == 0:
        return 0.0
    return min(1.0, mid_energy / total)


def _grid_subharmonic_ratio(
    col_grad: np.ndarray,
    row_grad: np.ndarray,
    tile_size: int,
    padding: int,
    rows: int,
    cols: int,
) -> float:
    """Bölünen eksenlerdeki ara-sınır (hücre ortası) enerji oranlarının ortalaması.

    Yüksek değer, seçili tile_size'ın gerçek periyodun bir KATI olduğuna işaret
    eder (harmonik takma-ad). Padding'li grid'lerde hücre ortası kavramı güvenilir
    değildir; bu yüzden yalnız padding=0 durumunda uygulanır.
    """
    if padding != 0:
        return 0.0
    period = tile_size
    parts: list[float] = []
    if cols > 1:
        parts.append(_axis_subharmonic_ratio(col_grad, period, cols))
    if rows > 1:
        parts.append(_axis_subharmonic_ratio(row_grad, period, rows))
    if not parts:
        return 0.0
    return sum(parts) / len(parts)


def _autocorr_axis_match(period: int, ac: int, cells: int) -> bool:
    """Bir eksenin grid periyodu, otokorelasyon periyoduyla (≥3 tekrar) uyuşuyor mu?

    ≥3 net tekrar şarttır: tek sprite'ta böyle bir periyodik imza yoktur, bu yüzden
    bu sinyal yanlışlıkla tek sprite'ı dilimletmez — yalnız gerçek tekrar eden grid'i
    ödüllendirir.
    """
    if ac <= 0 or cells < 3:
        return False
    tol = max(2, period // 10)
    return abs(period - ac) <= tol


def _autocorr_match_bonus(period: int, rows: int, cols: int, ac_col: int, ac_row: int) -> float:
    """Bölünen eksenlerden en az biri autocorr temel periyoduyla uyuşuyorsa bonus."""
    if (cols > 1 and _autocorr_axis_match(period, ac_col, cols)) or (
        rows > 1 and _autocorr_axis_match(period, ac_row, rows)
    ):
        return 0.25
    return 0.0


def _autocorr_reliability(
    col_grad: np.ndarray,
    row_grad: np.ndarray,
    grid: GridDetectionResult,
) -> float:
    """Otokorelasyon güvenilirlik kanalı (grid_reliability'nin 3. sinyali).

    Gutter'sız, bağlı (tek CC) bir tileset'te gutter kanıtı ve sınır-enerjisi zayıf
    kalır (ör. çit/terrain), ama içerik NET bir temel periyotta ≥3 kez tekrar ederse
    bu başlı başına güçlü bir "gerçek grid" kanıtıdır. Her iki eksende de uyum tam
    güven, tek eksende (şerit) eşiğin hemen üstü verir. Tek sprite'larda periyodik
    tekrar olmadığından (≥3 tekrar şartı) tetiklenmez.
    """
    period = grid.tile_width + grid.padding
    ac_col = autocorr_period(col_grad)
    ac_row = autocorr_period(row_grad)
    matches = 0
    axes = 0
    if grid.cols > 1:
        axes += 1
        if _autocorr_axis_match(period, ac_col, grid.cols):
            matches += 1
    if grid.rows > 1:
        axes += 1
        if _autocorr_axis_match(period, ac_row, grid.rows):
            matches += 1
    if matches == 0:
        return 0.0
    # Tek eksen uyumu (şerit) 0.82, iki eksen 0.85 — ikisi de FLOOR (0.8) üstü.
    return 0.85 if matches >= 2 else 0.82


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
    # 3. sinyal: içerik bu boyutta ≥3 kez net tekrar ediyorsa (autocorr), gutter'sız
    # bağlı tileset'lerde bile "gerçek grid" güvencesi verir (bkz. _autocorr_reliability).
    autocorr_ch = _autocorr_reliability(col_grad, row_grad, grid)
    return max(gutter, energy, autocorr_ch)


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
