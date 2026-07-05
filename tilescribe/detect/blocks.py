"""Bağımsız blok ayırıcı — Faz 1 Adım 1.2.

Boşluklarla (tam şeffaf VEYA düz opak arka plan rengi) ayrılmış connected
component'leri bulur. Her blok ayrı ayrı grid tespiti ve sınıflandırmaya tabi
tutulur.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from tilescribe.image_utils import MIN_TILE_DIM, content_mask


@dataclass
class ImageBlock:
    """Sheet içindeki bağımsız bir görsel bloğu."""

    block_id: int
    # Orijinal görseldeki bounding box (sol üst köşe + boyut)
    x: int
    y: int
    width: int
    height: int
    # Kırpılmış RGBA görüntü (numpy array, shape: H x W x 4)
    pixels: np.ndarray


def split_into_blocks(
    image: Image.Image,
    min_area: int | None = None,
    min_dim: int = MIN_TILE_DIM,
) -> list[ImageBlock]:
    """Görseli boşluklara (şeffaf/düz arka plan) göre bağımsız bloklara ayır.

    Args:
        image: RGBA veya LA/L modunda Pillow görseli
        min_area: Bu piksel sayısından küçük gürültü parçalarını yoksay.
            None ise min_dim*min_dim (varsayılan 8x8=64) kullanılır.
        min_dim: İşlenecek en küçük blok kenarı (px). Kullanıcı kuralı: min 8x8.

    Returns:
        Sıralı (yukarıdan aşağı, soldan sağa) blok listesi
    """
    rgba = image.convert("RGBA")
    arr = np.array(rgba)

    if min_area is None:
        min_area = min_dim * min_dim

    # İçerik maskesi: şeffaflık + düz opak arka plan rengi boşluk sayılır
    binary = content_mask(arr).astype(np.uint8)

    # 8-connectivity ile connected component etiketleme
    labeled, num_features = ndimage.label(binary)

    blocks: list[ImageBlock] = []

    for block_id in range(1, num_features + 1):
        mask = labeled == block_id
        area = int(mask.sum())
        if area < min_area:
            continue

        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]

        # Bounding box + 1 piksel padding (kenar taşması olmasın diye sınırlar içinde)
        h, w = arr.shape[:2]
        x0 = max(0, int(x_min))
        y0 = max(0, int(y_min))
        x1 = min(w, int(x_max) + 1)
        y1 = min(h, int(y_max) + 1)

        # Minimum 8x8 kuralı: daha küçük bloklar dekor/gürültü sayılır, atlanır
        if (x1 - x0) < min_dim or (y1 - y0) < min_dim:
            continue

        crop = arr[y0:y1, x0:x1].copy()

        blocks.append(
            ImageBlock(
                block_id=block_id,
                x=x0,
                y=y0,
                width=x1 - x0,
                height=y1 - y0,
                pixels=crop,
            )
        )

    # Okuma sırası: yukarıdan aşağı, soldan sağa
    blocks.sort(key=lambda b: (b.y, b.x))
    return blocks


def merge_strip_blocks(blocks: list[ImageBlock], full_pixels: np.ndarray) -> list[ImageBlock]:
    """Yatay/dikey şerit halinde hizalanmış küçük blokları birleştir.

    Animasyon sheet'lerinde frame içeriği birbirine dokunmayabilir; CC her frame'i
    ayrı blok sayar. Aynı satırda düzenli aralıklı bloklar tek sheet olarak birleştirilir.
    """
    if len(blocks) <= 1:
        return blocks

    merged: list[ImageBlock] = []
    used: set[int] = set()

    # Satır grupları: benzer y konumu ve yükseklik
    row_groups: dict[int, list[ImageBlock]] = {}
    for block in blocks:
        row_key = block.y // max(block.height, 1)
        row_groups.setdefault(row_key, []).append(block)

    for group in row_groups.values():
        # En az 3 hizalı parça iste — animasyon şeridi çok frame'lidir.
        # Böylece iki bağımsız tileset adası (örn. yeşil+sarı blok) birleşmez.
        if len(group) < 3:
            continue

        group.sort(key=lambda b: b.x)
        heights = [b.height for b in group]
        widths = [b.width for b in group]
        # Tüm bloklar yaklaşık aynı yükseklik VE genişlikte mi? (frame benzerliği)
        if max(heights) - min(heights) > 4:
            continue
        if max(widths) - min(widths) > 4:
            continue

        # Frame başlangıçları arası pitch (adım). Şeffaf boşluklu animasyonda
        # siluetlerin bbox'ı düzensiz olabilir; pitch düzenliyse frame'dir.
        starts = [b.x for b in group]
        pitches = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)]
        avg_pitch = sum(pitches) / len(pitches)
        if avg_pitch <= 0 or any(abs(p - avg_pitch) > 3 for p in pitches):
            continue

        ids = {b.block_id for b in group}
        used.update(ids)

        # Kare hücreli temiz bir şerit yeniden kur: her frame'i pitch x pitch
        # bir hücreye ortalayarak yerleştir. Böylece grid tespiti net N-sütun bulur.
        n = len(group)
        cell = max(int(round(avg_pitch)), max(heights))
        canvas = np.zeros((cell, n * cell, 4), dtype=np.uint8)
        for i, b in enumerate(group):
            bx = b.x - starts[0]  # gruba göre yatay konum (bilgi amaçlı)
            fh, fw = b.pixels.shape[:2]
            oy = (cell - fh) // 2
            ox = i * cell + (cell - fw) // 2
            oy = max(0, oy)
            ox = max(i * cell, ox)
            canvas[oy : oy + fh, ox : ox + fw] = b.pixels[: cell, : cell]

        merged.append(
            ImageBlock(
                block_id=group[0].block_id,
                x=min(b.x for b in group),
                y=min(b.y for b in group),
                width=n * cell,
                height=cell,
                pixels=canvas,
            )
        )

    # Birleştirilmeyen blokları olduğu gibi ekle
    for block in blocks:
        if block.block_id not in used:
            merged.append(block)

    merged.sort(key=lambda b: (b.y, b.x))
    return merged


def block_to_image(block: ImageBlock) -> Image.Image:
    """ImageBlock'u Pillow Image'e çevir."""
    return Image.fromarray(block.pixels, mode="RGBA")
