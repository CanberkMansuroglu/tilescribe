"""Ortak görüntü yardımcıları — arka plan/içerik maskesi ve sabitler.

Sprite sheet'lerde arka plan her zaman şeffaf (alpha=0) olmayabilir; bazı
pack'ler opak düz bir renk (genelde siyah) kullanır. Bu modül hem şeffaflığı
hem de baskın düz arka plan rengini "boşluk" olarak tespit eder. block_splitter
ve grid_detector aynı boşluk tanımını paylaşsın diye burada toplandı.
"""

from __future__ import annotations

import numpy as np

# Sabitler artık merkezî config.py'de. MIN_TILE_DIM buradan yeniden ihraç
# edilir (block_splitter/grid_detector `from image_utils import MIN_TILE_DIM`
# ile alır) — tek kaynak yine config'dir.
from tilescribe.config import BG_COLOR_TOLERANCE, BG_DOMINANCE_RATIO, MIN_TILE_DIM

__all__ = [
    "MIN_TILE_DIM",
    "AUTO_DETECT",
    "detect_background_color",
    "content_mask",
    "empty_lines_from_mask",
]


def detect_background_color(pixels: np.ndarray) -> tuple[int, int, int] | None:
    """Görselin kenarlarına bakarak baskın opak arka plan rengini bul.

    Şeffaf arka planlı görsellerde None döner (zaten alpha=0 boşluk sayılır).
    Kenğar çoğunlukla tek opak renkse (örn. siyah tilemap zemini) o rengi döndürür.
    """
    h, w = pixels.shape[:2]
    if h < 3 or w < 3:
        return None

    rgb = pixels[:, :, :3]
    alpha = pixels[:, :, 3]

    # Görsel çerçevesindeki (1px kenar) opak pikselleri topla
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    opaque_border = border_mask & (alpha > 0)
    if opaque_border.sum() == 0:
        # Kenarlar tamamen şeffaf → arka plan şeffaflık
        return None

    border_colors = rgb[opaque_border]
    # En sık görülen rengi bul (renkleri tek bir tam sayıya paketleyerek)
    packed = (
        border_colors[:, 0].astype(np.int64) * 256 * 256
        + border_colors[:, 1].astype(np.int64) * 256
        + border_colors[:, 2].astype(np.int64)
    )
    values, counts = np.unique(packed, return_counts=True)
    dominant = values[np.argmax(counts)]
    # Baskınlık tüm çerçeveye göre ölçülür, yalnız opak piksellere göre değil:
    # kenarı çoğunlukla şeffaf bir sheet'te kenara değen tek bir sprite'ın rengi
    # (ör. beyaz panel) arka plan sayılırsa o sprite içerik maskesinden silinir.
    dominance = counts.max() / int(border_mask.sum())

    if dominance < BG_DOMINANCE_RATIO:
        # Kenar çeşitli renklerde → düz arka plan yok
        return None

    r = int(dominant // (256 * 256))
    g = int((dominant // 256) % 256)
    b = int(dominant % 256)
    return (r, g, b)


# "Arka plan rengini otomatik tespit et" isteğini, "arka plan yok (yalnızca
# şeffaflık)" isteğinden ayırmak için sentinel. content_mask(pixels) çağrısı
# otomatik tespit yapar; content_mask(pixels, bg_color=None) sadece alpha'ya bakar.
AUTO_DETECT = object()


def content_mask(pixels: np.ndarray, bg_color=AUTO_DETECT) -> np.ndarray:
    """Gerçek içerik piksellerini işaretleyen boolean maske (True = içerik).

    Boşluk sayılan pikseller: tam şeffaf (alpha=0) VEYA verilen/baskın düz arka
    plan rengine yakın opak pikseller.

    Args:
        pixels: RGBA numpy array (H x W x 4)
        bg_color: (r,g,b) arka plan rengi. Varsayılan (_AUTO_DETECT) bu görselden
            otomatik tespit eder — DİKKAT: tek renk dolu küçük bir tile'da yanlış
            sonuç verir; bu yüzden tek tile'lar için sheet seviyesinde tespit edilen
            rengi açıkça geçirin. None verilirse yalnızca şeffaflık boşluk sayılır.
    """
    alpha = pixels[:, :, 3]
    mask = alpha > 0

    if bg_color is AUTO_DETECT:
        bg_color = detect_background_color(pixels)

    if bg_color is not None:
        rgb = pixels[:, :, :3].astype(np.int16)
        diff = np.abs(rgb - np.array(bg_color, dtype=np.int16))
        near_bg = np.all(diff <= BG_COLOR_TOLERANCE, axis=2)
        # İçerik = opak VE arka plan rengine yakın değil
        mask = mask & ~near_bg

    return mask


def empty_lines_from_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """İçerik maskesinden tamamen boş satır/sütunları çıkar."""
    empty_rows = ~np.any(mask, axis=1)
    empty_cols = ~np.any(mask, axis=0)
    return empty_rows, empty_cols
