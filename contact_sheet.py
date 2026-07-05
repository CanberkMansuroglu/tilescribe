"""Numaralı kontak sayfası (contact sheet) üretimi — Faz 3.2.

Aynı bloktaki tile'ları TEK bir grid görselinde birleştirir ve her hücreye
küçük bir numara/ID yazar. Belirsiz tile'lar modele "sadece şu numaraları
etiketle" diye sorulacağı için ayrı işaretlenir; net komşular yalnızca bağlam
için görünür.

Amaç: tek tek sormak yerine tek çağrıda, komşuluk bağlamıyla sınıflandırma.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# Bir hücrenin okunaklı olması için hedeflenen minimum kenar (px). Küçük
# pixel-art tile'lar (ör. 8px) bu boyuta NEAREST ile büyütülür.
_MIN_CELL_PX = 64

# Hücreler arası boşluk ve numara etiketi için kenar payı
_CELL_PADDING = 6
_LABEL_MARGIN = 2


@dataclass
class TileCell:
    """Contact sheet'e girecek tek bir tile.

    number:   görselde ve promptta kullanılacak ID
    path:     tile PNG yolu
    row/col:  grid içindeki konum (yoksa yerleşim sırayla yapılır)
    flagged:  True ise belirsiz (modele sorulacak / cloud'da çerçeveli)
    """

    number: int
    path: Path
    row: int
    col: int
    flagged: bool = False


def _load_font(size: int) -> ImageFont.ImageFont:
    """Okunaklı bir font yükle; sistemde yoksa Pillow varsayılanına düş."""
    for ad in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(ad, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _upscale(img: Image.Image, hedef: int) -> Image.Image:
    """Küçük tile'ı okunaklılık için tam kat NEAREST ile büyüt (pixel-art korunur)."""
    w, h = img.size
    if w == 0 or h == 0:
        return img
    kat = max(1, hedef // max(w, h))
    if kat <= 1:
        return img
    return img.resize((w * kat, h * kat), Image.NEAREST)


def _grid_boyutu(cells: list[TileCell]) -> tuple[int, int]:
    """Hücrelerin row/col değerlerinden grid satır/sütun sayısını çıkar."""
    max_row = max((c.row for c in cells), default=0)
    max_col = max((c.col for c in cells), default=0)
    return max_row + 1, max_col + 1


def build_contact_sheet(
    cells: list[TileCell],
    highlight_flagged: bool = False,
) -> Image.Image:
    """Verilen tile'lardan numaralı tek bir contact sheet görseli üret.

    Args:
        cells: Blok içindeki tüm tile'lar (belirsiz + bağlam komşuları).
        highlight_flagged: True ise belirsiz (flagged) hücrelere kırmızı çerçeve
            çizilir — cloud kuyruğu görselinde çözülemeyenleri belirginleştirmek için.

    Returns:
        RGBA PIL.Image — çağıran diske kaydeder / base64'e çevirir.
    """
    if not cells:
        # Boş blok — 1x1 saydam görsel döndür (çağıran genelde buna düşmez)
        return Image.new("RGBA", (_MIN_CELL_PX, _MIN_CELL_PX), (0, 0, 0, 0))

    # Her tile'ı yükle ve okunaklı boyuta büyüt
    yuklu: dict[int, Image.Image] = {}
    for c in cells:
        try:
            img = Image.open(c.path).convert("RGBA")
        except (OSError, ValueError):
            # Okunamayan tile — yer tutucu boş hücre
            img = Image.new("RGBA", (_MIN_CELL_PX, _MIN_CELL_PX), (0, 0, 0, 0))
        yuklu[c.number] = _upscale(img, _MIN_CELL_PX)

    # Tüm hücreleri aynı boyuta sabitle (en büyük tile'a göre)
    cell_w = max(img.width for img in yuklu.values())
    cell_h = max(img.height for img in yuklu.values())
    cell_w = max(cell_w, _MIN_CELL_PX)
    cell_h = max(cell_h, _MIN_CELL_PX)

    rows, cols = _grid_boyutu(cells)
    step_x = cell_w + _CELL_PADDING
    step_y = cell_h + _CELL_PADDING

    sheet_w = cols * step_x + _CELL_PADDING
    sheet_h = rows * step_y + _CELL_PADDING

    # Koyu-gri zemin (saydam tile'ların sınırları görünsün)
    sheet = Image.new("RGBA", (sheet_w, sheet_h), (40, 40, 40, 255))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(max(12, cell_h // 5))

    for c in cells:
        img = yuklu[c.number]
        # Hücre sol-üst köşesi
        x0 = _CELL_PADDING + c.col * step_x
        y0 = _CELL_PADDING + c.row * step_y

        # Tile'ı hücrenin ortasına yapıştır
        ox = x0 + (cell_w - img.width) // 2
        oy = y0 + (cell_h - img.height) // 2
        sheet.paste(img, (ox, oy), img)

        # Belirsiz hücreye kırmızı çerçeve (cloud görselinde)
        if highlight_flagged and c.flagged:
            draw.rectangle(
                [x0 - 1, y0 - 1, x0 + cell_w, y0 + cell_h],
                outline=(230, 60, 60, 255),
                width=3,
            )

        _numara_ciz(draw, font, x0 + _LABEL_MARGIN, y0 + _LABEL_MARGIN, c.number, c.flagged)

    return sheet


def _numara_ciz(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    x: int,
    y: int,
    numara: int,
    flagged: bool,
) -> None:
    """Hücrenin köşesine kontrast kutulu, okunaklı numara yaz.

    Belirsiz (flagged) hücrede kutu kırmızımsı; net komşuda koyu — böylece
    modelin hangi numaraları etiketleyeceği görselde de ayırt edilebilir.
    """
    metin = f"#{numara}"
    bbox = draw.textbbox((x, y), metin, font=font)
    kutu_bg = (200, 40, 40, 235) if flagged else (0, 0, 0, 200)
    # Metnin arkasına okunaklılık için dolu kutu
    draw.rectangle(
        [bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1],
        fill=kutu_bg,
    )
    draw.text((x, y), metin, fill=(255, 255, 255, 255), font=font)
