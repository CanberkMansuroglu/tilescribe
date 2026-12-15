"""README görseli: girdi sheet'i ile tilescribe'ın çıkardığı dosyaları yan yana çizer.

Kullanım:
    python tools/vitrin.py <girdi.png> <çıktı_klasörü> <hedef.png>

<çıktı_klasörü>, `python analyze.py <girdi>` koşusunun yazdığı klasördür (rapor.json'u okur).
Soldaki kırmızı çizgiler (blok kutuları ve ızgaralar) ve sağdaki dosya adları rapor.json'dan
gelir; elle çizilmez.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_YOLLARI = [
    "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
    "/System/Library/Fonts/SFNS.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
MONO_YOLLARI = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/System/Library/Fonts/Menlo.ttc"]
KIRMIZI = (230, 60, 60, 255)


def font(yollar: list[str], boy: int) -> ImageFont.ImageFont:
    for y in yollar:
        if Path(y).exists():
            return ImageFont.truetype(y, boy)
    return ImageFont.load_default()


def dama(w: int, h: int, kare: int = 8) -> Image.Image:
    """Şeffaflığı gösteren açık gri dama zemin."""
    im = Image.new("RGBA", (w, h), (236, 236, 236, 255))
    d = ImageDraw.Draw(im)
    for y in range(0, h, kare):
        for x in range((y // kare % 2) * kare, w, kare * 2):
            d.rectangle([x, y, x + kare - 1, y + kare - 1], fill=(222, 222, 222, 255))
    return im


def ozet(bloklar: list[dict]) -> str:
    tipler = sorted({b["sheet_type"] for b in bloklar})
    if len(bloklar) == 1:
        g = bloklar[0]["grid"]
        return f"{bloklar[0]['sheet_type']}  ·  {g['cols']}×{g['rows']} @ {g['tile_width']}px"
    return f"{len(bloklar)} blok  ·  {', '.join(tipler)}"


def main(girdi: Path, cikti: Path, hedef: Path, O: int = 0) -> None:
    rapor = json.loads((cikti / "rapor.json").read_text(encoding="utf-8"))
    bloklar = rapor["sheets"][0]["blocks"]
    kaynak = Image.open(girdi).convert("RGBA")
    if not O:  # piksel büyütme: küçük pixel-art büyür, büyük sheet sığar
        O = max(1, min(4, 1100 // max(kaynak.width, 1)))
    K = 8
    baslik, yazi, mono = font(FONT_YOLLARI, 26), font(FONT_YOLLARI, 18), font(MONO_YOLLARI, 14)

    # Sol: girdi; her blok kutusu ve bulunan ızgarası
    sol = dama(kaynak.width * O, kaynak.height * O)
    sol.alpha_composite(kaynak.resize((kaynak.width * O, kaynak.height * O), Image.NEAREST))
    d = ImageDraw.Draw(sol)
    for b in bloklar:
        g, bx, by = b["grid"], b["bbox"]["x"] * O, b["bbox"]["y"] * O
        for c in range(g["cols"] + 1):
            x = bx + c * g["tile_width"] * O
            d.line([x, by, x, by + g["rows"] * g["tile_height"] * O], fill=KIRMIZI, width=2)
        for r in range(g["rows"] + 1):
            y = by + r * g["tile_height"] * O
            d.line([bx, y, bx + g["cols"] * g["tile_width"] * O, y], fill=KIRMIZI, width=2)

    # Sağ: çıkan dosyalar, adlarıyla (satıra sığdıkça sola yaslı akış)
    dosyalar = {p.name: p for p in cikti.rglob("*.png")}
    tiles = [t for b in bloklar for t in sorted(b["tiles"], key=lambda t: (t["row"], t["col"]))]
    kok = Path(girdi).stem
    kutular = []
    for t in tiles:
        p = dosyalar.get(t["name"])
        im = Image.open(p).convert("RGBA") if p else Image.new("RGBA", (8, 8))
        im = im.resize((im.width * O, im.height * O), Image.NEAREST)
        ad = t["name"].replace(kok, "…")
        kutular.append((im, ad, max(im.width, int(mono.getlength(ad))) + 2 * K, im.height + 22 + 2 * K))
    genislik = max(sol.width, 600)
    if len({(k[0].width, k[0].height) for k in kutular}) == 1:  # eş boyutlu kareler: ızgara düzeni
        bloklar0 = bloklar[0]["grid"]
        genislik = bloklar0["cols"] * kutular[0][2]
    yerlesim, x, y, satir_h = [], 0, 0, 0
    for k in kutular:
        if x and x + k[2] > genislik:
            x, y, satir_h = 0, y + satir_h, 0
        yerlesim.append((k, x, y))
        x += k[2]
        satir_h = max(satir_h, k[3])
    sag = Image.new("RGBA", (max(x0 + k[2] for k, x0, _ in yerlesim), y + satir_h), (255, 255, 255, 255))
    ds = ImageDraw.Draw(sag)
    for (im, ad, w, h), x0, y0 in yerlesim:
        z = dama(im.width, im.height)
        z.alpha_composite(im)
        sag.alpha_composite(z, (x0 + K, y0 + K))
        ds.text((x0 + K, y0 + K + im.height + 3), ad, font=mono, fill=(70, 80, 90, 255))

    ust = 64
    sx = 24 + sol.width + 64
    W = sx + sag.width + 24
    H = max(sol.height + 40, sag.height) + ust + 24
    tuval = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    dt = ImageDraw.Draw(tuval)
    dt.text((24, 18), f"Girdi: {girdi.name}", font=baslik, fill=(29, 43, 51, 255))
    dt.text((sx, 18), f"Çıktı: {len(tiles)} dosya  ·  {ozet(bloklar)}", font=baslik, fill=(29, 43, 51, 255))
    tuval.alpha_composite(sol, (24, ust))
    dt.text((24 + sol.width + 14, ust + min(sol.height, 300) // 2 - 20), "→", font=font(FONT_YOLLARI, 34), fill=(120, 130, 140, 255))
    tuval.alpha_composite(sag, (sx - K, ust - K))
    dt.text((24, ust + sol.height + 8), "Kırmızı çizgiler: tilescribe'ın bulduğu bloklar ve ızgara (rapor.json)", font=yazi, fill=(110, 118, 126, 255))
    hedef.parent.mkdir(parents=True, exist_ok=True)
    tuval.convert("RGB").save(hedef)
    print(hedef, tuval.size)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
