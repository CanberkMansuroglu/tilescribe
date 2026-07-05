"""Sentetik test görselleri üretici ve pipeline doğrulama testleri.

5 senaryo:
1. 3x3 (9 tile) basit blob seti
2. 16x16 tile, 1px padding'li tileset
3. Aynı PNG'de iki bağımsız blok
4. Yatay animasyon şeridi
5. Bilinmeyen 5x7 grid
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

# Proje kökünü import path'e ekle
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tilescribe.analyze import (
    collect_images,
    process_image,
    relative_output_key,
    resolve_input_root,
    write_batch_report,
)


def _rgba(w: int, h: int, color: tuple[int, int, int, int]) -> np.ndarray:
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[:, :] = color
    return arr


def _fill_tile(arr: np.ndarray, row: int, col: int, tw: int, th: int, pad: int, color):
    """Grid hücresine renkli tile çiz."""
    period_x = tw + pad
    period_y = th + pad
    x0 = col * period_x
    y0 = row * period_y
    arr[y0 : y0 + th, x0 : x0 + tw] = color


def make_9_tile_blob(path: Path, tile_size: int = 16) -> None:
    """Senaryo 1: 3x3 basit blob — pattern_library ile eşleşmeli."""
    pad = 0
    w = h = 3 * tile_size
    img = np.zeros((h, w, 4), dtype=np.uint8)
    colors = [
        (200, 50, 50, 255),
        (200, 100, 50, 255),
        (200, 50, 100, 255),
        (100, 200, 50, 255),
        (50, 200, 50, 255),
        (50, 100, 200, 255),
        (150, 50, 200, 255),
        (50, 200, 200, 255),
        (200, 200, 50, 255),
    ]
    idx = 0
    for r in range(3):
        for c in range(3):
            _fill_tile(img, r, c, tile_size, tile_size, pad, colors[idx])
            idx += 1
    Image.fromarray(img, "RGBA").save(path)


def make_padded_tileset(path: Path, tile_size: int = 16, rows: int = 4, cols: int = 4) -> None:
    """Senaryo 2: 16x16 tile + 1px padding — grid kaymamalı."""
    pad = 1
    w = cols * tile_size + (cols - 1) * pad
    h = rows * tile_size + (rows - 1) * pad
    img = np.zeros((h, w, 4), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            color = (30 + r * 40, 80 + c * 30, 120, 255)
            _fill_tile(img, r, c, tile_size, tile_size, pad, color)
    Image.fromarray(img, "RGBA").save(path)


def make_two_blocks(path: Path) -> None:
    """Senaryo 3: Üstte 3x3 tileset, altta 3 tekil obje."""
    # Üst blok: 48x48 (3x16)
    # Boşluk: 8px
    # Alt blok: 3 obje yan yana 16x16, aralarında 4px boşluk
    top_h = 48
    gap = 8
    bottom_h = 16
    bottom_w = 16 * 3 + 4 * 2  # 56
    total_w = max(48, bottom_w)
    total_h = top_h + gap + bottom_h
    img = np.zeros((total_h, total_w, 4), dtype=np.uint8)

    # Üst tileset
    for r in range(3):
        for c in range(3):
            color = (50 + r * 50, 100 + c * 40, 60, 255)
            img[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16] = color

    # Alt tekil objeler
    y0 = top_h + gap
    for i in range(3):
        x0 = i * (16 + 4)
        img[y0 : y0 + 16, x0 : x0 + 16] = (200, 50 + i * 60, 50, 255)

    Image.fromarray(img, "RGBA").save(path)


def make_animation_strip(path: Path, frames: int = 6, tile_size: int = 32) -> None:
    """Senaryo 4: Yatay animasyon şeridi — run_0..run_N isimlendirme.

    Gerçekçi: şeffaf arka plan, her frame'de ortada bir karakter silueti.
    Siluetler ayrı CC blokları olur; pitch tespitiyle şerit yeniden kurulur.
    """
    w = frames * tile_size
    h = tile_size
    img = np.zeros((h, w, 4), dtype=np.uint8)
    for i in range(frames):
        x0 = i * tile_size
        cx = x0 + tile_size // 2
        cy = tile_size // 2 + (i % 2)
        for dy in range(-8, 8):
            for dx in range(-6, 6):
                x, y = cx + dx, cy + dy
                if x0 <= x < x0 + tile_size and 0 <= y < h:
                    img[y, x] = (80, 160, 220, 255)
    Image.fromarray(img, "RGBA").save(path)


def make_unknown_grid(path: Path) -> None:
    """Senaryo 5: 5x7 özel grid — bilinmeyen kalıp, düşük güven."""
    rows, cols, tw = 5, 7, 12
    w, h = cols * tw, rows * tw
    img = np.zeros((h, w, 4), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            color = (r * 30 + 20, c * 25 + 10, 100, 255)
            img[r * tw : (r + 1) * tw, c * tw : (c + 1) * tw] = color
    Image.fromarray(img, "RGBA").save(path)


def run_tests() -> int:
    """Tüm senaryoları çalıştır ve assert et."""
    tmp = Path(tempfile.mkdtemp(prefix="tilescribe_test_"))
    fixtures = tmp / "fixtures"
    output = tmp / "output"
    fixtures.mkdir()
    output.mkdir()

    failures: list[str] = []
    all_reports: list[dict] = []

    try:
        # --- Senaryo 1: 9-tile blob ---
        p1 = fixtures / "grass_tileset.png"
        make_9_tile_blob(p1)
        r1 = process_image(p1, output)
        all_reports.append(r1)
        block1 = r1["blocks"][0]
        if block1.get("pattern") != "simple_9_tile":
            failures.append(f"S1: pattern={block1.get('pattern')} beklenen simple_9_tile")
        named = [t for t in block1["tiles"] if t["status"] == "named"]
        if len(named) != 9:
            failures.append(f"S1: named count={len(named)} beklenen 9")
        if not any("top_left_corner" in t["name"] for t in named):
            failures.append("S1: top_left_corner etiketi bulunamadı")
        if block1["grid"]["tile_width"] != 16:
            failures.append(f"S1: tile_width={block1['grid']['tile_width']}")

        # --- Senaryo 2: padded 16x16 ---
        p2 = fixtures / "terrain_padded.png"
        make_padded_tileset(p2)
        r2 = process_image(p2, output)
        all_reports.append(r2)
        g2 = r2["blocks"][0]["grid"]
        if g2["tile_width"] != 16 or g2["padding"] != 1:
            failures.append(f"S2: grid={g2} beklenen 16px padding=1")
        if g2["rows"] != 4 or g2["cols"] != 4:
            failures.append(f"S2: rows/cols={g2['rows']}x{g2['cols']}")

        # --- Senaryo 3: iki blok ---
        p3 = fixtures / "combined_sheet.png"
        make_two_blocks(p3)
        r3 = process_image(p3, output)
        all_reports.append(r3)
        if len(r3["blocks"]) < 2:
            failures.append(f"S3: block count={len(r3['blocks'])} beklenen >=2")

        # --- Senaryo 4: animasyon ---
        p4 = fixtures / "character_run.png"
        make_animation_strip(p4)
        r4 = process_image(p4, output)
        all_reports.append(r4)
        b4 = r4["blocks"][0]
        if b4["sheet_type"] != "animation":
            failures.append(f"S4: sheet_type={b4['sheet_type']} beklenen animation")
        frame_names = [t["name"] for t in b4["tiles"] if t["status"] == "named"]
        if not any("character_run_0.png" in n for n in frame_names):
            failures.append(f"S4: frame isimleri yanlış: {frame_names[:3]}")
        if b4.get("pattern"):
            failures.append("S4: animasyon sheet'e kalıp atanmamalı")

        # --- Senaryo 5: bilinmeyen grid ---
        p5 = fixtures / "custom_5x7.png"
        make_unknown_grid(p5)
        r5 = process_image(p5, output)
        all_reports.append(r5)
        b5 = r5["blocks"][0]
        if b5.get("pattern"):
            failures.append("S5: bilinmeyen grid'e kalıp atanmamalı")
        unknown = [t for t in b5["tiles"] if t["status"] == "bilinmeyen_kalip"]
        if len(unknown) < 30:
            failures.append(f"S5: bilinmeyen_kalip count={len(unknown)}")

        # --- Senaryo 7: global konsensüs (gutter'sız terrain adaları) ---
        from tilescribe.detect.grid import compute_grid_consensus, grid_from_tile_size

        # Gerçek Tilemap_Flat ada boyutları: 64px tile, CC kırpması ±1-2px.
        # Ham GCD 1'e çöker; toleranslı konsensüs T=64 bulmalı.
        flat_islands = [
            (192, 192), (64, 191), (190, 189), (62, 188),
            (191, 64), (63, 63), (188, 61), (59, 60),
        ]
        c = compute_grid_consensus(flat_islands, 640, 256)
        if c.tile_size != 64 or c.status != "ok" or not c.decisive:
            failures.append(f"S7: karışık konsensüs={c} beklenen T=64 ok decisive")
        if c.fit_count != 8 or not c.pattern_confirmed:
            failures.append(f"S7: fit={c.fit_count}/8 pattern={c.pattern_confirmed}")

        # 192x192 blok, T=64 ile 3x3 grid vermeli
        g = grid_from_tile_size(np.zeros((192, 192, 4), dtype=np.uint8), 64)
        if g is None or (g.rows, g.cols) != (3, 3):
            failures.append(f"S7: grid_from_tile_size={g} beklenen 3x3")

        # Uniform-192 sheet: 64/96/192 eşit geçerli → decisive olsa da (pattern
        # 3x3'ü seçer) en azından T büyük tekil sprite'a (192) çökmemeli.
        uni = compute_grid_consensus([(192, 192)] * 4, 384, 384)
        if uni.tile_size not in (64, 48):
            failures.append(f"S7: uniform konsensüs T={uni.tile_size} (192'ye çökmemeli)")

        # <3 ada: konsensüs yok
        none_c = compute_grid_consensus([(100, 100), (50, 50)], 200, 200)
        if none_c.status != "yok":
            failures.append(f"S7: 2 ada status={none_c.status} beklenen yok")

        write_batch_report(output, all_reports, fixtures)
        if not (output / "rapor.json").exists():
            failures.append("Kök rapor.json eksik")
        if not (output / "rapor.md").exists():
            failures.append("Kök rapor.md eksik")
        for stem in ["grass_tileset", "character_run"]:
            out = output / stem
            if (out / "rapor.json").exists():
                failures.append(f"Sheet altında rapor kalmamalı: {stem}")
            if not (out / "tiles").is_dir():
                failures.append(f"tiles/ eksik: {stem}")

        # --- Senaryo 6: alt klasör yapısı korunmalı ---
        nested = fixtures / "Pack A" / "Resources" / "Trees"
        nested.mkdir(parents=True)
        nested_png = nested / "Tree.png"
        make_9_tile_blob(nested_png)
        pack_root = fixtures / "Pack A"
        found = collect_images(pack_root)
        if nested_png.resolve() not in {p.resolve() for p in found}:
            failures.append("S6: alt klasördeki PNG collect_images ile bulunamadı")
        r6 = process_image(nested_png, output / "nested", input_root=pack_root)
        expected_out = output / "nested" / "Resources" / "Trees" / "Tree"
        if Path(r6["output_dir"]).resolve() != expected_out.resolve():
            failures.append(
                f"S6: çıktı yolu={r6['output_dir']} beklenen {expected_out}"
            )
        if (expected_out / "rapor.json").exists():
            failures.append("S6: sheet altında rapor olmamalı")
        write_batch_report(output / "nested", [r6], pack_root)
        if not (output / "nested" / "rapor.json").exists():
            failures.append("S6: nested kök rapor.json eksik")
        key = relative_output_key(pack_root, nested_png)
        if key != Path("Resources/Trees/Tree"):
            failures.append(f"S6: relative_output_key={key}")

        # Tek dosya girdisi — geriye dönük uyumluluk (düz çıktı)
        single_root = resolve_input_root(nested_png)
        if single_root != nested:
            failures.append("S6b: tek dosya input_root yanlış")
        r6b = process_image(nested_png, output / "single")
        if not (output / "single" / "Tree" / "tiles").is_dir():
            failures.append("S6b: tek dosya girdisinde düz Tree/tiles/ yok")
        if (output / "single" / "Tree" / "rapor.json").exists():
            failures.append("S6b: sheet altında rapor olmamalı")
        write_batch_report(output / "single", [r6b], nested)
        if not (output / "single" / "rapor.json").exists():
            failures.append("S6b: kök rapor.json eksik")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if failures:
        print("BAŞARISIZ:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("Tüm 7 senaryo geçti ✓")
    return 0


def test_pipeline_scenarios():
    """pytest giriş noktası — tüm senaryolar başarılıysa 0 döner."""
    assert run_tests() == 0


if __name__ == "__main__":
    sys.exit(run_tests())
