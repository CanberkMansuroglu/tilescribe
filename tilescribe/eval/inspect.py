"""Tek-görsel karar izleyici — "neden bu kararı verdi?" (paste-dostu).

Teşhis (teshis.md) tüm koşuyu özetler; bu araç ise TEK bir görselin karar yolunu
adım adım döker: boyut, arka plan, CC blokları, frame-grid/detect_grid sonuçları,
güvenilirlik kanalları, konsensüs ve nihai slice kararı. Ayrıca **az-dilimleme
(under-segmentation) şüphesi** için ek sinyaller hesaplar: içeriğin otokorelasyon
periyodu ve iç CC sayısı — "aslında daha ince bir grid mi vardı?" sorusuna ipucu.

Kullanım:
    python -m tilescribe.eval.inspect "assets/input/.../Spring Crops.png"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tilescribe.decisions import decide_block_grid
from tilescribe.detect.blocks import ImageBlock, merge_strip_blocks, split_into_blocks
from tilescribe.detect.grid import (
    compute_grid_consensus,
    detect_frame_grid,
    detect_grid,
    grid_occupied_count,
    grid_reliability,
)
from tilescribe.detect.grid.base import autocorr_period
from tilescribe.image_utils import content_mask, detect_background_color


def _axis_profiles(pixels: np.ndarray, bg_color) -> tuple[np.ndarray, np.ndarray]:
    """İçerik gradyanının eksen projeksiyonu (otokorelasyon periyodu için)."""
    mask = content_mask(pixels, bg_color)
    rgb = pixels[:, :, :3].astype(np.float32)
    col = np.zeros(pixels.shape[1], dtype=np.float32)
    row = np.zeros(pixels.shape[0], dtype=np.float32)
    if pixels.shape[1] > 1:
        d = np.abs(rgb[:, 1:, :] - rgb[:, :-1, :]).mean(axis=2)
        v = mask[:, 1:] | mask[:, :-1]
        cnt = v.sum(axis=0)
        col[1:] = np.where(cnt > 0, (d * v).sum(axis=0) / np.maximum(cnt, 1), 0.0)
    if pixels.shape[0] > 1:
        d = np.abs(rgb[1:, :, :] - rgb[:-1, :, :]).mean(axis=2)
        v = mask[1:, :] | mask[:-1, :]
        cnt = v.sum(axis=1)
        row[1:] = np.where(cnt > 0, (d * v).sum(axis=1) / np.maximum(cnt, 1), 0.0)
    return col, row


def _under_seg_hint(pixels: np.ndarray, bg_color) -> str:
    """Bir bloğun içinde tekrar eden ince yapı (kaçırılmış grid) var mı ipucu."""
    col, row = _axis_profiles(pixels, bg_color)
    pc, pr = autocorr_period(col), autocorr_period(row)
    h, w = pixels.shape[:2]
    reps_x = f"{w // pc}" if pc else "-"
    reps_y = f"{h // pr}" if pr else "-"
    return (
        f"otokorelasyon periyot col={pc or '-'} (≈{reps_x} tekrar), "
        f"row={pr or '-'} (≈{reps_y} tekrar)"
    )


def explain_image(path: Path, print_fn=print) -> None:
    """Bir görselin tüm karar izini yazdır."""
    arr = np.array(Image.open(path).convert("RGBA"))
    h, w = arr.shape[:2]
    bg = detect_background_color(arr)

    print_fn(f"# Açıkla: {path.name}")
    print_fn(f"boyut: {w}x{h}  ·  arka plan: {bg if bg is not None else 'şeffaf'}")

    # 1) Frame-grid yolu
    fg = detect_frame_grid(arr, bg_color=bg)
    if fg is not None:
        occ = grid_occupied_count(arr, fg, bg)
        print_fn(
            f"[frame_grid] BULUNDU → {fg.cols}x{fg.rows} @ {fg.tile_width}px "
            f"(dolu hücre={occ}, conf={fg.confidence:.2f})"
        )
        print_fn(f"  ⓘ frame-grid seçilirse tüm görsel {fg.rows*fg.cols} hücreye bölünür")
    else:
        print_fn("[frame_grid] yok (gutter'lı sabit hücre bulunamadı)")

    # 2) Tam-görsel grid
    fullg = detect_grid(arr, bg_color=bg)
    rel_full = grid_reliability(arr, fullg, bg)
    print_fn(
        f"[full detect_grid] {fullg.cols}x{fullg.rows} @ {fullg.tile_width}px "
        f"pad={fullg.padding} conf={fullg.confidence:.2f} status={fullg.status} "
        f"→ reliability={rel_full:.2f}"
    )
    print_fn(f"  ⓘ tüm-görsel {_under_seg_hint(arr, bg)}")

    # 3) CC blokları
    blocks = split_into_blocks(Image.fromarray(arr, "RGBA"))
    if not blocks:
        blocks = [ImageBlock(1, 0, 0, w, h, arr)]
    else:
        blocks = merge_strip_blocks(blocks, arr)
    print_fn(f"[CC blokları] {len(blocks)} blok")

    # 4) Konsensüs (3+ blok)
    consensus = None
    if len(blocks) >= 3:
        consensus = compute_grid_consensus([(b.width, b.height) for b in blocks], w, h)
        print_fn(
            f"[konsensüs] T={consensus.tile_size} status={consensus.status} "
            f"decisive={consensus.decisive} fit={consensus.fit_count}/{consensus.total_islands}"
        )

    # 5) Blok blok karar
    for i, b in enumerate(blocks):
        dg = detect_grid(b.pixels, bg_color=bg)
        dec = decide_block_grid(b.pixels, dg, bg, consensus)
        rel = grid_reliability(b.pixels, dec.grid, bg)
        verdict = "TEK-SPRITE" if dec.is_single else "DİLİMLENDİ"
        print_fn(
            f"  blok {i}: {b.width}x{b.height} @({b.x},{b.y}) → {verdict}  "
            f"grid={dec.grid.cols}x{dec.grid.rows}@{dec.grid.tile_width}px "
            f"rel={rel:.2f} cons_ch={dec.consensus_channel:.2f}"
        )
        if dec.is_single:
            # Az-dilimleme şüphesi: tek-sprite ama içeride tekrar eden yapı var mı?
            print_fn(f"      ⚠ under-seg? {_under_seg_hint(b.pixels, bg)}")


def main(argv: list[str] | None = None) -> int:
    """CLI: bir görselin karar izini yazdır."""
    parser = argparse.ArgumentParser(
        description="Tek görselin slice karar izini döker (neden bu karar?)",
    )
    parser.add_argument("image", help="İncelenecek görsel (tam yol)")
    args = parser.parse_args(argv)

    path = Path(args.image)
    if not path.is_file():
        print(f"Hata: dosya bulunamadı: {path}", file=sys.stderr)
        return 1
    explain_image(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
