"""Sprite/Tileset analiz pipeline CLI — Faz 1 & 2 giriş noktası.

Kullanım:
    python analyze.py <assets/input altındaki dosya veya klasör adı>

Örnek:
    python analyze.py Tilemap_Flat.png
    python analyze.py Tiny\\ Swords

Girdi: assets/input/  ·  Çıktı: assets/output/<isim>_YYYYMMDD_HHMMSS/

Bu dosya yalnızca CLI kabuğudur: argümanları çözer, görselleri toplar ve her
birini pipeline.process_image ile işleyip birleşik raporu yazar. Asıl akış
pipeline.py'de, rapor render'ı report.py'de, yol çözümleme paths.py'dedir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tilescribe.paths import (
    DEFAULT_OUTPUT_DIR,
    collect_images,
    relative_output_key,
    resolve_input_arg,
    resolve_input_root,
    resolve_output_dir,
    resolve_run_output_dir,
)
from tilescribe.pipeline import process_image
from tilescribe.report import build_batch_report, write_batch_report, write_single_report

# Geriye dönük uyumluluk: bu isimler eskiden analyze.py içindeydi ve testler ile
# yardımcı scriptler `from analyze import ...` ile alıyor. Yeni yerlerinden
# yeniden ihraç edilirler.
__all__ = [
    "collect_images",
    "relative_output_key",
    "resolve_input_root",
    "resolve_output_dir",
    "resolve_run_output_dir",
    "process_image",
    "build_batch_report",
    "write_batch_report",
    "write_single_report",
    "main",
]


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası."""
    parser = argparse.ArgumentParser(
        description="Sprite/tileset analiz pipeline — Faz 1 (dilimleme) & Faz 2 (sınıflandırma)",
    )
    parser.add_argument(
        "input",
        help="assets/input altındaki dosya veya klasör adı (ör. Tilemap_Flat.png)",
    )
    args = parser.parse_args(argv)

    try:
        input_path = resolve_input_arg(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1

    images = collect_images(input_path)
    if not images:
        print("İşlenecek görsel bulunamadı.", file=sys.stderr)
        return 1

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_output = resolve_run_output_dir(input_path)
    run_output.mkdir(parents=True, exist_ok=True)
    input_root = resolve_input_root(input_path)
    single_file = input_path.is_file()

    print(f"{len(images)} görsel işlenecek → {run_output}")
    reports: list[dict] = []
    for img_path in images:
        rel_src = img_path.resolve().relative_to(input_root)
        print(f"  İşleniyor: {rel_src}")
        if single_file:
            report = process_image(
                img_path,
                run_output,
                input_root=input_root,
                out_dir=run_output,
            )
        else:
            report = process_image(img_path, run_output, input_root=input_root)
        reports.append(report)
        s = report["summary"]
        out_rel = Path(report["output_dir"]).relative_to(run_output.resolve())
        print(f"    → çıktı: {out_rel}/")
        print(
            f"    ✓ {s.get('named_tiles', 0)} isimlendirildi, "
            f"{s.get('uncertain_tiles', 0)} belirsiz, "
            f"Faz 3 kuyruğu: {s.get('phase3_queue_size', 0)}"
        )

    diagnostics = write_batch_report(run_output, reports, input_root)
    print(f"Birleşik rapor: {run_output / 'rapor.json'}")
    print(f"Teşhis özeti  : {run_output / 'teshis.md'} (bana paylaşmak için ideal)")
    _print_diagnostics_digest(diagnostics)

    print("Tamamlandı.")
    return 0


def _print_diagnostics_digest(diag: dict) -> None:
    """CLI sonunda tek bakışta teşhis: rota + slice kararı + dikkat sayısı."""
    routes = diag.get("routes", {})
    decisions = diag.get("slice_decisions", {})
    print("\n── Teşhis ──────────────────────────────")
    if routes:
        route_str = ", ".join(f"{k}={v}" for k, v in sorted(routes.items(), key=lambda kv: -kv[1]))
        print(f"  Rota      : {route_str}")
    if decisions:
        dec_str = ", ".join(f"{k}={v}" for k, v in sorted(decisions.items(), key=lambda kv: -kv[1]))
        print(f"  Slice     : {dec_str}")
    gc = diag.get("grid_confidence", {})
    if gc.get("sliced_blocks"):
        print(
            f"  Grid güven: min={gc.get('min')} ort={gc.get('mean')} "
            f"({gc.get('sliced_blocks')} blok)"
        )
    review = diag.get("attention_review_total", diag.get("attention_total", 0))
    info = diag.get("attention_info_total", 0)
    if review:
        suffix = f" (+{info} bilgi)" if info else ""
        print(f"  ⚠ Dikkat  : {review} gözden geçir{suffix} → teshis.md")
    elif info:
        print(f"  ✓ Dikkat  : anomali yok ({info} beklenen Faz 3 devri)")
    else:
        print("  ✓ Dikkat  : sınır durumu yok")
    print("────────────────────────────────────────")


if __name__ == "__main__":
    sys.exit(main())
