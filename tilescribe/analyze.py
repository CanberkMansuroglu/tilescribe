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
    parser.add_argument(
        "--no-resolve",
        action="store_true",
        help="Analiz sonrası belirsizleri otomatik VLM (Ollama) ile çözme adımını atla",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Otomatik çözümde kullanılacak Ollama modeli (varsayılan: proje varsayılanı)",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Otomatik çözümde kullanılacak Ollama host adresi",
    )
    parser.add_argument(
        "--max-tiles-per-call",
        type=int,
        default=None,
        help="Otomatik çözümde tek VLM çağrısında sorulacak en fazla belirsiz tile "
             "(1 → tek-tek/debug; boş → proje varsayılanı)",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        help="Otomatik çözümde VLM context penceresi (num_ctx); boş → proje varsayılanı",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Otomatik çözümde modelin 'düşünme' (thinking) çıktısını iste ve göster "
             "(varsayılan KAPALI; yavaşlatır, sadece hata ayıklama için)",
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

    write_batch_report(run_output, reports, input_root)
    print(f"Birleşik rapor: {run_output / 'rapor.json'}")

    # Otomatik Faz 3: belirsizler varsa ve Ollama erişilebilirse VLM'e sor;
    # erişemiyorsa hiç dokunma (belirsizler rapor.json'da olduğu gibi kalır).
    if not args.no_resolve:
        _auto_resolve(
            run_output,
            args.model,
            args.host,
            args.max_tiles_per_call,
            args.num_ctx,
            args.think,
        )

    print("Tamamlandı.")
    return 0


def _auto_resolve(
    run_output: Path,
    model: str | None,
    host: str | None,
    max_per_call: int | None,
    num_ctx: int | None,
    think: bool = False,
) -> None:
    """Analiz sonrası opsiyonel VLM çözümünü tetikle (bağımlılık yoksa nazikçe atla).

    Faz 3 modülleri (`requests` bağımlılığı) yalnızca burada, tembel olarak import
    edilir; böylece saf Faz 1-2 kullanımı bu bağımlılık olmadan da import edilebilir.
    """
    try:
        from tilescribe.config import PHASE3_MAX_TILES_PER_CALL, PHASE3_NUM_CTX
        from tilescribe.refine.ollama import DEFAULT_HOST, DEFAULT_MODEL
        from tilescribe.refine.resolve import auto_resolve_if_available
    except ImportError as exc:
        print(
            f"Not: otomatik VLM çözümü atlandı (bağımlılık eksik: {exc}). "
            f"'pip install requests' sonrası resolve_uncertain.py ile çözebilirsin."
        )
        return

    auto_resolve_if_available(
        run_output,
        model=model or DEFAULT_MODEL,
        host=host or DEFAULT_HOST,
        max_per_call=max_per_call if max_per_call is not None else PHASE3_MAX_TILES_PER_CALL,
        num_ctx=num_ctx if num_ctx is not None else PHASE3_NUM_CTX,
        think=think,
    )


if __name__ == "__main__":
    sys.exit(main())
