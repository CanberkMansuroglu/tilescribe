"""Faz 3.6 — manuel cloud cevaplarını geri besle.

Kullanım:
    python apply_cloud_answers.py <run_klasoru> <doldurulmus_cevap.json>

resolve_uncertain.py'nin ürettiği cloud kuyruğundaki `cevap_sablonu.json`
kullanıcı tarafından (Claude/ChatGPT çıktısıyla) doldurulduktan sonra bu script
ilgili tile dosyalarını yeniden adlandırır ve rapor.json'ı günceller. İnsan
onayı en yüksek güven sayılır (phase3_confidence = 1.0).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tilescribe.refine.io import (
    append_change_log,
    is_already_resolved,
    iter_sheets,
    load_report,
    now_iso,
    save_report,
    safe_rename,
)
from tilescribe.naming import build_new_name, sanitize_label
from tilescribe.refine.resolve import CLOUD_QUEUE_DIRNAME, QUEUE_INDEX_NAME


def _load_answers(path: Path) -> dict[int, str]:
    """Doldurulmuş cevap dosyasını {tile_number: label} sözlüğüne çevir.

    Hem [{"tile_number": N, "label": ".."}] listesini hem de {"N": ".."}
    sözlük biçimini kabul eder; boş label'lar atlanır.
    """
    ham = json.loads(Path(path).read_text(encoding="utf-8"))
    cevaplar: dict[int, str] = {}

    if isinstance(ham, list):
        for item in ham:
            if not isinstance(item, dict):
                continue
            no = item.get("tile_number")
            label = (item.get("label") or "").strip()
            if no is not None and label:
                cevaplar[int(no)] = label
    elif isinstance(ham, dict):
        for no, label in ham.items():
            label = (label or "").strip() if isinstance(label, str) else ""
            if label:
                cevaplar[int(no)] = label

    return cevaplar


def _find_tile(data: dict, fmt: str, sheet_index: int, block_id: int, name: str) -> dict | None:
    """Rapordaki tile kaydını sheet_index + block_id + isimle bul."""
    for i, sheet in enumerate(iter_sheets(data, fmt)):
        if i != sheet_index:
            continue
        for block in sheet.get("blocks", []):
            if block.get("block_id") != block_id:
                continue
            for tile in block.get("tiles", []):
                if tile.get("name") == name:
                    return tile
    return None


def apply_answers(run_dir: Path, answers_path: Path, print_fn=print) -> dict:
    """Cloud cevaplarını uygula — test edilebilir çekirdek.

    Döner: özet sözlüğü (uygulanan / atlanan sayıları).
    """
    run_dir = Path(run_dir)
    queue_dir = run_dir / CLOUD_QUEUE_DIRNAME
    index_path = queue_dir / QUEUE_INDEX_NAME
    if not index_path.exists():
        raise FileNotFoundError(
            f"Kuyruk indeksi bulunamadı: {index_path} "
            f"(önce resolve_uncertain.py çalıştırılmalı)"
        )

    index = json.loads(index_path.read_text(encoding="utf-8"))
    cevaplar = _load_answers(answers_path)
    data, fmt = load_report(run_dir)

    kullanilan_adlar: set[str] = set()
    uygulanan = 0
    atlanan = 0

    for no_str, kimlik in index.items():
        no = int(no_str)
        label = cevaplar.get(no)
        if not label:
            atlanan += 1
            continue

        tile = _find_tile(
            data, fmt, kimlik["sheet_index"], kimlik["block_id"], kimlik["tile"]
        )
        if tile is None:
            print_fn(f"  ! #{no}: tile bulunamadı ({kimlik['tile']}) — atlanıyor")
            atlanan += 1
            continue

        # İdempotency: zaten çözülmüşse tekrar uygulama
        if is_already_resolved(tile):
            atlanan += 1
            continue

        # tiles_dir DAİMA run_dir içinden kurulur (yanlış/başka klasör riski yok).
        # Yeni format "tiles_rel" (göreli); eski indekslerle uyum için fallback.
        tiles_rel = kimlik.get("tiles_rel", "tiles")
        tiles_dir = (run_dir / tiles_rel).resolve()
        try:
            tiles_dir.relative_to(run_dir.resolve())
        except ValueError:
            tiles_dir = run_dir / "tiles"
        eski_ad = tile["name"]
        hedef_ad = build_new_name(eski_ad, label)
        yeni_ad = safe_rename(tiles_dir, eski_ad, hedef_ad, kullanilan_adlar)

        tile["name"] = yeni_ad
        tile["status"] = "named"
        tile["semantic_tag"] = sanitize_label(label)
        tile["phase3_source"] = "manuel_cloud"
        tile["phase3_confidence"] = 1.0  # insan onayı = en yüksek güven

        append_change_log(
            run_dir,
            {
                "zaman": now_iso(),
                "sheet_index": kimlik["sheet_index"],
                "block_id": kimlik["block_id"],
                "eski_isim": eski_ad,
                "yeni_isim": yeni_ad,
                "label": tile["semantic_tag"],
                "kaynak": "manuel_cloud",
                "confidence": 1.0,
            },
        )
        print_fn(f"  ✓ #{no} → {yeni_ad}")
        uygulanan += 1

    # Güncellenmiş raporu atomik yaz (rapor.json bozulmadan)
    save_report(run_dir, data)

    print_fn("")
    print_fn(f"Uygulandı: {uygulanan}, atlandı (boş/çözülmüş): {atlanan}")
    return {"uygulanan": uygulanan, "atlanan": atlanan}


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası."""
    parser = argparse.ArgumentParser(
        description="Faz 3.6 — manuel cloud cevaplarını rapora ve dosya adlarına uygula",
    )
    parser.add_argument("run_dir", help="Faz 1-2 çıktı run klasörü")
    parser.add_argument("answers", help="Doldurulmuş cevap JSON dosyası (cevap_sablonu.json)")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    answers_path = Path(args.answers).resolve()
    if not run_dir.is_dir():
        print(f"Hata: klasör bulunamadı: {run_dir}", file=sys.stderr)
        return 1
    if not answers_path.is_file():
        print(f"Hata: cevap dosyası bulunamadı: {answers_path}", file=sys.stderr)
        return 1

    try:
        apply_answers(run_dir, answers_path)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
