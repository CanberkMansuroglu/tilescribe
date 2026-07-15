"""Rapor kurma, özetleme ve render (JSON + Markdown).

Rapor verisi düz `dict` olarak taşınır (JSON'a birebir serialize edilir);
buradaki fonksiyonlar bu dict'i inşa eder, özetler ve insan-okunur çıktıya
dönüştürür. Şema tanımları models.py'dedir.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from tilescribe.diagnostics import build_diagnostics, render_diagnostics_markdown
from tilescribe.models import BatchSummary, SheetSummary


def build_summary(report: dict) -> dict:
    """Tek sheet raporu için kısa özet istatistikler."""
    summary = SheetSummary(
        total_blocks=len(report.get("blocks", [])),
        phase3_queue_size=len(report.get("uncertain_for_phase3", [])),
        metadata_used=report.get("metadata_used", False),
    )

    for block in report.get("blocks", []):
        for tile in block.get("tiles", []):
            summary.total_tiles += 1
            status = tile.get("status", "")
            if status == "named":
                summary.named_tiles += 1
            elif status == "empty":
                summary.empty_tiles += 1
            else:
                summary.uncertain_tiles += 1

    return summary.to_dict()


def _merge_summaries(reports: list[dict]) -> dict:
    """Birden fazla sheet raporunun özet istatistiklerini birleştir."""
    merged = BatchSummary(total_sheets=len(reports))
    for report in reports:
        s = report.get("summary", {})
        merged.total_blocks += s.get("total_blocks", 0)
        merged.total_tiles += s.get("total_tiles", 0)
        merged.named_tiles += s.get("named_tiles", 0)
        merged.empty_tiles += s.get("empty_tiles", 0)
        merged.uncertain_tiles += s.get("uncertain_tiles", 0)
        merged.phase3_queue_size += s.get("phase3_queue_size", 0)
        if s.get("metadata_used"):
            merged.metadata_sheets += 1
    return merged.to_dict()


def build_batch_report(
    reports: list[dict],
    output_root: Path,
    input_root: Path,
) -> dict:
    """Tüm sheet raporlarını tek bir kök raporda birleştir."""
    return {
        "input_root": str(input_root.resolve()),
        "output_dir": str(output_root.resolve()),
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "summary": _merge_summaries(reports),
        "sheets": reports,
    }


def write_batch_report(output_root: Path, reports: list[dict], input_root: Path) -> dict:
    """Birleşik raporu (envanter) + teşhis (karar-odaklı özet) çıktı köküne yaz.

    Yazılan dosyalar:
      - rapor.json / rapor.md  → tam envanter (mevcut davranış, korunur).
      - teshis.json / teshis.md → kompakt, paylaşıma uygun teşhis (rota + slice
        kararı dağılımı + sınıra düşen kararların dikkat listesi + eşik snapshot).

    Döner: teşhis sözlüğü (CLI kompakt özeti buradan basar).
    """
    batch = build_batch_report(reports, output_root, input_root)
    json_path = output_root / "rapor.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(batch, f, indent=2, ensure_ascii=False)

    md_path = output_root / "rapor.md"
    md_path.write_text(render_batch_markdown_report(batch), encoding="utf-8")

    diagnostics = build_diagnostics(batch)
    with open(output_root / "teshis.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2, ensure_ascii=False)
    (output_root / "teshis.md").write_text(
        render_diagnostics_markdown(diagnostics), encoding="utf-8"
    )
    return diagnostics


def write_single_report(out_dir: Path, report: dict) -> None:
    """Tek sheet raporunu yaz (test/yardımcı kullanım)."""
    json_path = out_dir / "rapor.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md_path = out_dir / "rapor.md"
    md_path.write_text(render_markdown_report(report), encoding="utf-8")


def render_batch_markdown_report(batch: dict) -> str:
    """Birleşik kök rapor — tüm sheet'ler tek dosyada."""
    summary = batch.get("summary", {})
    lines = [
        "# tilescribe — Analiz Raporu",
        "",
        f"**Girdi kökü:** `{batch.get('input_root', '?')}`",
        f"**Çıktı klasörü:** `{batch.get('output_dir', '?')}`",
        f"**İşlem zamanı:** {batch.get('processed_at', '?')}",
        "",
        "## Genel Özet",
        "",
        "| Metrik | Değer |",
        "|--------|-------|",
        f"| Sheet sayısı | {summary.get('total_sheets', 0)} |",
        f"| Blok sayısı | {summary.get('total_blocks', 0)} |",
        f"| Toplam tile | {summary.get('total_tiles', 0)} |",
        f"| İsimlendirilmiş | {summary.get('named_tiles', 0)} |",
        f"| Boş tile | {summary.get('empty_tiles', 0)} |",
        f"| Belirsiz (Faz 3) | {summary.get('uncertain_tiles', 0)} |",
        f"| Faz 3 kuyruğu | {summary.get('phase3_queue_size', 0)} |",
        f"| Metadata kullanan sheet | {summary.get('metadata_sheets', 0)} |",
        "",
    ]

    for sheet in batch.get("sheets", []):
        rel = sheet.get("relative_source", sheet.get("source_file", "?"))
        s = sheet.get("summary", {})
        lines.append(f"## `{rel}`")
        lines.append("")
        lines.append(f"- Çıktı: `{sheet.get('output_dir', '?')}`")
        lines.append(
            f"- {s.get('named_tiles', 0)} isimlendirildi, "
            f"{s.get('uncertain_tiles', 0)} belirsiz, "
            f"Faz 3 kuyruğu: {s.get('phase3_queue_size', 0)}"
        )
        cons = sheet.get("grid_consensus")
        if cons and cons.get("status") == "ok" and cons.get("decisive"):
            sliced = len(sheet.get("consensus_sliced_blocks", []))
            lines.append(
                f"- Global konsensüs: {cons['tile_size']}px "
                f"({cons['fit_count']}/{cons['total_islands']} ada) → "
                f"{sliced} blok konsensüs yoluyla dilimlendi"
            )
        elif cons and cons.get("status") == "belirsiz":
            lines.append(
                f"- Global konsensüs belirsiz (öneri {cons['tile_size']}px, "
                f"boyuttan çözülemedi) → bloklar `konsensus_belirsiz` işaretli"
            )
        lines.append("")

        for block in sheet.get("blocks", []):
            grid = block.get("grid", {})
            if grid.get("from_metadata"):
                detail = f"metadata ({grid.get('frame_count', 0)} frame)"
            else:
                detail = (
                    f"{grid.get('cols', '?')}x{grid.get('rows', '?')} "
                    f"@ {grid.get('tile_width', '?')}px"
                )
            pattern = f", kalıp `{block['pattern']}`" if block.get("pattern") else ""
            lines.append(
                f"- Blok {block.get('block_id', '?')}: "
                f"{block.get('sheet_type', '?')} — {detail}{pattern}"
            )
        lines.append("")

    return "\n".join(lines)


def render_markdown_report(report: dict) -> str:
    """İnsan okunabilir markdown özet (tek sheet)."""
    summary = report.get("summary", {})
    lines = [
        "# tilescribe — Analiz Raporu",
        "",
        f"**Kaynak:** `{report.get('source_file', '?')}`",
        f"**Çıktı klasörü:** `{report.get('output_dir', '?')}`",
        f"**İşlem zamanı:** {report.get('processed_at', '?')}",
        f"**Metadata kullanıldı:** {'Evet' if report.get('metadata_used') else 'Hayır'}",
        "",
        "## Özet",
        "",
        "| Metrik | Değer |",
        "|--------|-------|",
        f"| Blok sayısı | {summary.get('total_blocks', 0)} |",
        f"| Toplam tile | {summary.get('total_tiles', 0)} |",
        f"| İsimlendirilmiş | {summary.get('named_tiles', 0)} |",
        f"| Boş tile | {summary.get('empty_tiles', 0)} |",
        f"| Belirsiz (Faz 3) | {summary.get('uncertain_tiles', 0)} |",
        f"| Faz 3 kuyruğu | {summary.get('phase3_queue_size', 0)} |",
        "",
    ]

    for block in report.get("blocks", []):
        lines.append(f"## Blok {block.get('block_id', '?')}")
        lines.append("")
        grid = block.get("grid", {})
        if grid.get("from_metadata"):
            lines.append(f"- Kaynak: metadata ({grid.get('frame_count', 0)} frame)")
        else:
            lines.append(
                f"- Grid: {grid.get('cols', '?')}x{grid.get('rows', '?')} "
                f"@ {grid.get('tile_width', '?')}px "
                f"(padding={grid.get('padding', 0)}, güven={grid.get('confidence', 0):.2f})"
            )
        lines.append(f"- Tip: {block.get('sheet_type', '?')}")
        if block.get("pattern"):
            lines.append(f"- Kalıp: `{block['pattern']}`")
        lines.append("")

        for tile in block.get("tiles", [])[:20]:
            conf = tile.get("confidence", 0)
            lines.append(
                f"  - `{tile.get('name')}` — {tile.get('status')} (güven: {conf:.2f})"
            )
        if len(block.get("tiles", [])) > 20:
            lines.append(f"  - ... ve {len(block['tiles']) - 20} tile daha")
        lines.append("")

    phase3 = report.get("uncertain_for_phase3", [])
    if phase3:
        lines.append("## Faz 3 Kuyruğu (belirsiz)")
        lines.append("")
        for item in phase3[:30]:
            lines.append(f"- {item.get('reason')}: blok {item.get('block_id')} "
                         f"{item.get('tile', '')}")
        if len(phase3) > 30:
            lines.append(f"- ... ve {len(phase3) - 30} kayıt daha")

    return "\n".join(lines)
