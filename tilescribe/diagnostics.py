"""Teşhis (diagnostics) katmanı — geliştirme için kompakt, karar-odaklı özet.

`rapor.json` bir ENVANTERdir ("ne üretildi": kaç tile, kaçı isimlendi). Teşhis ise
"NEDEN bu karar verildi ve nerede tereddüt edildi" sorusuna cevap verir. Amaç, gerçek
asset pack'lerde çalıştıktan sonra çıktının bir insana/LLM'e yapıştırılıp hızlı
"burası şüpheli, şuna bak" değerlendirmesi yapılabilmesidir. Bu yüzden:

  - **Tekrarlanabilirlik başlığı** (sürüm + kritik eşikler): çıktının hangi kod ve
    parametreyle üretildiği; yoksa paylaşınca kör kalınır.
  - **Rota dağılımı**: her sheet hangi yoldan geçti (metadata/frame-grid/tam-görsel/
    kör-CC) — bir hatayı teşhisin ilk adımı.
  - **Slice kararı dağılımı**: kaç blok dilimlendi / tek-sprite kaldı / belirsiz.
  - **Dikkat listesi**: SINIRA düşen kararlar (güvenilirlik kapısının hemen altında
    kalan tek-sprite'lar = "aslında dilimlenmeli miydi?" adayları), belirsiz grid'ler,
    konsensüs belirsizleri, bilinmeyen kalıplar. 4400-tile'lık pakette elle bulunamaz.

Bu katman `rapor.json`'a DOKUNMAZ; ayrı `teshis.json` + paste-dostu `teshis.md` üretir.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from tilescribe import __version__
from tilescribe.config import (
    CONSENSUS_FIT_THRESHOLD,
    CONSENSUS_MIN_ISLANDS,
    FULL_IMAGE_MIN_CONFIDENCE,
    GRID_MIN_CONFIDENCE,
    GRID_OK_CONFIDENCE,
    GRID_RELIABILITY_FLOOR,
)

# Dikkat listesi en fazla bu kadar kayıt taşır (paste-dostu kalsın); toplam sayı
# ayrıca `attention_total` alanında verilir.
MAX_ATTENTION = 60

# Tek-sprite kalan bir blok, güvenilirliği bu banttaysa "sınıra düştü" sayılır:
# [FLOOR - band, FLOOR) → dilimlemeye RAMAK kaldı, gözden geçirmeye değer.
NEAR_MISS_BAND = 0.2

# Near-miss bayrağı yalnız kısa kenarı bu eşiğin ÜSTÜNDE olan bloklarda gösterilir.
# Küçük sprite'larda (ikon/dekor, ~14-49px) siluet, önemsiz bir 2-hücre bölmesinde
# içerik kenarına denk geldiği için reliability doğası gereği 0.6-0.75'e çıkar; ama
# bunlar neredeyse her zaman GERÇEK tek sprite'tır → near-miss gürültüdür. Kaçırılmış
# bir grid ancak yeterince büyük bir bloğ­da olası olur; eşik oraya odaklar.
NEAR_MISS_MIN_BLOCK_DIM = 64


def _config_snapshot() -> dict:
    """Çıktıyı üreten kritik eşiklerin anlık görüntüsü (tekrarlanabilirlik)."""
    return {
        "grid_reliability_floor": GRID_RELIABILITY_FLOOR,
        "grid_ok_confidence": GRID_OK_CONFIDENCE,
        "grid_min_confidence": GRID_MIN_CONFIDENCE,
        "full_image_min_confidence": FULL_IMAGE_MIN_CONFIDENCE,
        "consensus_min_islands": CONSENSUS_MIN_ISLANDS,
        "consensus_fit_threshold": CONSENSUS_FIT_THRESHOLD,
    }


def _evidence_score(grid_evidences: dict | None, name: str) -> float | None:
    """grid_evidences.evidences içinden ada göre kanıt skorunu çek (yoksa None)."""
    if not grid_evidences:
        return None
    for ev in grid_evidences.get("evidences", []):
        if ev.get("name") == name:
            return ev.get("score")
    return None


def _block_decision(sheet: dict, block: dict) -> str:
    """Bir bloğun slice kararını mevcut alanlardan çıkar (rapor şemasını değiştirmeden)."""
    st = block.get("sheet_type")
    if st == "metadata":
        return "metadata"
    if st == "belirsiz_grid":
        return "belirsiz_grid"
    if st == "konsensus_belirsiz":
        return "consensus_uncertain"
    consensus_ids = {b.get("block_id") for b in sheet.get("consensus_sliced_blocks", [])}
    if block.get("block_id") in consensus_ids:
        return "consensus_sliced"
    if st == "tek_sprite":
        return "single_sprite"
    grid = block.get("grid", {})
    if grid.get("rows", 0) * grid.get("cols", 0) > 1:
        return "sliced"
    return "single_sprite"


def _block_min_dim(block: dict) -> int:
    """Bloğun kısa kenarı (px). bbox varsa oradan, yoksa grid tile boyutundan."""
    bbox = block.get("bbox", {})
    w, h = bbox.get("width"), bbox.get("height")
    if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
        return min(w, h)
    grid = block.get("grid", {})
    tw = grid.get("tile_width", 0) or 0
    th = grid.get("tile_height", tw) or tw
    return min(tw, th) if tw and th else 0


def _conf_bucket(conf: float) -> str:
    """Güven skorunu kaba banda ata (dağılım özeti için)."""
    if conf >= 0.9:
        return "yuksek(>=0.9)"
    if conf >= 0.6:
        return "orta(0.6-0.9)"
    if conf >= 0.3:
        return "dusuk(0.3-0.6)"
    return "cok_dusuk(<0.3)"


def _attention_for_block(sheet_rel: str, sheet: dict, block: dict, decision: str) -> dict | None:
    """Blok geliştirme açısından "bakılmaya değer" mi? Öyleyse dikkat kaydı üret.

    Öne çıkarılan durumlar: sınıra düşen tek-sprite (dilimlemeye ramak kalmış),
    belirsiz grid, konsensüs belirsizliği, dilimlenip kalıbı bilinmeyen tileset.
    """
    grid = block.get("grid", {})
    ev = block.get("grid_evidences")
    reliability = _evidence_score(ev, "grid_reliability")
    consensus_ch = _evidence_score(ev, "consensus_channel")
    base = {
        "sheet": sheet_rel,
        "block_id": block.get("block_id"),
        "decision": decision,
        "severity": "review",  # varsayılan: gözden geçirmeye değer anomali
        "tile": f"{grid.get('cols', '?')}x{grid.get('rows', '?')}@{grid.get('tile_width', '?')}px",
        "reliability": round(reliability, 3) if isinstance(reliability, (int, float)) else None,
        "consensus_channel": round(consensus_ch, 3)
        if isinstance(consensus_ch, (int, float))
        else None,
    }

    if decision == "belirsiz_grid":
        base["reason"] = "grid belirsiz — dilimlenemedi (metadata/isim ipucu gerekebilir)"
        return base
    if decision == "consensus_uncertain":
        base["reason"] = "konsensüs bir boyut öneriyor ama boyuttan kesin değil (uniform-blok)"
        return base

    if decision == "single_sprite":
        # Sınıra düşen mi? En güçlü kanal FLOOR'un hemen altındaysa öne çıkar.
        best = max(
            [s for s in (reliability, consensus_ch) if isinstance(s, (int, float))],
            default=None,
        )
        near_miss_low = GRID_RELIABILITY_FLOOR - NEAR_MISS_BAND
        if best is not None and near_miss_low <= best < GRID_RELIABILITY_FLOOR:
            # Küçük sprite'larda near-miss gürültüdür (bkz. NEAR_MISS_MIN_BLOCK_DIM):
            # yalnız yeterince büyük bloklarda göster (kaçırılmış grid orada olası).
            if _block_min_dim(block) < NEAR_MISS_MIN_BLOCK_DIM:
                return None
            base["reason"] = (
                f"tek-sprite ama güvenilirlik sınıra yakın ({best:.2f} < "
                f"{GRID_RELIABILITY_FLOOR}) — dilimlenmeli miydi? gözden geçir"
            )
            return base
        return None

    if decision in ("sliced", "consensus_sliced"):
        # Dilimlendi ama kalıbı bilinmiyor VEYA tip güveni çok düşük → şüpheli.
        unknown_tiles = sum(
            1 for t in block.get("tiles", []) if t.get("status") == "bilinmeyen_kalip"
        )
        type_conf = block.get("sheet_type_confidence", 1.0)
        if not block.get("pattern") and unknown_tiles > 0:
            if decision == "consensus_sliced":
                # Konsensüs terrain parçası: dilim DOĞRU, sadece bilinen kalıba
                # oturmuyor → tasarlanmış Faz 3 devri, anomali değil. Düşük öncelik
                # ("info") ki dikkat listesi gerçek sorunlarla sinyal-yoğun kalsın.
                base["severity"] = "info"
                base["reason"] = (
                    f"konsensüs ile dilimlendi, kalıp yok → Faz 3 "
                    f"({unknown_tiles} tile; beklenen terrain devri)"
                )
            else:
                base["reason"] = f"dilimlendi ama kalıp bilinmiyor ({unknown_tiles} tile Faz 3'e)"
            return base
        if isinstance(type_conf, (int, float)) and type_conf < 0.35:
            base["reason"] = f"dilimlendi ama tip güveni düşük ({type_conf:.2f})"
            return base
        return None

    return None


def build_diagnostics(batch: dict) -> dict:
    """Birleşik batch raporundan kompakt teşhis sözlüğü üret."""
    sheets = batch.get("sheets", [])
    routes: Counter[str] = Counter()
    decisions: Counter[str] = Counter()
    conf_buckets: Counter[str] = Counter()

    grid_confs: list[float] = []
    attention: list[dict] = []

    for sheet in sheets:
        routes[sheet.get("route", "unknown")] += 1
        sheet_rel = sheet.get("relative_source", sheet.get("source_file", "?"))

        for block in sheet.get("blocks", []):
            decision = _block_decision(sheet, block)
            decisions[decision] += 1

            grid = block.get("grid", {})
            if not grid.get("from_metadata"):
                conf = grid.get("confidence")
                if isinstance(conf, (int, float)) and grid.get("rows", 0) * grid.get("cols", 0) > 1:
                    grid_confs.append(float(conf))
                    conf_buckets[_conf_bucket(float(conf))] += 1

            item = _attention_for_block(sheet_rel, sheet, block, decision)
            if item is not None:
                attention.append(item)

    grid_conf_stats = {
        "sliced_blocks": len(grid_confs),
        "min": round(min(grid_confs), 3) if grid_confs else None,
        "mean": round(sum(grid_confs) / len(grid_confs), 3) if grid_confs else None,
        "buckets": dict(conf_buckets),
    }

    # Önce gerçek anomaliler (review), sonra beklenen devirler (info) — böylece
    # cap uygulanınca gözden geçirilmesi gerekenler asla düşmez.
    review = [a for a in attention if a.get("severity") != "info"]
    info = [a for a in attention if a.get("severity") == "info"]
    ordered = review + info

    return {
        "tilescribe_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_snapshot": _config_snapshot(),
        "summary": batch.get("summary", {}),
        "routes": dict(routes),
        "slice_decisions": dict(decisions),
        "grid_confidence": grid_conf_stats,
        "attention_total": len(attention),
        "attention_review_total": len(review),
        "attention_info_total": len(info),
        "attention": ordered[:MAX_ATTENTION],
    }


def render_diagnostics_markdown(diag: dict) -> str:
    """Teşhisin paste-dostu markdown gösterimi (LLM'e yapıştırmak için kompakt)."""
    cfg = diag.get("config_snapshot", {})
    summ = diag.get("summary", {})
    gc = diag.get("grid_confidence", {})

    lines = [
        "# tilescribe — Teşhis Özeti",
        "",
        f"**Sürüm:** {diag.get('tilescribe_version', '?')}  ·  "
        f"**Üretim:** {diag.get('generated_at', '?')}",
        "",
        "## Tekrarlanabilirlik (kritik eşikler)",
        "",
        "| Eşik | Değer |",
        "|------|-------|",
        f"| grid_reliability_floor | {cfg.get('grid_reliability_floor')} |",
        f"| grid_ok_confidence | {cfg.get('grid_ok_confidence')} |",
        f"| full_image_min_confidence | {cfg.get('full_image_min_confidence')} |",
        f"| consensus_min_islands | {cfg.get('consensus_min_islands')} |",
        f"| consensus_fit_threshold | {cfg.get('consensus_fit_threshold')} |",
        "",
        "## Genel",
        "",
        f"- Sheet: {summ.get('total_sheets', 0)}  ·  Blok: {summ.get('total_blocks', 0)}"
        f"  ·  Tile: {summ.get('total_tiles', 0)}",
        f"- İsimlendirilmiş: {summ.get('named_tiles', 0)}  ·  Boş: {summ.get('empty_tiles', 0)}"
        f"  ·  Belirsiz: {summ.get('uncertain_tiles', 0)}  ·  Faz 3 kuyruğu: "
        f"{summ.get('phase3_queue_size', 0)}",
        "",
        "## Tespit rotası (sheet dağılımı)",
        "",
    ]
    for route, n in sorted(diag.get("routes", {}).items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{route}`: {n}")

    lines += ["", "## Slice kararı (blok dağılımı)", ""]
    for dec, n in sorted(diag.get("slice_decisions", {}).items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{dec}`: {n}")

    lines += [
        "",
        "## Dilimlenen blok güveni",
        "",
        f"- Dilimlenen blok: {gc.get('sliced_blocks', 0)}  ·  "
        f"min: {gc.get('min')}  ·  ort: {gc.get('mean')}",
    ]
    for bucket, n in sorted(gc.get("buckets", {}).items()):
        lines.append(f"  - {bucket}: {n}")

    attention = diag.get("attention", [])
    review = [a for a in attention if a.get("severity") != "info"]
    info = [a for a in attention if a.get("severity") == "info"]
    review_total = diag.get("attention_review_total", len(review))
    info_total = diag.get("attention_info_total", len(info))

    def _fmt(item: dict) -> str:
        rel = _evfmt(item.get("reliability"))
        cons = _evfmt(item.get("consensus_channel"))
        return (
            f"- `{item.get('sheet')}` blok {item.get('block_id')} "
            f"[{item.get('decision')}] {item.get('tile')} "
            f"(rel={rel}, cons={cons}): {item.get('reason')}"
        )

    lines += ["", f"## Dikkat — gözden geçir ({review_total} kayıt)", ""]
    if not review:
        lines.append("- (gözden geçirilmesi gereken anomali yok — temiz)")
    else:
        lines.extend(_fmt(item) for item in review)

    lines += ["", f"## Bilgi — beklenen Faz 3 devri ({info_total} kayıt)", ""]
    if not info:
        lines.append("- (yok)")
    else:
        lines.extend(_fmt(item) for item in info)

    return "\n".join(lines)


def _evfmt(v) -> str:
    """Kanıt skorunu kısa göster (None → '-')."""
    return f"{v:.2f}" if isinstance(v, (int, float)) else "-"
