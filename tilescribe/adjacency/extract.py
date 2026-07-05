"""Faz 4 orkestrasyonu — adjacency.json üretimi + CLI.

Faz 1-3'ün ürettiği BİR çıktı run klasörünü (rapor.json + tiles/) alır; yalnız
`tileset` tipli blokları işler (animasyon blokları atlanır — komşuluk anlamsız).
Kurallar yalnız AYNI blok içinde aranır (çimle karakter frame'i karşılaştırılmaz).

Üç kanıt kanalı birleştirilir (öncelik: pattern > example > edge), ters-yönlü
simetrik kayıtlar türetilir, iç tutarlılık assert'le doğrulanır ve çelişkiler
`celiski_log.json`'a yazılır. Atomik yazma/idempotency için Faz 3'ün refine/io.py
altyapısı yeniden kullanılır.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from tilescribe.classify.patterns import match_pattern
from tilescribe.config import ADJ_EXAMPLE_MATCH_THRESHOLD
from tilescribe.refine.io import (
    atomic_write_json,
    iter_sheets,
    load_report,
    now_iso,
    resolve_tiles_dir,
)
from tilescribe.adjacency.calibrate import Calibration, calibrate_threshold
from tilescribe.adjacency.channels import (
    Verdict,
    channel_edges,
    channel_example,
    channel_pattern,
    collect_calibration_scores,
)
from tilescribe.adjacency.edges import tile_properties

ADJACENCY_NAME = "adjacency.json"
CONFLICT_LOG_NAME = "celiski_log.json"
SCHEMA_VERSION = 1

# Yalnız bu tip işlenir (rapor.json'daki sheet_type). Animasyon/tek_sprite/belirsiz atlanır.
PROCESSED_SHEET_TYPE = "tileset"
ANIMATION_SHEET_TYPE = "animation"

# Ters yön eşlemesi (kanonik → türetilen)
_REVERSE = {"right": "left", "down": "up"}


@dataclass
class BlockData:
    """İşlenecek tek bir tileset bloğu için toplanan veri."""

    sheet_index: int
    block_id: int
    pattern_name: str | None
    tiles: list[dict] = field(default_factory=list)  # {id, file, size, semantic_tag, props, array}


# --- Rapor → blok verisi toplama --------------------------------------------


def _load_tile_array(path: Path) -> np.ndarray | None:
    try:
        return np.array(Image.open(path).convert("RGBA"))
    except (OSError, ValueError):
        return None


def collect_blocks(data: dict, fmt: str, run_dir: Path) -> tuple[list[BlockData], int]:
    """Raporu tara; yalnız tileset bloklarını (diskteki tile'larıyla) topla.

    Döner: (blok listesi, atlanan_animasyon_blok_sayısı).
    """
    blocks: list[BlockData] = []
    skipped_animation = 0

    for sheet_index, sheet in enumerate(iter_sheets(data, fmt)):
        tiles_dir = resolve_tiles_dir(run_dir, sheet, data, fmt)
        for block in sheet.get("blocks", []):
            sheet_type = block.get("sheet_type")
            if sheet_type == ANIMATION_SHEET_TYPE:
                skipped_animation += 1
                continue
            if sheet_type != PROCESSED_SHEET_TYPE:
                continue

            grid = block.get("grid", {})
            pattern = match_pattern(grid.get("rows", 0), grid.get("cols", 0))
            pattern_name = block.get("pattern") or (pattern.name if pattern else None)

            bd = BlockData(
                sheet_index=sheet_index,
                block_id=block.get("block_id", 0),
                pattern_name=pattern_name,
            )
            for tile in block.get("tiles", []):
                name = tile.get("name", "")
                tpath = tiles_dir / name
                arr = _load_tile_array(tpath)
                if arr is None:
                    continue
                props = tile_properties(arr)
                try:
                    rel = tpath.resolve().relative_to(run_dir.resolve()).as_posix()
                except ValueError:
                    rel = f"tiles/{name}"
                bd.tiles.append(
                    {
                        "id": Path(name).stem,
                        "file": rel,
                        "size": [arr.shape[1], arr.shape[0]],
                        "semantic_tag": tile.get("semantic_tag"),
                        "props": props,
                        "array": arr,
                    }
                )
            if bd.tiles:
                blocks.append(bd)

    return blocks, skipped_animation


# --- Kanal birleştirme + çelişki tespiti ------------------------------------


def _conflict_entry(key, winner: Verdict, other: Verdict) -> dict:
    a, b, direction = key
    return {
        "a": a,
        "b": b,
        "direction": direction,
        "kazanan_kaynak": winner.source,
        "kazanan_karar": "izin" if winner.allowed else "yasak",
        "kazanan_guven": winner.confidence,
        "aykiri_kaynak": other.source,
        "aykiri_karar": "izin" if other.allowed else "yasak",
        "aykiri_skor": other.score,
    }


def merge_channels(
    channels_in_priority: list[dict[tuple[str, str, str], Verdict]],
) -> tuple[dict[tuple[str, str, str], Verdict], list[dict]]:
    """Öncelik sırasındaki kanal verdict'lerini birleştir.

    channels_in_priority: [Kanal1, Kanal2, Kanal3] (boş olanlar da geçilebilir).
    Bir çift için en yüksek öncelikli kanalın kararı geçerlidir; düşük öncelikli
    kanal AYKIRI (izin/yasak) diyorsa çelişki loglanır.

    Döner: (izin verilen kurallar {key: kazanan Verdict}, çelişki kayıtları).
    """
    keys: set[tuple[str, str, str]] = set()
    for ch in channels_in_priority:
        keys.update(ch.keys())

    allowed: dict[tuple[str, str, str], Verdict] = {}
    conflicts: list[dict] = []

    for key in keys:
        present = [ch[key] for ch in channels_in_priority if key in ch]
        winner = present[0]
        for other in present[1:]:
            if other.allowed != winner.allowed:
                conflicts.append(_conflict_entry(key, winner, other))
        if winner.allowed:
            allowed[key] = winner

    return allowed, conflicts


# --- Yön defteri: ters-yönlü simetrik kayıt + tutarlılık --------------------


def _rule_dict(a: str, b: str, direction: str, v: Verdict) -> dict:
    return {
        "a": a,
        "b": b,
        "direction": direction,
        "confidence": round(v.confidence, 4),
        "source": v.source,
        "low_variance_edge": bool(v.low_variance_edge),
    }


def expand_bidirectional(
    allowed: dict[tuple[str, str, str], Verdict],
) -> list[dict]:
    """Kanonik (right/down) kurallardan ters-yönlü (left/up) kayıtları türet.

    "A'nın sağına B" = "B'nin soluna A"; yukarı/aşağı aynı. Tek karşılaştırmadan
    iki kayıt üretilir.
    """
    out: dict[tuple[str, str, str], dict] = {}
    for (a, b, direction), v in allowed.items():
        out[(a, b, direction)] = _rule_dict(a, b, direction, v)
        rev = _REVERSE[direction]
        out[(b, a, rev)] = _rule_dict(b, a, rev, v)
    return list(out.values())


def check_consistency(rules: list[dict]) -> None:
    """Ters-yön simetrisini doğrula (A→right→B ⟺ B→left→A, down⟺up).

    Tutarsızlık bir bug'dır — assert ile yakalanır.
    """
    present = {(r["a"], r["b"], r["direction"]) for r in rules}
    forward = {"right": "left", "down": "up"}
    backward = {"left": "right", "up": "down"}
    for a, b, direction in present:
        if direction in forward:
            rev = (b, a, forward[direction])
            assert rev in present, f"ters kayıt eksik: {(a, b, direction)} var ama {rev} yok"
        elif direction in backward:
            rev = (b, a, backward[direction])
            assert rev in present, f"ters kayıt eksik: {(a, b, direction)} var ama {rev} yok"


# --- Şema kurma + doğrulama --------------------------------------------------


def _tile_public(tile: dict) -> dict:
    """Tile kaydını şemaya uygun (dahili _edges/array olmadan) sözlüğe indir."""
    props = {k: v for k, v in tile["props"].items() if k != "_edges"}
    return {
        "id": tile["id"],
        "file": tile["file"],
        "size": tile["size"],
        "properties": props,
    }


def build_adjacency(
    run_dir: Path,
    blocks: list[BlockData],
    calib: Calibration,
    rules: list[dict],
    skipped_animation: int,
) -> dict:
    """Kanonik adjacency.json sözlüğünü kur."""
    tiles_public: dict[str, dict] = {}
    for bd in blocks:
        for t in bd.tiles:
            tiles_public.setdefault(t["id"], _tile_public(t))

    return {
        "schema_version": SCHEMA_VERSION,
        "source_run": run_dir.name,
        "generated_at": now_iso(),
        "calibration": calib.to_dict(),
        "stats": {
            "processed_blocks": len(blocks),
            "skipped_animation_blocks": skipped_animation,
            "tile_count": len(tiles_public),
            "rule_count": len(rules),
        },
        "tiles": sorted(tiles_public.values(), key=lambda t: t["id"]),
        "rules": sorted(rules, key=lambda r: (r["a"], r["b"], r["direction"])),
    }


_VALID_DIRECTIONS = {"right", "left", "down", "up"}
_VALID_SOURCES = {"pattern", "example", "edge"}


def validate_adjacency(data: dict) -> list[str]:
    """adjacency.json'u şemaya karşı doğrula; hata mesajları listesi döndür (boş = geçerli)."""
    errors: list[str] = []

    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version {SCHEMA_VERSION} olmalı")
    for key in ("source_run", "generated_at", "calibration", "tiles", "rules"):
        if key not in data:
            errors.append(f"eksik anahtar: {key}")

    calib = data.get("calibration", {})
    if not isinstance(calib.get("threshold"), (int, float)):
        errors.append("calibration.threshold sayı olmalı")
    if not isinstance(calib.get("calibrated"), bool):
        errors.append("calibration.calibrated bool olmalı")
    if not isinstance(calib.get("sample_count"), int):
        errors.append("calibration.sample_count int olmalı")

    tile_ids: set[str] = set()
    for t in data.get("tiles", []):
        tid = t.get("id")
        if not isinstance(tid, str):
            errors.append("tile.id string olmalı")
            continue
        tile_ids.add(tid)
        if not isinstance(t.get("file"), str):
            errors.append(f"{tid}: file string olmalı")
        size = t.get("size")
        if not (isinstance(size, list) and len(size) == 2):
            errors.append(f"{tid}: size [w,h] olmalı")
        props = t.get("properties", {})
        mc = props.get("mean_color")
        if not (isinstance(mc, list) and len(mc) == 3):
            errors.append(f"{tid}: properties.mean_color [r,g,b] olmalı")
        if not isinstance(props.get("occupancy"), (int, float)):
            errors.append(f"{tid}: properties.occupancy sayı olmalı")
        for fld in ("edge_signatures", "edge_variance"):
            block = props.get(fld, {})
            if not all(side in block for side in ("top", "right", "bottom", "left")):
                errors.append(f"{tid}: properties.{fld} 4 kenar içermeli")

    present: set[tuple[str, str, str]] = set()
    for r in data.get("rules", []):
        a, b, direction = r.get("a"), r.get("b"), r.get("direction")
        if direction not in _VALID_DIRECTIONS:
            errors.append(f"geçersiz direction: {direction}")
        if r.get("source") not in _VALID_SOURCES:
            errors.append(f"geçersiz source: {r.get('source')}")
        conf = r.get("confidence")
        if not (isinstance(conf, (int, float)) and 0.0 <= conf <= 1.0):
            errors.append(f"geçersiz confidence: {conf}")
        if not isinstance(r.get("low_variance_edge"), bool):
            errors.append("low_variance_edge bool olmalı")
        if tile_ids and (a not in tile_ids or b not in tile_ids):
            errors.append(f"kural bilinmeyen tile referans ediyor: {(a, b)}")
        if isinstance(a, str) and isinstance(b, str) and direction in _VALID_DIRECTIONS:
            present.add((a, b, direction))

    # Ters-yön tutarlılığı
    rev_map = {"right": "left", "left": "right", "down": "up", "up": "down"}
    for a, b, direction in present:
        if (b, a, rev_map[direction]) not in present:
            errors.append(f"ters kayıt eksik: {(a, b, direction)}")

    return errors


# --- Çekirdek akış -----------------------------------------------------------


def extract_adjacency(
    run_dir: Path,
    example_path: Path | None = None,
    per_block: bool = False,
    print_fn=print,
) -> dict:
    """Faz 4 çekirdek akışı — adjacency.json + celiski_log.json yazar, veri döndürür."""
    run_dir = Path(run_dir).resolve()
    data, fmt = load_report(run_dir)
    blocks, skipped_animation = collect_blocks(data, fmt, run_dir)

    if not blocks:
        print_fn("İşlenecek tileset bloğu yok (yalnız tileset tipli bloklar işlenir).")

    # Örnek harita (opsiyonel) — verilirse bir kez yüklenir
    example_rgba = None
    if example_path is not None:
        example_rgba = _load_tile_array(Path(example_path))
        if example_rgba is None:
            print_fn(f"Uyarı: örnek görsel okunamadı, Kanal 2 atlanıyor: {example_path}")

    # 1) Kalibrasyon: kalıp eşleşmiş bloklardan doğru/yanlış kenar skorları topla
    true_scores: list[float] = []
    false_scores: list[float] = []
    for bd in blocks:
        if bd.pattern_name:
            ts, fs = collect_calibration_scores(bd.tiles, bd.pattern_name)
            true_scores.extend(ts)
            false_scores.extend(fs)
    calib = calibrate_threshold(true_scores, false_scores)
    if not calib.calibrated:
        print_fn(f"Uyarı: {calib.warning}")

    # 2) Blok blok kanalları çalıştır + birleştir
    all_rules: list[dict] = []
    all_conflicts: list[dict] = []
    per_block_outputs: list[tuple[BlockData, list[dict]]] = []

    for bd in blocks:
        c1: dict = {}
        c2: dict = {}
        c3: dict = channel_edges(bd.tiles, calib.threshold)

        if bd.pattern_name:
            c1 = channel_pattern(bd.tiles, bd.pattern_name)

        if example_rgba is not None and bd.tiles:
            tile_w, tile_h = bd.tiles[0]["size"]
            c2 = channel_example(
                example_rgba, tile_w, tile_h, bd.tiles, ADJ_EXAMPLE_MATCH_THRESHOLD
            )

        allowed, conflicts = merge_channels([c1, c2, c3])
        block_rules = expand_bidirectional(allowed)
        check_consistency(block_rules)

        all_rules.extend(block_rules)
        all_conflicts.extend(conflicts)
        per_block_outputs.append((bd, block_rules))

    # 3) Global tutarlılık (blok bazlı olsa da bütün küme simetrik olmalı)
    check_consistency(all_rules)

    result = build_adjacency(run_dir, blocks, calib, all_rules, skipped_animation)

    # 4) Atomik yaz
    atomic_write_json(run_dir / ADJACENCY_NAME, result)
    atomic_write_json(run_dir / CONFLICT_LOG_NAME, all_conflicts)

    if per_block:
        _write_per_block(run_dir, per_block_outputs, blocks, calib, skipped_animation)

    _print_summary(print_fn, run_dir, blocks, all_rules, all_conflicts, skipped_animation, calib)
    return result


def _write_per_block(
    run_dir: Path,
    per_block_outputs: list[tuple[BlockData, list[dict]]],
    blocks: list[BlockData],
    calib: Calibration,
    skipped_animation: int,
) -> None:
    """--per-block: her tileset bloğu için ayrı adjacency dosyası yaz."""
    for bd, block_rules in per_block_outputs:
        single = build_adjacency(run_dir, [bd], calib, block_rules, skipped_animation)
        fname = f"adjacency_s{bd.sheet_index}_b{bd.block_id}.json"
        atomic_write_json(run_dir / fname, single)


def _print_summary(print_fn, run_dir, blocks, rules, conflicts, skipped_animation, calib) -> None:
    print_fn("")
    print_fn("Faz 4 tamamlandı:")
    print_fn(f"  İşlenen tileset blok: {len(blocks)}")
    print_fn(f"  Atlanan animasyon blok: {skipped_animation}")
    print_fn(f"  Üretilen komşuluk kuralı: {len(rules)}")
    print_fn(
        f"  Kalibrasyon: eşik={calib.threshold:.3f} "
        f"({'kalibre' if calib.calibrated else 'varsayılan'}, "
        f"örnek={calib.sample_count})"
    )
    if conflicts:
        print_fn(f"  ! Çelişki (kalite-kontrol): {len(conflicts)} → {CONFLICT_LOG_NAME}")
    print_fn(f"  → {run_dir / ADJACENCY_NAME}")


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası."""
    parser = argparse.ArgumentParser(
        description="Faz 4 — isimlendirilmiş tile'lardan komşuluk (adjacency) çıkarımı",
    )
    parser.add_argument("run_dir", help="Faz 1-2 çıktı run klasörü (rapor.json + tiles/ içermeli)")
    parser.add_argument(
        "--example", default=None, help="Opsiyonel örnek harita/demo görseli (Kanal 2)"
    )
    parser.add_argument(
        "--per-block", action="store_true", help="Her tileset bloğu için ayrı adjacency dosyası da yaz"
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        print(f"Hata: klasör bulunamadı: {run_dir}", file=sys.stderr)
        return 1

    example = Path(args.example).resolve() if args.example else None
    try:
        extract_adjacency(run_dir, example_path=example, per_block=args.per_block)
    except FileNotFoundError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
