"""Sprite/Tileset analiz pipeline CLI — Faz 1 & 2 giriş noktası.

Kullanım:
    python analyze.py <assets/input altındaki dosya veya klasör adı>

Örnek:
    python analyze.py Tilemap_Flat.png
    python analyze.py Tiny\\ Swords

Girdi: assets/input/  ·  Çıktı: assets/output/<isim>_YYYYMMDD_HHMMSS/

Faz 3+ için classifier.classify_tile() hook'u hazır; vision model henüz bağlanmadı.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from block_splitter import ImageBlock, merge_strip_blocks, split_into_blocks
from classifier import (
    BlockClassification,
    NamingStatus,
    SheetType,
    classify_block,
    derive_base_name,
)
from grid_detector import (
    GridConsensus,
    _find_transparent_bands,
    compute_grid_consensus,
    consensus_reliability,
    detect_frame_grid,
    detect_grid,
    grid_from_tile_size,
    grid_occupied_count,
    grid_reliability,
    is_empty_tile,
    slice_grid,
)
from image_utils import content_mask, detect_background_color

# Bir grid'in "gerçek grid" (dilimlenmeli) sayılması için gereken en düşük
# güvenilirlik. Bu eşiğin altındaki bloklar dilimlenmez, tek sprite olarak
# çıkarılır. Ölçümlerde gerçek tek sprite'lar ≤0.71, gerçek grid'ler ~1.0.
_GRID_RELIABILITY_FLOOR = 0.8
from metadata_reader import MetadataResult, read_metadata


# Desteklenen görsel uzantıları
IMAGE_EXTENSIONS = {".png", ".webp", ".gif", ".bmp"}

# Sabit girdi/çıktı kökleri (proje köküne göre)
_PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = _PROJECT_ROOT / "assets" / "input"
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "assets" / "output"


def resolve_input_root(input_path: Path) -> Path:
    """Girdi kökünü belirle: klasör ise kendisi, tek dosya ise parent klasörü."""
    input_path = input_path.resolve()
    if input_path.is_file():
        return input_path.parent
    return input_path


def relative_output_key(input_root: Path, image_path: Path) -> Path:
    """Girdi köküne göre çıktı alt yolu (uzantısız dosya adı dahil)."""
    rel = image_path.resolve().relative_to(input_root.resolve())
    return rel.with_suffix("")


def resolve_input_arg(name: str) -> Path:
    """assets/input altında dosya veya klasör yolunu çöz."""
    input_root = DEFAULT_INPUT_DIR.resolve()
    candidate = (DEFAULT_INPUT_DIR / name).resolve()

    try:
        candidate.relative_to(input_root)
    except ValueError as exc:
        raise ValueError(
            f"Girdi yalnızca {DEFAULT_INPUT_DIR} altında olabilir: {name!r}"
        ) from exc

    if candidate.exists():
        return candidate

    # Uzantısız dosya adı verilmiş olabilir (ör. Tilemap_Flat)
    if candidate.suffix == "":
        for ext in sorted(IMAGE_EXTENSIONS):
            with_ext = candidate.with_suffix(ext)
            if with_ext.is_file():
                return with_ext

    raise FileNotFoundError(
        f"Girdi bulunamadı: {name!r} ({DEFAULT_INPUT_DIR} altında arandı)"
    )


def resolve_run_output_dir(input_path: Path) -> Path:
    """Koşu çıktı klasörü: assets/output/<dosya_veya_klasör_adı>_YYYYMMDD_HHMMSS."""
    stem = input_path.stem if input_path.is_file() else input_path.name
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = DEFAULT_OUTPUT_DIR / f"{stem}_{stamp}"
    counter = 2
    while candidate.exists():
        candidate = DEFAULT_OUTPUT_DIR / f"{stem}_{stamp}_{counter}"
        counter += 1
    return candidate


def resolve_output_dir(output_root: Path, stem: str) -> Path:
    """Görsel için çıktı klasörünü belirle; varsa tarih-saat ekiyle yenisini üret.

    Böylece aynı görseli tekrar işlerken önceki sonuçların üzerine yazılmaz;
    "nereden nereye geldik" karşılaştırması için her koşu ayrı klasörde kalır.
    """
    out_dir = output_root / stem
    if not out_dir.exists():
        return out_dir

    # Çakışma: <isim>_YYYYMMDD_HHMMSS ekle. Aynı saniyede ikinci koşu olursa sayaç ekle.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = output_root / f"{stem}_{stamp}"
    counter = 2
    while candidate.exists():
        candidate = output_root / f"{stem}_{stamp}_{counter}"
        counter += 1
    return candidate


def process_image(
    image_path: Path,
    output_root: Path,
    input_root: Path | None = None,
    out_dir: Path | None = None,
) -> dict:
    """Tek bir sprite sheet'i işle; rapor dict döndür (dosyaya yazmaz)."""
    image_path = image_path.resolve()
    if input_root is None:
        input_root = image_path.parent
    if out_dir is None:
        rel_key = relative_output_key(input_root, image_path)
        out_dir = resolve_output_dir(output_root / rel_key.parent, rel_key.name)
    else:
        out_dir = out_dir.resolve()
    tiles_dir = out_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGBA")
    report: dict = {
        "source_file": str(image_path),
        "relative_source": str(image_path.resolve().relative_to(input_root.resolve())),
        "output_dir": str(out_dir),
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "metadata_used": False,
        "blocks": [],
        "uncertain_for_phase3": [],
        "summary": {},
    }

    # --- Faz 1 Adım 1.1: Metadata kontrolü ---
    metadata = read_metadata(image_path)
    if metadata and metadata.frames:
        report["metadata_used"] = True
        report["metadata_source"] = metadata.source
        _process_from_metadata(image, metadata, tiles_dir, report)
    else:
        # --- Faz 1 Adım 1.2–1.4: Kör analiz modu ---
        _process_blind(image, image_path, tiles_dir, report)

    # Özet istatistikler
    report["summary"] = _build_summary(report)
    return report


def _process_from_metadata(
    image: Image.Image,
    metadata: MetadataResult,
    tiles_dir: Path,
    report: dict,
) -> None:
    """Metadata'dan gelen koordinatlarla doğrudan dilimle ve isimlendir."""
    arr = np.array(image)
    sheet_bg = detect_background_color(arr)
    block_report = {
        "block_id": 0,
        "source": "metadata",
        "confidence": 1.0,
        "grid": {"from_metadata": True, "frame_count": len(metadata.frames)},
        "sheet_type": "metadata",
        "tiles": [],
    }

    for frame in metadata.frames:
        tile_arr = arr[frame.y : frame.y + frame.height, frame.x : frame.x + frame.width]
        if tile_arr.size == 0:
            continue

        name = f"{frame.name}.png"
        out_path = tiles_dir / name
        Image.fromarray(tile_arr, "RGBA").save(out_path)

        empty = is_empty_tile(tile_arr, bg_color=sheet_bg)
        block_report["tiles"].append(
            {
                "name": name,
                "x": frame.x,
                "y": frame.y,
                "width": frame.width,
                "height": frame.height,
                "confidence": 1.0,
                "status": "empty" if empty else "named",
            }
        )

    report["blocks"].append(block_report)


def _process_blind(
    image: Image.Image,
    source_path: Path,
    tiles_dir: Path,
    report: dict,
) -> None:
    """Connected component + grid tespiti + sınıflandırma."""
    arr = np.array(image.convert("RGBA"))

    # Arka plan rengini SHEET seviyesinde bir kez tespit et; tüm alt adımlara geçir.
    # (Tek renk bir tile/blokta otomatik tespit yanıltır — bu yüzden sheet ölçeği.)
    sheet_bg = detect_background_color(arr)

    # Sabit hücreli frame/animasyon sheet'i mi? (gutter'la ayrılmış 128/192px kareler)
    # Öyleyse CC parçalamaya düşmeden tüm görseli tek grid olarak kes: her siluetin
    # kendi bloğuna ayrılıp minik çöp tile'lara doğranmasını önler.
    frame_grid = detect_frame_grid(arr, bg_color=sheet_bg)
    if frame_grid is not None:
        block = ImageBlock(
            block_id=1, x=0, y=0, width=arr.shape[1], height=arr.shape[0], pixels=arr
        )
        block_entry = _process_block(
            block, 0, source_path, tiles_dir, report, sheet_bg, None,
            precomputed_grid=frame_grid,
        )
        report["blocks"].append(block_entry)
        return

    # Önce tüm görselde grid var mı dene — padding'li tileset CC ile parçalanmasın
    full_grid = detect_grid(arr, bg_color=sheet_bg)
    has_split = _find_transparent_bands(arr, min_gap=4, bg_color=sheet_bg)
    use_full_image = (
        full_grid.status == "ok"
        and full_grid.confidence >= 0.55
        and full_grid.rows * full_grid.cols >= 2
        and not has_split
    )

    if use_full_image:
        blocks = [
            ImageBlock(
                block_id=1,
                x=0,
                y=0,
                width=arr.shape[1],
                height=arr.shape[0],
                pixels=arr,
            )
        ]
    else:
        blocks = split_into_blocks(image)

        # Tek opak bölge tüm görseli kaplıyorsa (boşluk yok) — tek blok say
        if not blocks:
            blocks = [
                ImageBlock(
                    block_id=1,
                    x=0,
                    y=0,
                    width=arr.shape[1],
                    height=arr.shape[0],
                    pixels=arr,
                )
            ]
        else:
            # Animasyon şeritleri: ayrı frame CC'leri tek blokta birleştir
            blocks = merge_strip_blocks(blocks, arr)

    # Çok bloklu sheet'te her bloğa konum bazlı benzersiz isim ipucu üret
    # (ör. top_left, top_right). Tek blokta ipucu yok — düz isim korunur.
    sheet_h, sheet_w = arr.shape[:2]
    position_hints = _build_position_hints(blocks, sheet_w, sheet_h)

    # Sheet-seviyesi global konsensüs: gutter'sız terrain adaları tek tek zayıf
    # kanıt verse de, tüm adaların ortak tile boyutunun katları olması güçlü bir
    # kanıttır. Blok döngüsünden önce bir kez hesaplanıp her bloğa geçirilir.
    consensus: GridConsensus | None = None
    if not use_full_image and len(blocks) >= 3:
        island_sizes = [(b.width, b.height) for b in blocks]
        consensus = compute_grid_consensus(island_sizes, sheet_w, sheet_h)
        report["grid_consensus"] = {
            "tile_size": consensus.tile_size,
            "fit_ratio": round(consensus.fit_ratio, 3),
            "fit_count": consensus.fit_count,
            "total_islands": consensus.total_islands,
            "decisive": consensus.decisive,
            "pattern_confirmed": consensus.pattern_confirmed,
            "status": consensus.status,
        }

    for block_index, block in enumerate(blocks):
        hint = position_hints[block_index]
        block_entry = _process_block(
            block, block_index, source_path, tiles_dir, report, sheet_bg, hint,
            consensus=consensus,
        )
        report["blocks"].append(block_entry)


def _build_position_hints(
    blocks: list[ImageBlock],
    sheet_w: int,
    sheet_h: int,
) -> list[str | None]:
    """Her blok için konum ipucu üret; aynı bölgeye düşenleri sayaçla ayır.

    Tek blok varsa ipucu None (düz isim kullanılır). Birden fazla blokta
    "top_left", "bottom_right" gibi çeyrek etiketi; aynı çeyrekte birden çok
    blok varsa sonuna sıra numarası eklenir (top_left, top_left2, ...).
    """
    if len(blocks) <= 1:
        return [None] * len(blocks)

    raw = [_quadrant_hint(b, sheet_w, sheet_h) for b in blocks]

    # Aynı çeyrekte birden fazla blok varsa numaralandır (benzersizlik şart:
    # aksi halde dosya isimleri çakışır ve tile'lar birbirinin üzerine yazılır).
    counts: dict[str, int] = {}
    for h in raw:
        counts[h] = counts.get(h, 0) + 1

    running: dict[str, int] = {}
    unique: list[str | None] = []
    for h in raw:
        if counts[h] > 1:
            running[h] = running.get(h, 0) + 1
            suffix = "" if running[h] == 1 else str(running[h])
            unique.append(f"{h}{suffix}")
        else:
            unique.append(h)
    return unique


def _quadrant_hint(block: ImageBlock, sheet_w: int, sheet_h: int) -> str:
    """Bloğun merkezine göre çeyrek etiketi: top/bottom + left/right."""
    cx = block.x + block.width / 2
    cy = block.y + block.height / 2
    vy = "top" if cy < sheet_h / 2 else "bottom"
    vx = "left" if cx < sheet_w / 2 else "right"
    return f"{vy}_{vx}"


def _process_block(
    block: ImageBlock,
    block_index: int,
    source_path: Path,
    tiles_dir: Path,
    report: dict,
    bg_color=None,
    position_hint: str | None = None,
    precomputed_grid=None,
    consensus: GridConsensus | None = None,
) -> dict:
    """Tek bağımsız bloğu grid tespiti + Faz 2 sınıflandırmasından geçir.

    precomputed_grid verilirse (sabit hücreli frame-grid yolu) grid tespiti
    atlanır ve blok doğrudan verilen grid ile dilimlenip animasyon olarak
    sınıflandırılır.

    consensus verilirse (sheet-geneli ortak tile boyutu) tek-sprite kararına
    üçüncü bir kanıt kanalı eklenir: kesin konsensüste blok, konsensüs boyutuyla
    dilimlenir; belirsiz konsensüste blok bütün kalır ama konsensus_belirsiz
    statüsüyle işaretlenir (sessizce kaybolmasın).
    """
    pixels = block.pixels

    # --- Faz 1 Adım 1.3: Grid tespiti (sheet arka plan rengiyle) ---
    if precomputed_grid is not None:
        grid = precomputed_grid
    else:
        grid = detect_grid(pixels, bg_color=bg_color)

        # Sheet konsensüsü kesinse ve blok konsensüs boyutuna uyuyorsa, o grid'i
        # benimse (gutter'sız terrain adaları tek başına zayıf kanıt verir).
        consensus_channel = 0.0
        if consensus is not None and consensus.status == "ok" and consensus.decisive:
            cons_grid = grid_from_tile_size(pixels, consensus.tile_size)
            if cons_grid is not None:
                grid = cons_grid
                consensus_channel = consensus_reliability(grid, consensus)

        # Tek sprite kararı: bir bloğu dilimlemek için POZİTİF kanıt şart.
        # Aşağıdaki durumlarda blok parçalanmaz, içeriğe kırpılmış tek sprite
        # olarak kaydedilir (UI, bina, ikon, dekor, tek karakter vb.):
        #   - grid belirsiz (net bir bölünme yok),
        #   - tek hücre (zaten bölünme yok),
        #   - grid bulundu ama gerçek grid kanıtı (gutter / sınır-enerjisi /
        #     global konsensüs) zayıf.
        # Böylece "kanıtsız dilimleme → çöp tile" yerine sprite bütün kalır.
        reliability = max(grid_reliability(pixels, grid, bg_color), consensus_channel)
        is_single = (
            grid.status != "ok"
            or grid.rows * grid.cols <= 1
            or grid_occupied_count(pixels, grid, bg_color) < 2
            or reliability < _GRID_RELIABILITY_FLOOR
        )
        if is_single:
            # Konsensüs belirsizse (uniform-blok, boyuttan çözülemiyor) ve blok bu
            # boyuta oturabiliyorsa ayrı statüyle işaretle: sıradan tek_sprite'la
            # karışmasın, isim-ipucu/metadata/Faz 3 hedefli devralabilsin.
            consensus_uncertain = (
                consensus is not None
                and consensus.status == "belirsiz"
                and grid_from_tile_size(pixels, consensus.tile_size) is not None
            )
            return _single_sprite_entry(
                block, block_index, source_path, tiles_dir, report,
                bg_color, position_hint,
                consensus_uncertain=consensus_uncertain,
            )
        # Konsensüs yoluyla dilimlendiğini rapora işle (izlenebilirlik).
        if consensus_channel >= _GRID_RELIABILITY_FLOOR:
            report.setdefault("consensus_sliced_blocks", []).append(
                {
                    "block_id": block.block_id,
                    "tile_size": consensus.tile_size,
                    "rows": grid.rows,
                    "cols": grid.cols,
                    "reliability": round(consensus_channel, 3),
                    "fit": f"{consensus.fit_count}/{consensus.total_islands}",
                }
            )

    block_entry: dict = {
        "block_id": block.block_id,
        "bbox": {"x": block.x, "y": block.y, "width": block.width, "height": block.height},
        "grid": {
            "tile_width": grid.tile_width,
            "tile_height": grid.tile_height,
            "padding": grid.padding,
            "rows": grid.rows,
            "cols": grid.cols,
            "confidence": grid.confidence,
            "status": grid.status,
        },
        "sheet_type": None,
        "pattern": None,
        "tiles": [],
    }

    if grid.status == "belirsiz_grid":
        block_entry["sheet_type"] = "belirsiz_grid"
        block_entry["sheet_type_confidence"] = 0.0
        report["uncertain_for_phase3"].append(
            {
                "reason": "belirsiz_grid",
                "block_id": block.block_id,
                "source": str(source_path),
            }
        )
        return block_entry

    # --- Faz 1 Adım 1.4: Dilimleme ---
    tiles = slice_grid(pixels, grid)

    # --- Faz 2: Sınıflandırma ve isimlendirme ---
    # Frame-grid yolunda tip kesindir (gutter'la ayrılmış bağımsız kareler): her
    # dolu hücre bir animasyon frame'i olarak isimlendirilir.
    forced = SheetType.ANIMATION if precomputed_grid is not None else None
    classification: BlockClassification = classify_block(
        block.block_id,
        grid,
        tiles,
        source_path,
        block_index,
        bg_color=bg_color,
        position_hint=position_hint,
        force_type=forced,
    )

    block_entry["sheet_type"] = classification.sheet_type.value
    block_entry["sheet_type_confidence"] = classification.sheet_type_confidence
    if classification.pattern:
        block_entry["pattern"] = classification.pattern.name

    if classification.sheet_type == SheetType.UNCERTAIN:
        report["uncertain_for_phase3"].append(
            {
                "reason": "belirsiz_tip",
                "block_id": block.block_id,
                "source": str(source_path),
            }
        )

    # Tile PNG'lerini kaydet
    for label in classification.labels:
        tile_pixels = _get_tile_pixels(tiles, label.row, label.col)
        if tile_pixels is None:
            continue

        out_path = tiles_dir / label.name
        Image.fromarray(tile_pixels, "RGBA").save(out_path)

        tile_info = {
            "name": label.name,
            "row": label.row,
            "col": label.col,
            "confidence": label.confidence,
            "status": label.status.value,
            "semantic_tag": label.semantic_tag,
        }
        block_entry["tiles"].append(tile_info)

        if label.status in (NamingStatus.UNCERTAIN, NamingStatus.UNKNOWN_PATTERN):
            report["uncertain_for_phase3"].append(
                {
                    "reason": label.status.value,
                    "tile": label.name,
                    "block_id": block.block_id,
                    "confidence": label.confidence,
                }
            )

    return block_entry


def _single_sprite_entry(
    block: ImageBlock,
    block_index: int,
    source_path: Path,
    tiles_dir: Path,
    report: dict,
    bg_color=None,
    position_hint: str | None = None,
    consensus_uncertain: bool = False,
) -> dict:
    """Bloğu dilimlemeden tek bir sprite olarak kaydet (içeriğe kırpılmış).

    Güvenilir grid kanıtı olmayan bloklar (UI elemanları, binalar, ikonlar,
    dekor, tek karakter sprite'ları) parçalanmaz — bütün olarak çıkarılır.

    consensus_uncertain=True ise: sheet konsensüsü bir tile boyutu öneriyor ama
    boyuttan kesin karar verilemiyor (uniform-blok belirsizliği). Blok yine
    bütün kalır ama konsensus_belirsiz statüsüyle işaretlenir ve Faz 3 kuyruğuna
    eklenir; böylece isim-ipucu/metadata yolu hedefli olarak devralabilir.
    """
    pixels = block.pixels
    mask = content_mask(pixels, bg_color)
    ys, xs = np.where(mask)
    if len(xs) > 0:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = pixels[y0:y1, x0:x1].copy()
    else:
        crop = pixels

    base_name = derive_base_name(source_path, block_index, position_hint)
    name = f"{base_name}.png"
    Image.fromarray(crop, "RGBA").save(tiles_dir / name)

    sheet_type = "konsensus_belirsiz" if consensus_uncertain else SheetType.SINGLE.value
    semantic_tag = "konsensus_belirsiz" if consensus_uncertain else "single_sprite"
    status = (
        NamingStatus.UNCERTAIN.value if consensus_uncertain else NamingStatus.NAMED.value
    )

    if consensus_uncertain:
        report["uncertain_for_phase3"].append(
            {
                "reason": "konsensus_belirsiz",
                "tile": name,
                "block_id": block.block_id,
                "source": str(source_path),
            }
        )

    return {
        "block_id": block.block_id,
        "bbox": {"x": block.x, "y": block.y, "width": block.width, "height": block.height},
        "grid": {
            "tile_width": crop.shape[1],
            "tile_height": crop.shape[0],
            "padding": 0,
            "rows": 1,
            "cols": 1,
            "confidence": 0.9,
            "status": "ok",
        },
        "sheet_type": sheet_type,
        "sheet_type_confidence": 0.9,
        "pattern": None,
        "tiles": [
            {
                "name": name,
                "row": 0,
                "col": 0,
                "confidence": 0.9,
                "status": status,
                "semantic_tag": semantic_tag,
            }
        ],
    }


def _get_tile_pixels(
    tiles: list[tuple[int, int, np.ndarray]],
    row: int,
    col: int,
) -> np.ndarray | None:
    """Grid dilim listesinden belirli hücreyi bul."""
    for r, c, px in tiles:
        if r == row and c == col:
            return px
    return None


def _build_summary(report: dict) -> dict:
    """Rapor için kısa özet istatistikler."""
    total_tiles = 0
    named = 0
    empty = 0
    uncertain = 0

    for block in report.get("blocks", []):
        for tile in block.get("tiles", []):
            total_tiles += 1
            status = tile.get("status", "")
            if status == "named":
                named += 1
            elif status == "empty":
                empty += 1
            else:
                uncertain += 1

    return {
        "total_blocks": len(report.get("blocks", [])),
        "total_tiles": total_tiles,
        "named_tiles": named,
        "empty_tiles": empty,
        "uncertain_tiles": uncertain,
        "phase3_queue_size": len(report.get("uncertain_for_phase3", [])),
        "metadata_used": report.get("metadata_used", False),
    }


def _merge_summaries(reports: list[dict]) -> dict:
    """Birden fazla sheet raporunun özet istatistiklerini birleştir."""
    merged = {
        "total_sheets": len(reports),
        "total_blocks": 0,
        "total_tiles": 0,
        "named_tiles": 0,
        "empty_tiles": 0,
        "uncertain_tiles": 0,
        "phase3_queue_size": 0,
        "metadata_sheets": 0,
    }
    for report in reports:
        s = report.get("summary", {})
        merged["total_blocks"] += s.get("total_blocks", 0)
        merged["total_tiles"] += s.get("total_tiles", 0)
        merged["named_tiles"] += s.get("named_tiles", 0)
        merged["empty_tiles"] += s.get("empty_tiles", 0)
        merged["uncertain_tiles"] += s.get("uncertain_tiles", 0)
        merged["phase3_queue_size"] += s.get("phase3_queue_size", 0)
        if s.get("metadata_used"):
            merged["metadata_sheets"] += 1
    return merged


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


def write_batch_report(output_root: Path, reports: list[dict], input_root: Path) -> None:
    """Birleşik raporu yalnızca çıktı köküne yaz."""
    batch = build_batch_report(reports, output_root, input_root)
    json_path = output_root / "rapor.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(batch, f, indent=2, ensure_ascii=False)

    md_path = output_root / "rapor.md"
    md_path.write_text(_render_batch_markdown_report(batch), encoding="utf-8")


def _write_reports(out_dir: Path, report: dict) -> None:
    """Tek sheet raporunu yaz (test/yardımcı kullanım)."""
    json_path = out_dir / "rapor.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md_path = out_dir / "rapor.md"
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")


def _render_batch_markdown_report(batch: dict) -> str:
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


def _render_markdown_report(report: dict) -> str:
    """İnsan okunabilir markdown özet."""
    summary = report.get("summary", {})
    lines = [
        f"# tilescribe — Analiz Raporu",
        "",
        f"**Kaynak:** `{report.get('source_file', '?')}`",
        f"**Çıktı klasörü:** `{report.get('output_dir', '?')}`",
        f"**İşlem zamanı:** {report.get('processed_at', '?')}",
        f"**Metadata kullanıldı:** {'Evet' if report.get('metadata_used') else 'Hayır'}",
        "",
        "## Özet",
        "",
        f"| Metrik | Değer |",
        f"|--------|-------|",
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


def collect_images(input_path: Path) -> list[Path]:
    """Tek dosya veya klasördeki (alt klasörler dahil) tüm görselleri topla."""
    input_path = input_path.resolve()
    if input_path.is_file():
        if input_path.suffix.lower() in IMAGE_EXTENSIONS:
            return [input_path]
        print(f"Uyarı: desteklenmeyen dosya uzantısı: {input_path}", file=sys.stderr)
        return []

    if input_path.is_dir():
        images = sorted(
            p for p in input_path.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        return images

    print(f"Hata: yol bulunamadı: {input_path}", file=sys.stderr)
    return []


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası."""
    parser = argparse.ArgumentParser(
        description="Sprite/tileset analiz pipeline — Faz 1 (dilimleme) & Faz 2 (sınıflandırma)",
    )
    parser.add_argument(
        "input",
        help=f"assets/input altındaki dosya veya klasör adı (ör. Tilemap_Flat.png)",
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

    print("Tamamlandı.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
