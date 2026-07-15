"""Faz 1 & 2 orkestrasyonu — tek bir sprite sheet'i işleyip rapor dict üretir.

CLI (analyze.py) yalnızca argümanları çözüp `process_image`'i çağırır; asıl
akış (metadata / frame-grid / kör analiz yolları, blok işleme, tek-sprite
kararının uygulanması) burada yaşar. Dilimleme kararının kendisi decisions.py'de,
rapor render'ı report.py'dedir.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from tilescribe.classify.classifier import (
    BlockClassification,
    NamingStatus,
    SheetType,
    classify_block,
)
from tilescribe.config import FULL_IMAGE_MIN_CONFIDENCE, GRID_RELIABILITY_FLOOR
from tilescribe.decisions import decide_block_grid
from tilescribe.detect.blocks import ImageBlock, merge_strip_blocks, split_into_blocks
from tilescribe.detect.grid import (
    GridConsensus,
    compute_grid_consensus,
    detect_frame_grid,
    detect_grid,
    find_transparent_bands,
    is_empty_tile,
    slice_grid,
)
from tilescribe.detect.metadata import MetadataResult, read_metadata
from tilescribe.image_utils import content_mask, detect_background_color
from tilescribe.models import (
    BBox,
    BlockReport,
    GridInfo,
    MetadataBlockReport,
    MetadataTile,
    TileReport,
)
from tilescribe.naming import derive_base_name
from tilescribe.paths import relative_output_key, resolve_output_dir
from tilescribe.report import build_summary


def _full_image_block(arr: np.ndarray) -> ImageBlock:
    """Tüm görseli kapsayan tek blok (frame-grid / tam-görsel grid yolları)."""
    return ImageBlock(
        block_id=1, x=0, y=0, width=arr.shape[1], height=arr.shape[0], pixels=arr
    )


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
        "route": "unknown",
        "blocks": [],
        "uncertain_for_phase3": [],
        "summary": {},
    }

    # --- Faz 1 Adım 1.1: Metadata kontrolü ---
    metadata = read_metadata(image_path)
    if metadata and metadata.frames:
        report["metadata_used"] = True
        report["metadata_source"] = metadata.source
        report["route"] = "metadata"
        _process_from_metadata(image, metadata, tiles_dir, report)
    else:
        # --- Faz 1 Adım 1.2–1.4: Kör analiz modu ---
        # route, _process_blind içinde hangi dalın seçildiğine göre doldurulur.
        _process_blind(image, image_path, tiles_dir, report)

    # Özet istatistikler
    report["summary"] = build_summary(report)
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
    block_report = MetadataBlockReport(block_id=0, frame_count=len(metadata.frames))

    for frame in metadata.frames:
        tile_arr = arr[frame.y : frame.y + frame.height, frame.x : frame.x + frame.width]
        if tile_arr.size == 0:
            continue

        name = f"{frame.name}.png"
        out_path = tiles_dir / name
        Image.fromarray(tile_arr, "RGBA").save(out_path)

        empty = is_empty_tile(tile_arr, bg_color=sheet_bg)
        block_report.tiles.append(
            MetadataTile(
                name=name,
                x=frame.x,
                y=frame.y,
                width=frame.width,
                height=frame.height,
                confidence=1.0,
                status="empty" if empty else "named",
            ).to_dict()
        )

    report["blocks"].append(block_report.to_dict())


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
        report["route"] = "frame_grid"
        block_entry = _process_block(
            _full_image_block(arr), 0, source_path, tiles_dir, report, sheet_bg, None,
            precomputed_grid=frame_grid,
        )
        report["blocks"].append(block_entry)
        return

    # Önce tüm görselde grid var mı dene — padding'li tileset CC ile parçalanmasın
    full_grid = detect_grid(arr, bg_color=sheet_bg)
    has_split = find_transparent_bands(arr, min_gap=4, bg_color=sheet_bg)
    use_full_image = (
        full_grid.status == "ok"
        and full_grid.confidence >= FULL_IMAGE_MIN_CONFIDENCE
        and full_grid.rows * full_grid.cols >= 2
        and not has_split
    )

    # Tespit rotasını kaydet (teşhis için): tam-görsel grid mi, kör-CC mi?
    report["route"] = "full_image_grid" if use_full_image else "blind_cc"

    if use_full_image:
        blocks = [_full_image_block(arr)]
    else:
        blocks = split_into_blocks(image)

        # Tek opak bölge tüm görseli kaplıyorsa (boşluk yok) — tek blok say
        if not blocks:
            blocks = [_full_image_block(arr)]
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


# --- Kanıt zinciri raporlama filtresi --------------------------------------
# Rapor şişmesini önlemek için (R10): yüksek güvenle dilimlenen bloklarda
# evidences None kalır. İzlenebilirlik gereken durumlar:
#   - dilimleme reddedildi (tek sprite / konsensus_belirsiz)
#   - kabul edildi ama güven düşük (< 0.9)
#   - herhangi bir veto tetiklenmiş (blocking_stage doludur)
_EVIDENCE_REPORT_CONFIDENCE = 0.9


def _should_report_evidences(decision) -> bool:
    """Bu kararın kanıt zinciri rapor.json'a yazılsın mı?

    Boyut ekonomisi: her bloğa evidences[] eklemek 4400+ kural içeren büyük
    tileset'lerde MB'lara çıkabilir. Sadece "neden?" cevabına ihtiyaç duyan
    durumlarda kanıt yaz.
    """
    v = decision.verdict
    if not v.allowed:
        return True
    if v.blocking_stage is not None:
        return True
    return v.confidence < _EVIDENCE_REPORT_CONFIDENCE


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

    # --- Faz 1 Adım 1.3: Grid tespiti + tek-sprite kararı ---
    decision = None
    if precomputed_grid is not None:
        grid = precomputed_grid
    else:
        detected = detect_grid(pixels, bg_color=bg_color)
        decision = decide_block_grid(pixels, detected, bg_color, consensus)
        grid = decision.grid

        # Tek sprite kararı: dilimlemek için POZİTİF kanıt yoksa blok bütün kalır
        # (UI, bina, ikon, dekor, tek karakter vb. çöp tile'a doğranmaz).
        if decision.is_single:
            return _single_sprite_entry(
                block, block_index, source_path, tiles_dir, report,
                bg_color, position_hint,
                consensus_uncertain=decision.consensus_uncertain,
                verdict=decision.verdict,
            )
        # Konsensüs yoluyla dilimlendiğini rapora işle (izlenebilirlik).
        if decision.consensus_channel >= GRID_RELIABILITY_FLOOR and consensus is not None:
            report.setdefault("consensus_sliced_blocks", []).append(
                {
                    "block_id": block.block_id,
                    "tile_size": consensus.tile_size,
                    "rows": grid.rows,
                    "cols": grid.cols,
                    "reliability": round(decision.consensus_channel, 3),
                    "fit": f"{consensus.fit_count}/{consensus.total_islands}",
                }
            )

    block_entry = BlockReport(
        block_id=block.block_id,
        bbox=BBox(x=block.x, y=block.y, width=block.width, height=block.height),
        grid=GridInfo.from_result(grid),
    )

    # Kanıt zincirini yalnız "izlenebilir" durumlarda rapora düşür: tek sprite
    # yolu, belirsiz grid, düşük güvenle geçen dilimleme. Yüksek güvenli
    # (confidence >= 0.9) dilimlemelerde evidences None kalır → rapor.json'un
    # kabaca %90'ı gereksiz yere şişmez (R10 azaltması).
    if decision is not None and _should_report_evidences(decision):
        block_entry.grid_evidences = decision.verdict.to_dict()

    if grid.status == "belirsiz_grid":
        block_entry.sheet_type = "belirsiz_grid"
        block_entry.sheet_type_confidence = 0.0
        report["uncertain_for_phase3"].append(
            {
                "reason": "belirsiz_grid",
                "block_id": block.block_id,
                "source": str(source_path),
            }
        )
        return block_entry.to_dict()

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

    block_entry.sheet_type = classification.sheet_type.value
    block_entry.sheet_type_confidence = classification.sheet_type_confidence
    if classification.pattern:
        block_entry.pattern = classification.pattern.name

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

        block_entry.tiles.append(
            TileReport(
                name=label.name,
                row=label.row,
                col=label.col,
                confidence=label.confidence,
                status=label.status.value,
                semantic_tag=label.semantic_tag,
            ).to_dict()
        )

        if label.status in (NamingStatus.UNCERTAIN, NamingStatus.UNKNOWN_PATTERN):
            report["uncertain_for_phase3"].append(
                {
                    "reason": label.status.value,
                    "tile": label.name,
                    "block_id": block.block_id,
                    "confidence": label.confidence,
                }
            )

    return block_entry.to_dict()


def _single_sprite_entry(
    block: ImageBlock,
    block_index: int,
    source_path: Path,
    tiles_dir: Path,
    report: dict,
    bg_color=None,
    position_hint: str | None = None,
    consensus_uncertain: bool = False,
    verdict=None,
) -> dict:
    """Bloğu dilimlemeden tek bir sprite olarak kaydet (içeriğe kırpılmış).

    Güvenilir grid kanıtı olmayan bloklar (UI elemanları, binalar, ikonlar,
    dekor, tek karakter sprite'ları) parçalanmaz — bütün olarak çıkarılır.

    consensus_uncertain=True ise: sheet konsensüsü bir tile boyutu öneriyor ama
    boyuttan kesin karar verilemiyor (uniform-blok belirsizliği). Blok yine
    bütün kalır ama konsensus_belirsiz statüsüyle işaretlenir ve Faz 3 kuyruğuna
    eklenir; böylece isim-ipucu/metadata yolu hedefli olarak devralabilir.

    verdict verilirse (`decide_block_grid` çıktısı) tam kanıt zinciri rapora
    düşer — "neden dilimlemedi?" sorusu tek satırda cevaplanır (hangi Evidence
    veto etti / gate'e mi takıldı).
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

    return BlockReport(
        block_id=block.block_id,
        bbox=BBox(x=block.x, y=block.y, width=block.width, height=block.height),
        grid=GridInfo(
            tile_width=crop.shape[1],
            tile_height=crop.shape[0],
            padding=0,
            rows=1,
            cols=1,
            confidence=0.9,
            status="ok",
        ),
        sheet_type=sheet_type,
        sheet_type_confidence=0.9,
        pattern=None,
        tiles=[
            TileReport(
                name=name,
                row=0,
                col=0,
                confidence=0.9,
                status=status,
                semantic_tag=semantic_tag,
            ).to_dict()
        ],
        grid_evidences=verdict.to_dict() if verdict is not None else None,
    ).to_dict()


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
