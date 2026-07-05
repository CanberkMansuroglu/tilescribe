"""Sınıflandırma ve isimlendirme — Faz 2.

Tileset vs animasyon sheet ayrımı, kalıp eşleştirme, güven skoru.
Faz 3 için vision model hook'u classify_tile() olarak bırakıldı.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
from PIL import Image

from grid_detector import GridDetectionResult
from image_utils import AUTO_DETECT, content_mask
from pattern_library import TilePattern, get_label_for_cell, match_pattern

# Bilinen kalıbı uygulamak için gereken minimum "görsel bağlanırlık" skoru.
# Komşu hücreler ortak sınırda birbirine değmiyorsa (bağımsız objeler gibi),
# grid boyutu kalıba uysa bile kalıp zorla uygulanmaz.
_PATTERN_CONNECTIVITY_THRESHOLD = 0.5


class SheetType(str, Enum):
    """Blok sınıflandırma sonucu."""

    TILESET = "tileset"
    ANIMATION = "animation"
    SINGLE = "tek_sprite"
    UNCERTAIN = "belirsiz_tip"


class NamingStatus(str, Enum):
    """Tek bir tile'ın isimlendirme durumu."""

    NAMED = "named"
    EMPTY = "empty"
    UNKNOWN_PATTERN = "bilinmeyen_kalip"
    UNCERTAIN = "belirsiz"


@dataclass
class Label:
    """Bir tile'ın sınıflandırma etiketi — Faz 3 vision model aynı yapıyı döndürebilir."""

    name: str
    confidence: float
    status: NamingStatus
    row: int
    col: int
    semantic_tag: str | None = None


@dataclass
class BlockClassification:
    """Bir bloğun sınıflandırma özeti."""

    block_id: int
    sheet_type: SheetType
    sheet_type_confidence: float
    pattern: TilePattern | None
    labels: list[Label] = field(default_factory=list)
    base_name: str = ""


# --- Faz 3 hook: vision model buraya bağlanacak ---


def classify_tile(
    tile_image: Image.Image,
    position: tuple[int, int],
    confidence: float,
    context: dict | None = None,
) -> Label:
    """Belirsiz tile'ları vision model ile sınıflandırmak için hook (Faz 3).

    Davranış `context` içeriğine göre iki moddadır:

    - `context` bir `ollama_client` içermiyorsa (analyze.py'nin çağırdığı yol):
      ESKİ davranış korunur — tile nötr koordinat ismiyle "belirsiz" işaretlenir,
      hiçbir AI/LLM çağrısı yapılmaz. Böylece Faz 1-2 akışı bağımsız çalışır.
    - `context` bir `ollama_client` içeriyorsa (Faz 3'te opsiyonel tek-tile yolu):
      tile tek başına yerel modele sorulur; model yeterli güvenle bir isim
      verirse NAMED, aksi halde yine UNCERTAIN döner.

    Toplu (contact sheet) çözüm ana akışı resolve_uncertain.py'dedir; bu hook
    tekil kullanım / geriye dönük uyumluluk içindir.

    Args:
        tile_image: Tek tile PNG
        position: (row, col) grid pozisyonu
        confidence: Mevcut güven skoru
        context: İsteğe bağlı ek bağlam (dosya adı, ollama_client, model, ...)

    Returns:
        Label — model sonucu varsa NAMED, yoksa nötr UNCERTAIN
    """
    row, col = position
    notr = Label(
        name=f"tile_r{row}_c{col}.png",
        confidence=confidence,
        status=NamingStatus.UNCERTAIN,
        row=row,
        col=col,
        semantic_tag=None,
    )

    client = (context or {}).get("ollama_client")
    if client is None:
        # analyze.py bu yolu kullanır — AI çağrısı yok, eski davranış aynen.
        return notr

    return _classify_tile_with_client(tile_image, position, confidence, context, notr, client)


def _classify_tile_with_client(
    tile_image: Image.Image,
    position: tuple[int, int],
    confidence: float,
    context: dict,
    fallback: Label,
    client,
) -> Label:
    """Tek bir tile'ı yerel vision modeliyle sınıflandır (Faz 3 opsiyonel yol).

    Hata/parse/düşük güven durumlarında `fallback` (nötr UNCERTAIN) döner —
    yani model emin olamazsa tile ZORLA isimlendirilmez.
    """
    # Faz 3 modülleri yalnızca bu yol seçildiğinde import edilir; Faz 1-2'nin
    # requests bağımlılığına ihtiyacı olmasın diye üst seviyede import edilmez.
    import base64
    import io

    from ollama_client import OllamaUnavailableError, parse_label_json

    row, col = position
    model_name = context.get("model", "local")

    buf = io.BytesIO()
    tile_image.convert("RGBA").save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    prompt = (
        "Bu görsel tek bir oyun tile'ıdır. Ne olduğunu kısa, snake_case bir "
        "isimle tahmin et. Emin değilsen label olarak \"bilmiyorum\" yaz.\n"
        "SADECE şu şemada bir JSON dizisi döndür, başka metin ekleme:\n"
        '[{"tile_number": 1, "label": "grass_center_fill", "confidence": 0.8}]'
    )

    try:
        ham = client.generate(prompt, [img_b64])
    except OllamaUnavailableError:
        return fallback

    cevaplar = parse_label_json(ham)
    if not cevaplar:
        return fallback

    cevap = cevaplar[0]
    label = (cevap.get("label") or "").strip().lower()
    conf = float(cevap.get("confidence", 0.0))
    if conf < 0.6 or label in ("", "bilmiyorum", "bilinmiyor", "unknown", "belirsiz"):
        return fallback

    tag = re.sub(r"[^a-z0-9_]+", "_", label.replace(" ", "_").replace("-", "_")).strip("_")
    return Label(
        name=f"tile_r{row}_c{col}_{tag}.png",
        confidence=conf,
        status=NamingStatus.NAMED,
        row=row,
        col=col,
        semantic_tag=tag,
    )


# --- Tip tespiti (tileset vs animasyon) ---


def detect_sheet_type(
    grid: GridDetectionResult,
    tile_pixels_list: list[tuple[int, int, np.ndarray]],
    source_name: str,
    bg_color=AUTO_DETECT,
) -> tuple[SheetType, float]:
    """Animasyon sheet mi tileset mi? Sinyalleri birleştirerek karar ver."""
    anim_score = 0.0
    tileset_score = 0.0

    rows, cols = grid.rows, grid.cols
    name_lower = source_name.lower()

    # Dosya adı ipuçları
    anim_keywords = ("run", "walk", "attack", "idle", "anim", "_fx", "jump", "death")
    tileset_keywords = ("tileset", "terrain", "tile", "autotile", "ground", "grass", "water")

    for kw in anim_keywords:
        if kw in name_lower:
            anim_score += 0.35
    for kw in tileset_keywords:
        if kw in name_lower:
            tileset_score += 0.35

    # Grid şekli: az satır, çok sütun → animasyon
    if rows <= 4 and cols >= rows * 2:
        anim_score += 0.4
    elif rows >= 3 and cols >= 3 and abs(rows - cols) <= 2:
        tileset_score += 0.35
    elif rows >= 2 and cols >= 2:
        tileset_score += 0.2

    # Siluet merkezi tutarlılığı — yalnızca animasyon benzeri düzende (az satır, çok sütun)
    if len(tile_pixels_list) >= 2:
        non_empty = [t[2] for t in tile_pixels_list if not _is_empty(t[2], bg_color)]
        centers = [_bbox_center_ratio(px, bg_color) for px in non_empty]
        if len(centers) >= 2:
            center_variance = _center_variance(centers)
            content_variance = _content_variance(non_empty, bg_color)

            is_strip_layout = rows <= 2 or (rows <= 4 and cols >= rows * 2)
            if is_strip_layout and center_variance < 0.02:
                anim_score += 0.35
            if rows >= 3 and cols >= 3 and content_variance > 0.01:
                tileset_score += 0.35
            elif content_variance > 0.15:
                tileset_score += 0.25

    # Görsel bağlanırlık: hücreler ortak sınırda birbirine değiyorsa tileset lehine.
    # Platform kenar şeridi (left-cap/middle/right-cap) bağlıdır; animasyon frame'leri
    # ise genelde bağımsızdır. Bu, "1x3 yatay şerit → yanlış animasyon" hatasını çözer.
    if len(tile_pixels_list) >= 2:
        connectivity = _pattern_connectivity_score(tile_pixels_list, bg_color=bg_color)
        if connectivity >= 0.6:
            tileset_score += 0.35
            anim_score -= 0.2

    # Karar
    if anim_score > tileset_score and anim_score >= 0.4:
        return SheetType.ANIMATION, min(1.0, anim_score)
    if tileset_score > anim_score and tileset_score >= 0.35:
        return SheetType.TILESET, min(1.0, tileset_score)
    if anim_score >= 0.3 and anim_score == tileset_score:
        return SheetType.UNCERTAIN, 0.3

    return SheetType.UNCERTAIN, 0.25


def _bbox_center_ratio(pixels: np.ndarray, bg_color=AUTO_DETECT) -> tuple[float, float]:
    """İçerik piksellerinin bounding box merkezini kare boyutuna normalize et."""
    # content_mask: şeffaflık + düz opak arka planı boşluk sayar (siyah zemin dahil)
    mask = content_mask(pixels, bg_color)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0.5, 0.5)
    h, w = pixels.shape[:2]
    cx = (xs.min() + xs.max()) / 2.0 / max(w - 1, 1)
    cy = (ys.min() + ys.max()) / 2.0 / max(h - 1, 1)
    return (cx, cy)


def _center_variance(centers: list[tuple[float, float]]) -> float:
    """Merkez noktalarının varyansı — düşük = animasyon."""
    arr = np.array(centers)
    return float(np.var(arr))


def _content_variance(tiles: list[np.ndarray], bg_color=AUTO_DETECT) -> float:
    """Tile'lar arası ortalama renk farkı — yüksek = tileset."""
    if len(tiles) < 2:
        return 0.0
    means = []
    for t in tiles:
        mask = content_mask(t, bg_color)
        if not mask.any():
            continue
        rgb = t[:, :, :3][mask]
        means.append(rgb.mean(axis=0))
    if len(means) < 2:
        return 0.0
    arr = np.array(means)
    return float(np.var(arr) / 65025.0)  # normalize ~255^2


def _is_empty(pixels: np.ndarray, bg_color=AUTO_DETECT) -> bool:
    """Tile tamamen boş mu? (şeffaf VEYA düz arka plan rengi)"""
    return not bool(content_mask(pixels, bg_color).any())


# --- İsimlendirme ---


def derive_base_name(
    source_path: Path,
    block_index: int = 0,
    position_hint: str | None = None,
) -> str:
    """Dosya/klasör adından taban isim türet.

    position_hint verilirse (ör. "top_left") blok bunu kullanır — böylece
    çok bloklu sheet'lerde "block1/block2" yerine konum bazlı okunur isimler olur.
    Verilmezse eski davranış (tek blokta düz isim, çok blokta blockN) korunur.
    """
    stem = source_path.stem
    stem = re.sub(r"[^\w\-]", "_", stem)
    if position_hint:
        return f"{stem}_{position_hint}"
    if block_index > 0:
        return f"{stem}_block{block_index}"
    return stem or "sprite"


def name_animation_tiles(
    base_name: str,
    tiles: list[tuple[int, int, np.ndarray]],
    grid_confidence: float,
    bg_color=AUTO_DETECT,
) -> list[Label]:
    """Animasyon sheet: soldan sağa, yukarıdan aşağı sıralı isimlendirme."""
    labels: list[Label] = []
    frame_idx = 0

    # Okuma sırası: row-major
    sorted_tiles = sorted(tiles, key=lambda t: (t[0], t[1]))

    for row, col, pixels in sorted_tiles:
        if _is_empty(pixels, bg_color):
            labels.append(
                Label(
                    name=f"{base_name}_empty_r{row}_c{col}.png",
                    confidence=grid_confidence,
                    status=NamingStatus.EMPTY,
                    row=row,
                    col=col,
                )
            )
            continue

        labels.append(
            Label(
                name=f"{base_name}_{frame_idx}.png",
                confidence=min(0.95, grid_confidence + 0.2),
                status=NamingStatus.NAMED,
                row=row,
                col=col,
                semantic_tag=f"frame_{frame_idx}",
            )
        )
        frame_idx += 1

    return labels


def _pattern_connectivity_score(
    tiles: list[tuple[int, int, np.ndarray]],
    strip: int = 2,
    bg_color=AUTO_DETECT,
) -> float:
    """Komşu hücrelerin ortak sınırda birbirine değme oranı (0-1).

    Gerçek bir tileset (autotile/blob) hücreleri kenarlarda birbirine bağlanır;
    bağımsız objelerden oluşan bir grid'de sınırlarda boşluk (arka plan) olur.
    Böylece "3x3 ama aslında 9 ayrı obje" durumu kalıba zorlanmaz.
    """
    # Her tile için içerik maskesini bir kez hesapla, sonra kenar şeritlerine bak
    masks = {(r, c): content_mask(px, bg_color) for r, c, px in tiles}
    checks = 0
    hits = 0

    for (r, c), mask in masks.items():
        # Sağ komşu ile dikey ortak sınır
        right = masks.get((r, c + 1))
        if right is not None:
            checks += 1
            if mask[:, -strip:].any() and right[:, :strip].any():
                hits += 1
        # Alt komşu ile yatay ortak sınır
        down = masks.get((r + 1, c))
        if down is not None:
            checks += 1
            if mask[-strip:, :].any() and down[:strip, :].any():
                hits += 1

    if checks == 0:
        return 1.0  # tek hücre — bağlanırlık kısıtı yok
    return hits / checks


def name_tileset_tiles(
    base_name: str,
    grid: GridDetectionResult,
    tiles: list[tuple[int, int, np.ndarray]],
    grid_confidence: float,
    bg_color=AUTO_DETECT,
) -> BlockClassification:
    """Tileset: bilinen kalıpla eşleştir veya nötr koordinat ismi kullan."""
    pattern = match_pattern(grid.rows, grid.cols)

    # Boyut bir kalıba uysa bile, hücreler görsel olarak birbirine bağlı değilse
    # (bağımsız objeler gibi) kalıbı zorla uygulama — dürüstçe "bilinmeyen" say.
    if pattern is not None:
        connectivity = _pattern_connectivity_score(tiles, bg_color=bg_color)
        if connectivity < _PATTERN_CONNECTIVITY_THRESHOLD:
            pattern = None

    labels: list[Label] = []

    for row, col, pixels in tiles:
        if _is_empty(pixels, bg_color):
            labels.append(
                Label(
                    name=f"{base_name}_empty_r{row}_c{col}.png",
                    confidence=grid_confidence,
                    status=NamingStatus.EMPTY,
                    row=row,
                    col=col,
                )
            )
            continue

        if pattern is not None:
            tag = get_label_for_cell(pattern, row, col)
            if tag:
                labels.append(
                    Label(
                        name=f"{base_name}_{tag}.png",
                        confidence=0.9,
                        status=NamingStatus.NAMED,
                        row=row,
                        col=col,
                        semantic_tag=tag,
                    )
                )
            else:
                # Kalıp grid'inde boş hücre (47-tile köşeler gibi)
                labels.append(
                    Label(
                        name=f"{base_name}_empty_r{row}_c{col}.png",
                        confidence=grid_confidence,
                        status=NamingStatus.EMPTY,
                        row=row,
                        col=col,
                    )
                )
        else:
            labels.append(
                Label(
                    name=f"{base_name}_r{row}_c{col}.png",
                    confidence=0.5,
                    status=NamingStatus.UNKNOWN_PATTERN,
                    row=row,
                    col=col,
                )
            )

    return BlockClassification(
        block_id=0,
        sheet_type=SheetType.TILESET,
        sheet_type_confidence=0.8 if pattern else 0.5,
        pattern=pattern,
        labels=labels,
        base_name=base_name,
    )


def classify_block(
    block_id: int,
    grid: GridDetectionResult,
    tiles: list[tuple[int, int, np.ndarray]],
    source_path: Path,
    block_index: int = 0,
    bg_color=AUTO_DETECT,
    position_hint: str | None = None,
    force_type: SheetType | None = None,
) -> BlockClassification:
    """Tek bir bloğu sınıflandır ve tile isimlerini üret.

    force_type verilirse tip tespiti atlanır ve verilen tip kullanılır. Sabit
    hücreli frame-grid yolunda (gutter'la ayrılmış bağımsız kareler) tipin
    ANIMATION olduğu kesindir; her dolu hücre bir frame olarak isimlendirilir.
    """
    base_name = derive_base_name(source_path, block_index, position_hint)
    if force_type is not None:
        sheet_type, type_conf = force_type, grid.confidence
    else:
        sheet_type, type_conf = detect_sheet_type(grid, tiles, source_path.stem, bg_color)

    if sheet_type == SheetType.ANIMATION:
        labels = name_animation_tiles(base_name, tiles, grid.confidence, bg_color)
        return BlockClassification(
            block_id=block_id,
            sheet_type=SheetType.ANIMATION,
            sheet_type_confidence=type_conf,
            pattern=None,
            labels=labels,
            base_name=base_name,
        )

    if sheet_type == SheetType.TILESET:
        result = name_tileset_tiles(base_name, grid, tiles, grid.confidence, bg_color)
        result.block_id = block_id
        result.sheet_type_confidence = type_conf
        return result

    # Belirsiz tip — nötr isimler, Faz 3'e devret
    labels = []
    for row, col, pixels in tiles:
        if _is_empty(pixels, bg_color):
            status = NamingStatus.EMPTY
            conf = grid.confidence
        else:
            status = NamingStatus.UNCERTAIN
            conf = 0.2

        label = classify_tile(
            Image.fromarray(pixels, "RGBA"),
            (row, col),
            conf,
            context={"source": str(source_path), "base_name": base_name},
        )
        label.row = row
        label.col = col
        label.status = status
        labels.append(label)

    return BlockClassification(
        block_id=block_id,
        sheet_type=SheetType.UNCERTAIN,
        sheet_type_confidence=type_conf,
        pattern=None,
        labels=labels,
        base_name=base_name,
    )
