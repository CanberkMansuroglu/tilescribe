"""Sprite sheet metadata okuyucu — Faz 1 Adım 1.1.

Yanındaki metadata dosyasından sprite koordinatlarını ve isimlerini okur.
Desteklenen formatlar: Aseprite/TexturePacker JSON, TexturePacker XML/.tpsheet,
Unity .meta dosyaları.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SpriteFrame:
    """Tek bir sprite diliminin metadata bilgisi."""

    name: str
    x: int
    y: int
    width: int
    height: int


@dataclass
class MetadataResult:
    """Metadata okuma sonucu."""

    source: str  # hangi dosyadan okundu (json, xml, meta, ...)
    frames: list[SpriteFrame] = field(default_factory=list)
    confidence: float = 1.0


def find_metadata_for_image(image_path: Path) -> Path | None:
    """Görselin yanındaki olası metadata dosyalarını sırayla ara."""
    stem = image_path.stem
    parent = image_path.parent

    candidates = [
        parent / f"{stem}.json",
        parent / f"{stem}.tpsheet",
        parent / f"{stem}.xml",
        parent / f"{image_path.name}.meta",  # Unity: image.png.meta
        parent / f"{stem}.png.meta",
        parent / f"{stem}.meta",
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def read_metadata(image_path: Path) -> MetadataResult | None:
    """Görsel için metadata varsa oku; yoksa None döndür."""
    meta_path = find_metadata_for_image(image_path)
    if meta_path is None:
        return None

    suffix = meta_path.suffix.lower()
    name_lower = meta_path.name.lower()

    try:
        if suffix == ".json":
            return _read_json_metadata(meta_path)
        if suffix in (".xml", ".tpsheet") or name_lower.endswith(".tpsheet"):
            return _read_xml_metadata(meta_path)
        if suffix == ".meta" or name_lower.endswith(".meta"):
            return _read_unity_meta(meta_path)
    except (json.JSONDecodeError, ET.ParseError, OSError, KeyError, ValueError):
        return None

    return None


def _read_json_metadata(path: Path) -> MetadataResult | None:
    """Aseprite / TexturePacker JSON formatını oku."""
    with open(path, encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    frames: list[SpriteFrame] = []

    # Aseprite format: {"frames": {"name": {"frame": {"x", "y", "w", "h"}, ...}}}
    if "frames" in data and isinstance(data["frames"], dict):
        for name, frame_data in data["frames"].items():
            frame_info = frame_data.get("frame") or frame_data
            frames.append(
                SpriteFrame(
                    name=_sanitize_name(name),
                    x=int(frame_info["x"]),
                    y=int(frame_info["y"]),
                    width=int(frame_info.get("w") or frame_info.get("width")),
                    height=int(frame_info.get("h") or frame_info.get("height")),
                )
            )
        if frames:
            return MetadataResult(source="json", frames=frames, confidence=1.0)

    # TexturePacker array format
    if "frames" in data and isinstance(data["frames"], list):
        for item in data["frames"]:
            name = item.get("filename") or item.get("name") or "sprite"
            frame_info = item.get("frame") or item
            frames.append(
                SpriteFrame(
                    name=_sanitize_name(name),
                    x=int(frame_info["x"]),
                    y=int(frame_info["y"]),
                    width=int(frame_info.get("w") or frame_info.get("width")),
                    height=int(frame_info.get("h") or frame_info.get("height")),
                )
            )
        if frames:
            return MetadataResult(source="json", frames=frames, confidence=1.0)

    return None


def _read_xml_metadata(path: Path) -> MetadataResult | None:
    """TexturePacker XML / .tpsheet formatını oku."""
    tree = ET.parse(path)
    root = tree.getroot()

    frames: list[SpriteFrame] = []

    # TexturePacker: <TextureAtlas><SubTexture name="..." x="..." y="..." width="..." height="..."/>
    for sub in root.iter("SubTexture"):
        name = sub.get("name") or "sprite"
        frames.append(
            SpriteFrame(
                name=_sanitize_name(name),
                x=int(sub.get("x", 0)),
                y=int(sub.get("y", 0)),
                width=int(sub.get("width", 0)),
                height=int(sub.get("height", 0)),
            )
        )

    if frames:
        return MetadataResult(source="xml", frames=frames, confidence=1.0)
    return None


def _read_unity_meta(path: Path) -> MetadataResult | None:
    """Unity .meta dosyasından sprite slice bilgisini oku."""
    text = path.read_text(encoding="utf-8", errors="replace")
    frames: list[SpriteFrame] = []

    # Unity YAML: sprite sheet mode — name + rect blokları
    # Örnek:
    #   name: tile_0
    #   rect:
    #     serializedVersion: 2
    #     x: 0
    #     y: 0
    #     width: 16
    #     height: 16

    name_pattern = re.compile(r"^\s*-\s*serializedVersion:\s*\d+\s*$", re.MULTILINE)
    if "spriteMode: 2" not in text and "m_Sprites:" not in text:
        # Tek sprite veya slice yok
        rect_match = re.search(
            r"rect:\s*\n\s*x:\s*(\d+)\s*\n\s*y:\s*(\d+)\s*\n\s*width:\s*(\d+)\s*\n\s*height:\s*(\d+)",
            text,
        )
        if rect_match:
            name_match = re.search(r"internalID:\s*\d+", text)
            sprite_name = path.stem.replace(".png", "").replace(".meta", "")
            frames.append(
                SpriteFrame(
                    name=_sanitize_name(sprite_name),
                    x=int(rect_match.group(1)),
                    y=int(rect_match.group(2)),
                    width=int(rect_match.group(3)),
                    height=int(rect_match.group(4)),
                )
            )
            return MetadataResult(source="unity_meta", frames=frames, confidence=1.0)
        return None

    # Çoklu sprite: her blok için name + rect çifti
    sprite_blocks = re.split(r"(?=^\s*-\s*serializedVersion:)", text, flags=re.MULTILINE)
    for block in sprite_blocks:
        name_m = re.search(r"^\s*name:\s*(.+)$", block, re.MULTILINE)
        rect_m = re.search(
            r"rect:\s*\n\s*x:\s*(\d+)\s*\n\s*y:\s*(\d+)\s*\n\s*width:\s*(\d+)\s*\n\s*height:\s*(\d+)",
            block,
        )
        if name_m and rect_m:
            frames.append(
                SpriteFrame(
                    name=_sanitize_name(name_m.group(1).strip()),
                    x=int(rect_m.group(1)),
                    y=int(rect_m.group(2)),
                    width=int(rect_m.group(3)),
                    height=int(rect_m.group(4)),
                )
            )

    if frames:
        return MetadataResult(source="unity_meta", frames=frames, confidence=1.0)
    return None


def _sanitize_name(name: str) -> str:
    """Dosya adı için güvenli isim üret."""
    base = Path(name).stem
    base = re.sub(r"[^\w\-]", "_", base)
    return base or "sprite"
