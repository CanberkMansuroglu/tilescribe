"""Ortak dosya-adı / etiket üretimi.

Faz 1-2 (blok taban ismi) ve Faz 3 (etiket temizleme, yeniden adlandırma) aynı
isimlendirme kurallarını paylaşsın diye tek modülde toplandı. Daha önce bu
mantık classifier ve resolve_uncertain arasında tekrarlanıyordu.
"""

from __future__ import annotations

import re
from pathlib import Path

# Semantik etiketin izin verilen karakter kümesi (dosya adı güvenliği)
_LABEL_SANITIZE = re.compile(r"[^a-z0-9_]+")
# Bir tile adının sonundaki koordinat eki (ör. _r0_c3)
_COORD_SUFFIX = re.compile(r"_r\d+_c\d+$")


def sanitize_label(label: str) -> str:
    """Bir etiketi güvenli snake_case dosya parçasına indir."""
    s = label.strip().lower().replace(" ", "_").replace("-", "_")
    s = _LABEL_SANITIZE.sub("_", s)
    return s.strip("_")


def build_new_name(eski_ad: str, label: str) -> str:
    """Yeni tile adı: base prefix korunur, koordinat eki etiketle değişir.

    Örn. Tilemap_Flat_block1_r0_c0.png + "grass_top_left_corner"
      -> Tilemap_Flat_block1_grass_top_left_corner.png
    """
    stem = Path(eski_ad).stem
    base = _COORD_SUFFIX.sub("", stem)  # sondaki _r#_c# varsa at
    if not base:
        base = "tile"
    return f"{base}_{sanitize_label(label)}.png"


def derive_base_name(
    source_path: Path,
    block_index: int = 0,
    position_hint: str | None = None,
) -> str:
    """Dosya/klasör adından blok taban ismi türet.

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
