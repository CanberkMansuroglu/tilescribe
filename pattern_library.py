"""Bilinen tileset kalıp kütüphanesi — Faz 2 Adım 2.2b.

Grid boyutu ve hücre pozisyonuna göre semantik etiket eşleştirmesi.
Yeni kalıplar bu dict'e eklenebilir.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TilePattern:
    """Bir tileset kalıbının tanımı."""

    name: str
    rows: int
    cols: int
    # (row, col) -> semantik etiket
    labels: dict[tuple[int, int], str]


# --- 9-tile basit blob (3x3): 4 köşe + 4 kenar + 1 orta ---
PATTERN_9_TILE = TilePattern(
    name="simple_9_tile",
    rows=3,
    cols=3,
    labels={
        (0, 0): "top_left_corner",
        (0, 1): "top_edge",
        (0, 2): "top_right_corner",
        (1, 0): "left_edge",
        (1, 1): "center_fill",
        (1, 2): "right_edge",
        (2, 0): "bottom_left_corner",
        (2, 1): "bottom_edge",
        (2, 2): "bottom_right_corner",
    },
)

# --- Kenar-maskesi isimlendirme yardımcısı ---
# 4-bit maske: bit0=N(kuzey), bit1=E(doğu), bit2=S(güney), bit3=W(batı).
# Bir bit set ise o kenar komşu tile'a "bağlı/dolu" demektir. Bu adlandırma
# Faz 4'te (WFC adjacency) doğrudan komşuluk kuralı olarak kullanılabilir.
_DIR_BITS = (("N", 1), ("E", 2), ("S", 4), ("W", 8))


def edge_mask_name(mask: int) -> str:
    """4-bit kenar maskesini okunur bir etikete çevir.

    Örnekler: 0 -> "isolated", 0b0001 -> "edge_N", 0b0101 -> "edge_NS",
    0b1111 -> "fill_center".
    """
    if mask == 0:
        return "isolated"  # hiçbir kenar bağlı değil — tekil tile
    if mask == 0b1111:
        return "fill_center"  # 4 kenar da bağlı — iç dolgu
    dirs = "".join(name for name, bit in _DIR_BITS if mask & bit)
    return f"edge_{dirs}"


# --- 16-tile Wang/blob (4x4) — 4-bit kenar kombinasyon seti ---
# Yaygın row-major yerleşim: hücre indeksi = row*4 + col, indeks de kenar maskesidir
# (Tiled/genel "16 terrain" düzeni). Farklı bir tileset düzeni gelirse bu tablo
# tek yerden güncellenebilir.
def _build_16_wang_labels() -> dict[tuple[int, int], str]:
    labels: dict[tuple[int, int], str] = {}
    for r in range(4):
        for c in range(4):
            mask = r * 4 + c  # 0..15
            labels[(r, c)] = f"wang_{mask:04b}_{edge_mask_name(mask)}"
    return labels


PATTERN_16_WANG = TilePattern(
    name="wang_16_tile",
    rows=4,
    cols=4,
    labels=_build_16_wang_labels(),
)

# --- 47-tile blob (7x7 grid, köşeler boş) — RPG Maker tarzı ---
# Sadece dolu hücreler için etiket; boş hücreler atlanır
def _build_47_tile_labels() -> dict[tuple[int, int], str]:
    """47-tile blob için standart 7x7 yerleşim etiketleri."""
    # RPG Maker MV/MZ autotile B düzeni — 47 aktif hücre
    # Satır bazlı indeksleme (yaygın export düzeni)
    layout = [
        [None, "blob_0", "blob_1", "blob_2", "blob_3", "blob_4", None],
        ["blob_5", "blob_6", "blob_7", "blob_8", "blob_9", "blob_10", "blob_11"],
        ["blob_12", "blob_13", "blob_14", "blob_15", "blob_16", "blob_17", "blob_18"],
        ["blob_19", "blob_20", "blob_21", "blob_22", "blob_23", "blob_24", "blob_25"],
        ["blob_26", "blob_27", "blob_28", "blob_29", "blob_30", "blob_31", "blob_32"],
        ["blob_33", "blob_34", "blob_35", "blob_36", "blob_37", "blob_38", "blob_39"],
        [None, "blob_40", "blob_41", "blob_42", "blob_43", "blob_44", None],
    ]
    labels: dict[tuple[int, int], str] = {}
    for r, row in enumerate(layout):
        for c, label in enumerate(row):
            if label is not None:
                labels[(r, c)] = label
    return labels


PATTERN_47_BLOB = TilePattern(
    name="blob_47_tile",
    rows=7,
    cols=7,
    labels=_build_47_tile_labels(),
)

# Tüm bilinen kalıplar — boyut eşleşmesiyle aranır
KNOWN_PATTERNS: list[TilePattern] = [
    PATTERN_9_TILE,
    PATTERN_16_WANG,
    PATTERN_47_BLOB,
]


def match_pattern(rows: int, cols: int) -> TilePattern | None:
    """Grid boyutu bilinen bir kalıpla eşleşiyorsa kalıbı döndür."""
    for pattern in KNOWN_PATTERNS:
        if pattern.rows == rows and pattern.cols == cols:
            return pattern
    return None


def get_label_for_cell(pattern: TilePattern, row: int, col: int) -> str | None:
    """Kalıp içindeki hücre için semantik etiket."""
    return pattern.labels.get((row, col))
