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
# Faz 4'te (komşuluk/adjacency çıkarımı) doğrudan komşuluk kuralı olarak
# kullanılabilir — hangi harita üretici tükettiğinden bağımsız.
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


# ---------------------------------------------------------------------------
# Faz 4 — kalıptan komşuluk (adjacency) türetme
#
# Kalıp yalnız isim vermez; kalıbın kendisi komşuluğu TANIMLAR. Aşağıdaki
# yardımcılar bir kalıp içindeki iki tile'ın belirli bir yönde (yalnız kanonik
# "right"/"down") yan yana durup duramayacağını KESİN olarak söyler. Ters yönler
# (left/up) çağıran tarafından simetriyle türetilir.
# ---------------------------------------------------------------------------

# 9-tile kenar tipleri: bir tile'ın 4 kenarının "iç" (I) mi "sınır" (B) mi
# olduğunu kodlar. "I" = komşu grass tile'a bakar (o taraftan başka grass gelir),
# "B" = grass'ın bittiği dış sınır (o tarafa başka grass tile gelemez).
# Sıra: (top, right, bottom, left). Bu ~9 satırlık sabit veri, 3x3 blob'un
# komşuluğunu tam tanımlar (kenar-eşleşmesi terrain'i sonsuz döşenebilir yapar:
# ör. top_edge kendi sağında yine top_edge kabul eder).
_EDGE_INTERIOR = "I"
_EDGE_BORDER = "B"
NINE_TILE_EDGES: dict[str, tuple[str, str, str, str]] = {
    "top_left_corner": (_EDGE_BORDER, _EDGE_INTERIOR, _EDGE_INTERIOR, _EDGE_BORDER),
    "top_edge": (_EDGE_BORDER, _EDGE_INTERIOR, _EDGE_INTERIOR, _EDGE_INTERIOR),
    "top_right_corner": (_EDGE_BORDER, _EDGE_BORDER, _EDGE_INTERIOR, _EDGE_INTERIOR),
    "left_edge": (_EDGE_INTERIOR, _EDGE_INTERIOR, _EDGE_INTERIOR, _EDGE_BORDER),
    "center_fill": (_EDGE_INTERIOR, _EDGE_INTERIOR, _EDGE_INTERIOR, _EDGE_INTERIOR),
    "right_edge": (_EDGE_INTERIOR, _EDGE_BORDER, _EDGE_INTERIOR, _EDGE_INTERIOR),
    "bottom_left_corner": (_EDGE_INTERIOR, _EDGE_INTERIOR, _EDGE_BORDER, _EDGE_BORDER),
    "bottom_edge": (_EDGE_INTERIOR, _EDGE_INTERIOR, _EDGE_BORDER, _EDGE_INTERIOR),
    "bottom_right_corner": (_EDGE_INTERIOR, _EDGE_BORDER, _EDGE_BORDER, _EDGE_INTERIOR),
}
# Kenar tuple'ındaki indeksler
_TOP, _RIGHT, _BOTTOM, _LEFT = 0, 1, 2, 3


def parse_wang_mask(tag: str) -> int | None:
    """16-Wang semantik etiketinden 4-bit kenar maskesini çıkar.

    Etiket biçimi `_build_16_wang_labels`'ten gelir: "wang_0101_edge_NS".
    Maske biti: N=1, E=2, S=4, W=8 (bkz. _DIR_BITS) — bit set ise o kenar dolu.
    Eşleşmezse None.
    """
    if not tag or not tag.startswith("wang_"):
        return None
    parts = tag.split("_")
    if len(parts) < 2:
        return None
    bits = parts[1]
    if len(bits) != 4 or any(ch not in "01" for ch in bits):
        return None
    return int(bits, 2)


def _bit(mask: int, name: str) -> int:
    """Maskede verilen yön bitinin (N/E/S/W) durumu (0/1)."""
    for n, b in _DIR_BITS:
        if n == name:
            return 1 if (mask & b) else 0
    return 0


def pattern_adjacency(
    pattern_name: str,
    tag_a: str,
    tag_b: str,
    direction: str,
) -> bool | None:
    """A tile'ının B tile'ının komşusu olabileceğini kalıptan kesin türet.

    direction yalnız kanonik "right" (A solda, B sağda; A.sağ ↔ B.sol) veya
    "down" (A üstte, B altta; A.alt ↔ B.üst) olabilir.

    Döner:
      True  — kalıp bu komşuluğa İZİN verir
      False — kalıp bu komşuluğu YASAKLAR
      None  — kalıp bu tile'lar için karar veremez (etiketler tanınmadı; ör.
              47-blob "blob_N" etiketleri kardinal kenar bilgisi taşımaz →
              Kanal 3'e bırakılır)
    """
    if direction not in ("right", "down"):
        raise ValueError(f"kanonik yön 'right'/'down' olmalı, verilen: {direction}")

    if pattern_name == PATTERN_9_TILE.name:
        ea = NINE_TILE_EDGES.get(tag_a)
        eb = NINE_TILE_EDGES.get(tag_b)
        if ea is None or eb is None:
            return None
        if direction == "right":
            return ea[_RIGHT] == _EDGE_INTERIOR and eb[_LEFT] == _EDGE_INTERIOR
        return ea[_BOTTOM] == _EDGE_INTERIOR and eb[_TOP] == _EDGE_INTERIOR

    if pattern_name == PATTERN_16_WANG.name:
        ma = parse_wang_mask(tag_a)
        mb = parse_wang_mask(tag_b)
        if ma is None or mb is None:
            return None
        # Temas eden kenar bitleri uyuşmalı (dolu-dolu veya boş-boş).
        if direction == "right":
            return _bit(ma, "E") == _bit(mb, "W")
        return _bit(ma, "S") == _bit(mb, "N")

    # 47-blob ve bilinmeyen kalıplar: kardinal kenar bilgisi etiketten türetilemez.
    return None
