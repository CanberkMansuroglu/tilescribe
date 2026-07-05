"""Üç kanıt kanalı — komşuluk kuralı üreticileri.

Öncelik sırası (yüksekten düşüğe): Kanal 1 (pattern) > Kanal 2 (example) >
Kanal 3 (edge). Her kanal, blok içi tile çiftleri hakkında kanonik yönlerde
("right"/"down") bir "verdict" (izin/yasak + güven) üretir; birleştirme ve
çelişki tespiti extract.py'de yapılır.

Bir kanal bir çift hakkında konuşmuyorsa o çift için verdict üretilmez (dict'te
yer almaz) — böylece "sessizlik" ile "yasak" birbirine karışmaz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tilescribe.classify.patterns import pattern_adjacency
from tilescribe.config import (
    ADJ_CONF_EDGE,
    ADJ_CONF_EDGE_LOW_VARIANCE,
    ADJ_CONF_EXAMPLE,
    ADJ_CONF_PATTERN,
    ADJ_LOW_VARIANCE_THRESHOLD,
)
from tilescribe.adjacency.edges import edge_similarity

# Kanal kaynak etiketleri (şemadaki "source" alanı + öncelik anahtarı)
SOURCE_PATTERN = "pattern"
SOURCE_EXAMPLE = "example"
SOURCE_EDGE = "edge"

# Kanonik yönler (ters yönler simetriyle türetilir)
CANONICAL_DIRECTIONS = ("right", "down")

# Kanonik yönde temas eden kenar çiftleri: A'nın hangi kenarı B'nin hangi kenarına değer
_TOUCHING = {
    "right": ("right", "left"),   # A.sağ ↔ B.sol
    "down": ("bottom", "top"),    # A.alt ↔ B.üst
}


@dataclass
class Verdict:
    """Bir kanalın tek bir (a, b, yön) çifti hakkındaki kararı."""

    allowed: bool
    confidence: float
    source: str
    low_variance_edge: bool = False
    score: float | None = None  # kanal 3 benzerlik skoru (çelişki logu için)


# --- Kanal 1: kalıptan tanımsal türetme -------------------------------------


def channel_pattern(
    tiles: list[dict],
    pattern_name: str,
) -> dict[tuple[str, str, str], Verdict]:
    """Kalıp eşleşmiş bir blok için kesin komşuluk kararları.

    `tiles`: her biri en az {"id", "semantic_tag"} içeren tile kayıtları.
    Kalıp bir çift için karar veremezse (None) o çift atlanır — bu tile'lar
    Kanal 3'e kalır. Kalıbın karar verdiği çiftlerde bu kanal son sözdür
    (hem izin hem YASAK verdict'i üretir).
    """
    verdicts: dict[tuple[str, str, str], Verdict] = {}
    for a in tiles:
        tag_a = a.get("semantic_tag")
        if not tag_a:
            continue
        for b in tiles:
            tag_b = b.get("semantic_tag")
            if not tag_b:
                continue
            for direction in CANONICAL_DIRECTIONS:
                allowed = pattern_adjacency(pattern_name, tag_a, tag_b, direction)
                if allowed is None:
                    continue
                verdicts[(a["id"], b["id"], direction)] = Verdict(
                    allowed=allowed,
                    confidence=ADJ_CONF_PATTERN,
                    source=SOURCE_PATTERN,
                )
    return verdicts


# --- Kanal 3: toleranslı kenar imzası karşılaştırma -------------------------


def channel_edges(
    tiles: list[dict],
    threshold: float,
) -> dict[tuple[str, str, str], Verdict]:
    """Kenar benzerliğinden komşuluk çıkar (piksel kanıtı).

    `tiles`: her biri {"id", "props"} içeren kayıtlar; props tile_properties()
    çıktısıdır ("_edges" ham şeritleri ve "edge_variance" içerir).

    Düşük varyanslı (tek renge yakın) kenardan üretilen kurala güven cezası
    uygulanır ve low_variance_edge işaretlenir — kural SİLİNMEZ, yalnız şüpheli
    olduğu belirtilir.
    """
    verdicts: dict[tuple[str, str, str], Verdict] = {}
    for a in tiles:
        ea = a["props"]["_edges"]
        va = a["props"]["edge_variance"]
        for b in tiles:
            eb = b["props"]["_edges"]
            vb = b["props"]["edge_variance"]
            for direction in CANONICAL_DIRECTIONS:
                side_a, side_b = _TOUCHING[direction]
                score = edge_similarity(ea[side_a], eb[side_b])
                low_var = (
                    va[side_a] < ADJ_LOW_VARIANCE_THRESHOLD
                    or vb[side_b] < ADJ_LOW_VARIANCE_THRESHOLD
                )
                conf = ADJ_CONF_EDGE_LOW_VARIANCE if low_var else ADJ_CONF_EDGE
                verdicts[(a["id"], b["id"], direction)] = Verdict(
                    allowed=score >= threshold,
                    confidence=conf,
                    source=SOURCE_EDGE,
                    low_variance_edge=low_var,
                    score=round(float(score), 4),
                )
    return verdicts


def collect_calibration_scores(
    tiles: list[dict],
    pattern_name: str,
) -> tuple[list[float], list[float]]:
    """Kalibrasyon için kalıbın kesin-doğru/kesin-yanlış çiftlerinin kenar skorları.

    Kalıbın "izin verdiği" (True) çiftlerin kenar-benzerlik skorları → true_scores;
    "yasakladığı" (False) çiftlerinki → false_scores. Bu iki dağılım Kanal 3
    eşiğini kalibre etmekte kullanılır (calibrate.py).
    """
    id_props = {t["id"]: t["props"] for t in tiles}
    true_scores: list[float] = []
    false_scores: list[float] = []
    for a in tiles:
        tag_a = a.get("semantic_tag")
        if not tag_a:
            continue
        for b in tiles:
            tag_b = b.get("semantic_tag")
            if not tag_b:
                continue
            for direction in CANONICAL_DIRECTIONS:
                allowed = pattern_adjacency(pattern_name, tag_a, tag_b, direction)
                if allowed is None:
                    continue
                side_a, side_b = _TOUCHING[direction]
                score = edge_similarity(
                    id_props[a["id"]]["_edges"][side_a],
                    id_props[b["id"]]["_edges"][side_b],
                )
                (true_scores if allowed else false_scores).append(float(score))
    return true_scores, false_scores


# --- Kanal 2: örnek haritadan gözlem (opsiyonel) ----------------------------


def _cell_hash(cell: np.ndarray) -> bytes:
    """Örnek harita hücresinin tam-eşleşme için ham baytları."""
    return np.ascontiguousarray(cell[:, :, :3]).tobytes()


def channel_example(
    example_rgba: np.ndarray,
    tile_w: int,
    tile_h: int,
    tiles: list[dict],
    match_threshold: float,
) -> dict[tuple[str, str, str], Verdict]:
    """Örnek haritada FİİLEN yan yana görülen çiftleri kural olarak kaydet.

    Her hücre eldeki tile'larla eşleştirilir: önce tam piksel-hash, bulunamazsa
    en yakın toleranslı eşleşme; eşik altındaysa hücre atlanır. Sanatçı niyetini
    tahmin etmez, gözlemler — bu yüzden yüksek güven (0.9) alır.
    """
    h, w = example_rgba.shape[:2]
    if tile_w <= 0 or tile_h <= 0 or w < tile_w or h < tile_h:
        return {}

    rows = h // tile_h
    cols = w // tile_w

    # Tile referansları: tam-hash tablosu + benzerlik için kenar şeritleri
    hash_to_id: dict[bytes, str] = {}
    for t in tiles:
        arr = t.get("array")
        if arr is None or arr.shape[0] != tile_h or arr.shape[1] != tile_w:
            continue
        hash_to_id.setdefault(_cell_hash(arr), t["id"])

    def match_cell(cell: np.ndarray) -> str | None:
        exact = hash_to_id.get(_cell_hash(cell))
        if exact is not None:
            return exact
        # Toleranslı: tüm-hücre RGB benzerliği (kenar metriğiyle aynı ölçek)
        best_id, best_score = None, -1.0
        cell_flat = cell[:, :, :3].astype(np.float64).reshape(-1, 3)
        for t in tiles:
            arr = t.get("array")
            if arr is None or arr.shape[0] != tile_h or arr.shape[1] != tile_w:
                continue
            other = arr[:, :, :3].astype(np.float64).reshape(-1, 3)
            dist = np.sqrt(np.sum((cell_flat - other) ** 2, axis=1)).mean()
            score = 1.0 - dist / (np.sqrt(3.0) * 255.0)
            if score > best_score:
                best_id, best_score = t["id"], score
        if best_id is not None and best_score >= match_threshold:
            return best_id
        return None

    # Izgarala ve her hücreyi eşleştir
    grid_ids: list[list[str | None]] = []
    for r in range(rows):
        row_ids: list[str | None] = []
        for c in range(cols):
            cell = example_rgba[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w]
            row_ids.append(match_cell(cell))
        grid_ids.append(row_ids)

    verdicts: dict[tuple[str, str, str], Verdict] = {}

    def observe(a_id: str | None, b_id: str | None, direction: str) -> None:
        if a_id is None or b_id is None:
            return
        verdicts[(a_id, b_id, direction)] = Verdict(
            allowed=True, confidence=ADJ_CONF_EXAMPLE, source=SOURCE_EXAMPLE
        )

    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                observe(grid_ids[r][c], grid_ids[r][c + 1], "right")
            if r + 1 < rows:
                observe(grid_ids[r][c], grid_ids[r + 1][c], "down")

    return verdicts
