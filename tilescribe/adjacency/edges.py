"""Kenar imzası, varyans, hash ve toleranslı benzerlik metriği (Kanal 3 çekirdeği).

Pixel art'ta yan yana gelmesi için çizilmiş tile'ların kenarları bile kontur
çizgisi/dithering yüzünden birebir aynı olmayabilir; bu yüzden tam eşitlik
YASAK — benzerlik sürekli bir 0-1 skoruyla ölçülür. Ayrıca düz dolgu tile'ının
(ör. çim_orta) neredeyse tek renk kenarları her şeyle "eşleşme" eğilimindedir;
bu tuzak edge_variance ile ölçülüp çağıran tarafında cezalandırılır.
"""

from __future__ import annotations

import hashlib

import numpy as np

# Kenar şeridi genişliği (px). 1px, pixel-art kontur/geçişi için yeterli.
EDGE_STRIP_WIDTH = 1

# RGB Öklid uzaklığının teorik maksimumu (0-1 normalizasyonu için).
_MAX_RGB_DIST = float(np.sqrt(3.0) * 255.0)

# Kenar yönleri (tile'ın 4 kenarı)
EDGE_NAMES = ("top", "right", "bottom", "left")


def _as_rgb(rgba: np.ndarray) -> np.ndarray:
    """(H,W,4|3) girişten RGB (H,W,3) float dizi döndür."""
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("RGB(A) görsel bekleniyor (H,W,>=3)")
    return arr[:, :, :3].astype(np.float64)


def extract_edges(rgba: np.ndarray) -> dict[str, np.ndarray]:
    """Tile'ın 4 kenarından birer piksel şeridi çıkar.

    Döner: {"top","right","bottom","left"} → her biri (L, 3) RGB float dizi.
    top/bottom uzunluğu = genişlik; left/right uzunluğu = yükseklik.
    """
    rgb = _as_rgb(rgba)
    return {
        "top": rgb[0, :, :].copy(),
        "bottom": rgb[-1, :, :].copy(),
        "left": rgb[:, 0, :].copy(),
        "right": rgb[:, -1, :].copy(),
    }


def edge_variance(strip: np.ndarray) -> float:
    """Kenar şeridinin renk varyansı → 0-1 (kanal std'lerinin ortalaması / 255).

    ~0 = tek renge yakın (düşük varyans, "simetrik kenar tuzağı" adayı).
    """
    if strip.size == 0:
        return 0.0
    std = np.std(strip.astype(np.float64), axis=0)  # kanal başına std
    return float(np.mean(std) / 255.0)


def _resample(strip: np.ndarray, length: int) -> np.ndarray:
    """Kenar şeridini verilen uzunluğa (doğrusal interpolasyonla) örnekle.

    Farklı boyutlu tile'ların kenarları karşılaştırılabilsin diye; aynı blok
    içinde tile'lar genelde aynı boyuttadır, bu yalnız güvenlik ağıdır.
    """
    n = strip.shape[0]
    if n == length:
        return strip
    if n == 0:
        return np.zeros((length, 3), dtype=np.float64)
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, length)
    return np.stack([np.interp(dst, src, strip[:, c]) for c in range(3)], axis=1)


def edge_similarity(strip_a: np.ndarray, strip_b: np.ndarray) -> float:
    """İki kenar şeridi arasındaki benzerlik (0-1; 1 = birebir).

    Metrik: piksel çifti başına RGB Öklid uzaklığı, kenar boyunca ortalanıp
    teorik maks. uzaklığa normalize edilir; skor = 1 - normalize(uzaklık).
    Tam eşitlik dayatılmaz — kontur/dithering farkları toleranslı ele alınır.
    """
    a = np.asarray(strip_a, dtype=np.float64)
    b = np.asarray(strip_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return 0.0
    if a.shape[0] != b.shape[0]:
        length = min(a.shape[0], b.shape[0])
        a = _resample(a, length)
        b = _resample(b, length)
    dist = np.sqrt(np.sum((a - b) ** 2, axis=1))  # piksel başına Öklid
    mean_dist = float(np.mean(dist))
    score = 1.0 - (mean_dist / _MAX_RGB_DIST)
    return max(0.0, min(1.0, score))


def edge_hash(strip: np.ndarray) -> str:
    """Kenar şeridinden kısa, kararlı bir imza hash'i (şema gösterimi için).

    Renkler 8-adımlık kovalara nicemlenir ki 1-2 tonluk gürültü aynı hash'i
    versin (kaba görsel imza); tam-eşleşme kararı bu hash'e değil, edge_similarity
    metriğine dayanır.
    """
    if strip.size == 0:
        return "empty"
    quant = (np.asarray(strip, dtype=np.int32) // 8).astype(np.uint8)
    return hashlib.blake2s(quant.tobytes(), digest_size=6).hexdigest()


def mean_color(rgba: np.ndarray) -> list[int]:
    """İçerik (alpha>0) piksellerinin ortalama RGB'si; içerik yoksa [0,0,0]."""
    arr = np.asarray(rgba)
    rgb = arr[:, :, :3].astype(np.float64)
    if arr.shape[2] >= 4:
        mask = arr[:, :, 3] > 0
        if mask.any():
            return [int(round(v)) for v in rgb[mask].mean(axis=0)]
        return [0, 0, 0]
    return [int(round(v)) for v in rgb.reshape(-1, 3).mean(axis=0)]


def occupancy(rgba: np.ndarray) -> float:
    """İçerik (alpha>0) piksel oranı; alpha yoksa 1.0."""
    arr = np.asarray(rgba)
    if arr.shape[2] < 4:
        return 1.0
    total = arr.shape[0] * arr.shape[1]
    if total == 0:
        return 0.0
    return float((arr[:, :, 3] > 0).sum()) / total


def tile_properties(rgba: np.ndarray) -> dict:
    """Bir tile için şemaya giren tüm özellikleri hesapla.

    Döner: mean_color, occupancy, edge_signatures (4 hash), edge_variance (4 float).
    Ayrıca dahili kullanım için ham kenar şeritlerini de içerir ("_edges" anahtarı,
    JSON'a yazılmaz — çağıran metrik hesabında kullanır).
    """
    edges = extract_edges(rgba)
    return {
        "mean_color": mean_color(rgba),
        "occupancy": round(occupancy(rgba), 4),
        "edge_signatures": {name: edge_hash(edges[name]) for name in EDGE_NAMES},
        "edge_variance": {name: round(edge_variance(edges[name]), 4) for name in EDGE_NAMES},
        "_edges": edges,
    }
