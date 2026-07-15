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


def extract_edges(rgba: np.ndarray) -> dict[str, np.ndarray]:
    """Tile'ın 4 kenarından birer piksel şeridi çıkar.

    Döner: {"top","right","bottom","left"} → her biri (L, C) float dizi; C girişte
    alpha varsa 4 (RGBA), yoksa 3 (RGB). top/bottom uzunluğu = genişlik; left/right
    uzunluğu = yükseklik. Alpha korunur çünkü kenar EŞLEŞMESİ şeffaflığa duyarlıdır:
    dolu bir kenar ile boş (şeffaf) bir kenar yan yana gelince süreklilik kopar.
    """
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("RGB(A) görsel bekleniyor (H,W,>=3)")
    chan = arr[:, :, : min(4, arr.shape[2])].astype(np.float64)
    return {
        "top": chan[0, :, :].copy(),
        "bottom": chan[-1, :, :].copy(),
        "left": chan[:, 0, :].copy(),
        "right": chan[:, -1, :].copy(),
    }


def edge_variance(strip: np.ndarray) -> float:
    """Kenar şeridinin renk varyansı → 0-1 (RGB kanal std'lerinin ortalaması / 255).

    ~0 = tek renge yakın (düşük varyans, "simetrik kenar tuzağı" adayı). Varyans
    yalnız RGB üzerinden ölçülür (alpha kanalı hariç): amaç görünür renk çeşitliliği.
    """
    arr = np.asarray(strip, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    rgb = arr[:, :3]
    std = np.std(rgb, axis=0)  # kanal başına std
    return float(np.mean(std) / 255.0)


def _resample(strip: np.ndarray, length: int) -> np.ndarray:
    """Kenar şeridini verilen uzunluğa (doğrusal interpolasyonla) örnekle.

    Farklı boyutlu tile'ların kenarları karşılaştırılabilsin diye; aynı blok
    içinde tile'lar genelde aynı boyuttadır, bu yalnız güvenlik ağıdır. Kanal
    sayısı (RGB veya RGBA) korunur.
    """
    n = strip.shape[0]
    channels = strip.shape[1] if strip.ndim == 2 else 3
    if n == length:
        return strip
    if n == 0:
        return np.zeros((length, channels), dtype=np.float64)
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, length)
    return np.stack([np.interp(dst, src, strip[:, c]) for c in range(channels)], axis=1)


def _split_rgb_alpha(strip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Şeritten (RGB, alpha) ayır; alpha yoksa tümü opak (1.0) kabul edilir."""
    rgb = strip[:, :3]
    if strip.shape[1] >= 4:
        alpha = strip[:, 3] / 255.0
    else:
        alpha = np.ones(strip.shape[0], dtype=np.float64)
    return rgb, alpha


def edge_similarity(strip_a: np.ndarray, strip_b: np.ndarray) -> float:
    """İki kenar şeridi arasındaki alpha-duyarlı benzerlik (0-1; 1 = birebir).

    Piksel çifti başına birleşik uyum:
      - iki piksel de OPAK ise → RGB Öklid uzaklığından renk benzerliği,
      - ikisi de ŞEFFAF ise → süreklilik korunur, tam uyum (boş boşa mate olur),
      - biri opak biri şeffaf ise → süreksizlik, uyumsuz (~0).
    Kapsama farkı `1 - |αa - αb|` ile, paylaşılan opaklık `min(αa, αb)` ile tartılır.
    Alpha yoksa (RGB giriş) tüm pikseller opak sayılır → saf RGB metriğine indirgenir
    (geriye tam uyumlu). Tam eşitlik dayatılmaz — kontur/dithering toleranslıdır.
    """
    a = np.asarray(strip_a, dtype=np.float64)
    b = np.asarray(strip_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return 0.0
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("kenar şeridi (L, C) biçiminde olmalı")
    if a.shape[0] != b.shape[0]:
        length = min(a.shape[0], b.shape[0])
        a = _resample(a, length)
        b = _resample(b, length)

    rgb_a, alpha_a = _split_rgb_alpha(a)
    rgb_b, alpha_b = _split_rgb_alpha(b)

    dist = np.sqrt(np.sum((rgb_a - rgb_b) ** 2, axis=1))  # piksel başına Öklid
    color_sim = 1.0 - dist / _MAX_RGB_DIST  # opak-opak renk uyumu

    shared = np.minimum(alpha_a, alpha_b)  # ortak opaklık payı
    coverage_match = 1.0 - np.abs(alpha_a - alpha_b)  # kapsama uyumu
    # shared=1 (iki opak) → renk uyumu; shared=0 (iki şeffaf) → 1 (süreklilik).
    per_pixel = coverage_match * (shared * color_sim + (1.0 - shared))

    score = float(np.mean(per_pixel))
    return max(0.0, min(1.0, score))


def edge_hash(strip: np.ndarray) -> str:
    """Kenar şeridinden kısa, kararlı bir imza hash'i (şema gösterimi için).

    RGB renkler 8-adımlık kovalara nicemlenir ki 1-2 tonluk gürültü aynı hash'i
    versin (kaba görsel imza); tam-eşleşme kararı bu hash'e değil, edge_similarity
    metriğine dayanır.
    """
    arr = np.asarray(strip, dtype=np.int32)
    if arr.size == 0:
        return "empty"
    quant = (arr[:, :3] // 8).astype(np.uint8)
    return hashlib.blake2s(quant.tobytes(), digest_size=6).hexdigest()


def edge_socket(strip: np.ndarray, samples: int = 8, color_levels: int = 8) -> str:
    """Kenardan TOLERANSLI ayrık "soket" kodu (WFC-tarzı komşuluk için).

    edge_similarity süreklidir ve kalibre bir eşik ister; soket ise kenarı sabit
    uzunlukta, kaba nicemlenmiş bir dizeye indirir. İki kenarın SOKETİ eşitse
    ayrık-eşleşme (kalibrasyonsuz, tutarlı) yapılabilir — bir exporter bu alanı
    doğrudan "kenar tipi" olarak kullanabilir.

    Tolerans üç yerden gelir: (1) sabit `samples`'a yeniden örnekleme boyut/uzunluk
    farkını yutar, (2) renk `color_levels` kovaya nicemlenir (dithering toleransı),
    (3) şeffaf piksel rengi anlamsız olduğundan 'X' token'ıyla kodlanır (alpha
    duyarlı). Döner: kısa, kararlı hex imza.
    """
    arr = np.asarray(strip, dtype=np.float64)
    if arr.size == 0:
        return "empty"
    res = _resample(arr, samples)
    rgb, alpha = _split_rgb_alpha(res)
    step = 256 // color_levels
    quant = np.clip((rgb // step).astype(np.int32), 0, color_levels - 1)
    tokens: list[str] = []
    for i in range(res.shape[0]):
        if alpha[i] <= 0.5:
            tokens.append("X")  # şeffaf: renk yok sayılır
        else:
            tokens.append(f"{quant[i, 0]}{quant[i, 1]}{quant[i, 2]}")
    raw = "-".join(tokens).encode("ascii")
    return hashlib.blake2s(raw, digest_size=6).hexdigest()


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

    Döner: mean_color, occupancy, edge_signatures (4 hash), edge_sockets (4 toleranslı
    ayrık soket kodu), edge_variance (4 float). Ayrıca dahili kullanım için ham kenar
    şeritlerini de içerir ("_edges" anahtarı, JSON'a yazılmaz — çağıran metrik
    hesabında kullanır).
    """
    edges = extract_edges(rgba)
    return {
        "mean_color": mean_color(rgba),
        "occupancy": round(occupancy(rgba), 4),
        "edge_signatures": {name: edge_hash(edges[name]) for name in EDGE_NAMES},
        "edge_sockets": {name: edge_socket(edges[name]) for name in EDGE_NAMES},
        "edge_variance": {name: round(edge_variance(edges[name]), 4) for name in EDGE_NAMES},
        "_edges": edges,
    }
