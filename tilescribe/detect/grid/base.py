"""Grid tespiti — ortak veri tipi ve aday hücre boyutları.

Tüm grid alt modülleri (detector / consensus / frame / slice) bu modüle bağlıdır;
kendileri arasında bağımlılık yoktur (döngüsüz).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tilescribe.config import MAX_FRAME_CELLS, MIN_TILE_DIM, STANDARD_TILE_SIZES


@dataclass
class GridDetectionResult:
    """Bir blok için grid tespit sonucu."""

    tile_width: int
    tile_height: int
    padding: int  # tile'lar arası şeffaf boşluk (px)
    rows: int
    cols: int
    confidence: float  # 0-1
    status: str  # "ok" | "belirsiz_grid"


def candidate_cell_sizes(w: int, h: int) -> list[int]:
    """Denenecek kare hücre boyutları — ölçekten bağımsız.

    Sabit `STANDARD_TILE_SIZES` yalnızca pixel-art'a (≤64px) uygundu; yüksek
    çözünürlüklü sprite'larda gerçek tile 128/192/256px olabilir. Bu yüzden
    standart listeye ek olarak, görselin genişlik/yüksekliğini 2..64 hücreye
    tam bölen boyutlar da aday olur. Böylece hem 8px pixel-art hem büyük kareler
    tek mantıkla yakalanır.
    """
    sizes: set[int] = {s for s in STANDARD_TILE_SIZES if s >= MIN_TILE_DIM}
    for dim in (w, h):
        for n in range(2, MAX_FRAME_CELLS + 1):
            if dim % n == 0:
                cell = dim // n
                if cell >= MIN_TILE_DIM:
                    sizes.add(cell)
    return sorted(sizes)


def autocorr_period(profile: np.ndarray) -> int:
    """Gradyan projeksiyon profilinin otokorelasyonundan TEMEL periyodu tahmin et.

    Aday-tarama (candidate_cell_sizes) yalnız görselin tam bölenlerini üretir;
    kenarında birkaç px artık margin olan sheet'lerde gerçek boyut hiçbir bölen
    olmayabilir. Otokorelasyon ise periyodu doğrudan sinyalin kendinden çıkarır:
    parça-sabit bir grid'de profil, tile adımında (pitch) kendini tekrar eder;
    bu tekrar otokorelasyonun ilk belirgin tepesindedir.

    Ölçek bağımsızdır ve harmonikleri temelden ayırır: 2T'de de tepe olur ama
    İLK anlamlı tepe temel periyottur (T), 2T değil. Böylece aday havuzuna gerçek
    boyut da eklenir; margin'li sheet'lerde "hiçbir bölen uymuyor" durumu düzelir.

    Returns:
        Temel periyot (px) veya güvenilir tepe yoksa 0.
    """
    n = len(profile)
    if n < 2 * MIN_TILE_DIM:
        return 0
    # DC bileşenini (ortalama parlaklık) çıkar; sadece SALINIM otokorelasyona girsin.
    sig = profile.astype(np.float64) - float(profile.mean())
    if not np.any(sig):
        return 0
    # Tam otokorelasyon (yalnız non-negatif gecikmeler); lag=0 enerjiye normalize.
    full = np.correlate(sig, sig, mode="full")
    acf = full[n - 1 :]
    zero = acf[0]
    if zero <= 0:
        return 0
    acf = acf / zero

    # İlk belirgin yerel tepe: MIN_TILE_DIM'den başlayıp komşularından büyük ve
    # yeterince güçlü (>=0.3) ilk lag. Bu, en küçük tekrar adımı = temel periyottur.
    best_lag = 0
    best_val = 0.3  # zayıf/gürültü tepelerini ele
    upper = min(n // 2, n - 1)
    for lag in range(MIN_TILE_DIM, upper):
        v = acf[lag]
        if v >= best_val and v >= acf[lag - 1] and v >= acf[lag + 1]:
            best_lag = lag
            best_val = v
            break
    return best_lag
