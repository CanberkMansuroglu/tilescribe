"""Kanal 3 kenar-benzerliği eşiğinin kalibrasyonu.

Eşik SABİT KODLANMAZ: Kanal 1'in kesin-doğru (kalıptan izinli) ve kesin-yanlış
(kalıbın yasakladığı) çiftleri üzerinde Kanal 3 metriği çalıştırılır; iki dağılımı
ayıran eşik seçilir. Bu, güvenilirlik kapısındaki 0.8 kalibrasyonuyla aynı
yöntemdir. Kalıp eşleşmesi olmayan bir koşuda kalibrasyon verisi yoksa muhafazakâr
bir varsayılan kullanılır ve "kalibre edilmemiş" uyarısı düşülür.
"""

from __future__ import annotations

from dataclasses import dataclass

from tilescribe.config import (
    ADJ_EDGE_DEFAULT_THRESHOLD,
    ADJ_EDGE_THRESHOLD_MAX,
    ADJ_EDGE_THRESHOLD_MIN,
)

_UNCALIBRATED_WARNING = (
    "kalibre edilmemiş eşik: hiç kalıp eşleşmediğinden Kanal 3 için "
    "muhafazakâr varsayılan eşik kullanıldı"
)


@dataclass
class Calibration:
    """Kalibrasyon sonucu — şemadaki `calibration` bloğuna serialize edilir."""

    threshold: float
    calibrated: bool
    sample_count: int
    warning: str | None = None

    def to_dict(self) -> dict:
        d = {
            "threshold": round(self.threshold, 4),
            "calibrated": self.calibrated,
            "sample_count": self.sample_count,
        }
        if self.warning:
            d["warning"] = self.warning
        return d


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def calibrate_threshold(
    true_scores: list[float],
    false_scores: list[float],
) -> Calibration:
    """İki dağılımdan Kanal 3 eşiğini seç.

    - İki dağılım tamamen ayrıksa (min(true) > max(false)): eşik tam ortalarına.
    - Örtüşme varsa: medyanların ortası (dağılımları en iyi ayıran makul nokta).
    - Herhangi biri boşsa: kalibrasyon yapılamaz → varsayılan + uyarı.
    Sonuç güvenli aralığa ([MIN, MAX]) sıkıştırılır.
    """
    if not true_scores or not false_scores:
        return Calibration(
            threshold=ADJ_EDGE_DEFAULT_THRESHOLD,
            calibrated=False,
            sample_count=len(true_scores) + len(false_scores),
            warning=_UNCALIBRATED_WARNING,
        )

    if min(true_scores) > max(false_scores):
        raw = (min(true_scores) + max(false_scores)) / 2.0
    else:
        raw = (_median(true_scores) + _median(false_scores)) / 2.0

    threshold = max(ADJ_EDGE_THRESHOLD_MIN, min(ADJ_EDGE_THRESHOLD_MAX, raw))
    return Calibration(
        threshold=threshold,
        calibrated=True,
        sample_count=len(true_scores) + len(false_scores),
    )
