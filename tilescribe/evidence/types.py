"""Kanıt zinciri veri tipleri.

Rapor serileştirmesi için `to_dict()` sağlanır (models.py stiliyle uyumlu).
Evidence nesneleri kararlı sıralanabilsin diye alanlar frozen dataclass
olarak tutulur — aynı girdi aynı çıktı garantisi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EvidenceStage(str, Enum):
    """Zincirdeki dört aşama.

    - HYPOTHESIS: adayı üretti (T, padding, rows, cols…). İlk sürümde kullanılmıyor
      (mevcut `detect_grid` tek hipotez üretir) ama otokorelasyon/dosya-adı
      hipotezleri eklenince buraya girecek.
    - CHANNEL:    "gerçek grid mi?" güvenilirlik kanalı (0-1 sürekli skor).
    - CROSS_CHECK: bağımsız doğrulama; genelde `veto=True` işaretlidir
      (ör. dolu hücre sayısı < 2 → tek başına dilimlemeyi engeller).
    - GATE:       genel güvenilirlik kapısı (max/weighted-avg + floor).
    """

    HYPOTHESIS = "hypothesis"
    CHANNEL = "channel"
    CROSS_CHECK = "cross_check"
    GATE = "gate"


@dataclass(frozen=True)
class Evidence:
    """Tek bir kanıt kaydı.

    score:          0.0-1.0 arası sürekli değer (yüksek = pozitif kanıt).
    weight:         birleştirmede ağırlık (şimdilik yalnız rapor için;
                    karar mantığı CHANNEL kanallarının max'ını alır).
    veto:           True ise `score < veto_threshold` durumu zinciri
                    tek başına reddeder. Bu, mevcut `or ...` guard'larının
                    (grid.status != "ok", occupied < 2 vb.) doğrudan
                    karşılığıdır — davranış bit-eşit korunur.
    detail:         debug/rapor için serbest form ek bilgi (ör. hangi
                    hipotez, hangi tile boyutu, kaç ada uyumu).
    """

    stage: EvidenceStage
    name: str
    score: float
    weight: float = 1.0
    veto: bool = False
    veto_threshold: float = 0.5
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {
            "stage": self.stage.value,
            "name": self.name,
            "score": round(float(self.score), 4),
        }
        if self.weight != 1.0:
            d["weight"] = round(float(self.weight), 4)
        if self.veto:
            d["veto"] = True
            d["veto_threshold"] = round(float(self.veto_threshold), 4)
        if self.detail:
            d["detail"] = self.detail
        return d


@dataclass
class ChainVerdict:
    """Zincirin nihai kararı — `evaluate_chain` çıktısı.

    allowed:         True → kanıt zinciri "geç" der (Faz 1'de dilimle,
                     Faz 4'te kural üret). False → zincir reddedildi.
    confidence:      allowed=True ise en güçlü CHANNEL skorunun değeri.
                     False ise (varsa) reddedilme skoru; yoksa 0.
    blocking_stage:  reddedildiyse hangi aşamada takıldı ("cross_check",
                     "gate", ...). Rapor/debug için kritik: "neden bu blok
                     dilimlenmedi?" sorusunu tek satırda cevaplar.
    blocking_name:   reddedildiyse hangi Evidence.name veto etti.
    evidences:       zincirdeki tüm kanıtlar (rapora eklenir; şu an
                     opsiyoneldir, geriye uyumluluk için).
    """

    allowed: bool
    confidence: float
    blocking_stage: str | None = None
    blocking_name: str | None = None
    evidences: list[Evidence] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "allowed": bool(self.allowed),
            "confidence": round(float(self.confidence), 4),
            "evidences": [e.to_dict() for e in self.evidences],
        }
        if self.blocking_stage:
            d["blocking_stage"] = self.blocking_stage
        if self.blocking_name:
            d["blocking_name"] = self.blocking_name
        return d
