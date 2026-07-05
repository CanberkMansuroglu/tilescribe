"""Ortak kanıt zinciri (evidence chain) altyapısı.

Fazlar arası tekrar eden "hipotez üret → kanıt topla → çapraz doğrula →
güvenilirlik kapısı" pattern'inin tek soyutlaması. İlk kullanıcı Faz 1
`decide_block_grid`, sonraki adımlarda Faz 4 (adjacency) da aynı yapıya
taşınabilir.

Amaç: yeni bir kanıt kaynağı (ör. autocorrelation, cut-line veto, SSIM)
eklemek "yeni Evidence üret + zincire ekle" seviyesine iner; karar mantığı
tek yerde yaşar ve rapora tam izlenebilirlik döner.

Not: Bu paketin ilk sürümü davranış-nötrdür. `evaluate_chain` mevcut
`decide_block_grid` semantiğiyle bit-eşit sonuç üretecek şekilde tasarlandı;
yalnızca kanıtları toplanmış hâlde döner.
"""

from __future__ import annotations

from .evaluate import evaluate_chain
from .types import ChainVerdict, Evidence, EvidenceStage

__all__ = [
    "ChainVerdict",
    "Evidence",
    "EvidenceStage",
    "evaluate_chain",
]
