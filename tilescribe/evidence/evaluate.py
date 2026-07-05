"""Zincir değerlendirme mantığı.

Mevcut `decide_block_grid`'in davranışını bit-eşit korumak için karar sırası:

    1. Herhangi bir Evidence(veto=True) skoru veto_threshold'un altındaysa
       → zincir reddedilir. Bu, `grid.status != "ok" or rows*cols<=1
       or occupied<2` gibi mevcut short-circuit guard'ların doğrudan
       karşılığıdır.
    2. CHANNEL aşamasındaki en yüksek skor `floor`'un altındaysa → zincir
       reddedilir. `max(grid_reliability, consensus_channel) < FLOOR`
       kontrolünün doğrudan karşılığı.
    3. Aksi halde → zincir kabul edilir; confidence = en güçlü kanal skoru.

Not: Weighted-average birleştirme (tartışılan "iki aşamalı karar" mantığı)
bu ilk sürümde eklenmiyor — çünkü mevcut mantık zaten "tek güçlü kanal
yeterli" (max) davranışında ve regresyon güvencesi için önce bit-eşit
taşıma yapılıyor. Sonraki adımlarda weighted-avg opsiyonel ikinci aşama
olarak eklenecek (rollout flag ile).
"""

from __future__ import annotations

from .types import ChainVerdict, Evidence, EvidenceStage


def evaluate_chain(evidences: list[Evidence], floor: float) -> ChainVerdict:
    """Kanıt zincirini değerlendir; kabul/red kararı ve gerekçe döndür.

    Args:
        evidences: Zincirdeki tüm kanıtlar (hipotez + kanal + çapraz + kapı).
        floor:     CHANNEL aşamasındaki en yüksek skor için alt eşik.

    Returns:
        ChainVerdict: allowed / confidence / blocking bilgisi + tam kanıt listesi.
    """
    # Aşama 1: veto tetiklemesi (bit-eşit `or ...` short-circuit karşılığı).
    for ev in evidences:
        if ev.veto and ev.score < ev.veto_threshold:
            return ChainVerdict(
                allowed=False,
                confidence=float(ev.score),
                blocking_stage=ev.stage.value,
                blocking_name=ev.name,
                evidences=list(evidences),
            )

    # Aşama 2: kanal skorlarının max'ı floor'un üstünde mi?
    channel_scores = [
        float(ev.score) for ev in evidences if ev.stage is EvidenceStage.CHANNEL
    ]
    best = max(channel_scores) if channel_scores else 0.0

    if best < floor:
        return ChainVerdict(
            allowed=False,
            confidence=best,
            blocking_stage=EvidenceStage.GATE.value,
            blocking_name="reliability_floor",
            evidences=list(evidences),
        )

    return ChainVerdict(
        allowed=True,
        confidence=best,
        evidences=list(evidences),
    )
