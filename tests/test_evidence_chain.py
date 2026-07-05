"""Kanıt zinciri (evidence chain) altyapı testleri.

İki katmanda doğrulama:

1. `evaluate_chain` biriminin karar mantığı — veto önce, gate sonra, max
   çalışıyor mu; mevcut `or ...` + `max()` semantiğini bit-eşit üretiyor mu.
2. `decide_block_grid` gerçek pikseller üzerinden — refactor davranışı
   değiştirmemiş olmalı; ek olarak verdict.evidences dolu ve to_dict()
   JSON-serialize edilebilir olmalı.
"""

from __future__ import annotations

import json

import numpy as np

from tilescribe.config import GRID_RELIABILITY_FLOOR
from tilescribe.decisions import decide_block_grid
from tilescribe.detect.grid import GridDetectionResult, detect_grid
from tilescribe.evidence import Evidence, EvidenceStage, evaluate_chain

# --- evaluate_chain birim testleri ------------------------------------------


def _channel(name: str, score: float) -> Evidence:
    return Evidence(stage=EvidenceStage.CHANNEL, name=name, score=score)


def _veto(name: str, score: float, threshold: float = 0.5) -> Evidence:
    return Evidence(
        stage=EvidenceStage.CROSS_CHECK,
        name=name,
        score=score,
        veto=True,
        veto_threshold=threshold,
    )


def test_empty_evidences_gate_reject():
    """Hiç kanıt yoksa gate reddi (confidence 0)."""
    v = evaluate_chain([], floor=0.8)
    assert v.allowed is False
    assert v.confidence == 0.0
    assert v.blocking_stage == EvidenceStage.GATE.value
    assert v.blocking_name == "reliability_floor"


def test_single_channel_above_floor_allowed():
    v = evaluate_chain([_channel("reliability", 0.85)], floor=0.8)
    assert v.allowed is True
    assert v.confidence == 0.85
    assert v.blocking_stage is None


def test_single_channel_below_floor_rejected():
    v = evaluate_chain([_channel("reliability", 0.5)], floor=0.8)
    assert v.allowed is False
    assert v.confidence == 0.5
    assert v.blocking_stage == EvidenceStage.GATE.value


def test_max_semantics_two_channels():
    """Mevcut max(reliability, consensus_channel) davranışı korunmalı."""
    v = evaluate_chain(
        [_channel("reliability", 0.3), _channel("consensus", 0.9)],
        floor=0.8,
    )
    assert v.allowed is True
    assert v.confidence == 0.9  # max, ortalama değil


def test_veto_short_circuits_before_gate():
    """Veto tetiği; kanal skoru yüksek olsa bile karar reddedilir."""
    v = evaluate_chain(
        [_veto("occupied_min", 0.0), _channel("reliability", 0.99)],
        floor=0.8,
    )
    assert v.allowed is False
    assert v.blocking_stage == EvidenceStage.CROSS_CHECK.value
    assert v.blocking_name == "occupied_min"


def test_veto_order_first_wins():
    """Mevcut `or A or B or C` short-circuit gibi ilk veto tetiği kazanır."""
    v = evaluate_chain(
        [
            _veto("first", 0.0),
            _veto("second", 0.0),
            _channel("reliability", 0.99),
        ],
        floor=0.8,
    )
    assert v.blocking_name == "first"


def test_veto_above_threshold_does_not_reject():
    """Veto evidence'ın score'u threshold'un üstündeyse zincire dahil olur ama reddetmez."""
    v = evaluate_chain(
        [_veto("occupied_min", 1.0), _channel("reliability", 0.9)],
        floor=0.8,
    )
    assert v.allowed is True
    assert v.confidence == 0.9


def test_verdict_to_dict_is_json_serializable():
    """Rapor yolu için: verdict.to_dict() düz JSON'a serialize edilebilmeli."""
    v = evaluate_chain(
        [
            _veto("occupied_min", 1.0),
            _channel("reliability", 0.85),
            _channel("consensus", 0.0),
        ],
        floor=0.8,
    )
    d = v.to_dict()
    s = json.dumps(d)
    parsed = json.loads(s)
    assert parsed["allowed"] is True
    assert parsed["confidence"] == 0.85
    assert len(parsed["evidences"]) == 3
    names = {e["name"] for e in parsed["evidences"]}
    assert names == {"occupied_min", "reliability", "consensus"}


def test_hypothesis_stage_ignored_by_gate():
    """HYPOTHESIS aşamasındaki kanıt tek başına gate'i geçirmez (yalnız CHANNEL)."""
    v = evaluate_chain(
        [
            Evidence(EvidenceStage.HYPOTHESIS, name="autocorr", score=0.99),
        ],
        floor=0.8,
    )
    assert v.allowed is False
    assert v.blocking_stage == EvidenceStage.GATE.value


# --- decide_block_grid entegrasyon testleri ---------------------------------


def _synthetic_9_tile_grid() -> np.ndarray:
    """3x3 farklı-renk tile'lı 48x48 gerçek grid görseli."""
    tile = 16
    arr = np.zeros((3 * tile, 3 * tile, 4), dtype=np.uint8)
    colors = [
        (200, 50, 50), (200, 100, 50), (200, 50, 100),
        (100, 200, 50), (50, 200, 50), (50, 100, 200),
        (150, 50, 200), (50, 200, 200), (200, 200, 50),
    ]
    for i, (r, c) in enumerate([(r, c) for r in range(3) for c in range(3)]):
        arr[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile, :3] = colors[i]
        arr[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile, 3] = 255
    return arr


def _synthetic_single_sprite() -> np.ndarray:
    """32x32 tek renkli düz sprite — dilimlemek için pozitif kanıt yok."""
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    arr[:, :, :3] = (120, 60, 200)
    arr[:, :, 3] = 255
    return arr


def test_decide_slices_real_grid():
    """Gerçek 3x3 grid: karar allowed, evidences dolu, veto yok."""
    arr = _synthetic_9_tile_grid()
    grid = detect_grid(arr, bg_color=None)
    decision = decide_block_grid(arr, grid, bg_color=None, consensus=None)

    assert decision.is_single is False
    assert decision.verdict.allowed is True
    assert decision.verdict.confidence >= GRID_RELIABILITY_FLOOR
    assert decision.verdict.blocking_stage is None
    # Beş kanıt: 3 veto (status/size/occupied) + 2 kanal (reliability/consensus)
    assert len(decision.verdict.evidences) == 5


def test_decide_keeps_single_sprite_whole():
    """Düz tek sprite: karar reddedildi, blocking_stage bilinen bir aşama."""
    arr = _synthetic_single_sprite()
    grid = detect_grid(arr, bg_color=None)
    decision = decide_block_grid(arr, grid, bg_color=None, consensus=None)

    assert decision.is_single is True
    assert decision.verdict.allowed is False
    # Ya grid güvenilirlik kapısında (gate) ya da veto (status/occupied) reddi;
    # her ikisi de meşru davranıştır. Önemli olan zincirin "neden" cevabını
    # üretebilmesi.
    assert decision.verdict.blocking_stage in {
        EvidenceStage.GATE.value,
        EvidenceStage.CROSS_CHECK.value,
    }
    assert decision.verdict.blocking_name is not None


def test_verdict_evidences_stage_distribution():
    """Zincir doğru şekilde CROSS_CHECK ve CHANNEL karışımı üretmeli."""
    arr = _synthetic_9_tile_grid()
    grid = detect_grid(arr, bg_color=None)
    decision = decide_block_grid(arr, grid, bg_color=None, consensus=None)

    stages = [e.stage for e in decision.verdict.evidences]
    assert stages.count(EvidenceStage.CROSS_CHECK) == 3
    assert stages.count(EvidenceStage.CHANNEL) == 2


def test_verdict_survives_json_roundtrip_via_report():
    """decide_block_grid çıktısı block report şemasında JSON-safe olmalı."""
    arr = _synthetic_9_tile_grid()
    grid = detect_grid(arr, bg_color=None)
    decision = decide_block_grid(arr, grid, bg_color=None, consensus=None)
    d = decision.verdict.to_dict()
    s = json.dumps(d)
    assert '"evidences"' in s
    # Round-trip: parse edildiğinde alan sayısı korunmalı
    parsed = json.loads(s)
    assert len(parsed["evidences"]) == len(decision.verdict.evidences)


# --- Regresyon: bit-eşit davranış kanıtı ------------------------------------


def test_behavior_bit_exact_with_manual_or_chain():
    """`evaluate_chain` mevcut `or ...` + `max()` mantığıyla bit-eşit karar vermeli.

    Rastgele kombinasyonlar üzerinde iki karar yolu (yeni zincir vs eski manuel
    formül) aynı sonucu vermeli. Refactor'ın davranış-nötr olduğunun sözleşmesi.
    """
    floor = GRID_RELIABILITY_FLOOR
    rng = np.random.default_rng(seed=42)

    scenarios = []
    for _ in range(200):
        status_ok = bool(rng.integers(0, 2))
        size_ok = bool(rng.integers(0, 2))
        occupied_ok = bool(rng.integers(0, 2))
        reliability = float(rng.uniform(0, 1))
        consensus_ch = float(rng.uniform(0, 1))
        scenarios.append((status_ok, size_ok, occupied_ok, reliability, consensus_ch))

    for status_ok, size_ok, occ_ok, rel, cons in scenarios:
        # Eski manuel formül
        old_is_single = (
            (not status_ok)
            or (not size_ok)
            or (not occ_ok)
            or (max(rel, cons) < floor)
        )

        # Yeni zincir
        evidences = [
            Evidence(EvidenceStage.CROSS_CHECK, "grid_status_ok",
                     score=1.0 if status_ok else 0.0, veto=True),
            Evidence(EvidenceStage.CROSS_CHECK, "grid_size_min",
                     score=1.0 if size_ok else 0.0, veto=True),
            Evidence(EvidenceStage.CROSS_CHECK, "occupied_cells_min",
                     score=1.0 if occ_ok else 0.0, veto=True),
            Evidence(EvidenceStage.CHANNEL, "grid_reliability", score=rel),
            Evidence(EvidenceStage.CHANNEL, "consensus_channel", score=cons),
        ]
        verdict = evaluate_chain(evidences, floor=floor)
        new_is_single = not verdict.allowed

        assert old_is_single == new_is_single, (
            f"davranış farkı: eski={old_is_single} yeni={new_is_single} "
            f"scenario=(status={status_ok}, size={size_ok}, occ={occ_ok}, "
            f"rel={rel:.3f}, cons={cons:.3f})"
        )


def test_gridresult_status_ok_creates_no_veto_trigger():
    """`status=ok` + boyut > 1 + occupied >= 2 → hiç veto tetiklenmemeli.

    Zincir yalnızca kanallara (reliability/consensus) bakmalı.
    """
    grid = GridDetectionResult(
        tile_width=16, tile_height=16, padding=0,
        rows=3, cols=3, confidence=0.9, status="ok",
    )
    arr = _synthetic_9_tile_grid()
    decision = decide_block_grid(arr, grid, bg_color=None, consensus=None)
    vetos = [
        e for e in decision.verdict.evidences
        if e.veto and e.score < e.veto_threshold
    ]
    assert vetos == [], f"beklenmedik veto tetiği: {vetos}"
