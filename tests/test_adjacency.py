"""Faz 4 doğrulama testleri (komşuluk/adjacency çıkarımı).

Kapsanan senaryolar (görev beklentisi):

1. Sentetik 9-tile set: kalıptan türetilen tablo, elle yazılmış doğru tabloyla
   BİREBİR eşleşir
2. Bitmask hesabı: 16-Wang'da iki çiftin komşuluğu maskeden (tablo kullanmadan)
   doğru hesaplanır
3. Kontur+dithering'li kenar çifti: toleranslı metrik eşleşmeyi bulur;
   farklı-tema (çim vs su) kenarı reddeder
4. Düz-renk tile: her şeyle eşleşme eğilimi güven cezası + low_variance_edge
   işaretiyle yakalanır
5. Yön defteri tutarlılığı: her A→right→B için B→left→A
6. Çelişki logu: kalıbın yasakladığı ama piksel skorunun onayladığı çift
   celiski_log.json'a düşer
7. Kalibrasyon: kalıp verisi varken eşik hesaplanır, yokken varsayılan + uyarı
8. Uçtan uca: adjacency.json şema doğrulamasından geçer, animasyon blokları atlanır
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tilescribe.classify.patterns import (
    NINE_TILE_EDGES,
    PATTERN_9_TILE,
    PATTERN_16_WANG,
    edge_mask_name,
    pattern_adjacency,
)
from tilescribe.config import (
    ADJ_CONF_EDGE_LOW_VARIANCE,
    ADJ_EDGE_DEFAULT_THRESHOLD,
)
from tilescribe.adjacency.calibrate import calibrate_threshold
from tilescribe.adjacency.channels import CANONICAL_DIRECTIONS, channel_edges
from tilescribe.adjacency.edges import edge_similarity, tile_properties
from tilescribe.adjacency.extract import (
    check_consistency,
    extract_adjacency,
    validate_adjacency,
)


# --- Test görsel yardımcıları ------------------------------------------------


def _solid(color, size=16):
    """Tek renk opak RGBA tile."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = color
    arr[:, :, 3] = 255
    return arr


def _gradient(base, size=16):
    """Yatay gradyanlı tile (kenar varyansı > 0 olsun diye)."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(size):
        shade = int(base[0] + c * 3) % 256, int(base[1] + c * 2) % 256, base[2]
        arr[:, c, :3] = shade
    arr[:, :, 3] = 255
    return arr


def _write_run(run_dir: Path, blocks: list[dict], tile_arrays: dict[str, np.ndarray]) -> None:
    """Sentetik bir Faz 1-2 çıktı run klasörü kur (tek-sheet rapor + tiles/)."""
    tiles_dir = run_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in tile_arrays.items():
        Image.fromarray(arr, "RGBA").save(tiles_dir / name)

    report = {
        "source_file": str(run_dir / "synthetic.png"),
        "relative_source": "synthetic.png",
        "output_dir": str(run_dir),
        "processed_at": "2026-07-05T00:00:00+00:00",
        "metadata_used": False,
        "blocks": blocks,
        "uncertain_for_phase3": [],
        "summary": {},
    }
    (run_dir / "rapor.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")


# --- 1) 9-tile kalıp tablosu birebir doğru ----------------------------------


def test_9_tile_pattern_table_matches_handwritten():
    # Elle yazılmış "doğru" kenar tipi tablosu (I=iç, B=sınır; top,right,bottom,left).
    # Modülden BAĞIMSIZ olarak burada tekrar tanımlanır — iki bağımsız kodlamanın
    # aynı komşuluğu vermesi gerçek bir çapraz kontroldür.
    expected_edges = {
        "top_left_corner": ("B", "I", "I", "B"),
        "top_edge": ("B", "I", "I", "I"),
        "top_right_corner": ("B", "B", "I", "I"),
        "left_edge": ("I", "I", "I", "B"),
        "center_fill": ("I", "I", "I", "I"),
        "right_edge": ("I", "B", "I", "I"),
        "bottom_left_corner": ("I", "I", "B", "B"),
        "bottom_edge": ("I", "I", "B", "I"),
        "bottom_right_corner": ("I", "B", "B", "I"),
    }
    assert NINE_TILE_EDGES == expected_edges  # modül tablosu elle yazılanla aynı

    tags = list(expected_edges.keys())
    T, R, Bt, L = 0, 1, 2, 3

    def expected_allowed(a, b, direction):
        ea, eb = expected_edges[a], expected_edges[b]
        if direction == "right":
            return ea[R] == "I" and eb[L] == "I"
        return ea[Bt] == "I" and eb[T] == "I"

    for a in tags:
        for b in tags:
            for d in CANONICAL_DIRECTIONS:
                assert pattern_adjacency(PATTERN_9_TILE.name, a, b, d) == expected_allowed(a, b, d)


# --- 2) 16-Wang bitmask hesabı ----------------------------------------------


def _wang_tag(mask: int) -> str:
    return f"wang_{mask:04b}_{edge_mask_name(mask)}"


def test_16_wang_bitmask_adjacency():
    name = PATTERN_16_WANG.name
    E_only = _wang_tag(0b0010)   # yalnız Doğu kenarı dolu
    W_only = _wang_tag(0b1000)   # yalnız Batı kenarı dolu
    empty = _wang_tag(0b0000)    # hiçbir kenar dolu değil

    # A.E(1) == B.W(1) → sağa komşuluk İZİNLİ
    assert pattern_adjacency(name, E_only, W_only, "right") is True
    # A.E(1) != B.W(0) → YASAK
    assert pattern_adjacency(name, E_only, empty, "right") is False
    # boş.E(0) == boş.W(0) → İZİNLİ (iki boş kenar da uyuşur)
    assert pattern_adjacency(name, empty, empty, "right") is True

    # Dikey: S vs N
    S_only = _wang_tag(0b0100)
    N_only = _wang_tag(0b0001)
    assert pattern_adjacency(name, S_only, N_only, "down") is True
    assert pattern_adjacency(name, S_only, empty, "down") is False


# --- 3) Toleranslı kenar metriği (kontur+dithering) -------------------------


def test_edge_metric_tolerant_match_and_theme_reject():
    rng = np.random.default_rng(42)
    H = 32
    base = np.array([90, 150, 60], dtype=np.int16)  # çim yeşili

    # A'nın sağ kenarı ile B'nin sol kenarı "aynı" çizilmiş ama dithering + 1px
    # kontur farkıyla birebir değil.
    right_a = np.clip(base + rng.integers(-5, 6, size=(H, 3)), 0, 255).astype(np.float64)
    left_b = np.clip(right_a + rng.integers(-4, 5, size=(H, 3)), 0, 255).astype(np.float64)
    left_b[0] = [20, 20, 20]  # 1px koyu kontur farkı
    left_b[-1] = [20, 20, 20]

    score_match = edge_similarity(right_a, left_b)
    assert score_match > 0.9  # toleranslı metrik eşleşmeyi bulur (tam eşitlik değil)

    # Farklı tema: su (mavi) kenarı — reddedilmeli
    water = np.clip(np.array([40, 70, 200]) + rng.integers(-5, 6, size=(H, 3)), 0, 255).astype(
        np.float64
    )
    score_theme = edge_similarity(right_a, water)
    # Çim vs su: varsayılan/kalibre eşiğin (0.83) altında kalır → reddedilir,
    # ve eşleşen çiftten belirgin şekilde ayrışır.
    assert score_theme < ADJ_EDGE_DEFAULT_THRESHOLD
    assert score_match - score_theme > 0.25


# --- 4) Düz-renk tile: düşük varyans cezası + işaret ------------------------


def test_flat_color_tile_low_variance_penalty():
    flat_a = _solid((100, 160, 70))
    flat_b = _solid((100, 160, 70))
    props_a = tile_properties(flat_a)
    props_b = tile_properties(flat_b)

    # Düz renk → tüm kenar varyansları ~0
    assert all(v < 0.01 for v in props_a["edge_variance"].values())

    tiles = [
        {"id": "flat_a", "props": props_a},
        {"id": "flat_b", "props": props_b},
    ]
    verdicts = channel_edges(tiles, threshold=0.5)
    v = verdicts[("flat_a", "flat_b", "right")]
    assert v.allowed is True           # düz renk her şeyle "eşleşir"
    assert v.low_variance_edge is True  # ama şüpheli işaretlenir
    assert v.confidence == ADJ_CONF_EDGE_LOW_VARIANCE  # güven cezası uygulanır


# --- 5) Yön defteri tutarlılığı ---------------------------------------------


def test_direction_bookkeeping_consistency():
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run"
        block, arrays = _make_9tile_block(_gradient)
        _write_run(run_dir, [block], arrays)

        data = extract_adjacency(run_dir, print_fn=lambda *a, **k: None)

        # Assert doğrudan: check_consistency raise etmemeli
        check_consistency(data["rules"])

        present = {(r["a"], r["b"], r["direction"]) for r in data["rules"]}
        for a, b, d in list(present):
            if d == "right":
                assert (b, a, "left") in present
            if d == "down":
                assert (b, a, "up") in present


# --- 6) Çelişki logu ---------------------------------------------------------


def _make_9tile_block(tile_factory, colors=None):
    """9-tile (simple_9_tile) tileset bloğu + tile dizileri üret."""
    tags = [
        "top_left_corner", "top_edge", "top_right_corner",
        "left_edge", "center_fill", "right_edge",
        "bottom_left_corner", "bottom_edge", "bottom_right_corner",
    ]
    tiles = []
    arrays = {}
    for i, tag in enumerate(tags):
        r, c = divmod(i, 3)
        name = f"tile_{tag}.png"
        color = (colors[i] if colors else (60 + i * 8, 150, 70))
        arrays[name] = tile_factory(color)
        tiles.append(
            {"name": name, "row": r, "col": c, "confidence": 0.9,
             "status": "named", "semantic_tag": tag}
        )
    block = {
        "block_id": 1,
        "bbox": {"x": 0, "y": 0, "width": 48, "height": 48},
        "grid": {"tile_width": 16, "tile_height": 16, "padding": 0,
                 "rows": 3, "cols": 3, "confidence": 0.9, "status": "ok"},
        "sheet_type": "tileset",
        "pattern": "simple_9_tile",
        "tiles": tiles,
    }
    return block, arrays


def test_conflict_log_pattern_forbids_pixel_approves():
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run"
        # Tüm tile'lar AYNI düz renk → tüm kenarlar birebir aynı → Kanal 3 her
        # çifte "izin" der; ama kalıp bazı çiftleri YASAKLAR → çelişki.
        same = [(100, 160, 70)] * 9
        block, arrays = _make_9tile_block(_solid, colors=same)
        _write_run(run_dir, [block], arrays)

        extract_adjacency(run_dir, print_fn=lambda *a, **k: None)

        conflicts = json.loads((run_dir / "celiski_log.json").read_text(encoding="utf-8"))
        assert len(conflicts) > 0
        # En az bir çelişki: kalıp yasak, kenar izin
        assert any(
            c["kazanan_kaynak"] == "pattern"
            and c["kazanan_karar"] == "yasak"
            and c["aykiri_kaynak"] == "edge"
            and c["aykiri_karar"] == "izin"
            for c in conflicts
        )


# --- 7) Kalibrasyon ----------------------------------------------------------


def test_calibration_with_and_without_pattern_data():
    # Kalıp verisi var: doğru (yüksek) ve yanlış (düşük) skorlar ayrılabilir
    calib = calibrate_threshold(true_scores=[0.95, 0.9, 0.88], false_scores=[0.2, 0.35, 0.3])
    assert calib.calibrated is True
    assert calib.sample_count == 6
    assert 0.35 < calib.threshold < 0.88  # iki dağılım arasında
    assert calib.warning is None

    # Kalıp verisi yok: varsayılan + uyarı
    calib2 = calibrate_threshold(true_scores=[], false_scores=[])
    assert calib2.calibrated is False
    assert calib2.threshold == ADJ_EDGE_DEFAULT_THRESHOLD
    assert calib2.warning is not None


# --- 8) Uçtan uca: şema doğrulaması + animasyon atlama ----------------------


def test_end_to_end_schema_and_animation_skip():
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run"
        tileset_block, arrays = _make_9tile_block(_gradient)

        # Animasyon bloğu — ATLANMALI (komşuluk anlamsız)
        anim_arrays = {"anim_0.png": _solid((200, 50, 50)), "anim_1.png": _solid((50, 50, 200))}
        arrays.update(anim_arrays)
        anim_block = {
            "block_id": 2,
            "bbox": {"x": 0, "y": 0, "width": 32, "height": 16},
            "grid": {"tile_width": 16, "tile_height": 16, "padding": 0,
                     "rows": 1, "cols": 2, "confidence": 0.9, "status": "ok"},
            "sheet_type": "animation",
            "pattern": None,
            "tiles": [
                {"name": "anim_0.png", "row": 0, "col": 0, "confidence": 0.9,
                 "status": "named", "semantic_tag": "frame_0"},
                {"name": "anim_1.png", "row": 0, "col": 1, "confidence": 0.9,
                 "status": "named", "semantic_tag": "frame_1"},
            ],
        }
        _write_run(run_dir, [tileset_block, anim_block], arrays)

        data = extract_adjacency(run_dir, print_fn=lambda *a, **k: None)

        # Şema doğrulamasından geçmeli
        assert validate_adjacency(data) == []

        # Diskte adjacency.json var ve geçerli
        on_disk = json.loads((run_dir / "adjacency.json").read_text(encoding="utf-8"))
        assert validate_adjacency(on_disk) == []

        # Animasyon blokları atlandı: anim tile'ları ne tiles'ta ne rules'ta
        tile_ids = {t["id"] for t in data["tiles"]}
        assert "anim_0" not in tile_ids and "anim_1" not in tile_ids
        assert data["stats"]["skipped_animation_blocks"] == 1

        rule_ids = {r["a"] for r in data["rules"]} | {r["b"] for r in data["rules"]}
        assert "anim_0" not in rule_ids and "anim_1" not in rule_ids


if __name__ == "__main__":
    # pytest'siz de çalışsın
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ✓ {name}")
    print("Tüm Faz 4 testleri geçti.")
