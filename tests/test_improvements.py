"""Yeni algoritma iyileştirmelerinin birim + entegrasyon testleri.

Kapsanan yetenekler:

1. Otokorelasyon temel-periyot: margin'li (tam bölen olmayan) sinyalden T bulur
2. Harmonik ayrımı: güçlü-sınırlı gutter'sız grid'de 2T yerine T seçilir
3. Alpha-duyarlı kenar metriği: aynı RGB'li opak↔şeffaf kenar UYUMSUZ sayılır
4. Geriye uyumluluk: saf RGB (alpha'sız) kenarda eski metriğe indirgenir
5. edge_socket: mate olmayan (opak vs şeffaf) kenarlar farklı soket üretir
6. Değerlendirme corpus'u: slice/no-slice ve tile-boyut doğruluğu tam (1.0)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tilescribe.adjacency.edges import edge_similarity, edge_socket
from tilescribe.detect.grid import detect_grid
from tilescribe.detect.grid.base import autocorr_period
from tilescribe.diagnostics import build_diagnostics, render_diagnostics_markdown
from tilescribe.eval import run_benchmark


# --- 1) Otokorelasyon temel periyot ----------------------------------------


def test_autocorr_finds_period_without_exact_divisor():
    # 100px'lik profilde her 16px'te bir tepe (7 tepe, kenarda margin). 100, 16'ya
    # tam bölünmez → aday-tarama bunu üretemez; otokorelasyon yine de 16 bulmalı.
    prof = np.zeros(100)
    for k in range(7):
        idx = k * 16
        if idx < 100:
            prof[idx] = 1.0
    assert autocorr_period(prof) == 16

    # Düz (salınımsız) profilde periyot yok → 0
    assert autocorr_period(np.ones(64)) == 0


# --- 2) Harmonik ayrımı -----------------------------------------------------


def test_detect_grid_prefers_fundamental_over_harmonic():
    rng = np.random.default_rng(7)
    T, N = 16, 8
    img = np.zeros((N * T, N * T, 4), dtype=np.uint8)
    img[:, :, 3] = 255
    for r in range(N):
        for c in range(N):
            img[r * T : (r + 1) * T, c * T : (c + 1) * T, :3] = rng.integers(0, 256, size=3)
    grid = detect_grid(img)
    # Her 16px'te güçlü sınır var; 2T=32 de sınırlara oturur ama harmonik cezası
    # temel periyodu (16) seçtirir.
    assert grid.tile_width == 16
    assert (grid.rows, grid.cols) == (8, 8)


# --- 3+4) Alpha-duyarlı kenar metriği ---------------------------------------


def test_edge_similarity_alpha_aware():
    H = 16
    green = np.array([90, 150, 60], dtype=np.float64)
    opaque = np.zeros((H, 4))
    opaque[:, :3] = green
    opaque[:, 3] = 255
    transparent = np.zeros((H, 4))
    transparent[:, :3] = green  # AYNI renk ama şeffaf
    transparent[:, 3] = 0

    # Dolu kenar ↔ boş kenar: RGB aynı olsa da süreklilik kopar → düşük
    assert edge_similarity(opaque, transparent) < 0.1
    # Boş ↔ boş: süreklilik korunur → tam uyum
    assert edge_similarity(transparent, transparent.copy()) > 0.99
    # Opak ↔ opak (aynı): tam uyum
    assert edge_similarity(opaque, opaque.copy()) > 0.99


def test_edge_similarity_rgb_backward_compatible():
    # Alpha'sız (L,3) giriş: eski saf-RGB metriğe indirgenir.
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, size=(24, 3)).astype(np.float64)
    b = a.copy()
    assert edge_similarity(a, b) > 0.999
    c = np.full((24, 3), 255.0)
    d = np.zeros((24, 3))
    # Beyaz ↔ siyah: en uzak → skor ~0
    assert edge_similarity(c, d) < 0.01


# --- 5) edge_socket ---------------------------------------------------------


def test_edge_socket_distinguishes_alpha():
    H = 16
    green = np.array([90, 150, 60], dtype=np.float64)
    opaque = np.zeros((H, 4))
    opaque[:, :3] = green
    opaque[:, 3] = 255
    transparent = np.zeros((H, 4))
    transparent[:, :3] = green
    transparent[:, 3] = 0

    # Aynı opak kenar → aynı soket (kararlılık)
    assert edge_socket(opaque) == edge_socket(opaque.copy())
    # Opak vs şeffaf → farklı soket (mate olmaz)
    assert edge_socket(opaque) != edge_socket(transparent)


# --- 6) Değerlendirme corpus'u ----------------------------------------------


def test_benchmark_corpus_perfect_on_curated_cases():
    result = run_benchmark()
    # Küratörlü corpus'ta karar yolu kusursuz olmalı; bir regresyon burada düşer.
    assert result.slice_accuracy == 1.0, [
        (o.name, o.got_slice, o.expect_slice) for o in result.outcomes if not o.slice_correct
    ]
    assert result.tile_size_accuracy == 1.0, [
        (o.name, o.got_tile, o.expect_tile) for o in result.outcomes if o.tile_correct is False
    ]
    assert result.precision == 1.0
    assert result.recall == 1.0


# --- 6c) frame_grid alt-grid guard'ı ----------------------------------------


def test_frame_grid_rejects_subgrid_keeps_animation():
    from tilescribe.detect.grid import detect_frame_grid

    # Explosion-benzeri: 4x1 @48px, her hücre TEK büyük silüet → KORUNMALI
    exp = np.zeros((48, 192, 4), dtype=np.uint8)
    for c in range(4):
        x0 = c * 48 + 8
        exp[8:40, x0 : x0 + 32, :3] = (200, 120, 40)
        exp[8:40, x0 : x0 + 32, 3] = 255
    fg = detect_frame_grid(exp)
    assert fg is not None and fg.cols == 4, "meşru animasyon frame_grid'i reddedildi"

    # Spring-benzeri: kaba 2x1 hücre ama içeride 16px ekin alt-grid'i → REDDEDİLMELİ
    spr = np.zeros((128, 192, 4), dtype=np.uint8)
    rng = np.random.default_rng(5)
    for half in range(2):
        for r in range(8):
            for c in range(6):
                if (r + c) % 3:
                    yy, xx = r * 16, half * 96 + c * 16
                    spr[yy : yy + 13, xx : xx + 13, :3] = rng.integers(40, 220, 3)
                    spr[yy : yy + 13, xx : xx + 13, 3] = 255
    assert detect_frame_grid(spr) is None, "alt-grid frame olarak kabul edildi"


# --- 6d) Autocorrelation güvenilirlik kanalı --------------------------------


def test_autocorr_reliability_channel():
    from tilescribe.detect.grid import GridDetectionResult
    from tilescribe.detect.grid.detector import _autocorr_reliability

    # ≥3 tekrarlı, periyot=16 profil → grid 16px, 5 hücre ile uyuşmalı (≥0.82)
    prof = np.zeros(80)
    for k in range(6):
        idx = k * 16
        if idx < 80:
            prof[idx] = 1.0
    grid_ok = GridDetectionResult(16, 16, 0, 5, 1, 0.8, "ok")  # 5 satır (dividing)
    assert _autocorr_reliability(np.zeros(48), prof, grid_ok) >= 0.82

    # 2 hücre (< 3 tekrar) → kanal tetiklenmez (tek sprite'ı yanlış dilimletmesin)
    grid_two = GridDetectionResult(16, 16, 0, 2, 1, 0.8, "ok")
    assert _autocorr_reliability(np.zeros(48), prof, grid_two) == 0.0


# --- 6b) Konsensüs küçük-T konfeti koruması ---------------------------------


def test_consensus_rejects_small_t_confetti_keeps_terrain():
    from tilescribe.detect.grid import compute_grid_consensus

    # Yıkık bina senaryosu: CC parçaları 8'in katına "uyar" ama gerçek grid yok.
    # Küçük-T (8px) toleransı vacuous olduğu için eskiden 8px konfetiye doğranıyordu;
    # CONSENSUS_MIN_TILE_SIZE artık bunu eler → konsensüs ateşlememeli.
    castle = [(24, 32), (40, 16), (16, 24), (64, 24), (24, 16), (72, 40), (48, 24), (120, 48)]
    c = compute_grid_consensus(castle, 400, 300)
    assert not (c.status == "ok" and c.tile_size < 16), (
        f"küçük-T konfeti hâlâ oluşuyor: T={c.tile_size}"
    )

    # Gerçek 64px terrain (CC kırpmalı) hâlâ dilimlenmeli — düzeltme onu bozmamalı.
    flat = [(192, 192), (64, 191), (190, 189), (62, 188), (191, 64), (63, 63), (188, 61), (59, 60)]
    f = compute_grid_consensus(flat, 640, 256)
    assert f.tile_size == 64 and f.status == "ok" and f.decisive


# --- 7) Teşhis katmanı ------------------------------------------------------


def _near_miss_evidences(reliability: float) -> dict:
    return {
        "allowed": False,
        "confidence": reliability,
        "evidences": [
            {"stage": "channel", "name": "grid_reliability", "score": reliability},
            {"stage": "channel", "name": "consensus_channel", "score": 0.0},
        ],
    }


def test_diagnostics_routes_decisions_and_attention():
    batch = {
        "summary": {"total_sheets": 2, "total_blocks": 3, "total_tiles": 10},
        "sheets": [
            {
                "relative_source": "pack/terrain.png",
                "route": "blind_cc",
                "consensus_sliced_blocks": [{"block_id": 3}],
                "blocks": [
                    {  # temiz dilimlenmiş tileset → dikkat listesine girmemeli
                        "block_id": 1,
                        "sheet_type": "tileset",
                        "sheet_type_confidence": 0.9,
                        "pattern": "simple_9_tile",
                        "grid": {"tile_width": 16, "rows": 3, "cols": 3, "confidence": 0.95},
                        "tiles": [],
                    },
                    {  # BÜYÜK sınıra düşen tek-sprite → dikkat listesine girmeli (review)
                        "block_id": 2,
                        "sheet_type": "tek_sprite",
                        "bbox": {"x": 0, "y": 0, "width": 128, "height": 96},
                        "grid": {"tile_width": 64, "rows": 1, "cols": 1, "confidence": 0.9},
                        "grid_evidences": _near_miss_evidences(0.72),
                        "tiles": [],
                    },
                    {  # KÜÇÜK sınıra düşen tek-sprite (ikon) → gürültü, GÖSTERİLMEMELİ
                        "block_id": 5,
                        "sheet_type": "tek_sprite",
                        "bbox": {"x": 0, "y": 0, "width": 20, "height": 20},
                        "grid": {"tile_width": 20, "rows": 1, "cols": 1, "confidence": 0.9},
                        "grid_evidences": _near_miss_evidences(0.71),
                        "tiles": [],
                    },
                    {  # konsensüs terrain parçası, kalıp yok → info (review DEĞİL)
                        "block_id": 3,
                        "sheet_type": "tileset",
                        "sheet_type_confidence": 0.5,
                        "pattern": None,
                        "grid": {"tile_width": 64, "rows": 1, "cols": 3, "confidence": 0.85},
                        "tiles": [
                            {"status": "bilinmeyen_kalip"},
                            {"status": "bilinmeyen_kalip"},
                            {"status": "bilinmeyen_kalip"},
                        ],
                    },
                ],
            },
            {
                "relative_source": "pack/char.png",
                "route": "metadata",
                "blocks": [
                    {
                        "block_id": 1,
                        "sheet_type": "belirsiz_grid",
                        "grid": {"tile_width": 0, "rows": 0, "cols": 0, "confidence": 0.2},
                        "tiles": [],
                    }
                ],
            },
        ],
    }

    diag = build_diagnostics(batch)

    # Rota dağılımı
    assert diag["routes"] == {"blind_cc": 1, "metadata": 1}
    # Slice kararı dağılımı
    assert diag["slice_decisions"]["sliced"] == 1
    assert diag["slice_decisions"]["single_sprite"] == 2  # büyük + küçük ikon
    assert diag["slice_decisions"]["belirsiz_grid"] == 1
    assert diag["slice_decisions"]["consensus_sliced"] == 1

    # Dikkat listesi: sınıra düşen tek-sprite + belirsiz_grid (temiz tileset DEĞİL)
    reasons = {(a["block_id"], a["sheet"]): a for a in diag["attention"]}
    assert (2, "pack/terrain.png") in reasons  # near-miss
    assert reasons[(2, "pack/terrain.png")]["reliability"] == 0.72
    assert (1, "pack/char.png") in reasons  # belirsiz_grid
    # Temiz dilimlenen blok dikkat listesinde OLMAMALI
    assert (1, "pack/terrain.png") not in reasons

    # Severity ayrımı: near-miss + belirsiz_grid "review"; konsensüs terrain "info"
    assert reasons[(2, "pack/terrain.png")]["severity"] == "review"
    assert reasons[(1, "pack/char.png")]["severity"] == "review"
    assert reasons[(3, "pack/terrain.png")]["severity"] == "info"
    assert diag["attention_review_total"] == 2
    assert diag["attention_info_total"] == 1

    # Küçük ikon (20px) near-miss'i GÜRÜLTÜ → gösterilmemeli; büyük (128px) gösterilmeli
    assert (5, "pack/terrain.png") not in reasons

    # Tekrarlanabilirlik başlığı + render (iki ayrı bölüm)
    assert diag["tilescribe_version"]
    assert "grid_reliability_floor" in diag["config_snapshot"]
    md = render_diagnostics_markdown(diag)
    assert "gözden geçir" in md and "beklenen Faz 3 devri" in md


# --- 8) Inspect (açıkla) aracı smoke ----------------------------------------


def test_inspect_explain_image_smoke():
    import tempfile

    from PIL import Image

    from tilescribe.eval import explain_image

    # Spring-Crops benzeri: ortada gutter → frame_grid 1x2 ama içeride 16px grid var.
    a = np.zeros((66, 96, 4), dtype=np.uint8)
    rng = np.random.default_rng(3)
    for grp in range(2):
        for r in range(2):
            for c in range(6):
                yy, xx = grp * 34 + r * 16, c * 16
                a[yy : yy + 14, xx : xx + 14, :3] = rng.integers(40, 220, 3)
                a[yy : yy + 14, xx : xx + 14, 3] = 255

    lines: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "Spring Crops.png"
        Image.fromarray(a, "RGBA").save(p)
        explain_image(p, print_fn=lambda *args: lines.append(" ".join(str(x) for x in args)))

    out = "\n".join(lines)
    # İz, hem kaba frame_grid'i hem ince detect_grid'i raporlamalı (karşılaştırma zemini)
    assert "frame_grid" in out
    assert "detect_grid" in out
    assert "otokorelasyon" in out


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ✓ {name}")
    print("Tüm iyileştirme testleri geçti.")
