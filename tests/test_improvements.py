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


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ✓ {name}")
    print("Tüm iyileştirme testleri geçti.")
