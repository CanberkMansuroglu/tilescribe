"""Sentetik ground-truth corpus + doğruluk metrikleri.

Her corpus vakası, kararı bilinen bir tek-blok görselidir: dilimlenmeli mi
(`expect_slice`) ve dilimlenecekse tile boyutu/satır/sütun ne olmalı. Harness
bunları gerçek karar yolundan (`detect_grid` → `decide_block_grid`) geçirir ve
şu metrikleri üretir:

  - slice/no-slice **precision / recall / accuracy** (pozitif = "dilimlenmeli"),
  - dilimlenmesi gereken vakalarda **tile-boyut doğruluğu**.

Vakalar bilinçli olarak karar sınırını zorlar: harmonik tuzağı (2T), gutter'sız
güçlü-sınırlı grid, tek sprite (bina/ikon/blob), margin'li grid. Böylece bir eşik
değişince hangi yönde regresyon/iyileşme olduğu tek sayıda görünür.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tilescribe.decisions import decide_block_grid
from tilescribe.detect.grid import detect_grid


@dataclass
class CorpusCase:
    """Kararı bilinen tek bir sentetik blok."""

    name: str
    pixels: np.ndarray
    expect_slice: bool
    tile_size: int | None = None  # dilimlenecekse beklenen kare boyut
    rows: int | None = None
    cols: int | None = None


@dataclass
class CaseOutcome:
    """Tek bir vakanın değerlendirme sonucu."""

    name: str
    expect_slice: bool
    got_slice: bool
    expect_tile: int | None
    got_tile: int | None
    slice_correct: bool
    tile_correct: bool | None  # yalnız gerçek-pozitiflerde anlamlı


@dataclass
class BenchmarkResult:
    """Corpus geneli toplu metrikler."""

    outcomes: list[CaseOutcome] = field(default_factory=list)

    # --- slice/no-slice karışıklık matrisi ---
    @property
    def tp(self) -> int:
        return sum(1 for o in self.outcomes if o.expect_slice and o.got_slice)

    @property
    def fp(self) -> int:
        return sum(1 for o in self.outcomes if not o.expect_slice and o.got_slice)

    @property
    def fn(self) -> int:
        return sum(1 for o in self.outcomes if o.expect_slice and not o.got_slice)

    @property
    def tn(self) -> int:
        return sum(1 for o in self.outcomes if not o.expect_slice and not o.got_slice)

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 1.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 1.0

    @property
    def slice_accuracy(self) -> float:
        if not self.outcomes:
            return 1.0
        return sum(1 for o in self.outcomes if o.slice_correct) / len(self.outcomes)

    @property
    def tile_size_accuracy(self) -> float:
        """Doğru dilimlenen (gerçek-pozitif) vakalarda tile boyutu doğruluğu."""
        judged = [o for o in self.outcomes if o.tile_correct is not None]
        if not judged:
            return 1.0
        return sum(1 for o in judged if o.tile_correct) / len(judged)


# --- Sentetik vaka üreticileri ---------------------------------------------


def _rgba(h: int, w: int) -> np.ndarray:
    """Tam şeffaf RGBA tuval."""
    return np.zeros((h, w, 4), dtype=np.uint8)


def _distinct_grid(n_rows: int, n_cols: int, tile: int, seed: int = 0) -> np.ndarray:
    """Gutter'sız, her hücresi farklı düz renk olan opak grid (güçlü sınırlar)."""
    rng = np.random.default_rng(seed)
    img = _rgba(n_rows * tile, n_cols * tile)
    img[:, :, 3] = 255
    for r in range(n_rows):
        for c in range(n_cols):
            img[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile, :3] = rng.integers(
                0, 256, size=3
            )
    return img


def _padded_grid(n_rows: int, n_cols: int, tile: int, pad: int) -> np.ndarray:
    """Şeffaf gutter'lı (padding'li) grid."""
    h = n_rows * tile + (n_rows - 1) * pad
    w = n_cols * tile + (n_cols - 1) * pad
    img = _rgba(h, w)
    for r in range(n_rows):
        for c in range(n_cols):
            y0 = r * (tile + pad)
            x0 = c * (tile + pad)
            img[y0 : y0 + tile, x0 : x0 + tile, :3] = (40 + r * 30, 80 + c * 25, 120)
            img[y0 : y0 + tile, x0 : x0 + tile, 3] = 255
    return img


def _gutterless_connected_grid(n_rows: int, n_cols: int, tile: int, seed: int = 0) -> np.ndarray:
    """Gutter'sız, BAĞLI (tek CC) tileset — hücreler ortak zeminle birbirine değer.

    Fence/terrain gibi: gutter YOK, motif hücre SINIRINDA değil MERKEZİNDE → sınır
    enerjisi ve gutter kanıtı ~0. Motif her hücrede aynı ve tile adımında tekrar eder;
    bu düzenliliği yalnız otokorelasyon kanalı "gerçek grid" olarak yakalar. `seed`
    imza uyumu için tutulur (kullanılmıyor — desen bilinçli olarak deterministiktir).
    """
    _ = seed
    img = _rgba(n_rows * tile, n_cols * tile)
    img[:, :, 3] = 255
    img[:, :, :3] = (150, 90, 50)  # sürekli ortak zemin → hücreler 1px dikişle bağlı (tek CC)
    pad = 1
    for r in range(n_rows):
        for c in range(n_cols):
            y0, x0 = r * tile + pad, c * tile + pad
            # hücreyi neredeyse dolduran özdeş blok (1px bağ dikişi bırakır): içerik
            # tile adımında net tekrar eder → her iki eksende temiz 16px otokorelasyon.
            img[y0 : (r + 1) * tile - pad, x0 : (c + 1) * tile - pad, :3] = (70, 40, 20)
    return img


def _blob_sprite(size: int = 96) -> np.ndarray:
    """Tek bir yumuşak dolu daire (tek sprite — dilimlenmemeli)."""
    img = _rgba(size, size)
    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = size / 2
    rad = size * 0.42
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = dist <= rad
    # Merkeze doğru koyulaşan yumuşak dolgu (iç gradyan → hücre-içi enerji yayılır)
    shade = np.clip(200 - dist, 30, 220).astype(np.uint8)
    img[:, :, 0][inside] = shade[inside]
    img[:, :, 1][inside] = (shade[inside] * 0.6).astype(np.uint8)
    img[:, :, 2][inside] = 60
    img[:, :, 3][inside] = 255
    return img


def _building_sprite(w: int = 120, h: int = 100) -> np.ndarray:
    """Tek opak bina benzeri sprite (dikdörtgen gövde + çatı — dilimlenmemeli)."""
    img = _rgba(h, w)
    img[20:h, 10 : w - 10, :3] = (120, 90, 70)
    img[20:h, 10 : w - 10, 3] = 255
    # çatı üçgeni
    for y in range(0, 20):
        half = int((w - 20) * (y / 20) / 2)
        cx = w // 2
        img[y, cx - half : cx + half, :3] = (150, 60, 50)
        img[y, cx - half : cx + half, 3] = 255
    return img


def build_corpus() -> list[CorpusCase]:
    """Ground-truth corpus'u kur (deterministik)."""
    return [
        # Gutter'sız güçlü-sınırlı grid'ler → dilimlenmeli, temel boyut seçilmeli
        CorpusCase("gutterless_6x6_16", _distinct_grid(6, 6, 16, seed=1), True, 16, 6, 6),
        CorpusCase("gutterless_4x4_32", _distinct_grid(4, 4, 32, seed=2), True, 32, 4, 4),
        # Harmonik tuzağı: gerçek 16, naif dedektör 32'yi seçebilir → 16 beklenir
        CorpusCase("harmonic_trap_8x8_16", _distinct_grid(8, 8, 16, seed=3), True, 16, 8, 8),
        # Padding'li tileset → dilimlenmeli
        CorpusCase("padded_4x4_16_pad1", _padded_grid(4, 4, 16, 1), True, 16, 4, 4),
        CorpusCase("padded_3x5_24_pad2", _padded_grid(3, 5, 24, 2), True, 24, 3, 5),
        # Gutter'sız bağlı grid (Fence/terrain) → autocorr kanalıyla dilimlenmeli
        CorpusCase(
            "gutterless_connected_5x3_16",
            _gutterless_connected_grid(5, 3, 16, seed=8),
            True, 16, 5, 3,
        ),
        # Tek sprite'lar → dilimlenmemeli
        CorpusCase("single_blob", _blob_sprite(96), False),
        CorpusCase("single_building", _building_sprite(120, 100), False),
    ]


# --- Değerlendirme ----------------------------------------------------------


def evaluate_case(case: CorpusCase) -> CaseOutcome:
    """Bir vakayı gerçek karar yolundan geçir ve sonucu ölç."""
    grid = detect_grid(case.pixels)
    decision = decide_block_grid(case.pixels, grid, None, consensus=None)
    got_slice = not decision.is_single
    got_tile = decision.grid.tile_width if got_slice else None

    slice_correct = got_slice == case.expect_slice
    tile_correct: bool | None = None
    if case.expect_slice and got_slice:
        # Gerçek-pozitif: tile boyutu da doğru mu?
        tile_correct = got_tile == case.tile_size

    return CaseOutcome(
        name=case.name,
        expect_slice=case.expect_slice,
        got_slice=got_slice,
        expect_tile=case.tile_size,
        got_tile=got_tile,
        slice_correct=slice_correct,
        tile_correct=tile_correct,
    )


def run_benchmark(corpus: list[CorpusCase] | None = None) -> BenchmarkResult:
    """Tüm corpus'u değerlendir ve toplu metrik döndür."""
    if corpus is None:
        corpus = build_corpus()
    result = BenchmarkResult()
    for case in corpus:
        result.outcomes.append(evaluate_case(case))
    return result


def format_report(result: BenchmarkResult) -> str:
    """İnsan-okunur metrik özeti (CLI çıktısı için)."""
    lines = ["tilescribe değerlendirme raporu", "=" * 34]
    for o in result.outcomes:
        mark = "✓" if o.slice_correct else "✗"
        detail = ""
        if o.expect_slice:
            detail = f" tile={o.got_tile} (beklenen {o.expect_tile})"
            if o.tile_correct is False:
                detail += " ⚠ boyut yanlış"
        lines.append(
            f"  {mark} {o.name}: slice={o.got_slice} (beklenen {o.expect_slice}){detail}"
        )
    lines += [
        "-" * 34,
        f"  slice doğruluğu : {result.slice_accuracy:.3f} "
        f"(TP={result.tp} TN={result.tn} FP={result.fp} FN={result.fn})",
        f"  precision       : {result.precision:.3f}",
        f"  recall          : {result.recall:.3f}",
        f"  tile-boyut doğr.: {result.tile_size_accuracy:.3f}",
    ]
    return "\n".join(lines)


def main() -> int:
    """CLI: corpus'u çalıştır, raporu yazdır."""
    result = run_benchmark()
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
