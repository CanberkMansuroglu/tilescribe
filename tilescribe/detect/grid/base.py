"""Grid tespiti — ortak veri tipi ve aday hücre boyutları.

Tüm grid alt modülleri (detector / consensus / frame / slice) bu modüle bağlıdır;
kendileri arasında bağımlılık yoktur (döngüsüz).
"""

from __future__ import annotations

from dataclasses import dataclass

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
