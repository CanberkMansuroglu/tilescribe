"""Rapor veri modeli — blok/tile/grid şemaları tek yerde, tip güvenli.

Faz 1-2 raporu diske JSON olarak yazılır ve Faz 3 onu `dict` olarak okur; bu
yüzden bu dataclass'lar `to_dict()` ile serialize edilir ve `process_image`
yine düz `dict` döndürür. Amaç davranışı değiştirmek değil, daha önce
`analyze.py` içinde üç ayrı yerde elle kurulan (ve kolayca sürüklenebilen)
şemayı **tek** tanıma indirgemektir.

Şema tek kaynağı burasıdır: bir alan eklemek/çıkarmak isteyen yalnızca bu
dosyayı değiştirir.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tilescribe.detect.grid import GridDetectionResult


@dataclass
class BBox:
    """Orijinal görseldeki blok sınırlayıcı kutusu."""

    x: int
    y: int
    width: int
    height: int

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


@dataclass
class GridInfo:
    """Bir bloğun grid parametreleri (rapor gösterimi)."""

    tile_width: int
    tile_height: int
    padding: int
    rows: int
    cols: int
    confidence: float
    status: str

    @classmethod
    def from_result(cls, grid: GridDetectionResult) -> GridInfo:
        return cls(
            tile_width=grid.tile_width,
            tile_height=grid.tile_height,
            padding=grid.padding,
            rows=grid.rows,
            cols=grid.cols,
            confidence=grid.confidence,
            status=grid.status,
        )

    def to_dict(self) -> dict:
        return {
            "tile_width": self.tile_width,
            "tile_height": self.tile_height,
            "padding": self.padding,
            "rows": self.rows,
            "cols": self.cols,
            "confidence": self.confidence,
            "status": self.status,
        }


@dataclass
class TileReport:
    """Kör analiz/tek-sprite yolunda üretilen bir tile kaydı."""

    name: str
    row: int
    col: int
    confidence: float
    status: str
    semantic_tag: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "row": self.row,
            "col": self.col,
            "confidence": self.confidence,
            "status": self.status,
            "semantic_tag": self.semantic_tag,
        }


@dataclass
class MetadataTile:
    """Metadata yolundan üretilen bir tile kaydı (piksel koordinatlı)."""

    name: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    status: str

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "confidence": self.confidence,
            "status": self.status,
        }


@dataclass
class BlockReport:
    """Kör analiz/tek-sprite bloğunun rapor kaydı.

    `grid_evidences` opsiyoneldir: Faz 1 karar zincirinin (evaluate_chain
    çıktısı) izlenebilirlik dökümü. Boş ise rapora eklenmez → mevcut şema
    tam olarak korunur (additive değişiklik).
    """

    block_id: int
    bbox: BBox
    grid: GridInfo
    sheet_type: str | None = None
    sheet_type_confidence: float = 0.0
    pattern: str | None = None
    tiles: list[dict] = field(default_factory=list)
    grid_evidences: dict | None = None

    def to_dict(self) -> dict:
        d = {
            "block_id": self.block_id,
            "bbox": self.bbox.to_dict(),
            "grid": self.grid.to_dict(),
            "sheet_type": self.sheet_type,
            "sheet_type_confidence": self.sheet_type_confidence,
            "pattern": self.pattern,
            "tiles": self.tiles,
        }
        if self.grid_evidences is not None:
            d["grid_evidences"] = self.grid_evidences
        return d


@dataclass
class MetadataBlockReport:
    """Metadata yolundan üretilen tek blok kaydı."""

    block_id: int
    frame_count: int
    tiles: list[dict] = field(default_factory=list)
    source: str = "metadata"
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "block_id": self.block_id,
            "source": self.source,
            "confidence": self.confidence,
            "grid": {"from_metadata": True, "frame_count": self.frame_count},
            "sheet_type": "metadata",
            "tiles": self.tiles,
        }


@dataclass
class SheetSummary:
    """Tek bir sheet raporu için özet istatistikler."""

    total_blocks: int = 0
    total_tiles: int = 0
    named_tiles: int = 0
    empty_tiles: int = 0
    uncertain_tiles: int = 0
    phase3_queue_size: int = 0
    metadata_used: bool = False

    def to_dict(self) -> dict:
        return {
            "total_blocks": self.total_blocks,
            "total_tiles": self.total_tiles,
            "named_tiles": self.named_tiles,
            "empty_tiles": self.empty_tiles,
            "uncertain_tiles": self.uncertain_tiles,
            "phase3_queue_size": self.phase3_queue_size,
            "metadata_used": self.metadata_used,
        }


@dataclass
class BatchSummary:
    """Birden fazla sheet raporunun birleşik özeti."""

    total_sheets: int = 0
    total_blocks: int = 0
    total_tiles: int = 0
    named_tiles: int = 0
    empty_tiles: int = 0
    uncertain_tiles: int = 0
    phase3_queue_size: int = 0
    metadata_sheets: int = 0

    def to_dict(self) -> dict:
        return {
            "total_sheets": self.total_sheets,
            "total_blocks": self.total_blocks,
            "total_tiles": self.total_tiles,
            "named_tiles": self.named_tiles,
            "empty_tiles": self.empty_tiles,
            "uncertain_tiles": self.uncertain_tiles,
            "phase3_queue_size": self.phase3_queue_size,
            "metadata_sheets": self.metadata_sheets,
        }
