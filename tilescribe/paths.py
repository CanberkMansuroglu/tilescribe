"""Girdi/çıktı yol çözümleme yardımcıları.

assets/input ve assets/output köklerini, koşu klasörü adlandırmasını ve görsel
toplama mantığını burada toplar. Orkestrasyon (pipeline) ve CLI (analyze) bu
yardımcıları paylaşır.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

# Desteklenen görsel uzantıları
IMAGE_EXTENSIONS = {".png", ".webp", ".gif", ".bmp"}

# Sabit girdi/çıktı kökleri (proje köküne göre).
# Bu dosya tilescribe/ paketi içindedir; proje kökü iki üst dizindir.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = _PROJECT_ROOT / "assets" / "input"
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "assets" / "output"


def resolve_input_root(input_path: Path) -> Path:
    """Girdi kökünü belirle: klasör ise kendisi, tek dosya ise parent klasörü."""
    input_path = input_path.resolve()
    if input_path.is_file():
        return input_path.parent
    return input_path


def relative_output_key(input_root: Path, image_path: Path) -> Path:
    """Girdi köküne göre çıktı alt yolu (uzantısız dosya adı dahil)."""
    rel = image_path.resolve().relative_to(input_root.resolve())
    return rel.with_suffix("")


def resolve_input_arg(name: str) -> Path:
    """assets/input altında dosya veya klasör yolunu çöz."""
    input_root = DEFAULT_INPUT_DIR.resolve()
    candidate = (DEFAULT_INPUT_DIR / name).resolve()

    try:
        candidate.relative_to(input_root)
    except ValueError as exc:
        raise ValueError(
            f"Girdi yalnızca {DEFAULT_INPUT_DIR} altında olabilir: {name!r}"
        ) from exc

    if candidate.exists():
        return candidate

    # Uzantısız dosya adı verilmiş olabilir (ör. Tilemap_Flat)
    if candidate.suffix == "":
        for ext in sorted(IMAGE_EXTENSIONS):
            with_ext = candidate.with_suffix(ext)
            if with_ext.is_file():
                return with_ext

    raise FileNotFoundError(
        f"Girdi bulunamadı: {name!r} ({DEFAULT_INPUT_DIR} altında arandı)"
    )


def resolve_run_output_dir(input_path: Path) -> Path:
    """Koşu çıktı klasörü: assets/output/<dosya_veya_klasör_adı>_YYYYMMDD_HHMMSS."""
    stem = input_path.stem if input_path.is_file() else input_path.name
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = DEFAULT_OUTPUT_DIR / f"{stem}_{stamp}"
    counter = 2
    while candidate.exists():
        candidate = DEFAULT_OUTPUT_DIR / f"{stem}_{stamp}_{counter}"
        counter += 1
    return candidate


def resolve_output_dir(output_root: Path, stem: str) -> Path:
    """Görsel için çıktı klasörünü belirle; varsa tarih-saat ekiyle yenisini üret.

    Böylece aynı görseli tekrar işlerken önceki sonuçların üzerine yazılmaz;
    "nereden nereye geldik" karşılaştırması için her koşu ayrı klasörde kalır.
    """
    out_dir = output_root / stem
    if not out_dir.exists():
        return out_dir

    # Çakışma: <isim>_YYYYMMDD_HHMMSS ekle. Aynı saniyede ikinci koşu olursa sayaç ekle.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = output_root / f"{stem}_{stamp}"
    counter = 2
    while candidate.exists():
        candidate = output_root / f"{stem}_{stamp}_{counter}"
        counter += 1
    return candidate


def collect_images(input_path: Path) -> list[Path]:
    """Tek dosya veya klasördeki (alt klasörler dahil) tüm görselleri topla."""
    input_path = input_path.resolve()
    if input_path.is_file():
        if input_path.suffix.lower() in IMAGE_EXTENSIONS:
            return [input_path]
        print(f"Uyarı: desteklenmeyen dosya uzantısı: {input_path}", file=sys.stderr)
        return []

    if input_path.is_dir():
        images = sorted(
            p for p in input_path.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        return images

    print(f"Hata: yol bulunamadı: {input_path}", file=sys.stderr)
    return []
