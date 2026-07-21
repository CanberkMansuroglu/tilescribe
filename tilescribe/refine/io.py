"""Faz 3 ortak güvenli G/Ç yardımcıları.

Hem `resolve_uncertain.py` hem `apply_cloud_answers.py` bu modülü paylaşır.
Üç kritik dayanıklılık gereksinimi burada toplanır:

1. İsim çakışmasında asla üzerine yazma (`safe_rename` → `_2/_3` eki).
2. Atomik yazma — yarım/bozuk `rapor.json` riski yok (`atomic_write_json`).
3. İdempotency — zaten çözülmüş kayıtları tekrar işleme (`is_already_resolved`).

Ayrıca rapor.json'un iki formatını (tek-sheet / batch) tek bir arayüzde soyutlar.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

# UNCERTAIN_THRESHOLD config.py'de tanımlıdır; buradan yeniden ihraç edilir
# (resolve modülü `from tilescribe.refine.io import UNCERTAIN_THRESHOLD` ile alır).
from tilescribe.config import UNCERTAIN_THRESHOLD


# Faz 1-2'nin ürettiği rapor dosyalarının sabit adları
REPORT_NAME = "rapor.json"
CHANGE_LOG_NAME = "faz3_degisiklik_log.json"
# Yerel VLM'in HAM yanıtlarının incelenebilir logu (her satır bir çağrı — JSONL)
MODEL_LOG_NAME = "faz3_model_log.jsonl"

# Faz 3'te işlenmeye aday tile durumları (belirsiz_grid bloklar bunun dışında,
# çünkü onların dilimlenmiş bir PNG'si yok — bilinçli olarak atlanır)
UNCERTAIN_STATUSES = {"bilinmeyen_kalip", "belirsiz"}


# --- Atomik JSON yazma ---


def atomic_write_json(path: Path, data) -> None:
    """JSON'u atomik yaz: aynı dizinde .tmp'ye yaz, fsync, sonra os.replace.

    Böylece yazma ortasında çökme (ör. Ollama bağlantısı koparsa) hedef dosyayı
    asla yarım/bozuk bırakmaz — ya eski hâli ya yeni hâli görünür.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # aynı dosya sisteminde atomik


# --- Güvenli yeniden adlandırma (çakışmada asla üzerine yazma) ---


def _split_ext(name: str) -> tuple[str, str]:
    """Dosya adını (kök, uzantı) olarak ayır — uzantı '.png' gibi."""
    p = Path(name)
    return p.stem, p.suffix


def unique_name(hedef_ad: str, kullanilan: set[str], tiles_dir: Path) -> str:
    """Hedef ad çakışıyorsa _2, _3 … ekleyerek benzersiz bir ad döndür.

    Çakışma iki kaynağa göre kontrol edilir:
      - `kullanilan`: bu çalışmada atanmış (dosya henüz yazılmamış olsa bile) adlar
      - `tiles_dir`: dosya sisteminde hâlihazırda var olan dosyalar
    """
    stem, ext = _split_ext(hedef_ad)

    def _cakisiyor(ad: str) -> bool:
        return ad in kullanilan or (tiles_dir / ad).exists()

    if not _cakisiyor(hedef_ad):
        return hedef_ad

    counter = 2
    while True:
        aday = f"{stem}_{counter}{ext}"
        if not _cakisiyor(aday):
            return aday
        counter += 1


def safe_rename(
    tiles_dir: Path,
    eski_ad: str,
    hedef_ad: str,
    kullanilan: set[str],
) -> str:
    """Tile dosyasını güvenle yeniden adlandır; çakışmada asla üzerine yazma.

    Dönen değer gerçek yeni addır (çakışma olduysa `_2/_3` ekli). Atanan ad
    `kullanilan` kümesine eklenir ki aynı çalışmada tekrar seçilmesin.
    """
    tiles_dir = Path(tiles_dir)
    if eski_ad == hedef_ad:
        # Zaten hedef adda (ör. idempotent tekrar) — dokunma
        kullanilan.add(hedef_ad)
        return hedef_ad

    gercek_ad = unique_name(hedef_ad, kullanilan, tiles_dir)
    kaynak = tiles_dir / eski_ad
    hedef = tiles_dir / gercek_ad

    if kaynak.exists():
        # unique_name hedefin var olmadığını garanti eder → üzerine yazma olmaz
        os.replace(kaynak, hedef)

    kullanilan.add(gercek_ad)
    return gercek_ad


# --- Değişiklik logu (oku-güncelle-atomik-yaz) ---


def append_change_log(run_dir: Path, entry: dict) -> None:
    """faz3_degisiklik_log.json'a bir kayıt ekle (atomik yeniden yazma).

    Append yerine oku-güncelle-yaz kullanılır; böylece log her zaman geçerli
    bir JSON dizisi olarak kalır (yarım satır riski yok).
    """
    run_dir = Path(run_dir)
    log_path = run_dir / CHANGE_LOG_NAME

    kayitlar: list[dict] = []
    if log_path.exists():
        try:
            kayitlar = json.loads(log_path.read_text(encoding="utf-8"))
            if not isinstance(kayitlar, list):
                kayitlar = []
        except (json.JSONDecodeError, OSError):
            # Bozuk/okunamaz log — sıfırdan başla (veri kaybını en aza indir)
            kayitlar = []

    kayitlar.append(entry)
    atomic_write_json(log_path, kayitlar)


def now_iso() -> str:
    """UTC zaman damgası (ISO 8601) — log kayıtları için."""
    return datetime.now(timezone.utc).isoformat()


def append_model_log(run_dir: Path, entry: dict) -> None:
    """Yerel VLM'in ham yanıtını incelenebilir JSONL loguna ekle (her satır bir çağrı).

    JSONL (satır başına bir JSON) kullanılır: append ucuzdur ve bir satır bozulsa
    bile diğerleri okunabilir kalır. Bu bir DEBUG/inceleme logudur; rapor.json'u
    veya karar mantığını etkilemez.
    """
    run_dir = Path(run_dir)
    log_path = run_dir / MODEL_LOG_NAME
    try:
        line = json.dumps(entry, ensure_ascii=False)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        # Log yazımı hiçbir zaman ana akışı bozmamalı — sessizce geç.
        pass


# --- rapor.json format soyutlaması (tek-sheet / batch) ---


def load_report(run_dir: Path) -> tuple[dict, str]:
    """rapor.json'u oku ve formatını tespit et.

    Döner: (veri, format) — format "batch" (kökte `sheets`) veya "single".
    """
    run_dir = Path(run_dir)
    report_path = run_dir / REPORT_NAME
    if not report_path.exists():
        raise FileNotFoundError(
            f"rapor.json bulunamadı: {report_path} "
            f"(argüman Faz 1-2'nin ürettiği bir çıktı run klasörü olmalı)"
        )

    data = json.loads(report_path.read_text(encoding="utf-8"))
    fmt = "batch" if isinstance(data.get("sheets"), list) else "single"
    return data, fmt


def save_report(run_dir: Path, data: dict) -> None:
    """Güncellenmiş rapor.json'u atomik olarak yerine yaz."""
    atomic_write_json(Path(run_dir) / REPORT_NAME, data)


def iter_sheets(data: dict, fmt: str) -> Iterator[dict]:
    """Format ne olursa olsun sheet sözlükleri üzerinde gez.

    Tek-sheet formatında raporun kökü tek bir sheet gibi ele alınır.
    """
    if fmt == "batch":
        yield from data.get("sheets", [])
    else:
        yield data


def resolve_tiles_dir(run_dir: Path, sheet: dict, data: dict, fmt: str) -> Path:
    """Bir sheet'in tile PNG klasörünü DAİMA `run_dir` içinde çöz.

    Rapordaki `output_dir` alanı göreli/mutlak ve BAŞKA bir koşuya (ör. bu run'ın
    kopyalanmadan önceki orijinali) ait olabilir. Bu yüzden asla doğrudan
    `output_dir`'e güvenmeyiz — aksi halde yanlış klasördeki dosyalar yeniden
    adlandırılabilir. Bunun yerine sheet'in run köküne göreli alt yolunu çıkarıp
    verilen `run_dir` ile birleştiririz; sonuç run_dir dışına çıkarsa `run_dir/tiles`e düşeriz.
    """
    run_dir = Path(run_dir).resolve()

    if fmt != "batch":
        # Tek-sheet formatı: tile'lar her zaman run kökündeki tiles/ altında
        return run_dir / "tiles"

    # Batch: sheet'in kök run'a göreli alt yolunu (varsa) hesapla
    rel = Path(".")
    root = data.get("output_dir")
    sub = sheet.get("output_dir")
    if root and sub:
        try:
            rel = Path(sub).relative_to(Path(root))
        except ValueError:
            rel = Path(".")

    candidate = (run_dir / rel / "tiles").resolve()
    # Güvenlik: sonuç kesinlikle run_dir altında kalmalı
    try:
        candidate.relative_to(run_dir)
    except ValueError:
        return run_dir / "tiles"

    if candidate.is_dir():
        return candidate
    return run_dir / "tiles"


# --- İdempotency ---


def is_already_resolved(tile: dict) -> bool:
    """Bu tile Faz 3'te zaten çözülmüş mü? (phase3_source alanı doluysa evet)

    Böylece resolve/apply aynı klasörde tekrar çalıştırıldığında çözülmüş
    kayıtlar atlanır — zaten adı değişmiş dosyayı tekrar rename denemeyiz ve
    cloud kuyruğuna mükerrer girdi eklenmez.
    """
    return bool(tile.get("phase3_source"))


def is_uncertain_tile(tile: dict) -> bool:
    """Tile Faz 3'e aday belirsiz mi? (düşük güven + belirsiz durum, çözülmemiş)"""
    if is_already_resolved(tile):
        return False
    status = tile.get("status")
    if status not in UNCERTAIN_STATUSES:
        return False
    confidence = tile.get("confidence", 1.0)
    return confidence < UNCERTAIN_THRESHOLD
