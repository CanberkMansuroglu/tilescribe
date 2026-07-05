"""Faz 3 doğrulama testleri (yerel model + manuel cloud kuyruğu).

Ollama'ya gerçek çağrı yapılmaz; aynı arayüze sahip sahte client'lar enjekte
edilir. Kapsanan senaryolar:

1. Ollama yokken nazik davranış — çökmeme + her şeyin cloud kuyruğuna gitmesi
2. Contact sheet'in doğru boyutta üretilmesi
3. Bozuk model çıktısı → retry sonrası cloud kuyruğu
4. apply_cloud_answers — dosya adı güncelleme + rapor.json bütünlüğü
5. İsim çakışması → _2 eki, dosya kaybı yok
6. İdempotency → ikinci çalıştırma çözülmüşleri atlar
7. Atomik yazma → geçerli JSON + .tmp artığı yok
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tilescribe.refine.apply_answers as apply_cloud_answers
import tilescribe.refine.resolve as resolve_uncertain
from tilescribe.refine.contact_sheet import TileCell, build_contact_sheet


# --- Sahte Ollama client'ları (aynı arayüz: is_available / generate / unavailable_message) ---


class FakeClient:
    """Yapılandırılabilir sahte client.

    mode:
      - "labels": generate, `labels` sözlüğüne (numara -> (label, conf)) göre JSON döndürür
      - "garbage": generate her zaman JSON olmayan metin döndürür (parse hatası)
    available: is_available() sonucu
    """

    def __init__(self, mode="labels", labels=None, available=True):
        self.mode = mode
        self.labels = labels or {}
        self.available = available
        self.generate_calls = 0

    def is_available(self):
        return self.available

    def unavailable_message(self):
        return "Ollama erişilemiyor (sahte)."

    def generate(self, prompt, images_b64):
        self.generate_calls += 1
        if self.mode == "garbage":
            return "bu bir json degil, sadece laf laf laf"
        dizi = [
            {"tile_number": no, "label": lbl, "confidence": conf}
            for no, (lbl, conf) in self.labels.items()
        ]
        return json.dumps(dizi)


# --- Sentetik run klasörü üretimi ---


def _save_tile(tiles_dir: Path, name: str, color) -> None:
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    arr[:, :] = color
    Image.fromarray(arr, "RGBA").save(tiles_dir / name)


def make_run(tmp: Path, tile_labels_status="bilinmeyen_kalip") -> Path:
    """Tek bloklu, 3 belirsiz tile'lı sentetik bir Faz 1-2 çıktı klasörü kur."""
    run_dir = tmp / "run"
    tiles_dir = run_dir / "tiles"
    tiles_dir.mkdir(parents=True)

    names = ["sheet_block1_r0_c0.png", "sheet_block1_r0_c1.png", "sheet_block1_r0_c2.png"]
    for i, name in enumerate(names):
        _save_tile(tiles_dir, name, (50 + i * 40, 120, 80, 255))

    tiles = [
        {
            "name": names[i],
            "row": 0,
            "col": i,
            "confidence": 0.5,
            "status": tile_labels_status,
            "semantic_tag": None,
        }
        for i in range(3)
    ]

    report = {
        "source_file": str(run_dir / "sheet.png"),
        "output_dir": str(run_dir),
        "metadata_used": False,
        "blocks": [
            {
                "block_id": 2,
                "bbox": {"x": 0, "y": 0, "width": 48, "height": 16},
                "grid": {"rows": 1, "cols": 3, "status": "ok"},
                "sheet_type": "tileset",
                "pattern": None,
                "tiles": tiles,
            }
        ],
        "uncertain_for_phase3": [
            {"reason": "bilinmeyen_kalip", "tile": n, "block_id": 2, "confidence": 0.5}
            for n in names
        ],
        "summary": {},
    }
    (run_dir / "rapor.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_dir


def _read_report(run_dir: Path) -> dict:
    return json.loads((run_dir / "rapor.json").read_text(encoding="utf-8"))


def _quiet(*_args, **_kwargs):
    """Test çıktısını bastırmak için sessiz print."""


def run_tests() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="sprite_phase3_test_"))
    failures: list[str] = []

    try:
        # --- Senaryo 1: Ollama yok → hepsi cloud kuyruğuna, çökme yok ---
        run1 = make_run(tmp / "s1")
        client = FakeClient(available=False)
        ozet = resolve_uncertain.resolve_run(run1, client, "test", print_fn=_quiet)
        if ozet["cloud_kuyrugu"] != 3 or ozet["local_cozuldu"] != 0:
            failures.append(f"S1: özet beklenmedik: {ozet}")
        queue = run1 / "faz3_cloud_kuyrugu"
        if not (queue / "sorular.md").exists():
            failures.append("S1: sorular.md üretilmedi")
        if not (queue / "cevap_sablonu.json").exists():
            failures.append("S1: cevap_sablonu.json üretilmedi")
        if not (queue / "kuyruk_index.json").exists():
            failures.append("S1: kuyruk_index.json üretilmedi")

        # --- Senaryo 2: contact sheet doğru boyutta ---
        run2 = make_run(tmp / "s2")
        tiles_dir = run2 / "tiles"
        cells = [
            TileCell(number=i + 1, path=tiles_dir / f"sheet_block1_r0_c{i}.png", row=0, col=i, flagged=True)
            for i in range(3)
        ]
        img = build_contact_sheet(cells, highlight_flagged=True)
        if img.width < 3 * 64 or img.height < 64:
            failures.append(f"S2: contact sheet boyutu küçük: {img.size}")

        # --- Senaryo 3: bozuk çıktı → retry sonrası cloud kuyruğu ---
        run3 = make_run(tmp / "s3")
        garbage = FakeClient(mode="garbage")
        ozet = resolve_uncertain.resolve_run(run3, garbage, "test", print_fn=_quiet)
        if ozet["cloud_kuyrugu"] != 3 or ozet["local_cozuldu"] != 0:
            failures.append(f"S3: bozuk çıktı özeti beklenmedik: {ozet}")
        if garbage.generate_calls != 2:
            failures.append(f"S3: retry olmadı, generate çağrısı={garbage.generate_calls} (beklenen 2)")

        # --- Senaryo 4: apply_cloud_answers rename + rapor bütünlüğü ---
        run4 = make_run(tmp / "s4")
        resolve_uncertain.resolve_run(run4, FakeClient(available=False), "test", print_fn=_quiet)
        template_path = run4 / "faz3_cloud_kuyrugu" / "cevap_sablonu.json"
        template = json.loads(template_path.read_text(encoding="utf-8"))
        for j, item in enumerate(template):
            item["label"] = f"grass_tile_{j}"
        template_path.write_text(json.dumps(template), encoding="utf-8")
        apply_cloud_answers.apply_answers(run4, template_path, print_fn=_quiet)
        rep4 = _read_report(run4)  # bozulmadan parse edilebilmeli
        named4 = [t for b in rep4["blocks"] for t in b["tiles"] if t["status"] == "named"]
        if len(named4) != 3:
            failures.append(f"S4: named tile sayısı={len(named4)} (beklenen 3)")
        if not all(t.get("phase3_source") == "manuel_cloud" for t in named4):
            failures.append("S4: phase3_source manuel_cloud değil")
        for t in named4:
            if not (run4 / "tiles" / t["name"]).exists():
                failures.append(f"S4: yeniden adlandırılan dosya yok: {t['name']}")

        # --- Senaryo 5: isim çakışması → _2 eki, dosya kaybı yok ---
        run5 = make_run(tmp / "s5")
        # İki tile'a AYNI label, üçüncüye farklı
        collide = FakeClient(labels={1: ("grass_center_fill", 0.9),
                                     2: ("grass_center_fill", 0.9),
                                     3: ("water_edge", 0.9)})
        ozet = resolve_uncertain.resolve_run(run5, collide, "test", print_fn=_quiet)
        if ozet["local_cozuldu"] != 3:
            failures.append(f"S5: local_cozuldu={ozet['local_cozuldu']} (beklenen 3)")
        rep5 = _read_report(run5)
        isimler = [t["name"] for b in rep5["blocks"] for t in b["tiles"]]
        if "sheet_block1_grass_center_fill.png" not in isimler:
            failures.append("S5: ilk çakışan isim yok")
        if "sheet_block1_grass_center_fill_2.png" not in isimler:
            failures.append(f"S5: _2 ekli çakışma çözümü yok: {isimler}")
        # Üç ayrı dosya diskte durmalı (hiçbiri ezilmemeli)
        disk = list((run5 / "tiles").glob("*.png"))
        if len(disk) != 3:
            failures.append(f"S5: disk dosya sayısı={len(disk)} (beklenen 3, dosya kaybı!)")

        # --- Senaryo 6: idempotency → ikinci çalıştırma çözülmüşleri atlar ---
        run6 = make_run(tmp / "s6")
        good = FakeClient(labels={1: ("grass_a", 0.9), 2: ("grass_b", 0.9), 3: ("grass_c", 0.9)})
        resolve_uncertain.resolve_run(run6, good, "test", print_fn=_quiet)
        ozet2 = resolve_uncertain.resolve_run(run6, good, "test", print_fn=_quiet)
        if ozet2["toplam_belirsiz"] != 0:
            failures.append(f"S6: ikinci çalıştırmada belirsiz={ozet2['toplam_belirsiz']} (beklenen 0)")

        # --- Senaryo 7: atomik yazma → geçerli JSON + .tmp artığı yok ---
        run7 = make_run(tmp / "s7")
        resolve_uncertain.resolve_run(run7, FakeClient(labels={1: ("a", 0.9), 2: ("b", 0.9), 3: ("c", 0.9)}), "test", print_fn=_quiet)
        try:
            _read_report(run7)
        except json.JSONDecodeError:
            failures.append("S7: rapor.json geçersiz JSON")
        if (run7 / "rapor.json.tmp").exists():
            failures.append("S7: rapor.json.tmp artığı kaldı")
        if not (run7 / "faz3_degisiklik_log.json").exists():
            failures.append("S7: değişiklik logu yok")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if failures:
        print("BAŞARISIZ:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("Tüm 7 Faz 3 senaryosu geçti ✓")
    return 0


def test_refine_scenarios():
    """pytest giriş noktası — tüm senaryolar başarılıysa 0 döner."""
    assert run_tests() == 0


if __name__ == "__main__":
    sys.exit(run_tests())
