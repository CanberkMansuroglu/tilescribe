"""tilescribe MCP server — Faz 5 (Cursor/AI entegrasyonu).

Bu dosya tilescribe'ı bir MCP (Model Context Protocol) sunucusuna dönüştürür.
MCP, bir AI istemcisinin (ör. Cursor) dışarıdaki bir programın "tool"larını
çağırabilmesini sağlayan standart bir protokoldür. Yani Cursor sana bir şey
sorduğunda, terminalde elle `python analyze.py ...` yazmak yerine burada
tanımlı fonksiyonları doğrudan çağırabilir.

--- Nasıl çalışır? (öğrenmen için özet) ---
1. `FastMCP` bir sunucu nesnesi kurar; `@mcp.tool()` ile işaretlenen her Python
   fonksiyonu, istemciye "çağrılabilir bir tool" olarak görünür.
2. Fonksiyonun tip ipuçları (input_name: str) ve docstring'i, istemciye tool'un
   parametrelerini ve ne işe yaradığını otomatik anlatır — ayrı şema yazmaya
   gerek yok.
3. `mcp.run()` sunucuyu "stdio" (standart girdi/çıktı) üzerinden başlatır.
   Cursor bu süreci başlatır ve onunla stdin/stdout üzerinden JSON konuşur.

--- Tasarım kararı ---
CLI `main()` fonksiyonlarını sarmak yerine (onlar ekrana yazıp int döndürür,
run_dir'i yakalamak kırılgan olur) doğrudan kütüphane fonksiyonlarını çağırıyoruz
(collect_images, process_image, write_batch_report). Böylece sonuçlar temiz ve
yapılandırılmış (dict) olarak döner.
"""

from __future__ import annotations

import json
from pathlib import Path

# FastMCP: MCP sunucusu kurmanın en kısa yolu. `mcp` paketiyle gelir.
from mcp.server.fastmcp import FastMCP

# tilescribe'ın kendi kütüphane fonksiyonları — CLI ile aynı mantığı paylaşırız.
from tilescribe.paths import (
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_DIR,
    IMAGE_EXTENSIONS,
    collect_images,
    resolve_input_arg,
    resolve_input_root,
    resolve_run_output_dir,
)
from tilescribe.pipeline import process_image
from tilescribe.report import write_batch_report

# Proje kökü: bu dosya tilescribe/ paketinin içinde, yani kök bir üst dizin.
# run_dir gibi göreli yolları bu köke göre çözeriz.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Sunucu nesnesi. "tilescribe" adı Cursor'ın araç listesinde görünür.
mcp = FastMCP("tilescribe")


def _resolve_run_dir(run_dir: str) -> Path:
    """Verilen run_dir'i mutlak yola çevir.

    Kullanıcı/AI hem mutlak yol ("C:/.../assets/output/X") hem de proje köküne
    göre göreli yol ("assets/output/X") verebilir. İkisini de destekleriz.
    """
    p = Path(run_dir)
    if not p.is_absolute():
        # Göreli verildiyse proje köküne ekleyerek mutlaklaştır.
        p = (_PROJECT_ROOT / p).resolve()
    return p


@mcp.tool()
def list_inputs() -> list[dict]:
    """assets/input altındaki parçalanabilir dosya/klasörleri listeler.

    AI bunu "elimde ne var?" diye bakmak için kullanır: analyze çağırmadan önce
    hangi asset paketlerinin mevcut olduğunu görür.

    Returns:
        Her biri {name, type, image_count} içeren liste. type: "file" | "dir".
    """
    # assets/input yoksa boş liste dön (henüz asset konmamış olabilir).
    if not DEFAULT_INPUT_DIR.exists():
        return []

    items: list[dict] = []
    # Sadece en üst seviye girişleri gez (klasör içi detayına inmeyiz).
    for entry in sorted(DEFAULT_INPUT_DIR.iterdir()):
        if entry.is_dir():
            # Klasörse: içindeki (alt klasörler dahil) tüm görselleri say.
            image_count = sum(
                1
                for p in entry.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            items.append({"name": entry.name, "type": "dir", "image_count": image_count})
        elif entry.suffix.lower() in IMAGE_EXTENSIONS:
            # Tek görsel dosyasıysa doğrudan ekle.
            items.append({"name": entry.name, "type": "file", "image_count": 1})
    return items


@mcp.tool()
def analyze(input_name: str, resolve: bool = True) -> dict:
    """Bir asset paketini (veya tek görseli) parçalar, sınıflandırır, isimlendirir.

    `assets/input/<input_name>` çözülür ve tilescribe pipeline'ı çalıştırılır.
    Çıktı `assets/output/<isim>_YYYYMMDD_HHMMSS/` altına yazılır (üzerine yazmaz).

    Analizden sonra belirsiz tile'lar varsa ve yerel Ollama VLM'ine erişilebiliyorsa
    otomatik olarak çözülmeye çalışılır (resolve=True). Ollama'ya erişilemiyorsa bu
    adım atlanır ve belirsizler olduğu gibi bırakılır (rapor.json'da kalır).

    Args:
        input_name: assets/input altındaki dosya veya klasör adı
                    (ör. "Tiny Swords" veya "Tilemap_Flat.png").
        resolve: True ise (varsayılan) belirsizler için otomatik VLM çözümü denenir.

    Returns:
        run_dir (sonraki tool'ların kullanacağı çıktı klasörü) ve özet sayaçlar.
        Otomatik çözüm çalıştıysa "resolve" alanında sonucu da döner.
        Hata olursa {error: "..."} döner.
    """
    # Girdi çözümü: resolve_input_arg SADECE assets/input altını kabul eder
    # (güvenlik + koddan sapmama). Bulunamazsa/dışarıysa hata döndürürüz.
    try:
        input_path = resolve_input_arg(input_name)
    except (FileNotFoundError, ValueError) as exc:
        return {"error": str(exc)}

    # Klasör mü tek dosya mı fark etmeksizin tüm görselleri topla.
    images = collect_images(input_path)
    if not images:
        return {"error": f"İşlenecek görsel bulunamadı: {input_name!r}"}

    # Çıktı köklerini hazırla ve bu koşu için zaman damgalı klasör üret.
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_output = resolve_run_output_dir(input_path)
    run_output.mkdir(parents=True, exist_ok=True)
    input_root = resolve_input_root(input_path)
    single_file = input_path.is_file()

    # Her görseli tek tek işle. Tek dosya koşusunda çıktı doğrudan run_output'a,
    # klasör koşusunda alt klasör yapısı korunarak yazılır (CLI ile aynı davranış).
    reports: list[dict] = []
    for img_path in images:
        if single_file:
            report = process_image(
                img_path, run_output, input_root=input_root, out_dir=run_output
            )
        else:
            report = process_image(img_path, run_output, input_root=input_root)
        reports.append(report)

    # Birleşik rapor.json + rapor.md'yi run_output köküne yaz.
    write_batch_report(run_output, reports, input_root)

    # Sheet tiplerini say (animation/tileset/tek_sprite/...) — AI'ya hızlı bakış.
    sheet_types: dict[str, int] = {}
    for report in reports:
        for block in report.get("blocks", []):
            st = block.get("sheet_type") or "bilinmiyor"
            sheet_types[st] = sheet_types.get(st, 0) + 1

    # Toplam özet: her sheet'in summary'sini topla.
    total = {"total_tiles": 0, "named": 0, "uncertain": 0, "empty": 0}
    for report in reports:
        s = report.get("summary", {})
        total["total_tiles"] += s.get("total_tiles", 0)
        total["named"] += s.get("named_tiles", 0)
        total["uncertain"] += s.get("uncertain_tiles", 0)
        total["empty"] += s.get("empty_tiles", 0)

    result = {
        # run_dir'i proje köküne göre göreli döneriz (okunur + taşınabilir).
        "run_dir": str(run_output.relative_to(_PROJECT_ROOT)),
        "run_dir_abs": str(run_output),
        "sheets": len(reports),
        "sheet_types": sheet_types,
        "summary": total,
        "uncertain_count": total["uncertain"],
    }

    # Belirsizler varsa ve Ollama erişilebilirse otomatik VLM çözümü dene.
    if resolve and total["uncertain"] > 0:
        result["resolve"] = _auto_resolve(run_output)

    return result


def _auto_resolve(run_output: Path) -> dict:
    """Belirsizleri yerel VLM ile otomatik çöz (Ollama erişilebilirse).

    MCP stdio protokolünü bozmamak için resolve çıktısı STDOUT'a basılmaz;
    print_fn ile bir listeye toplanıp "log" alanında döndürülür. Ollama
    erişilemezse çözüm denenmez ve {"ollama_available": False} döner.
    """
    try:
        from tilescribe.refine.ollama import DEFAULT_HOST, DEFAULT_MODEL
        from tilescribe.refine.resolve import auto_resolve_if_available
    except ImportError as exc:
        return {"attempted": False, "reason": f"bağımlılık eksik: {exc}"}

    log: list[str] = []
    summary = auto_resolve_if_available(
        run_output,
        model=DEFAULT_MODEL,
        host=DEFAULT_HOST,
        print_fn=lambda m: log.append(str(m)),
    )
    if summary is None:
        return {"attempted": True, "ollama_available": False, "log": log}
    return {"attempted": True, "ollama_available": True, "log": log, **summary}


@mcp.tool()
def get_manifest(run_dir: str) -> dict:
    """Bir çıktı koşusunun rapor.json'unu AI-dostu kompakt manifest'e çevirir.

    Ham rapor.json çok uzun olabilir (grid detayları, güven skorları, kanıt
    zinciri...). AI'nın oyun kurarken ihtiyacı olan öz bilgi: her sheet ne tip,
    hangi tile dosyaları var, nerede duruyorlar. Bu tool tam onu verir.

    Args:
        run_dir: analyze'ın döndürdüğü çıktı klasörü (göreli veya mutlak).

    Returns:
        Her sheet için {source, tiles_dir, blocks:[{type, pattern, tiles:[...]}]}
        biçiminde sadeleştirilmiş manifest. Hata olursa {error: "..."}.
    """
    run_path = _resolve_run_dir(run_dir)
    report_path = run_path / "rapor.json"
    if not report_path.exists():
        return {"error": f"rapor.json bulunamadı: {report_path}"}

    # Raporu oku. write_batch_report her zaman "batch" formatı yazar:
    # { input_root, output_dir, summary, sheets: [...] }
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)

    sheets_out: list[dict] = []
    for sheet in report.get("sheets", []):
        # Her sheet'in kendi çıktı klasörü var; tile PNG'leri onun tiles/ alt
        # klasöründe durur. AI dosyaları buradan yükleyecek.
        sheet_out_dir = Path(sheet.get("output_dir", run_path))
        blocks_out: list[dict] = []
        for block in sheet.get("blocks", []):
            # Her tile için sadece isim + durum tut (koordinat/güven detayını at).
            tiles = [
                {
                    "name": t.get("name"),
                    "status": t.get("status"),
                    # semantic_tag varsa AI için çok değerli (ör. grass_top_left).
                    "semantic_tag": t.get("semantic_tag"),
                }
                for t in block.get("tiles", [])
            ]
            blocks_out.append(
                {
                    "type": block.get("sheet_type"),
                    "pattern": block.get("pattern"),
                    "tile_count": len(tiles),
                    "tiles": tiles,
                }
            )
        sheets_out.append(
            {
                "source": sheet.get("relative_source") or sheet.get("source_file"),
                # tiles_dir'i proje köküne göre göreli veririz (Love2D path'i için).
                "tiles_dir": _relative_to_root(sheet_out_dir / "tiles"),
                "blocks": blocks_out,
            }
        )

    return {
        "run_dir": run_dir,
        "summary": report.get("summary", {}),
        "sheets": sheets_out,
    }


def _relative_to_root(path: Path) -> str:
    """Yolu proje köküne göre göreli string'e çevir; kök dışındaysa mutlak kalır."""
    try:
        return str(path.resolve().relative_to(_PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    """Sunucuyu stdio üzerinden başlat (Cursor bu komutu çalıştıracak)."""
    # transport="stdio": Cursor süreci başlatır, stdin/stdout ile konuşur.
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
