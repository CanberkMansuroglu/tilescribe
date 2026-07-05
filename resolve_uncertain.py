"""Faz 3 CLI — belirsiz tile'ları çöz (yerel model + manuel cloud kuyruğu).

Kullanım:
    python resolve_uncertain.py assets/output/Tilemap_Flat_20260705_052310/
    python resolve_uncertain.py <run> --model gemma3:4b --host http://localhost:11434

Faz 1-2'nin ürettiği BİR çıktı run klasörünü (içinde rapor.json + tiles/) alır,
`confidence < 0.6` belirsizleri önce yerel Ollama vision modeliyle çözmeye
çalışır; çözemediklerini insan onaylı bir "manuel cloud kuyruğu"na hazırlar.

Faz 1-2'nin analyze.py akışını BOZMAZ — bu bağımsız, opsiyonel bir ek adımdır.
"""

from __future__ import annotations

import argparse
import base64
import io
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from contact_sheet import TileCell, build_contact_sheet
from ollama_client import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    OllamaClient,
    OllamaUnavailableError,
    parse_label_json,
)
from phase3_io import (
    append_change_log,
    atomic_write_json,
    is_uncertain_tile,
    iter_sheets,
    load_report,
    now_iso,
    resolve_tiles_dir,
    safe_rename,
    save_report,
    UNCERTAIN_THRESHOLD,
)


# Cloud kuyruğu ve içindeki dosyaların sabit adları
CLOUD_QUEUE_DIRNAME = "faz3_cloud_kuyrugu"
QUEUE_INDEX_NAME = "kuyruk_index.json"
QUESTIONS_NAME = "sorular.md"
ANSWER_TEMPLATE_NAME = "cevap_sablonu.json"

# Modelin "çözemedim" anlamına gelen cevapları — bunlar kabul edilmez
_REJECT_LABELS = {
    "",
    "bilmiyorum",
    "bilinmiyor",
    "emin degilim",
    "emin değilim",
    "unknown",
    "idk",
    "belirsiz",
    "?",
    "none",
    "null",
}

# Semantik etiketin izin verilen karakter kümesi (dosya adı güvenliği)
_LABEL_SANITIZE = re.compile(r"[^a-z0-9_]+")
_COORD_SUFFIX = re.compile(r"_r\d+_c\d+$")


@dataclass
class BlockGroup:
    """Aynı bloğa ait, contact sheet'e girecek tile'lar.

    sheet_index: rapordaki sheet sırası (batch formatında >0 olabilir)
    block_id:    blok kimliği
    tiles_dir:   bu sheet'in tile PNG klasörü
    all_tiles:   bloğun diskte PNG'si bulunan TÜM tile kayıtları (bağlam dahil)
    uncertain:   yalnızca belirsiz (çözülecek) tile kayıtları — all_tiles alt kümesi
    """

    sheet_index: int
    block_id: int
    tiles_dir: Path
    all_tiles: list[dict] = field(default_factory=list)
    uncertain: list[dict] = field(default_factory=list)


def collect_block_groups(data: dict, fmt: str, run_dir: Path) -> tuple[list[BlockGroup], int]:
    """Raporu tara, çözülmemiş belirsizleri bloğa göre grupla.

    belirsiz_grid blokları (tiles boş) bilinçli olarak atlanır; kaç tane
    atlandığı ikinci değerle döndürülür (özet için).
    """
    gruplar: list[BlockGroup] = []
    atlanan_belirsiz_grid = 0

    for sheet_index, sheet in enumerate(iter_sheets(data, fmt)):
        tiles_dir = resolve_tiles_dir(run_dir, sheet, data, fmt)
        for block in sheet.get("blocks", []):
            # belirsiz_grid: dilimlenmiş PNG yok → Faz 3 dışı (planlı karar)
            if block.get("sheet_type") == "belirsiz_grid" or not block.get("tiles"):
                if block.get("sheet_type") == "belirsiz_grid":
                    atlanan_belirsiz_grid += 1
                continue

            belirsizler = [t for t in block["tiles"] if is_uncertain_tile(t)]
            if not belirsizler:
                continue

            # Bağlam için bloğun diskte var olan tüm tile'larını dahil et
            mevcut = [
                t for t in block["tiles"]
                if (tiles_dir / t.get("name", "")).exists()
            ]
            gruplar.append(
                BlockGroup(
                    sheet_index=sheet_index,
                    block_id=block.get("block_id", 0),
                    tiles_dir=tiles_dir,
                    all_tiles=mevcut,
                    uncertain=belirsizler,
                )
            )

    return gruplar, atlanan_belirsiz_grid


# --- İsimlendirme ---


def sanitize_label(label: str) -> str:
    """Model etiketini güvenli snake_case dosya parçasına indir."""
    s = label.strip().lower().replace(" ", "_").replace("-", "_")
    s = _LABEL_SANITIZE.sub("_", s)
    return s.strip("_")


def build_new_name(eski_ad: str, label: str) -> str:
    """Yeni tile adı: base prefix korunur, koordinat eki etiketle değişir.

    Örn. Tilemap_Flat_block1_r0_c0.png + "grass_top_left_corner"
      -> Tilemap_Flat_block1_grass_top_left_corner.png
    """
    stem = Path(eski_ad).stem
    base = _COORD_SUFFIX.sub("", stem)  # sondaki _r#_c# varsa at
    if not base:
        base = "tile"
    return f"{base}_{sanitize_label(label)}.png"


def _is_accepted(label: str, confidence: float) -> bool:
    """Model cevabı kabul edilir mi? (yeterli güven + "bilmiyorum" değil)"""
    if confidence < UNCERTAIN_THRESHOLD:
        return False
    return sanitize_label(label) not in _REJECT_LABELS and bool(sanitize_label(label))


# --- Contact sheet + base64 ---


def _encode_pil(img) -> str:
    """PIL görselini PNG olarak base64'e çevir (Ollama images alanı için)."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_prompt(flagged_numbers: list[int], strict: bool = False) -> str:
    """Local modele gönderilecek prompt — sadece belirsiz numaraları iste."""
    numaralar = ", ".join(f"#{n}" for n in flagged_numbers)
    satirlar = [
        "Bu numaralı contact sheet bir tileset/sprite bloğundan alınmış tile'ları gösteriyor.",
        f"SADECE şu numaralı tile'lar için kısa, snake_case bir isim öner: {numaralar}",
        "Diğer (numarasız veya sorulmayan) tile'lar yalnızca komşuluk bağlamı içindir; onları etiketleme.",
        "Emin değilsen label olarak \"bilmiyorum\" yaz ve confidence'ı düşük ver.",
        "Yanıt olarak SADECE şu şemada bir JSON dizisi döndür, başka HİÇBİR metin ekleme:",
        '[{"tile_number": 3, "label": "grass_top_left_corner", "confidence": 0.8}]',
    ]
    if strict:
        satirlar.insert(0, "ÖNEMLİ: Cevabın SADECE geçerli bir JSON dizisi olsun; markdown, açıklama veya kod bloğu YOK.")
    return "\n".join(satirlar)


def _classify_block_with_model(
    group: BlockGroup,
    client,
    print_fn,
) -> dict[int, dict]:
    """Bir bloğu contact sheet olarak modele sor; {tile_number: cevap} döndür.

    Parse edilemezse promptu sertleştirip 1 kez daha dener; yine olmazsa boş
    dict döner (çağıran bloğun tamamını cloud kuyruğuna alır).
    """
    # Blok içi yerel numaralandırma (izole çağrı)
    numara_map: dict[int, dict] = {}
    cells: list[TileCell] = []
    for i, tile in enumerate(group.all_tiles, start=1):
        flagged = tile in group.uncertain
        cells.append(
            TileCell(
                number=i,
                path=group.tiles_dir / tile["name"],
                row=tile.get("row", 0),
                col=tile.get("col", 0),
                flagged=flagged,
            )
        )
        numara_map[i] = tile

    flagged_numbers = [c.number for c in cells if c.flagged]
    sheet_img = build_contact_sheet(cells, highlight_flagged=False)
    img_b64 = _encode_pil(sheet_img)

    for deneme, strict in enumerate((False, True)):
        prompt = _build_prompt(flagged_numbers, strict=strict)
        ham = client.generate(prompt, [img_b64])
        cevaplar = parse_label_json(ham)
        if cevaplar is not None:
            # tile_number -> cevap sözlüğü
            return {
                int(c["tile_number"]): c
                for c in cevaplar
                if isinstance(c.get("tile_number"), (int, float))
            }
        if deneme == 0:
            print_fn(f"    ! JSON parse edilemedi, daha sıkı promptla tekrar deneniyor")

    print_fn(f"    ! Blok {group.block_id}: model çıktısı 2. denemede de bozuk → cloud kuyruğuna")
    return {}


def _numara_to_tile(numara_map: dict[int, dict], no) -> dict | None:
    """Model cevabındaki tile_number'ı (int/float) tile kaydına eşle."""
    try:
        return numara_map.get(int(no))
    except (TypeError, ValueError):
        return None


# --- Ana akış ---


def resolve_run(
    run_dir: Path,
    client,
    model_name: str,
    print_fn=print,
) -> dict:
    """Faz 3 çekirdek akışı — test edilebilir (client enjekte edilir).

    Döner: özet sözlüğü (toplam/çözülen/kuyruk sayıları).
    """
    run_dir = Path(run_dir)
    data, fmt = load_report(run_dir)
    gruplar, atlanan_grid = collect_block_groups(data, fmt, run_dir)

    toplam_belirsiz = sum(len(g.uncertain) for g in gruplar)
    if toplam_belirsiz == 0:
        print_fn("Çözülecek belirsiz tile yok (hepsi zaten çözülmüş veya hiç yok).")
        return {
            "toplam_belirsiz": 0,
            "local_cozuldu": 0,
            "cloud_kuyrugu": 0,
            "atlanan_belirsiz_grid": atlanan_grid,
        }

    # Aynı çalışmada üretilen yeni adları izle (çakışmayı dosya yazılmadan yakala)
    kullanilan_adlar: set[str] = set()
    cozulemeyen: list[tuple[BlockGroup, dict]] = []  # (grup, tile) — cloud'a gidecek
    local_cozuldu = 0

    # Ollama erişilemezse local adımı tümden atla, hepsini cloud'a al
    ollama_var = _guvenli_is_available(client)
    if not ollama_var:
        print_fn("Uyarı: Ollama erişilemiyor — yerel model adımı atlanıyor, "
                 "tüm belirsizler manuel cloud kuyruğuna alınacak.")
        if hasattr(client, "unavailable_message"):
            print_fn(client.unavailable_message())

    for group in gruplar:
        if not ollama_var:
            cozulemeyen.extend((group, t) for t in group.uncertain)
            continue

        print_fn(f"  Blok {group.block_id}: {len(group.uncertain)} belirsiz tile modele soruluyor")
        try:
            cevaplar = _classify_block_with_model(group, client, print_fn)
        except OllamaUnavailableError as exc:
            # Çalışma ortasında bağlantı koptu — kalanları cloud'a al, çökme yok
            print_fn(f"    ! Ollama bağlantısı koptu: {exc}")
            print_fn("    Kalan belirsizler manuel cloud kuyruğuna alınıyor.")
            ollama_var = False
            cozulemeyen.extend((group, t) for t in group.uncertain)
            continue

        # Blok içi numara → tile eşlemesini yeniden kur (contact sheet ile aynı sıra)
        numara_map = {i: t for i, t in enumerate(group.all_tiles, start=1)}

        for tile in group.uncertain:
            # Bu tile'ın blok içi numarasını bul
            no = next((i for i, t in numara_map.items() if t is tile), None)
            cevap = cevaplar.get(no) if no is not None else None

            if cevap and _is_accepted(cevap.get("label", ""), float(cevap.get("confidence", 0.0))):
                yeni_ad = _kabul_et(
                    run_dir, group, tile, cevap, model_name, kullanilan_adlar
                )
                print_fn(f"    ✓ #{no} → {yeni_ad}")
                local_cozuldu += 1
            else:
                cozulemeyen.append((group, tile))

    # Çözülemeyenler için manuel cloud kuyruğu hazırla
    cloud_sayisi = 0
    if cozulemeyen:
        cloud_sayisi = _build_cloud_queue(run_dir, cozulemeyen)

    # Güncellenmiş raporu atomik yaz
    save_report(run_dir, data)

    _ozet_bas(print_fn, run_dir, toplam_belirsiz, local_cozuldu, cloud_sayisi, atlanan_grid)
    return {
        "toplam_belirsiz": toplam_belirsiz,
        "local_cozuldu": local_cozuldu,
        "cloud_kuyrugu": cloud_sayisi,
        "atlanan_belirsiz_grid": atlanan_grid,
    }


def _guvenli_is_available(client) -> bool:
    """client.is_available() çağrısını hataya karşı sarmala."""
    try:
        return bool(client.is_available())
    except Exception:
        return False


def _kabul_et(
    run_dir: Path,
    group: BlockGroup,
    tile: dict,
    cevap: dict,
    model_name: str,
    kullanilan_adlar: set[str],
) -> str:
    """Kabul edilen bir cevabı uygula: rename + rapor kaydı + change log.

    Dönen değer gerçek yeni addır (çakışmada _2/_3 ekli olabilir).
    """
    eski_ad = tile["name"]
    hedef_ad = build_new_name(eski_ad, cevap["label"])
    yeni_ad = safe_rename(group.tiles_dir, eski_ad, hedef_ad, kullanilan_adlar)

    conf = float(cevap.get("confidence", 0.0))
    tile["name"] = yeni_ad
    tile["status"] = "named"
    tile["semantic_tag"] = sanitize_label(cevap["label"])
    tile["phase3_source"] = f"local_{model_name}"
    tile["phase3_confidence"] = conf

    append_change_log(
        run_dir,
        {
            "zaman": now_iso(),
            "sheet_index": group.sheet_index,
            "block_id": group.block_id,
            "eski_isim": eski_ad,
            "yeni_isim": yeni_ad,
            "label": tile["semantic_tag"],
            "kaynak": f"local_{model_name}",
            "confidence": conf,
        },
    )
    return yeni_ad


def _rel_to_run(run_dir: Path, tiles_dir: Path) -> str:
    """tiles_dir'i run_dir'e göreli string olarak döndür (index'te saklamak için)."""
    try:
        return str(Path(tiles_dir).resolve().relative_to(Path(run_dir).resolve()))
    except ValueError:
        # Beklenmedik durum — güvenli varsayılan
        return "tiles"


def _build_cloud_queue(run_dir: Path, cozulemeyen: list[tuple[BlockGroup, dict]]) -> int:
    """Çözülemeyenler için manuel cloud kuyruğu klasörünü sıfırdan üret.

    Her çalıştırmada baştan yazılır (yalnızca hâlâ çözülmemiş kayıtlar girer →
    mükerrer girdi olmaz). GLOBAL benzersiz numaralar kullanılır.
    """
    queue_dir = run_dir / CLOUD_QUEUE_DIRNAME
    queue_dir.mkdir(parents=True, exist_ok=True)

    # Çözülemeyenleri (sheet_index, block_id) bazında grupla
    bloklar: dict[tuple[int, int], tuple[BlockGroup, list[dict]]] = {}
    for group, tile in cozulemeyen:
        key = (group.sheet_index, group.block_id)
        if key not in bloklar:
            bloklar[key] = (group, [])
        bloklar[key][1].append(tile)

    global_no = 1
    index: dict[str, dict] = {}  # numara(str) -> tile kimliği
    sorular_bloklari: list[str] = []

    for (sheet_index, block_id), (group, cloud_tiles) in sorted(bloklar.items()):
        cells: list[TileCell] = []
        blok_flagged: list[int] = []
        cloud_set = {id(t) for t in cloud_tiles}

        for tile in group.all_tiles:
            flagged = id(tile) in cloud_set
            cells.append(
                TileCell(
                    number=global_no,
                    path=group.tiles_dir / tile["name"],
                    row=tile.get("row", 0),
                    col=tile.get("col", 0),
                    flagged=flagged,
                )
            )
            if flagged:
                blok_flagged.append(global_no)
                index[str(global_no)] = {
                    "sheet_index": sheet_index,
                    "block_id": block_id,
                    "tile": tile["name"],
                    # run_dir'e GÖRELİ sakla: apply, klasör taşınsa/kopyalansa bile
                    # tile'ı daima doğru run_dir içinde bulur (yanlış klasör riski yok)
                    "tiles_rel": _rel_to_run(run_dir, group.tiles_dir),
                }
            global_no += 1

        # Çözülemeyenler kırmızı çerçeveli contact sheet
        sheet_img = build_contact_sheet(cells, highlight_flagged=True)
        png_ad = f"blok_s{sheet_index}_b{block_id}.png"
        sheet_img.save(queue_dir / png_ad)

        numaralar = ", ".join(f"#{n}" for n in blok_flagged)
        sorular_bloklari.append(
            f"### `{png_ad}`\n\n"
            f"Bu contact sheet görselinde numaralı tile'lar var. Şu numaralar için "
            f"ne olduklarını tahmin et (kısa, snake_case isim öner):\n"
            f"{numaralar}\n\n"
            f'Format: {{"tile_number": N, "label": "..."}}\n'
        )

    # kuyruk_index.json (makine-okunur eşleme — apply script için)
    atomic_write_json(queue_dir / QUEUE_INDEX_NAME, index)

    # sorular.md (insan-okunur, sohbete yapıştırılabilir)
    sorular_metni = (
        "# Faz 3 — Manuel Cloud Soruları\n\n"
        "Aşağıdaki her blok için ilgili contact sheet görselini "
        "Claude/ChatGPT sohbetine yükleyip soruyu yapıştır. Cevapları "
        f"`{ANSWER_TEMPLATE_NAME}` dosyasına işle.\n\n"
        + "\n".join(sorular_bloklari)
    )
    (queue_dir / QUESTIONS_NAME).write_text(sorular_metni, encoding="utf-8")

    # cevap_sablonu.json (kullanıcı boş label'ları dolduracak)
    sablon = [{"tile_number": int(no), "label": ""} for no in sorted(index, key=int)]
    atomic_write_json(queue_dir / ANSWER_TEMPLATE_NAME, sablon)

    return len(index)


def _ozet_bas(print_fn, run_dir, toplam, local_cozuldu, cloud_sayisi, atlanan_grid) -> None:
    """Konsola Faz 3 özetini bas."""
    print_fn("")
    print_fn("Faz 3 tamamlandı:")
    print_fn(f"  Toplam belirsiz: {toplam}")
    print_fn(f"  Local model ile çözüldü: {local_cozuldu}")
    print_fn(f"  Manuel cloud kuyruğuna gitti: {cloud_sayisi}")
    if atlanan_grid:
        print_fn(f"  Atlanan belirsiz_grid blok (Faz 3 dışı): {atlanan_grid}")
    if cloud_sayisi:
        queue_dir = Path(run_dir) / CLOUD_QUEUE_DIRNAME
        print_fn(f"  → {queue_dir / QUESTIONS_NAME} dosyasını")
        print_fn(f"    Claude/ChatGPT'ye yapıştır, cevabı {ANSWER_TEMPLATE_NAME}'a işle,")
        print_fn(f"    sonra: python apply_cloud_answers.py {run_dir} "
                 f"{queue_dir / ANSWER_TEMPLATE_NAME}")


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası."""
    parser = argparse.ArgumentParser(
        description="Faz 3 — belirsiz tile'ları yerel model + manuel cloud ile çöz",
    )
    parser.add_argument("run_dir", help="Faz 1-2 çıktı run klasörü (rapor.json + tiles/ içermeli)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (varsayılan: {DEFAULT_MODEL})")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Ollama host (varsayılan: {DEFAULT_HOST})")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        print(f"Hata: klasör bulunamadı: {run_dir}", file=sys.stderr)
        return 1

    client = OllamaClient(model=args.model, host=args.host)
    try:
        resolve_run(run_dir, client, args.model)
    except FileNotFoundError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
