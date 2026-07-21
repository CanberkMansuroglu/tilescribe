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
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from tilescribe.config import (
    PHASE3_MAX_TILES_PER_CALL,
    PHASE3_NUM_CTX,
    PHASE3_STREAM,
    PHASE3_THINK,
)
from tilescribe.refine.contact_sheet import TileCell, build_contact_sheet
from tilescribe.naming import build_new_name, sanitize_label
from tilescribe.refine.ollama import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    OllamaClient,
    OllamaUnavailableError,
    parse_label_json,
)
from tilescribe.refine.io import (
    append_change_log,
    append_model_log,
    atomic_write_json,
    is_uncertain_tile,
    iter_sheets,
    load_report,
    MODEL_LOG_NAME,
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


# --- İsimlendirme (sanitize_label / build_new_name naming.py'de) ---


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


def _kisa_isimler(isimler: list[str], limit: int = 6) -> str:
    """Tile adlarını okunur biçimde kısalt (çok uzunsa '+N tane' ekle)."""
    if len(isimler) <= limit:
        return ", ".join(isimler)
    return ", ".join(isimler[:limit]) + f", +{len(isimler) - limit} tane"


def _generate_with_progress(
    client,
    prompt: str,
    images_b64: list[str],
    print_fn,
) -> tuple[str, float, str]:
    """Modeli çağır; beklerken/akarken canlı geri bildirim bas.

    İnteraktif konsolda (print_fn builtin print) ve client stream destekliyorsa
    (PHASE3_STREAM açık) yanıt CANLI akıtılır: önce "bekleniyor" saniye sayacı,
    ilk token gelince modelin düşünme (💭) ve cevap (📝) metni parça parça basılır.
    Aksi halde (MCP/test/stream kapalı) tek parça beklenir ve süre yazılır.

    Döner: (ham_yanit, gecen_saniye, thinking_metni)
    """
    interaktif = print_fn is print
    stream_var = (
        interaktif and PHASE3_STREAM and hasattr(client, "generate_stream")
    )

    if stream_var:
        return _generate_streaming(client, prompt, images_b64)

    # --- Akışsız yol: arka planda çağır, (interaktifse) saniye sayacı göster ---
    sonuc: dict = {}

    def worker() -> None:
        try:
            sonuc["text"] = client.generate(prompt, images_b64)
        except BaseException as exc:  # noqa: BLE001 - ana iş parçacığında yeniden fırlatılır
            sonuc["error"] = exc

    t = threading.Thread(target=worker, daemon=True)
    baslangic = time.monotonic()
    t.start()

    if interaktif:
        while t.is_alive():
            gecen = time.monotonic() - baslangic
            print(f"\r      \u23f3 bekleniyor... {gecen:5.1f} sn", end="", flush=True)
            t.join(timeout=0.5)
        gecen = time.monotonic() - baslangic
        print(f"\r      \u2713 yanıt geldi: {gecen:5.1f} sn{' ' * 12}")
    else:
        t.join()
        gecen = time.monotonic() - baslangic
        print_fn(f"      yanıt geldi: {gecen:.1f} sn")

    if "error" in sonuc:
        raise sonuc["error"]
    return sonuc.get("text", ""), gecen, ""


def _generate_streaming(client, prompt: str, images_b64: list[str]) -> tuple[str, float, str]:
    """Canlı stream: 'bekleniyor' sayacı → token geldikçe 💭 düşünme / 📝 cevap.

    Stream arka plan iş parçacığında okunur; ana thread ilk token'a kadar saniye
    sayar, sonra gelen parçaları anında ekrana basar. Döner: (yanit, sure, thinking).
    """
    import queue

    kuyruk: "queue.Queue" = queue.Queue()
    tut: dict = {}

    def on_delta(kind: str, text: str) -> None:
        kuyruk.put((kind, text))

    def worker() -> None:
        try:
            yanit, dusunce = client.generate_stream(prompt, images_b64, on_delta=on_delta)
            tut["yanit"] = yanit
            tut["thinking"] = dusunce
        except BaseException as exc:  # noqa: BLE001 - ana thread'de yeniden fırlatılır
            tut["error"] = exc
        finally:
            kuyruk.put(None)  # bitiş işareti

    t = threading.Thread(target=worker, daemon=True)
    baslangic = time.monotonic()
    t.start()

    basladi = False
    son_kind = None
    while True:
        try:
            item = kuyruk.get(timeout=0.25)
        except queue.Empty:
            if not basladi:
                gecen = time.monotonic() - baslangic
                print(f"\r      \u23f3 bekleniyor... {gecen:5.1f} sn", end="", flush=True)
            continue

        if item is None:
            break

        kind, text = item
        if not basladi:
            # 'bekleniyor' satırını temizle
            print("\r" + " " * 40 + "\r", end="", flush=True)
            basladi = True
        if kind != son_kind:
            baslik = "\n      \U0001f4ad düşünüyor: " if kind == "thinking" else "\n      \U0001f4dd cevap: "
            print(baslik, end="", flush=True)
            son_kind = kind
        print(text, end="", flush=True)

    t.join()
    gecen = time.monotonic() - baslangic
    print(f"\n      \u2713 tamamlandı: {gecen:5.1f} sn")

    if "error" in tut:
        raise tut["error"]
    return tut.get("yanit", ""), gecen, tut.get("thinking", "")


def _build_prompt(flagged_numbers: list[int], strict: bool = False) -> str:
    """Local modele gönderilecek prompt — sadece belirsiz numaraları iste.

    Prompt bilinçli olarak GÖRSELE bağlar (model "resmi göremiyorum" halüsinasyonuna
    düşmesin), tek bir somut örnekle KATEGORİ önyargısı (ör. hep 'grass') yaratmaz,
    ve KISA cevap + istenen HER numara için tam bir kayıt ister (uzun uzun düşünüp
    döngüye girmesin).
    """
    numaralar = ", ".join(f"#{n}" for n in flagged_numbers)
    satirlar = [
        "Sana bir contact sheet GÖRSELİ verildi: numaralı bir tile (karo) ızgarası.",
        "GÖRSELE BAK. Her karonun sol-üst köşesinde #N biçiminde bir numara yazıyor; "
        "kırmızı kutulu numaralar senin etiketleyeceklerin.",
        f"Yalnızca şu numaralı karolara, GÖRDÜĞÜN içeriğe göre kısa snake_case bir isim ver: {numaralar}",
        "Numarasız/sorulmayan karolar sadece komşuluk bağlamıdır; onları ETİKETLEME.",
        "Uzun uzun düşünme; her karoya doğrudan bak ve tek bir isim ver. "
        "İstenen HER numara için tam olarak bir kayıt döndür.",
        "İsim gördüğün nesneyi betimlesin (ör. içeriğe göre kısa bir ad). "
        "Gerçekten seçemiyorsan o karonun label'ını \"bilmiyorum\" yap, confidence'ı düşük ver.",
        "Yanıt olarak SADECE şu şemada bir JSON dizisi döndür, başka HİÇBİR metin ekleme:",
        '[{"tile_number": <numara>, "label": "<kisa_snake_case_ad>", "confidence": <0.0-1.0>}]',
    ]
    if strict:
        satirlar.insert(
            0,
            "ÖNEMLİ: Cevabın SADECE geçerli bir JSON dizisi olsun; markdown, açıklama veya kod bloğu YOK.",
        )
    return "\n".join(satirlar)


def _classify_block_with_model(
    group: BlockGroup,
    client,
    print_fn,
    max_per_call: int = PHASE3_MAX_TILES_PER_CALL,
    log_fn=None,
) -> dict[int, dict]:
    """Bloğun belirsizlerini modele sor; {id(tile): cevap} döndür.

    Belirsiz sayısı `max_per_call`'ı aşarsa, tek dev contact sheet yerine
    belirsizler parçalara bölünüp her parça AYRI çağrılır. Böylece model her
    seferinde küçük, geçerli bir JSON üretir (çıktı kesilmesi/bozulması azalır)
    ve çağrılar hızlanır. Parça başına bir parça bozulsa bile yalnız o parça
    çözümsüz kalır — koca blok değil.

    Eşleme güvenliği: cevap, contact sheet'teki blok-içi numaradan tile'a, oradan
    da `id(tile)` anahtarına çevrilir (numaralar parçalar arasında tekrarlanabilir;
    id benzersizdir).
    """
    max_per_call = max(1, int(max_per_call))
    flagged = group.uncertain
    single_call = len(flagged) <= max_per_call

    if single_call:
        # Tek çağrı: tüm blok bağlam olarak gönderilir (komşuluk ipucu korunur),
        # yalnız belirsizler etiketlenmek üzere işaretlenir.
        chunks: list[list[dict]] = [list(flagged)]
    else:
        chunks = [
            list(flagged[i : i + max_per_call])
            for i in range(0, len(flagged), max_per_call)
        ]

    answers_by_id: dict[int, dict] = {}
    for chunk_index, chunk in enumerate(chunks):
        # Tek çağrıda bağlam = tüm blok; parçalı modda görseli küçük tutmak için
        # bağlam = yalnız parçanın kendi tile'ları (kompakt, kareye yakın yerleşim).
        context_tiles = group.all_tiles if single_call else chunk
        cevaplar = _ask_model_for_chunk(
            group, context_tiles, chunk, single_call, client, print_fn,
            log_fn=log_fn,
            chunk_label=f"{chunk_index + 1}/{len(chunks)}",
        )
        if cevaplar is None:
            if len(chunks) > 1:
                print_fn(
                    f"    ! Blok {group.block_id} parça {chunk_index + 1}/{len(chunks)}: "
                    f"model çıktısı bozuk → bu parça cloud kuyruğuna"
                )
            else:
                print_fn(
                    f"    ! Blok {group.block_id}: model çıktısı 2. denemede de bozuk "
                    f"→ cloud kuyruğuna"
                )
            continue
        answers_by_id.update(cevaplar)

    return answers_by_id


def _ask_model_for_chunk(
    group: BlockGroup,
    context_tiles: list[dict],
    targets: list[dict],
    keep_layout: bool,
    client,
    print_fn,
    log_fn=None,
    chunk_label: str = "1/1",
) -> dict[int, dict] | None:
    """Tek bir contact sheet çağrısı: {id(tile): cevap} döndür (parse olmazsa None).

    context_tiles: sheet'e girecek tüm tile'lar (bağlam dahil).
    targets:       yalnızca etiketlenmesi istenen (belirsiz) tile'lar.
    keep_layout:   True ise tile'ların gerçek row/col'u korunur (bağlam anlamlı);
                   False ise kompakt kareye-yakın yeni bir yerleşim kullanılır
                   (parçalı modda görseli küçük tutar).
    """
    target_ids = {id(t) for t in targets}

    if keep_layout:
        layout = [(t.get("row", 0), t.get("col", 0)) for t in context_tiles]
    else:
        ncols = max(1, math.ceil(math.sqrt(len(context_tiles))))
        layout = [(idx // ncols, idx % ncols) for idx in range(len(context_tiles))]

    numara_map: dict[int, dict] = {}
    cells: list[TileCell] = []
    for i, tile in enumerate(context_tiles, start=1):
        r, c = layout[i - 1]
        cells.append(
            TileCell(
                number=i,
                path=group.tiles_dir / tile["name"],
                row=r,
                col=c,
                flagged=id(tile) in target_ids,
            )
        )
        numara_map[i] = tile

    flagged_numbers = [c.number for c in cells if c.flagged]
    # İncelenebilirlik için: hangi numara hangi tile dosyasına denk geliyor
    sorulan = {n: numara_map[n]["name"] for n in flagged_numbers}
    sheet_img = build_contact_sheet(cells, highlight_flagged=False)
    img_b64 = _encode_pil(sheet_img)

    for deneme, strict in enumerate((False, True)):
        prompt = _build_prompt(flagged_numbers, strict=strict)

        # Ne gönderildiğini bas: blok/parça, kaç tile ve isimleri (kısaltılmış)
        deneme_etiket = " (sıkı tekrar)" if strict else ""
        print_fn(
            f"    → Blok {group.block_id} parça {chunk_label}{deneme_etiket}: "
            f"{len(sorulan)} tile soruluyor → {_kisa_isimler(list(sorulan.values()))}"
        )

        ham, gecen, thinking = _generate_with_progress(client, prompt, [img_b64], print_fn)
        cevaplar = parse_label_json(ham)

        # Ham yanıtı (+ varsa thinking) incelenebilir loga yaz (her deneme ayrı kayıt)
        if log_fn is not None:
            log_fn(
                {
                    "zaman": now_iso(),
                    "block_id": group.block_id,
                    "sheet_index": group.sheet_index,
                    "parca": chunk_label,
                    "deneme": deneme + 1,
                    "strict": strict,
                    "sure_sn": round(gecen, 2),
                    "sorulan": {str(k): v for k, v in sorulan.items()},
                    "thinking": thinking or None,
                    "ham_yanit": ham,
                    "parse_ok": cevaplar is not None,
                    "cevaplar": cevaplar,
                }
            )

        if cevaplar is not None:
            sonuc: dict[int, dict] = {}
            for c in cevaplar:
                no = c.get("tile_number")
                if isinstance(no, (int, float)):
                    tile = numara_map.get(int(no))
                    if tile is not None:
                        sonuc[id(tile)] = c
            print_fn(f"      ↳ {len(sonuc)}/{len(sorulan)} tile için cevap ayrıştırıldı")
            return sonuc

        if deneme == 0:
            print_fn("    ! JSON parse edilemedi, daha sıkı promptla tekrar deneniyor")
        else:
            # İkinci denemede de bozuksa ham yanıtı konsola da bas (kısaltarak)
            ozet = (ham or "").strip().replace("\n", " ")
            if len(ozet) > 300:
                ozet = ozet[:300] + "…"
            print_fn(f"    ! Ham model yanıtı (parse edilemedi): {ozet or '<boş>'}")

    return None


# --- Ana akış ---


def resolve_run(
    run_dir: Path,
    client,
    model_name: str,
    print_fn=print,
    max_per_call: int = PHASE3_MAX_TILES_PER_CALL,
) -> dict:
    """Faz 3 çekirdek akışı — test edilebilir (client enjekte edilir).

    max_per_call: tek VLM çağrısında sorulacak en fazla belirsiz tile (bkz.
    PHASE3_MAX_TILES_PER_CALL). 1 → tek-tek mod (debug).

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

    # Yerel modelin HAM yanıtları incelenebilir bir loga yazılır (faz3_model_log.jsonl)
    def log_fn(entry: dict) -> None:
        append_model_log(run_dir, entry)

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
            cevaplar = _classify_block_with_model(
                group, client, print_fn, max_per_call=max_per_call, log_fn=log_fn
            )
        except OllamaUnavailableError as exc:
            # Çalışma ortasında bağlantı koptu — kalanları cloud'a al, çökme yok
            print_fn(f"    ! Ollama bağlantısı koptu: {exc}")
            print_fn("    Kalan belirsizler manuel cloud kuyruğuna alınıyor.")
            ollama_var = False
            cozulemeyen.extend((group, t) for t in group.uncertain)
            continue

        # Cevaplar tile kimliğine (id) göre eşlenir — parça numaraları çakışsa bile güvenli
        for tile in group.uncertain:
            cevap = cevaplar.get(id(tile))
            label = (cevap or {}).get("label", "")
            conf = float((cevap or {}).get("confidence", 0.0))

            if cevap and _is_accepted(label, conf):
                yeni_ad = _kabul_et(
                    run_dir, group, tile, cevap, model_name, kullanilan_adlar
                )
                print_fn(f"    \u2713 {tile['name']} → {yeni_ad}  (güven {conf:.2f})")
                local_cozuldu += 1
            else:
                # Neden kabul edilmedi? (cevap yok / düşük güven / 'bilmiyorum')
                if not cevap:
                    neden = "model bu tile'a cevap vermedi"
                elif conf < UNCERTAIN_THRESHOLD:
                    neden = f"güven düşük ({conf:.2f} < {UNCERTAIN_THRESHOLD})"
                else:
                    neden = f"kabul edilmeyen etiket ('{sanitize_label(label) or label}')"
                print_fn(f"    \u2717 {tile['name']} → cloud kuyruğuna ({neden})")
                cozulemeyen.append((group, tile))

    # Çözülemeyenler için manuel cloud kuyruğu hazırla
    cloud_sayisi = 0
    if cozulemeyen:
        cloud_sayisi = _build_cloud_queue(run_dir, cozulemeyen)

    # Güncellenmiş raporu atomik yaz
    save_report(run_dir, data)

    _ozet_bas(print_fn, run_dir, toplam_belirsiz, local_cozuldu, cloud_sayisi, atlanan_grid)
    model_log = run_dir / MODEL_LOG_NAME
    if model_log.exists():
        print_fn(f"  Yerel model ham yanıt logu: {model_log}")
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


def auto_resolve_if_available(
    run_dir: Path,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    print_fn=print,
    max_per_call: int = PHASE3_MAX_TILES_PER_CALL,
    num_ctx: int = PHASE3_NUM_CTX,
    think: bool = PHASE3_THINK,
) -> dict | None:
    """analyze sonrası otomatik Faz 3: Ollama erişilebilirse belirsizleri çöz.

    Davranış (kullanıcı kuralı): "belirsizler varsa VE Ollama'ya erişilebiliyorsa
    sor; erişemiyorsa sorma".

    - Ollama erişilebilir → `resolve_run` çağrılır (yerel model + çözülemeyenler
      için cloud kuyruğu). Özet sözlüğü döner.
    - Ollama erişilemez → HİÇBİR ŞEY yapılmaz (cloud kuyruğu bile üretilmez),
      nazik bir not basılır ve None döner. Belirsizler rapor.json'da olduğu gibi
      kalır; kullanıcı istediğinde `resolve_uncertain.py` ile sonradan çözebilir.
    """
    run_dir = Path(run_dir)
    client = OllamaClient(model=model, host=host, num_ctx=num_ctx, think=think)
    if not _guvenli_is_available(client):
        print_fn(
            f"Ollama erişilemiyor ({host}) — belirsizler VLM'e sorulmadan bırakıldı. "
            f"Sonra çözmek için: python resolve_uncertain.py <run>"
        )
        return None

    print_fn(f"Ollama erişilebilir → belirsizler {model} ile çözülüyor...")
    return resolve_run(
        run_dir, client, model, print_fn=print_fn, max_per_call=max_per_call
    )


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
    parser.add_argument(
        "--max-tiles-per-call",
        type=int,
        default=PHASE3_MAX_TILES_PER_CALL,
        help=(
            "Tek VLM çağrısında sorulacak en fazla belirsiz tile "
            f"(varsayılan: {PHASE3_MAX_TILES_PER_CALL}). 1 → tek-tek (debug)."
        ),
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=PHASE3_NUM_CTX,
        help=(
            "VLM context penceresi (num_ctx). Ollama'nın 4096 varsayılanı contact "
            f"sheet + JSON için düşük kalır (varsayılan: {PHASE3_NUM_CTX})."
        ),
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Modelin 'düşünme' (thinking) çıktısını iste ve stream'de göster "
             "(varsayılan KAPALI; yavaşlatır, sadece hata ayıklama için).",
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        print(f"Hata: klasör bulunamadı: {run_dir}", file=sys.stderr)
        return 1

    client = OllamaClient(
        model=args.model, host=args.host, num_ctx=args.num_ctx, think=args.think
    )
    try:
        resolve_run(run_dir, client, args.model, max_per_call=args.max_tiles_per_call)
    except FileNotFoundError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
