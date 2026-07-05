# tilescribe

Unity projelerinde kullanılan **sprite sheet** ve **tileset** görsellerini analiz
edip içindeki her sprite'ı otomatik olarak tespit eden, dilimleyen ve anlamlı
isimlerle yeniden adlandıran bir Python CLI aracı.

Binlerce tile'ı elle ayırıp isimlendirmek saatler alır. Bu işin büyük kısmı
aslında **deterministik** bir problemdir — yani AI'ya hiç gerek kalmadan kural
motoruyla çözülebilir. Bu araç tam olarak bunu yapar: "önce ucuz ve kesin
yöntem, sonra pahalı ve belirsiz yöntem" mantığıyla çalışır.

> Bu depo, daha büyük bir pipeline'ın **Faz 1 (dilimleme)**,
> **Faz 2 (kalıp tanıma + sınıflandırma)** ve **Faz 3 (belirsizleri vision
> model + manuel cloud ile çözme)** kısımlarını içerir. Faz 4+ (WFC adjacency,
> Unity import) için kod içinde hazır hook'lar bırakılmıştır.

---

## Ne yapar?

Bir sprite sheet verildiğinde sırayla şunları yapar:

1. **Metadata kontrolü** — Görselin yanında bir `.json` (Aseprite/TexturePacker),
   `.xml`/`.tpsheet` veya Unity `.meta` dosyası varsa, koordinatları doğrudan
   oradan okur (en yüksek güven).
2. **Bağımsız blok ayırma** — Aynı PNG içindeki bağımsız görsel grupları
   (örn. yeşil tileset + sarı tileset + tekil objeler) birbirinden ayırır.
   Arka plan hem tam şeffaflık hem de düz opak renk (ör. siyah zemin) olabilir.
3. **Grid tespiti** — Her blok için doğru tile boyutunu (8–64 px) kanıta dayalı
   tespit eder: gutter/padding kanıtı + komşu hücre renk kopukluğu. Pixel-art'ta
   1 piksel kayma tüm grid'i bozacağı için bu adım hassastır.
4. **Sınıflandırma** — Her bloğun tileset mi yoksa animasyon şeridi mi olduğuna
   karar verir (ikisi tamamen farklı isimlendirilir).
5. **İsimlendirme**
   - **Tileset** → bilinen kalıp kütüphanesiyle eşleşirse semantik isim
     (`grass_top_left_corner.png`, `grass_center_fill.png` ...).
   - **Animasyon** → sıralı isim (`run_0.png`, `run_1.png` ...).
   - Eşleşme yoksa → dürüstçe "bilmiyorum" olarak işaretlenir ve Faz 3 kuyruğuna
     eklenir (nötr koordinat ismiyle: `sheet_r2_c3.png`).
6. **Rapor** — Her tile için güven skoru (0–1) ile birlikte `rapor.json` ve
   insan-okunur `rapor.md` üretir.

---

## Kurulum

Python 3.10+ gerekir. Faz 1-2 için `Pillow`, `numpy`, `scipy`; Faz 3 için ek
olarak `requests` (Ollama HTTP API) yeterlidir — ağır ML kütüphanesi yoktur.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Kullanım

Girdi dosyalarını `assets/input/` altına koyun; çıktı otomatik olarak
`assets/output/` altında açılır.

```bash
# Tek bir sprite sheet (assets/input/Tilemap_Flat.png)
python analyze.py Tilemap_Flat.png

# Uzantısız dosya adı da olur
python analyze.py Tilemap_Flat

# Bir klasördeki tüm görseller (alt klasörler dahil)
python analyze.py "Tiny Swords (Update 010)"
```

- **Girdi:** `assets/input/` altındaki dosya veya klasör adı (tam yol gerekmez).
  Desteklenen uzantılar: `.png`, `.webp`, `.gif`, `.bmp`.
- **Çıktı:** her koşu için `assets/output/<isim>_YYYYMMDD_HHMMSS/` klasörü.
  Klasör girdisinde alt klasör yapısı çıktıda korunur.

### Çıktı klasör yapısı

Tile PNG'leri girdi yoluna göre alt klasörlerde; **rapor yalnızca çıktı kökünde**
(`rapor.json` + `rapor.md`) — her sheet klasöründe ayrı rapor yok.

```
assets/output/
  Tilemap_Flat_20260705_052310/       # tek dosya koşusu
    rapor.json
    rapor.md
    tiles/
      Tilemap_Flat_top_left_corner.png
      ...
  Tiny Swords (Update 010)_20260705_060000/   # klasör koşusu
    rapor.json
    rapor.md
    Resources/
      Trees/
        Tree/
          tiles/
            Tree_....png
```

### Sonuçların üzerine yazılmaz (izlenebilirlik)

Her koşu tarih-saat ekiyle ayrı bir klasöre yazılır; önceki sonuçların
**üzerine yazılmaz**:

```
assets/output/
  Tilemap_Flat_20260705_043920/      # ilk koşu
  Tilemap_Flat_20260705_052310/      # ikinci koşu
```

Böylece "nereden nereye geldik" karşılaştırmasını kolayca yapabilirsiniz. Her
raporda `source_file` (girdi) ve `output_dir` (çıktı) alanları da bulunur.

---

## Rapordaki güven skorları

| Durum | Güven | Anlamı |
|-------|-------|--------|
| Metadata'dan geldi | 1.0 | Kesin koordinat |
| Bilinen kalıba tam eşleşti | 0.9 | `top_left_corner` gibi semantik isim |
| Grid bulundu, kalıp bilinmiyor | ~0.5 | `bilinmeyen_kalip`, Faz 3'e devredildi |
| Grid/tip belirsiz | ~0.2 | `belirsiz`, Faz 3'e devredildi |

---

## Proje yapısı

```
tilescribe/
├── analyze.py           # CLI giriş noktası, pipeline orkestrasyonu
├── metadata_reader.py   # Faz 1.1 — JSON/XML/Unity .meta okuma
├── block_splitter.py    # Faz 1.2 — bağımsız blok ayırma (connected component)
├── grid_detector.py     # Faz 1.3 — kanıta dayalı grid tespiti + dilimleme
├── pattern_library.py   # Faz 2.2b — bilinen tileset kalıpları (9/16/47 tile)
├── classifier.py        # Faz 2 — tip tespiti, isimlendirme, Faz 3 hook (dolu)
├── image_utils.py       # Ortak: içerik/arka-plan maskesi, min 8x8 kuralı
├── phase3_io.py         # Faz 3 — atomik yazma, güvenli rename, idempotency
├── ollama_client.py     # Faz 3 — Ollama HTTP istemcisi + JSON ayrıştırma
├── contact_sheet.py     # Faz 3 — numaralı contact sheet üretimi
├── resolve_uncertain.py # Faz 3 — ana CLI (yerel model + cloud kuyruğu)
├── apply_cloud_answers.py # Faz 3 — manuel cevapları geri besleme
├── requirements.txt
├── tests/
│   └── test_pipeline.py # 5 sentetik senaryo
└── assets/
    ├── input/           # kaynak sprite sheet'ler
    └── output/          # analiz sonuçları
```

---

## Bilinen kalıp kütüphanesi

`pattern_library.py` içinde sabit veri yapısı olarak tanımlıdır ve kolayca
genişletilebilir:

- **9-tile** (3×3): 4 köşe + 4 kenar + 1 orta — en yaygın basit durum
- **16-tile** Wang/blob (4×4)
- **47-tile** blob (7×7, RPG Maker tarzı)

---

## Test

```bash
python tests/test_pipeline.py
```

Sentetik görsellerle 5 senaryoyu doğrular:

1. 3×3 (9 tile) basit blob — net eşleşme, yüksek güven
2. 16×16 tile + 1px padding — grid kayması olmamalı
3. Aynı PNG'de iki bağımsız blok — karıştırılmadan ayrı işlenmeli
4. Yatay animasyon şeridi — sıralı isimlendirme, kalıba zorlanmamalı
5. Bilinmeyen 5×7 grid — zorla kalıba uydurulmamalı, düşük güvenle işaretlenmeli

---

## Faz 3 — Belirsizleri çözme (vision model + manuel cloud)

Faz 1-2'nin `rapor.json`'unda düşük güvenle (`confidence < 0.6`) işaretlenmiş
tile'lar, ayrı ve **opsiyonel** bir CLI aracıyla çözülür. Faz 1-2 akışı
bağımsız çalışmaya devam eder; Faz 3 mevcut bir çıktı klasörünün üzerine
rafine edici bir adım olarak eklenir.

Mantık iki kademelidir:

1. **Yerel model** — aynı bloktaki belirsizler tek bir numaralı **contact
   sheet** görselinde birleştirilir ve tek promptta yerel bir Ollama
   vision-language modeline (varsayılan `qwen2.5vl:7b`) sorulur. Model yeterli
   güvenle (`>= 0.6`) isim verirse tile yeniden adlandırılır.
2. **Manuel cloud kuyruğu** — model emin olamazsa (düşük güven / "bilmiyorum" /
   bozuk çıktı) tile zorla isimlendirilmez; `faz3_cloud_kuyrugu/` altında
   Claude/ChatGPT'ye yapıştırılabilir hazır bir soru metni + cevap şablonu
   üretilir. İnsan cevabı geri beslenir.

### Kurulum (Faz 3 ek gereksinimi)

Yeni tek bağımlılık `requests` (zaten `requirements.txt`'te). Yerel model için
[Ollama](https://ollama.com) kurulu ve ayakta olmalı:

```bash
ollama serve
ollama pull qwen2.5vl:7b
```

Ollama kurulu değilse Faz 3 sessizce çökmez — nazikçe uyarır ve tüm
belirsizleri doğrudan manuel cloud kuyruğuna alır.

### Kullanım

```bash
# 1) Belirsizleri çöz (yerel model + cloud kuyruğu hazırlama)
python resolve_uncertain.py assets/output/Tilemap_Flat_20260705_052310/

# Farklı/daha hafif model ile
python resolve_uncertain.py <run> --model gemma3:4b

# 2) sorular.md'yi Claude/ChatGPT'ye yapıştır, cevap_sablonu.json'ı doldur, sonra:
python apply_cloud_answers.py <run> <run>/faz3_cloud_kuyrugu/cevap_sablonu.json
```

Her değişiklik (eski isim → yeni isim, kaynak, zaman) `faz3_degisiklik_log.json`
içinde izlenir. `rapor.json` ve log **atomik** yazılır (yarım/bozuk dosya
oluşmaz); isim çakışmasında dosyalar `_2/_3` ekiyle korunur, asla üzerine
yazılmaz; araç **idempotent**tir (aynı klasörde tekrar çalıştırmak zaten
çözülmüş kayıtları atlar).

### Faz 3 dosyaları

```
phase3_io.py          # atomik yazma, güvenli rename, idempotency, rapor formatı
ollama_client.py      # Ollama HTTP API istemcisi + JSON çıktı ayrıştırma
contact_sheet.py      # numaralı contact sheet üretimi (Pillow)
resolve_uncertain.py  # Faz 3 ana CLI (yerel model + cloud kuyruğu)
apply_cloud_answers.py# manuel cevapları geri besleme
```

`classifier.classify_tile()` hook'u da dolduruldu: `context` içinde bir
`ollama_client` verilirse tek-tile sınıflandırma yapar; verilmezse (analyze.py'nin
kullandığı yol) eski nötr davranış aynen korunur.

---

## Sınırlar (bilinçli kapsam dışı)

Faz 1-2: okur, dilimler, kesin kurallarla isimlendirir, gerisini dürüstçe
"bilmiyorum" der. Faz 3: belirsizleri yerel model + manuel cloud ile çözer.
Henüz **yapılmayanlar**:

- Otomatik cloud API çağrısı (Anthropic/OpenAI) — cloud adımı manuel
- Unity'ye import, MCP tool çağrısı
- WFC adjacency / komşuluk çıkarımı (Faz 4-5)
```

