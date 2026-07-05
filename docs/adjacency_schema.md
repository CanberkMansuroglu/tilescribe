# `adjacency.json` — Kanonik Komşuluk Şeması (Faz 4)

Bu dosya, Faz 4 (`extract_adjacency.py`) tarafından bir çıktı run klasörüne
yazılan `adjacency.json`'ın **tek referans** tanımıdır. İleride bir harita
üretici (cellular automata, kural-tabanlı yerleştirici, WFC, ...) veya bir
hedef-format exporter'ı (Unity RuleTile, mxgmn XML, ...) yazacak kişinin/LLM'in
tahmin yürütmesi gerekmesin diye alanlar, güven seviyeleri ve kanallar burada
açıklanır.

> **Kapsam:** Bu araç **veri çıkarıcı**dır, harita üretici değildir. Çıktı
> tamamen algoritma-bağımsızdır: hiçbir üretim algoritmasına özgü alan içermez.

---

## Üst düzey yapı

```json
{
  "schema_version": 1,
  "source_run": "Tilemap_Flat_20260705_054707",
  "generated_at": "2026-07-05T09:00:00+00:00",
  "calibration": { "threshold": 0.83, "calibrated": true, "sample_count": 48 },
  "stats": { "processed_blocks": 3, "skipped_animation_blocks": 5, "tile_count": 27, "rule_count": 144 },
  "tiles": [ ... ],
  "rules": [ ... ]
}
```

| Alan | Tip | Anlamı |
|------|-----|--------|
| `schema_version` | int | Şema sürümü (şu an `1`). |
| `source_run` | string | Kaynak run klasörünün adı (izlenebilirlik). |
| `generated_at` | string | ISO 8601 (UTC) üretim zamanı. |
| `calibration` | object | Kanal 3 eşiğinin kalibrasyon durumu (aşağıya bakın). |
| `stats` | object | Özet sayaçlar (bilgi amaçlı; tüketici için zorunlu değil). |
| `tiles` | array | İşlenen tüm tile'ların özellikleri (`id`'ye göre sıralı). |
| `rules` | array | Komşuluk kuralları (`(a, b, direction)`'a göre sıralı). |

---

## `calibration`

Kanal 3 (kenar imzası) eşiği **sabit kodlanmaz, kalibre edilir**.

| Alan | Tip | Anlamı |
|------|-----|--------|
| `threshold` | float | Kanal 3'te "komşu olabilir" demek için gereken min. kenar-benzerlik skoru. |
| `calibrated` | bool | Eşik kalıp verisiyle mi hesaplandı (`true`) yoksa varsayılan mı (`false`). |
| `sample_count` | int | Kalibrasyona giren doğru+yanlış çift sayısı. |
| `warning` | string? | Yalnız `calibrated=false` iken bulunur: "kalibre edilmemiş eşik" uyarısı. |

Kalibrasyon yöntemi: Kanal 1'in kesin-doğru (kalıbın izin verdiği) ve
kesin-yanlış (kalıbın yasakladığı) çiftlerinde Kanal 3 metriği çalıştırılır; iki
dağılımı ayıran eşik seçilir (güvenilirlik kapısındaki 0.8 kalibrasyonuyla aynı
mantık). Kalıp eşleşmesi yoksa muhafazakâr varsayılan (`0.83`) + uyarı kullanılır.

---

## `tiles[]`

Her tile yalnız komşuluk için değil, komşuluk-dışı generator kararları için de
(ör. "su tile'larını alçak bölgeye koy") gereken özellikleri taşır. Bu veriler
zaten hesaplandığından şemaya koymak bedavadır.

```json
{
  "id": "Tilemap_Flat_grass_top_left_corner",
  "file": "tiles/Tilemap_Flat_grass_top_left_corner.png",
  "size": [64, 64],
  "properties": {
    "mean_color": [92, 148, 62],
    "occupancy": 0.97,
    "edge_signatures": { "top": "a1b2c3", "right": "…", "bottom": "…", "left": "…" },
    "edge_variance":  { "top": 0.02, "right": 0.31, "bottom": 0.28, "left": 0.30 }
  }
}
```

| Alan | Tip | Anlamı |
|------|-----|--------|
| `id` | string | Tile kimliği (PNG dosya adının uzantısız hali). Kurallar bu id'yi referans eder. |
| `file` | string | Tile PNG'sinin run klasörüne göreli yolu. |
| `size` | [int, int] | `[genişlik, yükseklik]` piksel. |
| `properties.mean_color` | [int,int,int] | İçerik (alpha>0) piksellerinin ortalama RGB'si. |
| `properties.occupancy` | float | İçerik piksel oranı (0-1). |
| `properties.edge_signatures` | object | 4 kenarın kısa imza hash'i (kaba görsel eşitlik ipucu; karar metriği değil). |
| `properties.edge_variance` | object | 4 kenarın renk varyansı (0-1). ~0 = tek renge yakın kenar. |

`edge_variance` düşükse (tek renk), o kenardan üretilen kural "simetrik kenar
tuzağı" adayıdır (bkz. Kanal 3c) ve kuralda `low_variance_edge: true` işaretlenir.

---

## `rules[]`

```json
{
  "a": "Tilemap_Flat_grass_top_left_corner",
  "b": "Tilemap_Flat_grass_top_edge",
  "direction": "right",
  "confidence": 0.95,
  "source": "pattern",
  "low_variance_edge": false
}
```

| Alan | Tip | Anlamı |
|------|-----|--------|
| `a` | string | Referans tile id. |
| `b` | string | `a`'nın verilen yönündeki komşu tile id. |
| `direction` | string | `right` / `left` / `down` / `up` (aşağıya bakın). |
| `confidence` | float | Kuralın güveni (0-1; kaynağa göre — aşağıdaki tablo). |
| `source` | string | Kuralı üreten kanal: `pattern` / `example` / `edge`. |
| `low_variance_edge` | bool | Kural düşük-varyanslı (tek renge yakın) bir kenardan mı üretildi. |

### Yön (`direction`) konvansiyonu

Bu şema **4 yönü de açıkça yazar** (tüketicinin ters yönü türetmesi gerekmez):

- `right`: `b`, `a`'nın **sağında** durabilir (`a`'nın sağ kenarı `b`'nin sol kenarına değer).
- `down`: `b`, `a`'nın **altında** durabilir (`a`'nın alt kenarı `b`'nin üst kenarına değer).
- `left`, `up`: yukarıdakilerin ters kayıtları. **Değişmez (invariant):**
  her `A →right→ B` için `B →left→ A`, her `A →down→ B` için `B →up→ A` bulunur.

`right`/`down` kanonik; `left`/`up` bunlardan simetriyle türetilir. Bu tutarlılık
her koşuda assert ile doğrulanır (`schema_version` doğrulaması da içerir).

### Güven seviyeleri (kaynağa göre)

| `source` | Kanal | Güven | Açıklama |
|----------|-------|-------|----------|
| `pattern` | 1 | 0.95 | Kalıp komşuluğu TANIMLAR (9-tile kenar tablosu; 16-Wang bitmask). Kesin. |
| `example` | 2 | 0.90 | Örnek haritada FİİLEN yan yana gözlemlendi (tahmin değil, gözlem). |
| `edge` | 3 | 0.70 | Toleranslı kenar imzası benzerliği (piksel kanıtı). |
| `edge` (low-var) | 3c | 0.50 | Düşük-varyanslı kenardan üretildi → `low_variance_edge: true`, cezalı güven. |

---

## Üç kanıt kanalı ve öncelik

Aynı çift hakkında birden fazla kanal konuşursa **öncelik: pattern > example >
edge**. Yüksek öncelikli kanalın kararı `rules`'a girer.

1. **Kanal 1 — kalıptan tanımsal türetme (0.95).** Kalıp eşleşen bloklarda son
   sözdür. 9-tile için içsel kenar tipi tablosu (iç/sınır) ile; 16-Wang için tile
   adındaki 4-bit maskeden (temas eden kenar bitleri uyuşuyor mu) hesaplanır.
   *Not:* 47-blob etiketleri (`blob_N`) kardinal kenar bilgisi taşımadığından
   Kanal 1 bu tile'lar için karar vermez — Kanal 3'e bırakılır.
2. **Kanal 2 — örnek haritadan gözlem (0.90).** Yalnız `--example` verilirse.
   Örnek harita bloğun tile boyutuyla ızgaralanır, hücreler tile'larla eşleştirilir
   (önce tam piksel-hash, sonra toleranslı), fiilen yan yana çiftler kaydedilir.
3. **Kanal 3 — toleranslı kenar imzası (0.70 / cezalı 0.50).** Kalıpsız/örneksiz
   tile'lar için. Her kenardan piksel şeridi alınır; temas eden kenarların RGB
   benzerliği kalibre edilmiş eşikle karşılaştırılır. Tam eşitlik YASAK (kontur/
   dithering toleransı). Düşük-varyanslı kenarlarda güven cezası + işaret.

### `celiski_log.json` (çelişki logu)

Düşük öncelikli bir kanal, yüksek öncelikli kanalın kararına **aykırı** sonuç
verirse (ör. kalıp "yasak" der ama kenar skoru "izin" der) bu çift ayrı bir
`celiski_log.json` dosyasına yazılır. Bu, Faz 2 isimlendirme hatalarını veya
kalibrasyon sorunlarını yakalayan bedava bir kalite kontroldür — sessizce
yutulmaz. `adjacency.json`'daki `rules` her zaman yüksek öncelikli kararı yansıtır.
