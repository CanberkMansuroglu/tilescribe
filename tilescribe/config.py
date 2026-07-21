"""Merkezî kalibrasyon sabitleri — tüm eşikler tek yerde.

Bu değerler gerçek veriyle kalibre edildi; dağınık modüllerde "sihirli sayı"
olarak durmak yerine burada toplandılar ki bütünsel yeniden kalibrasyon
mümkün olsun. Her sabitin yanındaki yorum "neden bu değer" bilgisini taşır.

Modüller bu değerleri buradan import eder; başka yerde yeniden tanımlanmaz.
"""

from __future__ import annotations

# --- Boyut kuralları --------------------------------------------------------

# İşlenecek en küçük tile/blok kenarı (px). Bundan küçük parçalar gürültü/dekor
# sayılıp atlanır. Kullanıcı kuralı: minimum 8x8 üzerinden çalış.
MIN_TILE_DIM = 8

# Pixel-art'ta yaygın tile boyutları (px). Minimum 8x8 kuralı gereği 8'den
# küçük boyut denenmez. Bu liste tek başına yeterli değildir; _candidate_cell_sizes
# ayrıca görselin bölenlerini de aday olarak ekler (yüksek çözünürlük için).
STANDARD_TILE_SIZES = (8, 12, 16, 24, 32, 48, 64)


# --- Arka plan tespiti (image_utils) ---------------------------------------

# Bir pikselin "arka plan rengine yakın" sayılması için kanal başına tolerans.
BG_COLOR_TOLERANCE = 12

# Kenar piksellerinin en az bu oranı tek renkse, o renk arka plan kabul edilir.
BG_DOMINANCE_RATIO = 0.6


# --- Grid tespiti (grid_detector.detect_grid) ------------------------------

# Bir grid sonucunun "ok" (net) sayılması için gereken en düşük güven.
GRID_OK_CONFIDENCE = 0.45
# Bu güvenin altındaki en iyi aday bile "belirsiz_grid" sayılır.
GRID_MIN_CONFIDENCE = 0.4
# grid_from_tile_size ile konsensüs boyutundan kurulan grid'in sabit güveni.
GRID_FROM_TILE_CONFIDENCE = 0.85


# --- Tam-görsel grid yolu (analyze._process_blind) -------------------------

# Tüm görseli tek grid saymak için gereken en düşük detect_grid güveni
# (CC ile parçalanmaması gereken padding'li tileset'ler için).
FULL_IMAGE_MIN_CONFIDENCE = 0.55


# --- Güvenilirlik kapısı (tek-sprite koruması) -----------------------------

# Bir grid'in "gerçek grid" (dilimlenmeli) sayılması için gereken en düşük
# güvenilirlik. Altındaki bloklar dilimlenmez, tek sprite olarak çıkarılır.
# Ölçümlerde gerçek tek sprite'lar ≤0.71, gerçek grid'ler ~1.0 puan aldı.
GRID_RELIABILITY_FLOOR = 0.8


# --- Sabit hücreli frame-grid (grid_detector.detect_frame_grid) ------------

# Bir eksende beklenen en fazla hücre sayısı. Bundan fazlası büyük ihtimalle
# küçük-tile'lı bir tileset'tir; frame-grid yolu devreye girmez.
MAX_FRAME_CELLS = 64
# Bir hücrenin en küçük kenarı (px). Bundan küçük hücre "frame" sayılmaz.
MIN_FRAME_CELL = 16
# İçerik bileşenlerinin tek hücre içinde kalma oranı için alt eşik.
FRAME_CONTAINMENT_THRESHOLD = 0.9
# İç sınırların "gutter'a oturmuş" (boş) sayılması için gereken oran.
BOUNDARY_EMPTY_RATIO = 0.9


# --- Global grid konsensüsü (grid_detector.compute_grid_consensus) ---------

# Konsensüs için minimum bağımsız ada sayısı (tek/iki adayla tesadüf olabilir).
CONSENSUS_MIN_ISLANDS = 3
# Bir T'nin "konsensüs" sayılması için ona uyması gereken ada oranı.
CONSENSUS_FIT_THRESHOLD = 0.75
# Konsensüs istatistiğine katılacak en küçük ada kısa kenarı (px).
CONSENSUS_MIN_ISLAND_DIM = 16


# --- Sınıflandırma (classifier) --------------------------------------------

# Bilinen kalıbı uygulamak için gereken minimum "görsel bağlanırlık" skoru.
# Komşu hücreler ortak sınırda birbirine değmiyorsa kalıp zorla uygulanmaz.
PATTERN_CONNECTIVITY_THRESHOLD = 0.5


# --- Faz 3 (refine/io / resolve_uncertain) ---------------------------------

# confidence bu eşiğin ALTINDA olan tile'lar belirsiz sayılır (plan gereği).
UNCERTAIN_THRESHOLD = 0.6

# Faz 3'te tek bir VLM çağrısında sorulacak en fazla belirsiz tile sayısı.
# Bir blokta bundan çok belirsiz varsa, contact sheet parçalara bölünüp her parça
# ayrı çağrılır. Tek dev çağrı modelin geçerli JSON üretememesine (çıktı kesilmesi)
# ve aşırı yavaşlığa yol açar; küçük parçalar hem güvenilir JSON hem hız sağlar.
# 1 yapılırsa "tek tek" mod olur (debug için ideal; komşuluk bağlamı olmaz).
PHASE3_MAX_TILES_PER_CALL = 12

# Yerel VLM çağrısında kullanılacak context penceresi (num_ctx). Ollama'nın VRAM
# tabanlı varsayılanı (12GB'da 4096) contact sheet görsel token'ları + JSON çıktısı
# için DÜŞÜK kalır → çıktı kesilip bozuk JSON'a, hatta görsel token'ları aşınca
# sunucu 500'üne yol açar. 8192 çoğu durum için güvenli; 12GB VRAM'e rahat sığar
# (kv cache ~1.1 GiB). Gerekirse artırılabilir (VRAM ve gecikme artar).
PHASE3_NUM_CTX = 8192

# Tek çağrıda üretilecek EN FAZLA token (num_predict). Varsayılan model DÜŞÜNMEZ,
# yani doğrudan JSON döner; parça başına ~12 tile'lık JSON ~250-400 token, 2048
# fazlasıyla yeter ve kazara uzun çıktıya karşı emniyet sağlar.
# UYARI: "thinking" modeli (ör. qwen3-vl:8b) kullanırsanız reasoning bu tavanı
# yiyip JSON'ı aç bırakır; o modeli zorunlu kullanacaksanız bunu 8192+ yapın.
PHASE3_NUM_PREDICT = 2048

# İnteraktif konsolda modelin yanıtını CANLI (stream) göster. Kapalıysa yanıt tek
# parça beklenir (eski davranış). MCP/test gibi non-interaktif yerlerde otomatik
# olarak stream KULLANILMAZ (stdout/protokol kirlenmesin diye).
PHASE3_STREAM = True

# Modelin "düşünme" (thinking) çıktısını iste (ve stream'de göster). VARSAYILAN
# KAPALI: thinking bu toplu sınıflandırma işinde yavaşlatır ve num_predict tavanını
# reasoning'e harcayıp JSON'ı yarıda bırakabilir. Yalnız hata ayıklarken `--think`
# ile açılır. Model thinking desteklemezse istek nazikçe think'siz tekrar denenir.
PHASE3_THINK = False


# --- Faz 4 (komşuluk/adjacency çıkarımı) -----------------------------------

# Kanal güven skorları (adjacency kural kaynaklarına göre). Öncelik sırası da
# bu büyüklüğe paraleldir: pattern > example > edge.
ADJ_CONF_PATTERN = 0.95  # Kanal 1 — kalıptan tanımsal türetme (kesin)
ADJ_CONF_EXAMPLE = 0.9   # Kanal 2 — örnek haritadan gözlem
ADJ_CONF_EDGE = 0.7      # Kanal 3 — toleranslı kenar imzası
# Simetrik/düşük-varyanslı kenardan üretilen kurala uygulanan cezalı güven
# (düz dolgu tile'ı her şeyle eşleşme eğilimindedir — bkz. Kanal 3c).
ADJ_CONF_EDGE_LOW_VARIANCE = 0.5

# Kanal 3 kenar-benzerliği eşiği KALİBRE edilir; kalibrasyon verisi yoksa
# (hiç kalıp eşleşmediyse) bu muhafazakâr varsayılan kullanılır + rapora uyarı.
ADJ_EDGE_DEFAULT_THRESHOLD = 0.83
# Kalibre edilen eşik bu aralığa sıkıştırılır (aşırı gevşek/sıkı eşiği önler).
ADJ_EDGE_THRESHOLD_MIN = 0.55
ADJ_EDGE_THRESHOLD_MAX = 0.95

# Bir kenar "düşük varyanslı" (tek renge yakın) sayılırsa (edge_variance <),
# o kenardan üretilen kurala güven cezası uygulanır ve low_variance_edge işaretlenir.
ADJ_LOW_VARIANCE_THRESHOLD = 0.06

# Kanal 2 (örnek harita) hücre eşleme toleransı: tam piksel-hash bulunamazsa
# en yakın tile bu benzerlik eşiğinin üstündeyse eşleşme sayılır, altındaysa atlanır.
ADJ_EXAMPLE_MATCH_THRESHOLD = 0.9
