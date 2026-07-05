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


# --- Faz 3 (phase3_io / resolve_uncertain) ---------------------------------

# confidence bu eşiğin ALTINDA olan tile'lar belirsiz sayılır (plan gereği).
UNCERTAIN_THRESHOLD = 0.6
