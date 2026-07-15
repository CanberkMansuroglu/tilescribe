# tilescribe

Unity (ve genel oyun) projelerinde kullanılan **sprite sheet**, **tileset** ve
**animasyon** görsellerini analiz edip içindeki her sprite'ı otomatik tespit
eden, dilimleyen ve anlamlı isimlerle yeniden adlandıran bir Python CLI aracı.

Binlerce tile'ı elle ayırıp isimlendirmek saatler alır. Bu işin büyük kısmı
aslında **deterministik** bir problemdir — yani AI'ya hiç gerek kalmadan kural
motoruyla çözülebilir. Bu araç tam olarak bunu yapar: "önce ucuz ve kesin
yöntem, sonra pahalı ve belirsiz yöntem" mantığıyla çalışır.

> Bu depo, daha büyük bir pipeline'ın **Faz 1 (dilimleme)**,
> **Faz 2 (kalıp tanıma + sınıflandırma)**, **Faz 3 (belirsizleri vision
> model + manuel cloud ile çözme)** ve **Faz 4 (algoritma-bağımsız komşuluk/
> adjacency çıkarımı)** kısımlarını içerir. Faz 5+ (Unity import, MCP) için kod
> içinde hazır hook'lar bırakılmıştır.

---

## Temel felsefe

Aracın tüm dilimleme mantığı tek bir ilkeye dayanır:

> **Bir görseli yalnızca "gerçek bir grid/frame düzeni" olduğuna dair POZİTİF
> kanıt varsa dilimle. Kanıt yoksa parçalama — içeriği tek bir sprite olarak
> çıkar.**

Bunun nedeni pratik: aşırı-dilimleme (over-segmentation) anlamsız minik "çöp
tile"lar üretir ve bunu geri toplamak zordur; az-dilimleme ise en fazla bütün
bir sprite üretir — ki bu zararsız ve kurtarılabilirdir. Gerçek dünyada
kenar-kenara bir terrain tileset'i ile tek bir sprite'ı **sadece piksellerden**
ayırt etmek çoğu zaman belirsizdir; bu yüzden şüphede kalınan her durumda
güvenli taraf "tek sprite"tır (bkz. [Güvenilirlik kapısı](#4-güvenilirlik-kapısı--tek-sprite-koruması)).

---

## Ne yapar? (pipeline sırası)

Bir sprite sheet verildiğinde, ilk başarılı olan yol kazanacak şekilde sırayla
şunları dener:

1. **Metadata kontrolü** — Yanında `.json` (Aseprite/TexturePacker),
   `.xml`/`.tpsheet` veya Unity `.meta` varsa koordinatları doğrudan oradan
   okur (en yüksek güven, 1.0). Metadata varsa alttaki tüm sezgisel adımlar
   atlanır.
2. **Sabit hücreli frame-grid tespiti** (`detect_frame_grid`) — Şeffaf gutter'la
   ayrılmış, sabit boyutlu hücrelerde ortalanmış karelerden oluşan animasyon/
   obje sheet'lerini tüm-görsel olarak yakalar (ör. 6×8 @192px karakter,
   8×2 @128px koyun). Bu adım pixel-art olmayan büyük kareleri de çözer.
3. **Kör analiz (blind) modu** — Metadata ve frame-grid yoksa:
   - **Bağımsız blok ayırma** (connected component) → aynı PNG'deki ayrı görsel
     grupları birbirinden ayrılır.
   - **Grid tespiti** (`detect_grid`) → her blok için kanıta dayalı, ölçekten
     bağımsız tile boyutu.
   - **Global grid konsensüsü** (`compute_grid_consensus`) → aynı sheet'teki tüm
     adaların ortak tile boyutunu çıkarır; gutter'sız terrain adaları tek başına
     zayıf kanıt verse de, hepsinin ortak bir boyutun katı olması güçlü bir
     kanıttır.
   - **Güvenilirlik kapısı** → grid kanıtı (gutter / kenar-enerji / **global
     konsensüs**) zayıfsa blok tek sprite olarak çıkarılır (dilimlenmez).
4. **Sınıflandırma** — Blok `animation` / `tileset` / `tek_sprite` / `belirsiz`
   olarak etiketlenir; her tip farklı isimlendirilir.
5. **İsimlendirme**
   - **Animasyon** → sıralı frame: `Warrior_Blue_0.png`, `Warrior_Blue_1.png` …
     (boş hücreler `..._empty_r{r}_c{c}.png`).
   - **Tileset** → bilinen kalıpla eşleşirse semantik: `grass_top_left_corner.png`,
     `grass_center_fill.png` … eşleşmezse nötr `..._r{r}_c{c}.png`.
   - **Tek sprite** → içeriğe kırpılmış tek dosya: `House_Blue.png`.
   - Belirsizse → dürüstçe işaretlenir ve Faz 3 kuyruğuna eklenir.
6. **Rapor** — Her tile için güven skoru (0–1) ile birlikte kök `rapor.json` ve
   insan-okunur `rapor.md`.

---

## Algoritmalar ve yöntemler

Bu bölüm dilimleme kararlarının nasıl verildiğini ayrıntılandırır. Tüm boşluk
tanımı (`content_mask`) ortaktır: bir piksel ya **tam şeffaf** (alpha=0) ya da
**baskın düz arka plan rengine yakın** (ör. siyah/lacivert tilemap zemini) ise
"boşluk" sayılır. Arka plan rengi sheet kenarlarından tespit edilir ve tüm alt
adımlara aynı renk geçirilir (tek renk bir hücrede otomatik tespit yanıltıcıdır).

### 1. Metadata okuma (`metadata_reader.py`)

Aseprite/TexturePacker JSON, generic XML/tpsheet ve Unity `.meta` sprite
dilimlerini okur. Frame koordinatları birebir kullanılır — en güvenilir yol.

### 2. Sabit hücreli frame-grid tespiti (`detect_frame_grid`)

Animasyon/obje paketlerinde her kare, şeffaf boşlukla (gutter) çevrili sabit
boyutlu bir hücrenin içinde durur. Klasik grid tespiti bunu iki nedenle
kaçırıyordu: (a) yalnızca küçük (≤64px) tile boyutlarını deniyordu, (b) kareler
arası şeffaf bant, görseli connected-component ile parçalamaya düşürüp her
silueti ayrı bir bloğa bölüyordu. Bu dedektör bunun yerine:

1. **Eksen adayları** (`_axis_candidates`): Her eksende, iç sınırların çoğu
   (≥%90) şeffaf gutter'a oturan bölenleri bulur (inceden kabaya). Böylece hücre
   adımı (pitch) doğrudan içerik projeksiyonundaki düzenli boşluklardan çıkar —
   **ölçek bağımsız** (128, 192, 256px farketmez).
2. **Containment doğrulaması** (`_frame_containment_ratio`): Her içerik
   bileşeninin (CC) bounding box'ı tek bir hücre içinde kalıyorsa "gerçek frame
   grid" sayılır (alan-ağırlıklı oran ≥ 0.9). Kenar-kenara terrain'de büyük
   bağlı bölgeler hücre sınırlarını aştığı için bu oran düşer → dedektör devre
   dışı kalır (güvenli).
3. **Doluluk guard'ı** (`_occupied_cell_count`): Gerçek bir grid'in en az **2
   dolu hücresi** olmalı ve hücrelerin **çoğu dolu** olmalı. Bu, "tek bir obje
   büyük/uzun bir tuvalde yüzünce sahte grid" hatasını (tek ikon → 1×4, tek bina
   → 1×2) engeller.
4. **Alt-grid guard'ı** (`_cells_hold_subgrid`): Gerçek bir animasyon frame'i
   **tek silüettir**. Bir aday frame hücresi hücre başına çok sayıda bağımsız
   bileşen (CC) **ve** içinde daha ince bir tekrar periyodu barındırıyorsa, bu bir
   frame değil bir **alt-grid'dir** (ör. 16px ekin koleksiyonu, kaba 2×1 hücrelere
   sıkışıyor) → frame-grid reddedilir, `detect_grid`/CC yolu ince yapıyı devralır.
   İki koşul birlikte gerekir: Explosion gibi meşru animasyonlar (hücre başına ~1
   silüet, alt-periyot yok) etkilenmez.

Bulunursa tüm görsel tek blok olarak, her dolu hücre bir animasyon frame'i
olacak şekilde kesilir.

### 3. Ölçekten bağımsız grid tespiti (`detect_grid`)

Bağımsız bir blok için doğru tile boyutunu ve padding'i kanıta dayalı bulur.

- **Aday boyutlar** (`_candidate_cell_sizes`): Sabit `STANDARD_TILE_SIZES`
  (8,12,16,24,32,48,64) **artık tek kaynak değil**. Buna ek olarak görselin
  genişlik/yüksekliğini 2..64 hücreye tam bölen boyutlar da aday olur → yüksek
  çözünürlüklü (128/192/256px) tile'lar da denenir.
- **Otokorelasyon adayı** (`autocorr_period`): Aday-tarama yalnız *tam bölenleri*
  üretir; kenarında birkaç px artık margin olan sheet'lerde gerçek boyut hiçbir
  bölen olmayabilir. Bu yüzden gradyan projeksiyon profilinin **otokorelasyonu**
  hesaplanır ve ilk belirgin tepe (temel periyot) aday havuzuna eklenir — periyodu
  doğrudan sinyalin kendinden, ölçek ve margin bağımsız çıkarır.
- **Harmonik cezası** (`_grid_subharmonic_ratio`): Gerçek tile 16px ise, 2T=32px'in
  *her* sınırı aynı zamanda 16'nın da sınırıdır → enerji yine sınırlara oturur ve
  32 yanlışlıkla yüksek puan alır (klasik harmonik takma-ad). Ara sınırlarda (hücre
  ortası = 2T'nin böleceği ek sınırlar) da güçlü enerji varsa gerçek periyot daha
  incedir; skordan `subharm * 0.4` düşülerek **temel periyot** seçtirilir.
- **Kanıt skorlaması**: Her aday `(tile_size, padding)` için:
  - *padding kanıtı* — tile'lar arası boşlukların periyodik tam-şeffaf olması,
  - *iç gutter kanıtı* (`_interior_gap_evidence`) — iç sınırların boş satır/
    sütuna oturması,
  - *kenar kopukluğu* (`_boundary_edge_evidence`) — komşu hücreler arası renk
    sıçraması,
  - **gradyan-enerji oranı** (`_grid_energy_ratio`) — renk sıçramalarının
    (gradyan enerjisinin) tam hücre sınırlarında toplanma oranı. Doğru pitch'te
    enerji sınırlara denk gelir → yüksek; yanlış pitch'te hücre içine düşer →
    düşük. Zayıf renk farklarında bile (kenar kanıtı yetersizken) **doğru boyutu
    seçtirir** ve eşitlikte "büyük tile'ı seç" hatasını giderir.

### 4. Güvenilirlik kapısı — tek sprite koruması

Grid tespiti bir boyut bulsa bile, bunun **gerçek bir grid** olduğuna dair
güvenilir kanıt aranır. Güvenilirlik **dört kanalın en büyüğüdür**:
`max(gutter kanıtı, gradyan-enerji oranı, otokorelasyon, global konsensüs)`.

Dördüncü kanal (`_autocorr_reliability`) gutter'sız **bağlı** (tek CC) tileset'ler
için kritiktir: çit/terrain gibi sheet'lerde gutter yok ve sınır-enerjisi zayıftır,
ama içerik NET bir temel periyotta **≥3 kez tekrar ederse** bu başlı başına güçlü
bir "gerçek grid" kanıtıdır. ≥3 tekrar şartı tek sprite'ları korur (tek bir sprite'ta
periyodik tekrar yoktur). Aynı otokorelasyon sinyali `detect_grid` skoruna da bonus
verir; böylece alt-harmonik (8px) yerine temel periyot (16px) seçilir (bkz. bölüm 5).
Aşağıdaki durumların herhangi biri varsa blok **dilimlenmez**, içeriğe kırpılmış
tek sprite olarak kaydedilir:

- grid belirsiz (net bölünme yok),
- tek hücre (zaten bölünme yok),
- grid'in **2'den az dolu hücresi** var (`grid_occupied_count`),
- güvenilirlik eşiğin altında (`< 0.8`).

Eşik, gerçek veriyle kalibre edildi: ölçümlerde gerçek tek sprite'lar (bina,
ikon, buton, dekor) ≤ 0.71, parça-sabit gerçek grid'ler ~1.0 puan aldı; 0.8
ikisini net ayırır. **Bilinçli davranış:** *tek başına duran* gutter'sız terrain
sheet'i (tek büyük ada, referans yok) hâlâ tek sprite olarak geçer — çünkü boyut
belirsizdir; ama çok-adalı terrain sheet'leri artık global konsensüs kanalıyla
dilimlenir (bölüm 5).

#### Kanıt zinciri (evidence chain) altyapısı

Bu karar mantığı `tilescribe.evidence` paketi üzerinden yürütülür: veto rolündeki
sezgisel guard'lar (status/size/occupied) ve güvenilirlik kanalları (reliability/
konsensüs) tek soyutlamada (`Evidence` + `evaluate_chain`) toplanır. Amaç
davranışı değiştirmek değil, kararın gerekçesini raporda **izlenebilir** kılmak
ve sonraki adımlarda (otokorelasyon hipotezi, cut-line veto, SSIM kenar
eşleştirme, WFC overlap) yeni kanıt kaynaklarının "yeni Evidence + zincire ekle"
seviyesinde eklenmesini sağlamaktır. Karar sırası bit-eşit korunur:

1. Herhangi bir `veto=True` kanıt eşiğin altındaysa → RED
2. Aksi halde `max(CHANNEL skorları) < 0.8` ise → RED
3. Aksi halde → ALLOW; `confidence = max(CHANNEL skorları)`

Rapora yansıması `grid_evidences` alanıdır (bkz. [Rapordaki güven skorları](#rapordaki-güven-skorları)):
yalnız "neden?" cevabına ihtiyaç olan durumlarda (dilimlenmeyen bloklar, düşük
güvenle geçen kararlar) yazılır — yüksek güvenli dilimlemede rapor şişmez.

### 5. Global grid konsensüsü (`compute_grid_consensus`)

Gutter'sız (kenar-kenara) terrain tileset'leri tek tek bakıldığında güvenilirlik
kapısından geçemez: çim sürekli olduğu için gradyan enerjisi sınırlarda
toplanmaz ve gutter yoktur. Ama bu sheet'ler connected-component ile birden çok
**adaya** bölünür (ör. 3×3, 1×3, 1×1 terrain blokları) ve bu adaların hepsi
**ortak bir tile boyutunun (T) tam katıdır**. Bu "boyutsal konsensüs" başlı
başına güçlü, üçüncü bir kanıt kanalıdır.

1. **Ham GCD değil, toleranslı oylama.** Connected-component kırpması ada
   kenarından 1-2 px alır (192 yerine 190/191 çıkar), bu yüzden ham GCD anında
   1'e çöker. Onun yerine aday tile boyutları (`_candidate_cell_sizes`) tek tek
   denenir; her T için kaç adanın T'nin katına **tolerans içinde** oturduğu
   sayılır (`detect_grid`'deki `tol = max(3, T//8)` mantığı).
2. **Kabul kapıları:** en az **3 ada**, adaların **≥ %75'i** T'ye uymalı **ve
   T ≥ 16px** (`CONSENSUS_MIN_TILE_SIZE`). Bu son kapı kritik: küçük T'de fit
   toleransı (CC-kırpma ~2-3px) periyodun büyük bir kesri olur (T=8'de ±3px =
   %37.5) → neredeyse her ada "8'in katı" sayılır ve konsensüs anlamsızca
   ateşler; ör. yıkık bina sprite'ı 8px konfetiye doğranırdı. Tolerans ancak
   periyodun küçük bir kesriyken bilgi taşır → sahte küçük-T elenirken gerçek
   yüksek çözünürlüklü terrain (64/96/192px) etkilenmez.
3. **Karar:** tekil en yüksek uyum oranını veren T seçilir (kesin). Örn. karışık
   terrain sheet'te 64px'lik adalar T=128'i eler → T=64 tek başına 1.0 alır.
4. **Belirsizlik (uniform-blok):** tüm adalar aynı boyuttaysa 64/96/192 gibi
   birçok T eşit derecede geçerlidir — boyuttan çözülemez. Bu durumda **boyutsal
   pattern tie-break** devreye girer: T ile dilimlenince bilinen bir kalıba
   (3×3/4×4/7×7) oturan T yeğlenir. O da ayırt edemezse konsensüs `belirsiz`
   sayılır; blok bütün kalır ama `konsensus_belirsiz` statüsüyle işaretlenip Faz
   3 kuyruğuna eklenir (sessizce kaybolmaz — isim-ipucu/metadata devralabilir).
5. **Orantılı güven:** konsensüs kanalının güvenilirliği sabit değil, güce
   orantılıdır (`consensus_reliability`): 8/8 ada → ~0.85, eşik sınırındaki 6/8
   → ~0.80. Böylece "ezici" ve "zar zor geçen" konsensüs raporda ayrışır.

Kesin konsensüste her ada, T boyutlu grid'le dilimlenir; rapora
`consensus_sliced_blocks` altında hangi blokların konsensüs yoluyla kesildiği
(T, ada uyumu, güven) işlenir.

> **Kalan sınır (bilinçli):** 3+ *dolu* sprite tesadüfen aynı T-katı boyutlarda
> olursa yanlış dilimlenebilir. Belirsizlik kapısı çoğunu yakalar; tam kapatan
> yapısal doluluk/bağlanırlık doğrulaması (özellikle 47-blob köşe imzası) sonraki
> tura bırakıldı.

### 6. Sınıflandırma (`classifier.py`)

Grid şekli, dosya adı ipuçları, siluet-merkezi tutarlılığı ve komşu hücre
bağlanırlığı sinyalleriyle blok tipini belirler:

- **Animasyon** — az satır/çok sütun düzeni, tutarlı siluet merkezleri, bağımsız
  (birbirine değmeyen) hücreler. Frame-grid yolunda tip zaten kesin (ANIMATION).
- **Tileset** — kare-benzeri grid, hücreler kenarlarda birbirine bağlı
  (autotile/blob). Boyut bilinen bir kalıba uysa **ve** hücreler görsel olarak
  bağlıysa kalıp uygulanır; sadece boyut uyuyor diye zorlanmaz.
- **Tek sprite / belirsiz** — yukarıdakiler yoksa.

Dosya-adı ipuçları (`ANIMATION_NAME_KEYWORDS` / `TILESET_NAME_KEYWORDS`, config'te)
tip tespitine yalnız **zayıf bir ön-bilgi** katar; asla tek başına belirleyici
değildir (geometri + siluet + bağlanırlık sinyalleriyle birleşir). Eşleşme **token
bazlıdır**: ad harf-dışı ayraçlardan bölünüp tam token aranır, böylece "su" gibi
kısa kelimeler "sunset" içinde yanlış eşleşmez. Listeler **çok dilli** (İngilizce +
Türkçe) ve config'ten genişletilebilir.

### 7. İsimlendirme ve kalıp kütüphanesi (`pattern_library.py`)

Bilinen tileset kalıpları boyut + hücre pozisyonuna göre semantik etiket verir:

- **9-tile** (3×3): 4 köşe + 4 kenar + 1 orta
- **16-tile** Wang/blob (4×4): 4-bit kenar maskesi adlandırması
- **47-tile** blob (7×7, RPG Maker tarzı)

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
      Sheep/
        HappySheep_All/
          tiles/
            HappySheep_All_0.png       # animasyon frame'leri
            ...
    Factions/Knights/Buildings/House/
      House_Blue/
        tiles/
          House_Blue.png               # tek sprite (dilimlenmedi)
```

### Sonuçların üzerine yazılmaz (izlenebilirlik)

Her koşu tarih-saat ekiyle ayrı bir klasöre yazılır; önceki sonuçların
**üzerine yazılmaz**. Böylece "nereden nereye geldik" karşılaştırmasını kolayca
yapabilirsiniz. Her raporda `source_file` (girdi) ve `output_dir` (çıktı)
alanları da bulunur.

---

## Teşhis çıktısı (`teshis.json` + `teshis.md`)

`rapor.json` bir **envanterdir** ("ne üretildi"): kaç tile, kaçı isimlendi. Ama bir
koşuyu değerlendirmek / paylaşmak için asıl gereken **"neden bu karar verildi ve
nerede tereddüt edildi"**. Bu yüzden her koşu ayrıca kompakt, karar-odaklı bir
teşhis üretir (çıktı kökünde `teshis.json` + paste-dostu `teshis.md`):

- **Tekrarlanabilirlik başlığı** — sürüm + kritik eşiklerin anlık görüntüsü
  (`grid_reliability_floor`, `consensus_*` …). Bir çıktı paylaşıldığında hangi kod
  ve parametreyle üretildiği belli olur.
- **Tespit rotası dağılımı** — her sheet hangi yoldan geçti: `metadata` /
  `frame_grid` / `full_image_grid` / `blind_cc`. Bir hatayı teşhisin ilk adımı.
- **Slice kararı dağılımı** — `sliced` / `consensus_sliced` / `single_sprite` /
  `consensus_uncertain` / `belirsiz_grid` blok sayıları.
- **Dilimlenen blok güveni** — min/ortalama + banda göre dağılım.
- **Dikkat listesi** — geliştirme için en değerli kısım; iki önceliğe ayrılır:
  - **Gözden geçir (review)** — gerçek anomaliler: **sınıra düşen kararlar**
    (güvenilirlik kapısının hemen altında kalıp tek-sprite bırakılan bloklar =
    "aslında dilimlenmeli miydi?" adayları), belirsiz grid'ler, konsensüs
    belirsizlikleri, dilimlenip kalıbı bilinmeyen (konsensüs-dışı) tileset'ler.
  - **Bilgi (info)** — beklenen Faz 3 devirleri: konsensüs ile doğru dilimlenmiş
    ama bilinen kalıba oturmayan terrain parçaları. Anomali değildir; ana listeyi
    şişirmesin diye ayrı tutulur.

  Her kayıt kanıt skorları (`rel`, `cons`) + tek satır gerekçe taşır. Near-miss
  bayrağı yalnız yeterince büyük bloklarda (`NEAR_MISS_MIN_BLOCK_DIM`) gösterilir:
  küçük ikon/dekor sprite'larında reliability doğası gereği gürültülüdür ve tek-
  sprite kararı neredeyse her zaman doğrudur, bu yüzden bunlar öne çıkarılmaz.
  4400-tile'lık bir pakette elle bulunamayacak sınır durumlarını süzer.

CLI koşu sonunda bu teşhisin tek-bakış özetini de basar. Küçük ve odaklı olduğu
için `teshis.md`, sonuçları tartışmak üzere doğrudan paylaşmaya uygundur.

## Rapordaki güven skorları

| Durum | Güven | Anlamı |
|-------|-------|--------|
| Metadata'dan geldi | 1.0 | Kesin koordinat |
| Frame-grid animasyon frame'i | ~0.9 | Sabit hücreli, containment doğrulandı |
| Tek sprite (dilimlenmedi) | 0.9 | Güvenilir grid kanıtı yok, bütün çıkarıldı |
| Bilinen kalıba tam eşleşti | 0.9 | `top_left_corner` gibi semantik isim |
| Global konsensüs ile dilimlendi | ~0.85 | Sheet-geneli ortak tile boyutu (bkz. bölüm 5) |
| Konsensüs belirsiz (uniform-blok) | 0.9 | `konsensus_belirsiz`, bütün bırakıldı + Faz 3 |
| Grid bulundu, kalıp bilinmiyor | ~0.5 | `bilinmeyen_kalip`, Faz 3'e devredildi |
| Grid/tip belirsiz | ~0.2 | `belirsiz`, Faz 3'e devredildi |

### `grid_evidences` — kanıt zinciri kaydı (opsiyonel alan)

Her bloğun kararı `tilescribe.evidence` altyapısıyla üretilir. "İzlenebilir"
durumlarda (dilimlenmeyen blok, düşük güvenli karar, veto tetiği) rapora
`grid_evidences` alanı düşer; "neden bu blok dilimlenmedi?" sorusu tek satırda
cevaplanır:

```json
"grid_evidences": {
  "allowed": false,
  "confidence": 0.0,
  "blocking_stage": "cross_check",
  "blocking_name": "occupied_cells_min",
  "evidences": [
    {"stage": "cross_check", "name": "grid_status_ok",     "score": 1.0, "veto": true},
    {"stage": "cross_check", "name": "grid_size_min",      "score": 1.0, "veto": true},
    {"stage": "cross_check", "name": "occupied_cells_min", "score": 0.0, "veto": true},
    {"stage": "channel",     "name": "grid_reliability",   "score": 0.42},
    {"stage": "channel",     "name": "consensus_channel",  "score": 0.0}
  ]
}
```

Alan yüksek güvenle dilimlenen bloklarda **yer almaz** (mevcut şema tam olarak
korunur — additive değişiklik). Detay için bkz. [Güvenilirlik kapısı](#4-güvenilirlik-kapısı--tek-sprite-koruması).

---

## Proje yapısı

Kod, kök dizindeki tek dosyalık yığından katmanlı bir `tilescribe/` paketine
taşındı. Kök dizindeki `analyze.py` / `resolve_uncertain.py` /
`apply_cloud_answers.py` yalnızca ince CLI kabuklarıdır (mevcut komutları korur);
asıl mantık pakettedir.

```
.
├── pyproject.toml              # paketleme, bağımlılıklar, konsol komutları, pytest/ruff
├── requirements.txt
├── analyze.py                  # ince CLI kabuğu → tilescribe.analyze:main
├── resolve_uncertain.py        # ince CLI kabuğu → tilescribe.refine.resolve:main
├── apply_cloud_answers.py      # ince CLI kabuğu → tilescribe.refine.apply_answers:main
├── extract_adjacency.py        # ince CLI kabuğu → tilescribe.adjacency.extract:main
│
├── tilescribe/                 # ana paket
│   ├── config.py               # TÜM kalibrasyon eşikleri (tek kaynak)
│   ├── models.py               # rapor/blok/tile şeması (dataclass'lar)
│   ├── naming.py               # ortak dosya-adı / etiket üretimi
│   ├── paths.py                # girdi/çıktı yol çözümleme
│   ├── image_utils.py          # içerik/arka-plan maskesi, min 8x8 kuralı
│   ├── decisions.py            # "gerçek grid mi, tek sprite mı?" — kanıt zinciri
│   ├── pipeline.py             # Faz 1 & 2 orkestrasyonu (process_image)
│   ├── report.py               # rapor kurma + özet + JSON/Markdown render
│   ├── analyze.py              # CLI main() (argümanlar → pipeline → rapor)
│   │
│   ├── evidence/               # ortak kanıt zinciri altyapısı (fazlar arası)
│   │   ├── types.py            # Evidence, ChainVerdict, EvidenceStage
│   │   └── evaluate.py         # evaluate_chain (veto → gate; bit-eşit max())
│   │
│   ├── detect/                 # Faz 1 — dilimleme
│   │   ├── metadata.py         # 1.1 — JSON/XML/Unity .meta okuma
│   │   ├── blocks.py           # 1.2 — bağımsız blok ayırma (connected component)
│   │   └── grid/               # 1.3 — grid tespiti (alt modüllere bölündü)
│   │       ├── base.py         # GridDetectionResult + aday hücre boyutları
│   │       ├── detector.py     # detect_grid + grid_reliability (kanıt tabanlı)
│   │       ├── consensus.py    # global tile boyutu konsensüsü
│   │       ├── frame.py        # sabit hücreli frame/animasyon grid'i
│   │       └── slice.py        # slice_grid, is_empty_tile, find_transparent_bands
│   │
│   ├── classify/               # Faz 2 — sınıflandırma
│   │   ├── classifier.py       # tip tespiti + isimlendirme + Faz 3 hook
│   │   └── patterns.py         # bilinen tileset kalıpları (9/16/47 tile)
│   │
│   ├── refine/                 # Faz 3 — belirsizlik çözümü (rafine adım)
│   │   ├── io.py               # atomik yazma, güvenli rename, idempotency
│   │   ├── ollama.py           # Ollama HTTP istemcisi + JSON ayrıştırma
│   │   ├── contact_sheet.py    # numaralı contact sheet üretimi
│   │   ├── resolve.py          # ana Faz 3 mantığı + CLI main
│   │   └── apply_answers.py    # manuel cevapları geri besleme + CLI main
│   │
│   └── adjacency/              # Faz 4 — komşuluk (adjacency) çıkarımı
│       ├── edges.py            # kenar imzası/varyans/hash + toleranslı benzerlik
│       ├── channels.py         # 3 kanıt kanalı (pattern/example/edge)
│       ├── calibrate.py        # kenar eşiği kalibrasyonu
│       └── extract.py          # orkestrasyon + şema/çelişki + CLI main
│
├── tests/
│   ├── test_pipeline.py        # 7 sentetik Faz 1-2 senaryosu (pytest uyumlu)
│   ├── test_refine.py          # 7 Faz 3 senaryosu (pytest uyumlu)
│   ├── test_adjacency.py       # 8 Faz 4 senaryosu (pytest uyumlu)
│   └── test_evidence_chain.py  # 15 kanıt zinciri birim + entegrasyon testi
└── assets/
    ├── input/                  # kaynak sprite sheet'ler
    └── output/                 # analiz sonuçları
```

### `tilescribe/detect/grid/` içindeki başlıca fonksiyonlar

Dış çağıranlar `from tilescribe.detect.grid import ...` ile erişir (public API
`grid/__init__.py`'de yeniden ihraç edilir).

| Fonksiyon | Modül | Görev |
|-----------|-------|-------|
| `detect_frame_grid` | frame | Sabit hücreli frame/animasyon grid'i (tüm-görsel) |
| `detect_grid` | detector | Ölçekten bağımsız, kanıta dayalı blok grid tespiti |
| `grid_reliability` | detector | Grid'in "gerçek grid" olma güvenilirliği (0-1) |
| `compute_grid_consensus` | consensus | Sheet-geneli ortak tile boyutu (toleranslı oylama + pattern tie-break) |
| `grid_from_tile_size` | consensus | Bloğa konsensüs boyutuyla grid kurar (uymazsa None) |
| `consensus_reliability` | consensus | Konsensüs kanalının orantılı güvenilirlik katkısı |
| `grid_occupied_count` | frame | Dolu hücre sayısı (tek-sprite guard'ı) |
| `slice_grid` | slice | Grid'e göre tile kesme (şeffaf dolguyla kenar koruması) |
| `candidate_cell_sizes` | base | Standart + bölen tabanlı aday boyut üretimi |

---

## Test

Önerilen (pytest — geliştirme bağımlılıklarıyla):

```bash
pip install -e ".[dev]"          # paketi + pytest/ruff kurar
pytest                           # tüm Faz 1-2 ve Faz 3 senaryoları
```

Bağımlılık kurmadan, doğrudan script olarak da çalıştırılabilir:

```bash
python tests/test_pipeline.py    # Faz 1-2
python tests/test_refine.py      # Faz 3
python tests/test_adjacency.py   # Faz 4
```

### Değerlendirme harness'ı (`tilescribe.eval`)

Eşiklerin ("0.8 güvenilirlik kapısı", harmonik cezası, konsensüs) hangi yönde
çalıştığını **ölçülebilir** kılmak için bilinen-doğru (ground-truth) sentetik bir
corpus üzerinde slice/no-slice **precision/recall** ve **tile-boyut doğruluğu**
raporlanır. Hem regresyon kalkanı (`tests/test_improvements.py`) hem yeniden
kalibrasyon zeminidir:

```bash
python -m tilescribe.eval.benchmark      # veya: tilescribe-eval
```

Corpus karar sınırını bilinçle zorlar: harmonik tuzağı (2T), gutter'sız güçlü-sınırlı
grid, margin'li grid, tek sprite (blob/bina). Bir eşik kıpırdayınca hangi vakanın
kaydığı tek satırda görünür.

`test_pipeline.py` sentetik görsellerle 7 senaryoyu doğrular:

1. 3×3 (9 tile) basit blob — net eşleşme, yüksek güven
2. 16×16 tile + 1px padding — grid kayması olmamalı
3. Aynı PNG'de iki bağımsız blok — karıştırılmadan ayrı işlenmeli
4. Yatay animasyon şeridi — sıralı isimlendirme, kalıba zorlanmamalı
5. Bilinmeyen 5×7 grid — zorla kalıba uydurulmamalı, düşük güvenle işaretlenmeli
6. Alt klasör yapısının çıktıda korunması
7. Global grid konsensüsü — CC kırpmalı ada boyutlarından doğru T (64) bulunmalı,
   uniform-blok belirsizliği 192'ye çökmemeli, <3 ada konsensüs vermemeli

---

## Faz 3 — Belirsizleri çözme (vision model + manuel cloud)

Faz 1-2'nin `rapor.json`'unda düşük güvenle işaretlenmiş tile'lar, ayrı ve
**opsiyonel** bir CLI aracıyla çözülür. Faz 1-2 akışı bağımsız çalışmaya devam
eder; Faz 3 mevcut bir çıktı klasörünün üzerine rafine edici bir adım olarak
eklenir. Mantık iki kademelidir:

1. **Yerel model** — aynı bloktaki belirsizler tek bir numaralı **contact
   sheet** görselinde birleştirilir ve tek promptta yerel bir Ollama
   vision-language modeline (varsayılan `qwen2.5vl:7b`) sorulur. Model yeterli
   güvenle (`>= 0.6`) isim verirse tile yeniden adlandırılır.
2. **Manuel cloud kuyruğu** — model emin olamazsa tile zorla isimlendirilmez;
   `faz3_cloud_kuyrugu/` altında Claude/ChatGPT'ye yapıştırılabilir hazır bir
   soru metni + cevap şablonu üretilir. İnsan cevabı geri beslenir.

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
içinde izlenir. `rapor.json` ve log **atomik** yazılır; isim çakışmasında
dosyalar `_2/_3` ekiyle korunur; araç **idempotent**tir.

---

## Sınırlar (bilinçli kapsam dışı)

Faz 1-2: okur, dilimler, kesin kurallarla isimlendirir, gerisini dürüstçe
"bilmiyorum" der. Faz 3: belirsizleri yerel model + manuel cloud ile çözer.
Piksel geometrisiyle güvenilir çözülemeyen, **metadata/isim ipucu** gerektiren
durumlar (bilinçli olarak tek sprite bırakılır):

- **Tek-adalı gutter'sız terrain sheet'leri** — çok-adalı terrain sheet'leri
  artık global konsensüsle (bölüm 5) dilimlenir; ama tek büyük ada / uniform blok
  gibi referanssız durumlarda boyut belirsizdir ve `konsensus_belirsiz` olarak
  metadata/isim ipucuna (ör. "Terrain" → 64px) veya Faz 3'e bırakılır.
- **UI 9-slice / 3-slice** — şu an bölünmez (tek sprite); istenirse `_9Slides`
  gibi isim ipucuyla eklenebilir.
- **Bitişik (gutter'sız) animasyon şeritleri** — frame'ler birbirine değiyorsa
  projeksiyon pitch bulamaz; metadata gerekir.

Ayrıca henüz yapılmayanlar:

- Otomatik cloud API çağrısı (Anthropic/OpenAI) — cloud adımı manuel
- Unity'ye import, MCP tool çağrısı (Faz 5)
- Hedef-format exporter'ları (Unity RuleTile, mxgmn XML, TilePalette) — Faz 4'ün
  ürettiği kanonik `adjacency.json`'dan ayrı, küçük exporter script'leri olacak

---

## Faz 4 — Komşuluk (adjacency) çıkarımı

Faz 1-3'ün ürettiği isimlendirilmiş tile'lardan, "hangi tile hangi tile'ın hangi
yönünde durabilir" bilgisini otomatik çıkaran, **algoritma-bağımsız** kanonik bir
`adjacency.json` üretir. Bu araç bir harita ÜRETİCİ değil, VERİ ÇIKARICI'dır:
hangi üretim algoritması (cellular automata, kural-tabanlı yerleştirici, WFC, ...)
tüketirse tüketsin işe yarayacak yapılandırılmış komşuluk + tile-özellik verisi
üretmekte biter. Faz 1-3 akışını BOZMAZ — bağımsız, ek bir adımdır.

Üç kanıt kanalı, öncelik sırasıyla birleştirilir (yüksek öncelikli kanalın kararı
geçerli):

1. **Kalıptan tanımsal türetme (0.95)** — kalıbın kendisi komşuluğu tanımlar.
   9-tile için içsel kenar tipi tablosu; 16-Wang için tile adındaki 4-bit maskeden
   hesap (tablo yok).
2. **Örnek haritadan gözlem (0.90)** — `--example` verilirse: örnek harita tile
   boyutuyla ızgaralanır, fiilen yan yana görülen çiftler kaydedilir.
3. **Toleranslı kenar imzası (0.70 / cezalı 0.50)** — kalıpsız/örneksiz tile'lar
   için. Kenar-benzerlik eşiği kalıp verisiyle **kalibre edilir**; tam eşitlik
   YASAK (kontur/dithering toleransı); düz-renk kenar tuzağı `low_variance_edge`
   ile işaretlenir. Benzerlik metriği **alpha-duyarlıdır** (`edge_similarity`):
   aynı RGB'ye sahip olsa bile *dolu* bir kenar ile *şeffaf* bir kenar yan yana
   gelince süreklilik kopar → uyumsuz sayılır; iki şeffaf kenar ise mate olur.
   Ayrıca her kenar için **toleranslı ayrık soket kodu** (`edge_socket`) üretilir
   (`edge_sockets` alanı): sabit uzunlukta, kaba nicemlenmiş, alpha-duyarlı bir
   imza — exporter'ların kalibrasyonsuz, tutarlı "kenar tipi eşitliği" yapmasına
   olanak tanır.

Kanallar çelişirse (kalıp "yasak" ama piksel "izin") çift `celiski_log.json`'a
yazılır — sessizce yutulmayan bedava kalite kontrol. Yalnız `tileset` tipli bloklar
işlenir; animasyon blokları atlanır (komşuluk anlamsız). Yazma atomiktir (Faz 3'ün
`refine/io.py` altyapısı yeniden kullanılır).

```bash
# Tek bir çıktı run klasörü üzerinde çalıştır
python extract_adjacency.py assets/output/Tilemap_Flat_20260705_054707/

# Örnek harita ile (Kanal 2 devreye girer)
python extract_adjacency.py <run> --example assets/input/demo_map.png

# Her tileset bloğu için ayrı adjacency dosyası da yaz
python extract_adjacency.py <run> --per-block
```

Çıktı şeması (`adjacency.json`) tam olarak
[`docs/adjacency_schema.md`](docs/adjacency_schema.md)'de dokümante edilmiştir —
ileride exporter yazacak kişinin/LLM'in tek referansı budur.
