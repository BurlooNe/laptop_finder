# Teknik Rapor
## Ürün Özellikleri İçin Vektör Benzerliği Sistemi

**Proje:** Laptop Finder
**Veri kümesi:** 560 benzersiz gaming laptop (Hepsiburada)
**Tarih:** Ağustos 2026

---

## 1. Problem Tanımı

Bir e-ticaret sitesindeki ürün ilanları düz metin olarak saklanır. Kullanıcı bir
ürüne baktığında "buna benzer başka neler var?" sorusunun cevabı, ürün
özelliklerinin anlamsal olarak karşılaştırılmasını gerektirir.

Klasik anahtar kelime araması bu problemde yetersiz kalır:

- `"RTX 4060"` araması `"GeForce RTX4060 Laptop GPU"` ilanını bulamaz
- `"16 GB DDR5"` ile `"16GB DDR5 5600MHz"` farklı metinlerdir
- Marka isimleri, model kodları ve teknik terimler farklı biçimlerde yazılır

Vektör tabanlı yaklaşım bu problemleri anlamsal düzeyde çözer. Ancak beraberinde
kendi zorluklarını getirir — bu raporun büyük bölümü o zorlukların nasıl
aşıldığını anlatıyor.

---

## 2. Veri Toplama

### 2.1 Kaynak ve yöntem

Hepsiburada'nın gaming laptop kategorisi Playwright ile kazındı. Statik HTTP
istekleri yetersizdi: sayfa içeriği JavaScript ile üretiliyor ve bot koruması
devrede.

Çözüm olarak üç önlem alındı:

| Önlem | Neden |
|---|---|
| Görünür tarayıcı (`headless=False`) | Gizli mod bot korumasını tetikliyordu |
| `navigator.webdriver` gizleme | Otomasyon tespitini atlatır |
| Türkçe locale + timezone | Bölgesel doğrulamayı geçer |

Gizli modda sayfa `1798 byte` boyutunda bir güvenlik uyarısı döndürüyordu;
görünür modda `3.9 MB`'lık gerçek sayfa geldi.

### 2.2 Özellik çıkarma stratejisi

Ürün sayfasından teknik özellikler dört kademeli olarak aranıyor:

```
1. #techSpecs div'i        → Hepsiburada'nın güncel yapısı
2. JSON-LD                 → schema.org yapılandırılmış veri
3. __NEXT_DATA__           → React SSR verisi
4. key-features bölümü     → yedek
```

İlk başarılı strateji kullanılır. Bu yaklaşım site yapısı değiştiğinde
dayanıklılık sağlıyor — nitekim geliştirme sırasında Hepsiburada iki kez
yapı değiştirdi ve sistem yedek stratejilerle çalışmaya devam etti.

### 2.3 Fiyat çıkarımının zorluğu

Bir ürün sayfasında **20'den fazla** fiyat ifadesi bulunuyor:

```
data-test-id='price'              35.999,00 TL   ← satış fiyatı
data-test-id='prev-price'         36.999 TL      ← liste fiyatı
data-test-id='price-current-price' 38.808,89 TL  ← başka satıcı
data-test-id='see-earnings'        1.000 TL      ← kazanç hesabı
data-test-id='campaign-bundle'    36.248,00 TL   ← paket fiyatı
data-test-id='vas'                 2.799,00 TL   ← ek hizmet
```

İlk denemede `price-current-price` seçilmişti; bu yanlış satıcının fiyatını
veriyordu. Doğru sıralama tespit edilerek `price` → `default-price` şeklinde
düzeltildi. Ayrıca "Sepete özel", "Kazancımı gör" gibi gürültü ifadeleri
düzenli ifadeyle elendi.

---

## 3. Normalizasyon

Görevin ikinci maddesi. İki katmanlı bir yaklaşım kullanıldı.

### 3.1 Genel metin katmanı (`text_norm.py`)

| Adım | Örnek |
|---|---|
| Unicode NFKC | Birleşik karakterler ayrıştırılır |
| Küçük harf (Türkçe duyarlı) | `İŞLEMCİ` → `işlemci` |
| Sayı formatı | `1.234,56` → `1234.56` |
| Birim standardı | `16gb` → `16 gb` |
| Noktalama | `144Hz IPS!!!` → `144 hz ips` |
| Gürültü filtresi | `HEDİYELİ`, `Belirtilmemiş` atılır |
| Ürün kodu filtresi | `83JE00JLTR` atılır, `RTX4060` korunur |

**Türkçe Unicode tuzağı.** Python'da `"İ".lower()` iki karakter üretir:
`i` + U+0307 (combining dot above). Bu, sözlükteki normal `i` ile eşleşmez.
Sonuç: `"İşlemci Tipi"` gibi alanların **hiçbiri** tanınmıyordu — 600 ürünün
599'unda CPU bilgisi kayboluyordu.

İkinci tuzak: `"I".lower()` Türkçe'de `ı` olmalı ama İngilizce kısaltmalarda
`i` olmalı. Naif dönüşüm `HDMI` → `hdmı` üretiyor, eşleşme bozuluyor.

Çözüm kelime bazlı akıllı dönüşüm:

```python
def _normalize_key(s: str) -> str:
    # İ her zaman i olur
    s = s.replace("İ", "i").replace("Ş", "ş")...

    # I → ı sadece kelimede Türkçe harf varsa
    for word in s.split(" "):
        if "I" in word:
            has_tr = any(c in "şğüöçıŞĞÜÖÇ" for c in word)
            word = word.replace("I", "ı" if has_tr else "i")

    s = unicodedata.normalize("NFC", s).replace("\u0307", "")
```

Bu düzeltme sonrası tanınmayan alan sayısı **22'den 14'e**, örnek bir üründe
**11'den 3'e** düştü. Kalan 14 alan stok adedi, ithalatçı bilgisi gibi
gerçekten kullanılmayan alanlar.

### 3.2 Alan bazlı katman (`normalize.py`)

150 alan adı eşlemesi (`"ekran kartı hafızası"` → `gpu_vram`) ve alan başına
özel değer normalizatörleri:

| Alan | Girdi | Çıktı |
|---|---|---|
| GPU | `NVIDIA GeForce RTX4060` | `RTX 4060` |
| CPU | `i7 13650HX` | `Intel Core i7-13650HX` |
| RAM | `16GB` | `16 GB` |
| Depolama | `1tb` | `1 TB SSD` |
| Çözünürlük | `FHD` | `1920x1080 (FHD)` |
| Panel | `IPS-Level` | `IPS` |

**Alan eşlemesinde uzunluk önceliği.** İlk implementasyon kısmi eşleşme
kullanıyordu ve `"işlemci hızı"` alanı `"işlemci"` alias'ına takılıyordu.
Çözüm: en uzun eşleşen alias kazanır.

### 3.3 Başlıktan çıkarım

Ürün özellik tablosunun boş geldiği durumlar var. Bu ürünlerde bilgi başlıkta
gizli:

```
"HP Omen 17-DB1015NT Ryzen AI 7-350 16GB 1TB RTX5060 8GB 17.3 Freedos"
                                     ↑RAM  ↑disk        ↑VRAM
```

Buradaki zorluk: hangi kapasite neye ait? Üç `GB` ifadesi var ve hiçbirinde
`SSD` veya `DDR` etiketi yok.

Çözüm konumsal bağlam analizi:

```python
# 1. Tüm kapasiteleri konumlarıyla topla
# 2. GPU'dan hemen sonraki → VRAM (elenir)
# 3. DDR yakınında olan → kesin RAM
# 4. SSD yakınında olan → kesin disk
# 5. TB olan → kesin disk
# 6. Kalanlar: konum sırasına göre ilk küçük RAM, sonraki disk
```

İlk implementasyon "SSD kelimesi 14 karakter içinde mi?" diye bakıyordu.
`"16GB 512GB SSD"` metninde bu test 16 GB için de doğru dönüyor ve RAM
diske kaçıyordu. Yakınlık penceresi 8 karaktere daraltıldı ve konum sıralaması
eklendi.

**Sonuç:** 600 ürünün tamamında RAM, depolama ve CPU başarıyla çıkarıldı.

```
RAM      : 600/600  (100.0%)
Depolama : 600/600  (100.0%)
CPU      : 600/600  (100.0%)
```

---

## 4. Embedding Modelleri

### 4.1 Model seçimi

Görev en az 5 model istiyor. Türkçe ürün metinleri için multilingual modeller
seçildi ve ağırlık spektrumu boyunca dağıtıldı:

| Model | Boyut | Seçilme gerekçesi |
|---|---|---|
| BAAI/bge-m3 | 1024 | En yüksek retrieval doğruluğu, 100+ dil |
| intfloat/multilingual-e5-large | 1024 | E5 ailesinin büyük versiyonu |
| intfloat/multilingual-e5-base | 768 | Hız/doğruluk dengesi, Türkçe güçlü |
| paraphrase-multilingual-mpnet-base-v2 | 768 | Farklı mimari (MPNet) |
| sentence-transformers/LaBSE | 768 | 109 dil, Google BERT tabanlı |
| paraphrase-multilingual-MiniLM-L12-v2 | 384 | En hafif, RAM kısıtlı senaryolar |

Bu dağılım bilinçli: hem büyük hem küçük modelleri karşılaştırarak
"daha büyük her zaman daha iyi mi?" sorusunu test etmek mümkün oldu.
(Cevap: hayır — bkz. bölüm 8.)

### 4.2 E5 prefix sorunu

E5 modelleri metnin önüne rol öneki ekler. Varsayılan kullanım:

```
Index'te:  "passage: Ekran Kartı: RTX 2050, bellek 4 GB"
Aramada:   "query: Ekran Kartı: RTX 2050, bellek 4 GB"
```

Bu asimetrik kurgu, kısa bir soruyla uzun bir belgeyi eşleştirmek için
tasarlanmış. Ancak bizim problemimiz **simetrik**: ürün ile ürünü
karşılaştırıyoruz, ikisi de aynı türden metin.

Sonuç: aynı ürün kendisiyle karşılaştırıldığında `1.000` yerine `0.95` skoru
alıyordu. Bu sessiz bir hataydı — sistem çalışıyor görünüyor ama tüm E5
skorları sistematik olarak düşük çıkıyordu.

Tespit için özel bir test yazıldı (`check_selfsim.py`): aynı metin hem passage
hem query olarak encode edilip kosinüs benzerliği ölçüldü.

```
bge-m3                1.0000  [OK]
multilingual-e5-base  0.9466  [SORUN]
multilingual-e5-large 0.9577  [SORUN]
mpnet                 1.0000  [OK]
minilm                1.0000  [OK]
labse                 1.0000  [OK]
custom-word2vec       1.0000  [OK]
```

Çözüm: her iki tarafta da `"query: "` öneki kullanmak. E5 dokümantasyonu
simetrik görevler (STS, benzerlik) için bunu öneriyor. Düzeltme sonrası
her iki model de `1.0000` veriyor.

**Çıkarım:** Model dokümantasyonundaki varsayılan kullanım her probleme
uymayabilir. Kendine benzerlik testi bu tür sessiz hataları yakalamak için
etkili bir doğrulama aracı.

### 4.3 Modülerlik

Görevin üçüncü maddesi yeni model eklemenin kolay olmasını istiyor. Sistemde
bu tek bir sözlük girdisi:

```python
"yeni-model": {
    "hf_name": "org/model",
    "dim": 768,
    "use_prefix": False,
    "approx_ram_mb": 1100,
    "tier": "heavy",
}
```

Kod tarafında değişiklik gerekmiyor. `Embedder` sınıfı prefix, boyut ve
yükleme detaylarını bu sözlükten okuyor.

---

## 5. Kendi Embedding Modelim

Görevin en öğretici kısmı. Hiçbir hazır kütüphane kullanılmadan Skip-gram
(Word2Vec) implementasyonu yazıldı.

### 5.1 Mimari

```
merkez kelime ──► [W_in]  ──► v_c  (d boyutlu)
bağlam kelime ──► [W_out] ──► u_o  (d boyutlu)

skor = v_c · u_o
kayıp = -log σ(v_c·u_o) - Σ log σ(-v_c·u_neg)
```

Gradyanlar elle türetildi:

```
∂L/∂v_c = Σ (σ(v_c·u_j) - label_j) × u_j
∂L/∂u_j = (σ(v_c·u_j) - label_j) × v_c
```

### 5.2 Uygulanan teknikler

| Teknik | Amaç |
|---|---|
| Negative sampling | Softmax yerine k negatif örnek — O(V) yerine O(k) |
| `P(w) ∝ freq(w)^0.75` | Nadir kelimelere düz frekanstan fazla şans |
| Subsampling | Sık kelimeler (`gb`, `var`) seyreltilir |
| Dinamik pencere | Yakın kelimelere daha fazla ağırlık |
| Lineer LR azalması | Eğitim sonuna doğru ince ayar |
| IDF ağırlıklı belge vektörü | Nadir kelimeler belge temsilinde daha etkili |

### 5.3 Vektör çöküşü ve teşhisi

İlk eğitimde tüm benzerlikler `1.000` çıktı — vektörler tek bir yöne
kollaps etmişti. İki sebep tespit edildi:

**Sebep 1: Agresif subsampling.** `subsample=1e-3` küçük korpuslarda
neredeyse her token'ı eliyordu:

```
Eğitim başlıyor: ~26,880 çift
  epoch 1/4  çift=859     ← %97'si elenmiş
```

**Sebep 2: Sıfır başlatma.** `W_out` sıfırdan başlıyordu; bu durumda
`grad_v = 0` oluyor ve `W_in` hiç güncellenmiyordu.

Çözümler:
- Korpus 50.000 token altındaysa subsampling otomatik kapatılır
- `W_out` küçük rastgele değerlerle başlatılır (simetri kırılır)

Bu tür sorunları erken yakalamak için `collapse_score` metriği eklendi:
tüm kelime vektörlerinin ortalama ikili kosinüs benzerliği.

```
0.00 – 0.15  → çok iyi
0.15 – 0.35  → iyi
0.35 – 0.50  → zayıf
> 0.85       → kollaps
```

Düzeltme sonrası 600 ürünlük korpusta `collapse_score = 0.258` — sağlıklı
aralıkta.

### 5.4 Öğrenilen temsiller

Model hiç etiket verilmeden anlamsal grupları keşfetti:

```
intel   → 14450hx, 13500hx, core, i3, 12450hx, 12600hx
ryzen   → amd, 7435hs, 9955hx, 7445hs, 8940hx
lenovo  → dell, hp, thunderobot, monster, asus
4060    → 4070, 5080, 3050, 3060, 4050
144     → 165, 1920x1080, fhd, lcd
```

Marka, CPU serisi, GPU numarası ve ekran özellikleri kendiliğinden
kümelenmiş durumda. Bu, Skip-gram'ın dağılımsal hipotezi
("benzer bağlamda geçen kelimeler benzer anlamlıdır") doğrudan gösteriyor.

---

## 6. Benzerlik Hesaplama

### 6.1 Standart metrikler

Görevin istediği üçü ve üç ek metrik uygulandı. Hepsi `[0,1]` aralığına
normalize edilir, böylece doğrudan karşılaştırılabilirler.

| Metrik | Formül | Özellik |
|---|---|---|
| Cosine | `A·B / (‖A‖‖B‖)` | Uzunluktan bağımsız — metin için standart |
| Dot Product | `Σ(aᵢ×bᵢ)` | Yön + büyüklük birlikte |
| Euclidean | `1/(1+√Σ(aᵢ-bᵢ)²)` | Uzayda düz çizgi farkı |
| Manhattan | `1/(1+Σ\|aᵢ-bᵢ\|/d)` | Aykırı değerlere dayanıklı |
| Chebyshev | `1/(1+max\|aᵢ-bᵢ\|)` | Tek boyuttaki maksimum fark |
| Angular | `1 - arccos(cos)/π` | Cosine'ın doğrusallaştırılmış hali |

Sistem birden fazla metriği aynı anda kullanabilir; seçili metriklerin
ortalaması alınır. Bu, tek bir metriğin kör noktalarını dengeliyor.

### 6.2 Karşılaştırma testi

Aynı ürün çifti için altı metriğin verdiği sonuçlar test edildi. Tümü aynı
ürünü #1 olarak seçti — yani metrik seçimi bu problemde sıralamayı
büyük ölçüde değiştirmiyor, ancak skor ölçekleri farklı:

```
Metrik       #1 Ürün                    Skor
cosine       Lenovo ThinkBook 16P G6    0.959
dot          Lenovo ThinkBook 16P G6    0.838
euclidean    Lenovo ThinkBook 16P G6    0.779
manhattan    Lenovo ThinkBook 16P G6    0.989
chebyshev    Lenovo LOQ 15AHP10         0.956   ← farklı
angular      Lenovo ThinkBook 16P G6    0.894
```

Chebyshev tek boyuttaki maksimum farka baktığı için ayrıksı davranıyor.
Bu, ensemble yaklaşımının değerini gösteriyor: tek metriğe güvenmek yerine
birkaçının ortalamasını almak daha kararlı.

---

## 7. Kendi Benzerlik Algoritmam

Görevin beşinci maddesi. İki katmanlı özgün bir yaklaşım geliştirildi.

### 7.1 Parça bazlı ağırlıklı benzerlik

**Gözlem:** Bir laptopu tek metin olarak embed etmek bilgi kaybettirir.
"GPU tamamen farklı ama RAM aynı" ile "her ikisi de biraz farklı" aynı
skoru üretebilir.

**Yaklaşım:** Ürün 7 parçaya ayrılır. Her parça **ayrı vektör uzayında**
saklanır ve ayrı karşılaştırılır.

```
gpu      → "Ekran Kartı: RTX 4060, bellek 8 GB, bellek tipi GDDR6"
cpu      → "İşlemci: Intel Core i7-13650HX, nesil 13.Nesil, çekirdek 14"
ram      → "Bellek (RAM): 16 GB, tip DDR5, hız 5600 MHz"
storage  → "Depolama: 1 TB SSD"
screen   → "Ekran: panel IPS, boyut 15.6 inch, çözünürlük 1920x1080 (FHD)"
os       → "İşletim Sistemi: FreeDOS"
brand    → "Marka & Model: marka Lenovo, model LOQ"
```

Skor hesabı:

```
model_skoru = Σ(parça_skoru × ağırlık) ÷ Σ(ağırlık)
```

Ağırlıklar bir gaming laptopta hangi parçanın ne kadar belirleyici olduğuna
göre ayarlandı ve arayüzden değiştirilebilir:

```
Ekran Kartı 2.0 · İşlemci 2.0 · Bellek 2.0 · Depolama 1.5
Ekran 1.2 · Marka & Model 1.0 · İşletim Sistemi 0.2
```

Bu yaklaşımın avantajı sadece doğruluk değil — **açıklanabilirlik**.
Raporda her parçanın skoru ayrı görünüyor, yani "bu ürün neden benzer
bulundu?" sorusu cevaplanabiliyor.

### 7.2 Hibrit skorlama

**Gözlem:** Embedding modelleri sayısal büyüklüğe kör. Test edildiğinde:

```
Sorgu:  "Ekran Kartı: RTX 2050, bellek 4 GB"
Aday:   "Ekran Kartı: RTX 5060, bellek 8 GB"
Embedding skoru: 0.87   ← "çok benzer" diyor
```

Model için ikisi de "RTX + 4 rakam + GB". Üç nesil ve iki kat performans
farkı görünmüyor.

**Yaklaşım:** Embedding skoruna üç ölçüt daha karıştırılır.

| Bileşen | Ağırlık | Ne ölçer | Örnek |
|---|---|---|---|
| Embedding | 0.55 | Anlamsal yakınlık | 7 modelin ortalaması |
| Jaccard | 0.15 | Ortak token oranı | `{rtx,4060,gb}` / `{rtx,4060,8,6,gb}` = 0.60 |
| N-gram | 0.15 | Karakter örtüşmesi | `RTX4060` ≈ `RTX 4060` = 0.55 |
| Numeric | 0.15 | Sayısal oran | `16 GB` / `32 GB` = 0.50 |

Kritik nokta: bu üç ölçüt **her parça için ayrı** hesaplanır, sonra parça
ağırlıklarıyla ortalanır. Böylece "GPU sayısal olarak 0.40 uzak ama depolama
1.00 aynı" bilgisi korunur.

Gerçek bir hesap örneği:

| Bileşen | Skor | Ağırlık | Katkı |
|---|---:|---:|---:|
| Embedding | 0.870 | 0.55 | 0.479 |
| Jaccard | 0.520 | 0.15 | 0.078 |
| N-gram | 0.610 | 0.15 | 0.092 |
| Numeric | 0.406 | 0.15 | 0.061 |
| | | | **0.710** |

Embedding tek başına 0.870 diyordu; Numeric bileşeni "bu iki GPU arasında
2.5 kat fark var" sinyalini vererek skoru 0.710'a çekti.

### 7.3 Birim farkındalıklı sayısal karşılaştırma

`numeric_similarity` fonksiyonu birim çevrimi yapar:

```
"512 GB SSD" vs "1 TB SSD"  →  512/1024 = 0.50
"3.2 GHz"    vs "4.9 GHz"   →  3200/4900 = 0.65
```

`TB→GB`, `GHz→MHz` çevrimleri tablo üzerinden yapılır; aynı birimdeki
değerler eşleştirilip oranlanır.

### 7.4 Denenip vazgeçilen yaklaşım

Sayısal ayrımı güçlendirmek için "seviye kodlaması" düşünüldü:

```
8 GB   → "8 GB (düşük seviye bellek)"
32 GB  → "32 GB (yüksek seviye bellek)"
```

Gerekçe: embedding modelleri `düşük/orta/yüksek` kelimelerinin anlamsal
sıralamasını biliyor, sayıların büyüklüğünü bilmiyor.

Vazgeçilme sebebi: eşik değerleri keyfi ve zamanla eskiyor. Bugün "yüksek"
sayılan 32 GB iki yıl sonra "orta" olacak. Hibrit modun `numeric` bileşeni
aynı işi öznel yargı olmadan yapıyor.

Bu, geliştirme sürecinin bir parçası olarak raporlanıyor — her fikir
uygulanmaya değmez.

---

## 8. Performans Analizi

Görevin yedinci maddesi. 560 ürün, 20 sorgu örneği, CPU üzerinde ölçüldü.

### 8.1 Hız

| Model | Dim | Embedding (ms/ürün) | Sorgu (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| custom-word2vec | 128 | **0.2** | **0.9** | 1.6 |
| minilm-multilingual | 384 | 18.8 | 47.7 | 51.6 |
| labse | 768 | 60.4 | 176.2 | 203.4 |
| multilingual-e5-base | 768 | 69.4 | 142.8 | 152.0 |
| mpnet-multilingual | 768 | 80.2 | 164.3 | 178.0 |
| bge-m3 | 1024 | 219.8 | 687.8 | 779.8 |
| multilingual-e5-large | 1024 | 297.9 | 554.0 | 607.5 |

Kendi modelim bge-m3'ten **764× hızlı**. Bu şaşırtıcı değil — Word2Vec
tek bir matris araması yaparken transformer 12+ katman hesaplıyor.

### 8.2 Bellek ve boyut

| Model | Model RAM | Index RAM | Index Disk |
|---|---:|---:|---:|
| custom-word2vec | **9 MB** | 0.9 MB | 1.8 MB |
| labse | 90 MB | 3.6 MB | 7.1 MB |
| minilm-multilingual | 219 MB | 2.0 MB | 3.9 MB |
| mpnet-multilingual | 234 MB | 3.6 MB | 7.1 MB |
| multilingual-e5-base | 242 MB | 3.6 MB | 7.1 MB |
| multilingual-e5-large | 246 MB | 4.7 MB | 9.2 MB |
| bge-m3 | 620 MB | 4.7 MB | 9.2 MB |

Index boyutları `float16` depolama sayesinde yarıya indi. `float32`'de
bge-m3 index'i 18.4 MB olurdu.

### 8.3 Kalite

| Model | Self-Retrieval | Self Skor | Konsensüs |
|---|---:|---:|---:|
| bge-m3 | 100% | 1.0000 | 0.612 |
| multilingual-e5-base | 100% | 1.0000 | **0.631** |
| mpnet-multilingual | 100% | 1.0000 | 0.616 |
| minilm-multilingual | 100% | 1.0000 | 0.532 |
| labse | 100% | 1.0000 | 0.610 |
| custom-word2vec | 100% | 1.0000 | 0.570 |
| multilingual-e5-large | 95% | 1.0000 | 0.564 |

**Self-Retrieval:** Index'teki bir ürünü sorgu olarak verip kendini #1
sırada bulma oranı. Objektif bir doğruluk testi — etiketli veri gerektirmiyor.

**Konsensüs:** Bir modelin diğer altısıyla top-5 komşu örtüşmesi (Jaccard).
Yüksekse model çoğunlukla aynı sonuçlara varıyor.

### 8.4 Değerlendirme

**Büyük model her zaman daha iyi değil.** bge-m3 en pahalı model (620 MB,
688 ms) ama konsensüs skorunda e5-base'in (242 MB, 143 ms) gerisinde.
Bu problem için 1024 boyutlu temsil gereksiz — ürün özellik metinleri
kısa ve yapılandırılmış.

**Kendi modelim rekabetçi.** 128 boyut, 9 MB RAM, 0.9 ms sorgu ile
%100 self-retrieval ve 0.570 konsensüs. Bu, büyük transformerlerin
aralığında (0.53–0.63). Sebep: bu problem dar bir alan — sınırlı kelime
dağarcığı (597 kelime) ve tekrarlayan yapı. Genel dil anlayışı gerekmiyor.

**Ensemble mantıklı.** Konsensüs skorları 0.53–0.63 aralığında; yani
modeller top-5'in yaklaşık yarısında hemfikir, yarısında ayrışıyor.
Tek modele güvenmek yerine ortalama almak bu ayrışmayı dengeliyor.
Rapordaki "sapma" sütunu bunu ölçüyor: düşük sapma = modeller hemfikir =
güvenilir sonuç.

---

## 9. Mühendislik Kararları

### 9.1 Bellek yönetimi

7 modelin toplam bellek ihtiyacı ~9 GB. Hedef 2 GB tavanda çalışmaktı.

Çözüm kademeli yükleme:

```
light modeller (minilm, custom-w2v)  → sürekli bellekte
heavy modeller (bge-m3, e5, ...)     → sırayla yüklenip boşaltılır
```

Bütçe `MODEL_MEMORY_BUDGET` ile ayarlanıyor. Sistem başlangıçta modelleri
ağırlıklarına göre iki gruba ayırıyor, bütçeye sığanları kalıcı tutuyor.

Maliyet: her arama sırasında heavy modeller yeniden yükleniyor (~2-4 sn/model).
Kazanç: 9 GB yerine 2 GB'da çalışıyor.

### 9.2 Vektör depolama

| Karar | Kazanç |
|---|---|
| `float16` | Bellek ve disk yarıya iner, doğruluk kaybı ~0.001 |
| `mmap` | Index dosyası diskte kalır, sadece okunan sayfalar RAM'e gelir |
| Lazy component load | Sadece kullanılan parçalar belleğe alınır |

### 9.3 Hız optimizasyonları

| Optimizasyon | Öncesi | Sonrası |
|---|---|---|
| Toplu sorgu encode | 7 ayrı çağrı | 1 çağrı (4× hızlı) |
| Tek matris dönüşümü | 6 metrik × dönüşüm | 1 dönüşüm |
| Çevrimdışı model | Her açılışta HF kontrolü | Yerel diskten |

### 9.4 Tekilleştirme

600 ham ilanda 40 tekrar tespit edildi — aynı ürün farklı satıcılarda ayrı
ilan olarak listelenmiş:

```
Asus Rog Strix G16 G614PH-RV036 Amd Ryzen 9 8940HX 16GB   × 6
```

Bunlar index'te tutulsaydı aynı laptop sonuçlarda 6 kez çıkacak, gerçekten
farklı 5 alternatif görünmeyecekti. Başlık bazlı tekilleştirme uygulandı;
600 ilan → 560 benzersiz ürün.

---

## 10. Karşılaşılan Sorunlar ve Çözümleri

| Sorun | Belirti | Kök neden | Çözüm |
|---|---|---|---|
| Bot koruması | `1798 byte` güvenlik sayfası | Headless mod tespiti | Görünür tarayıcı + stealth |
| CPU alanları kayıp | 599/600 üründe CPU yok | `"İ".lower()` → 2 karakter | Unicode NFC + akıllı dönüşüm |
| HDMI eşleşmiyor | `hdmı` üretiliyor | `"I".lower()` → `ı` | Kelime bazlı Türkçe testi |
| E5 skorları düşük | Aynı ürün 0.95 veriyor | Asimetrik prefix | Her iki tarafta `query:` |
| RAM diske kaçıyor | RAM %42 dolu | Yakınlık penceresi geniş | 8 karakter + konum sırası |
| Vektör kollapsı | Tüm benzerlikler 1.000 | Agresif subsampling + sıfır init | Otomatik eşik + rastgele init |
| Fiyat yanlış | Başka satıcının fiyatı | Yanlış seçici önceliği | `price` → `default-price` |
| 5070Ti yakalanmıyor | GPU boş | `\d{4}\b` sınırı | Ti/Super eki desteği |

---

## 11. Sonuç

Sistem görevin yedi maddesini de karşılıyor:

1. **7 embedding modeli** — 6 HuggingFace + sıfırdan yazılmış Word2Vec
2. **İki katmanlı normalizasyon** — genel metin + alan bazlı, %100 çıkarım
3. **Modüler yapı** — yeni model = 1 sözlük girdisi
4. **6 benzerlik metriği** — istenen üçü + üç ek
5. **Özgün algoritma** — parça bazlı ağırlıklı + hibrit skorlama
6. **Model karşılaştırması** — raporda her modelin skoru ayrı sütunda
7. **Performans analizi** — hız, bellek, boyut, kalite ölçümleri

### Öne çıkan bulgular

**Model boyutu tek başına kalite göstergesi değil.** Bu problem için 384
boyutlu MiniLM, 1024 boyutlu bge-m3 kadar iyi self-retrieval veriyor ve
14× hızlı.

**Dar alanlarda basit modeller yeterli olabilir.** Sıfırdan yazılan 128
boyutlu Word2Vec, 600 ürünlük bir korpusta transformerlerle karşılaştırılabilir
sonuçlar üretti — 764× hızlı ve 69× hafif olarak.

**Embedding tek başına yetersiz.** Sayısal büyüklük körlüğü, hibrit
yaklaşımı zorunlu kıldı. Sözlüksel ve sayısal ölçütler embedding'i
tamamlıyor.

**Sessiz hatalar en tehlikelisi.** E5 prefix sorunu sistemi çökertmiyordu;
sadece skorları sistematik olarak düşürüyordu. Kendine benzerlik testi
olmasaydı fark edilmeyecekti.

### Geliştirilebilecek yönler

- **Etiketli değerlendirme kümesi** — self-retrieval iyi bir vekil ölçüt ama
  insan yargısıyla doğrulanmış "bu ikisi gerçekten benzer" etiketleri
  daha güvenilir olurdu
- **Cross-encoder yeniden sıralama** — ilk 50 sonuç daha ağır bir modelle
  yeniden sıralanabilir
- **Ağırlık öğrenimi** — parça ağırlıkları elle ayarlanıyor; kullanıcı
  geri bildiriminden öğrenilebilir
- **Artımlı index** — şu an tüm index yeniden kuruluyor; sadece yeni
  ürünler eklenebilir