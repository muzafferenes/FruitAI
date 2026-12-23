# AH-MPC: Adaptive Horizon Model Predictive Control

Bu belge `adaptive_horizon.py` ve `run_ahmpc.py` dosyalarının matematiksel
açıklamasıdır. Her sembol koddaki bir değişkene karşılık gelir.

## 1. Problem

Sabit ufuklu CEM-MPC her kararda `h` adım öteye planlar. Maliyet `h` ile
büyür (ölçüm: H8 ≈ 40 ms, H10 ≈ 48 ms, H16 ≈ 72 ms; yaklaşık `8 + 4h` ms),
ama her durumda uzun ufuk gerekmez. AH-MPC her karar için
`h ∈ ℋ = {4, 6, 8, 10}` seçer. Seçim **yalnızca o anki 101 boyutlu gözleme**
ve **geçmişte ölçülen karar sürelerine** bağlıdır; gerçek gelecek hiçbir
yerde kullanılmaz. Planlama mevcut `CEMPlanner` ile yapılır.

## 2. Gözlemden türeyen büyüklükler

Sabitler: `F = 4` kare/karar, `v_p` oyuncu hızı (px/kare), `half` sepet yarı
genişliği, `PLAYER_Y = 480`, ekran genişliği `W = 300`.
`p` sepetin x konumu, `ℓ` kalan can, `L` seviye.

Henüz sepeti geçmemiş her nesne `i` için (`y_i − r_i ≤ 498`):

| Sembol | Tanım |
|---|---|
| `a_i` | ilk temasa kadar süre (kare): `max(0, 480 − y_i − r_i) / v_i` |
| `k_i` | temasın olabileceği ilk karar adımı (0 tabanlı): `⌊(max(1,⌈a_i⌉) − 1)/F⌋` |
| `D_i` | gereken yanal yol (px). Çöp: tehlike bölgesinden (`half + r_i + margin`) çıkmak için ekranda mümkün olan en kısa yön; yoksa `∞`. Meyve: `max(0, abs(x_i − p) − (half + r_i))` |
| `cap_i` | temasa kadar yanal kapasite: `v_p · max(1,⌈a_i⌉)` |
| `κ_i` | yapılabilirlik: `σ((cap_i − D_i)/s)`, `D_i = ∞` ise 0 (`s` = 8 px) |
| `ψ_i` | hareket gerekliliği: `D_i > 0` ise 1, değilse `ψ₀ = 0,3` |
| `μ_i` | manevra süresi (adım): `D_i / (F · v_p)` |
| `u_i` | aciliyet: `σ((μ_i + m − a_i/F)/ρ)` — manevra **şimdi** başlamalı mı? |
| `V_i` | değer (puan). Meyve: `fruit − missed = 12`. Çöp: `V_T(ℓ) = abs(ceza) · (3/ℓ)^e + 1[ℓ=1]·abs(game_over)` |
| `φ_i` | (meyve) yakalama aralığının, ±12 kare içinde gelen çöplerin yanal gölgesinde kalan oranı (1 boyutlu aralık birleşimi) |

Karar ağırlığı (puan cinsinden, "bu nesneyi görmemenin bedeli"):

```
çöp   :  w_i = V_i · κ_i · ψ_i · u_i
meyve :  w_i = V_i · κ_i · ψ_i · u_i · (c₀ + φ_i)        (c₀ = 1)
```

Mantık: bir nesne, tepki için zaman varken ufka girmek zorunda değildir.
Ufka ancak **kaçınma/yakalama manevrası başlamak zorunda kaldığı anda**
(`a_i/F ≲ μ_i + m`) girmelidir. `u_i` bunu yumuşak bir kapı olarak ifade eder.
Kaçınılamaz tehditlerin (`κ ≈ 0`) planlama değeri yoktur.

## 3. Amaç fonksiyonu

`h` ufkunda planlayıcı yalnızca `k_i ≤ h − 1` olan nesneleri görür.

```
J(h) = R(h) + K(h) + L(h) + S(h)

R(h) = α_R · Σ_{çöp,  k_i ≤ h_max−1,  k_i > h−1}  w_i       tehdit riski
K(h) = α_K · Σ_{meyve, k_i ≤ h_max−1,  k_i > h−1}  w_i       karar karmaşıklığı
L(h) = λ_c · ĉ(h)/B  +  λ_b · ( max(0, ĉ_q(h) − θB) / B )²   gecikme bedeli
S(h) = λ_s · | idx(h) − idx(h_önceki) |                      geçiş bedeli
```

* `R` ve `K`: ufkun **dışında kalan acil nesnelerin puan cinsinden değeri**.
  `R` çöp tehdidini (yaklaşan çöp sayısı, kalan can, varış süresi, hareket
  kapasitesi), `K` meyve ve meyve–çöp konum çatışmasını temsil eder.
* `L`: `ĉ(h)` tahmini ortalama, `ĉ_q(h)` tahmini ≈p95 karar süresi (ms),
  `B = 66,67 ms`, `θ = 0,8`. İlk terim hesaplama maliyeti, ikinci terim
  bütçeye yaklaşma cezasıdır. Bu bir **gerçek zaman garantisi değildir**.
* `S`: gereksiz ufuk değişimini caydırır.
* Seçim: `h* = argmin J(h)` (eşitlikte küçük ufuk).

**Özellikler.**
(P1) `R` ve `K`, `h` arttıkça artmaz (görünürlük tekdüzedir). `J` içinde `h` ile
artan tek terim `L`'dir. Dolayısıyla `h*`, "ek ufuğun kapsadığı acil değer,
ek gecikme bedelini aşıyor mu?" sorusunun cevabıdır.
(P2) `h_max`'ten sonra temas edecek nesneler hiçbir ufukta görünmez, seçimi
değiştirmez.
(P3) Gecikme terimi sınırsız büyürse `h* = h_min`; `λ_c = λ_b = λ_s = 0`
iken `h*`, tüm acil değeri kapsayan en küçük ufuktur.

## 4. Gecikme modeli

`ĉ(h) = a + b·h`. Önsel `(a₀, b₀) = (8, 4)` ms (H8/H16 ölçümlerinden).
Her kararda ölçülen süre `y` (3·B ile kırpılır) için unutmalı ridge en küçük
kareler güncellenir (`ρ_f = 0,98`, ridge 5):

```
S ← ρ_f·S + φφᵀ,   r ← ρ_f·r + φ·y,   θ = (S + λI)⁻¹ (r + λθ₀),   φ = [1, h]
σ² ← ρ_f·σ² + (1 − ρ_f)·e²,           ĉ_q = ĉ + 1,64·σ
```

`latency_mode="fixed"` önsel değerleri sabit tutar (deterministik; testler ve
`ahmpc_nolatency` ablasyonu bunu kullanır).

## 5. Histerezis

* Artış anında uygulanır (risk yükseldiğinde ufuk uzar).
* Düşüş için ham seçimin art arda `down_patience` (varsayılan 2) karar
  boyunca daha küçük çıkması gerekir; bu sürede önceki ufuk korunur (`HOLD`).
* `S(h)` ek olarak her indeks basamağı için `λ_s = 0,3` puan ekler.
  (`λ_s`, gecikme tasarrufundan küçük tutulmalıdır; aksi halde ufuk "yapışır".
  Bu hata geliştirme sırasında görüldü ve düzeltildi.)

## 6. Gerekçe kodları (her karar için kaydedilir)

| Kod | Anlamı |
|---|---|
| `NO_GAIN` | Daha uzun ufuk kapsanan değeri artırmıyor |
| `RISK` / `COMPLEXITY` | Seçilen ufuk, en küçük ufka göre çöp tehdidi / meyve-çatışması değeri kazandırıyor |
| `LATENCY_BOUND` | Daha uzun ufuk değer katardı ama gecikme bedeli aşıyor |
| `HOLD` | Histerezis (bekleme veya geçiş ataleti) seçimi belirledi |
| `CONTROL` | Kontrol seçicisi (random / nearest) |

`decisions/*.npz` her oyun için karar bazında `horizon, raw_horizon, reason,
risk, complexity, latency_cost, predicted_ms, latency_ms, n_trash, level,
lives` dizilerini; `--trace-episodes K` ise `R, K, L, S` bileşenlerini ve metin
açıklamasını (`explanation`) JSONL olarak saklar.

## 7. Pseudocode

```
girdi: gözlem o, önceki ufuk h_prev, gecikme modeli M
durum ← decode(o)                                   # yalnızca gözlem
için her görünür nesne i:  (a_i, k_i, D_i, κ_i, ψ_i, μ_i, u_i, V_i, φ_i) → w_i
için her h ∈ ℋ:
    R(h), K(h) ← ufuk dışındaki acil ağırlıkların toplamı
    (ĉ, ĉ_q) ← M.predict(h)
    L(h) ← λ_c·ĉ/B + λ_b·max(0, ĉ_q − θB)²/B²
    S(h) ← λ_s·|idx(h) − idx(h_prev)|
h_ham ← argmin_h  R+K+L+S
eğer h_ham < h_prev:   sayaç++ ;  h ← h_prev  (sayaç < patience ise)  değilse h_ham
aksi:                  sayaç ← 0 ;  h ← h_ham
gerekçe ← kod(h, h_ham, R, K, L, S)
(a, bilgi) ← CEMPlanner[h].plan(o)                  # mevcut planlayıcı
M.update(h, ölçülen_süre)
```

Ufuk değişince CEM sıcak başlangıç dağılımı kırpılır veya düzgün dağılımla
uzatılır. Her ufuk için ayrı `CEMPlanner` örneği vardır; ağırlıklar paylaşılır.

## 8. Ablasyonlar ve kontroller

| Ajan | Fark |
|---|---|
| `ahmpc` | tam algoritma |
| `ahmpc_norisk` | `R ≡ 0` |
| `ahmpc_nocomplexity` | `K ≡ 0` (meyve/çatışma yok sayılır) |
| `ahmpc_nolatency` | `L ≡ 0`, gecikme geri bildirimi yok |
| `ahmpc_nohysteresis` | `λ_s = 0`, `patience = 0` |
| `ctrl_random` | ufuk ℋ'den rastgele (uyarlanabilirliğin değil, karışımın etkisini ölçer) |
| `ctrl_nearest` | basit eşik: en yakın çöpün temasını kapsayan en küçük ufuk |

`ctrl_*` olmadan "adaptiflik" ile "farklı ufukların karışımı" ayrıştırılamaz.

## 9. Deney protokolü (akademik güvenilirlik)

| Küme | Seed | Kullanım |
|---|---|---|
| `tune` | 4.910.000+ | parametre ayarı |
| `dev` | 4.900.000+ | geliştirme karşılaştırması (önceki 10 ortak seed dahil) |
| `final` | 6.000.000+ | mühürlü, bir kez kullanılan taze küme |

`main` (4.000.000+), val/test ve 20000/50000 seed'leri kodda reddedilir.
Final kümesi `--make-final-seeds N` ile **bir kez** oluşturulur; SHA-256 ile
mühürlenir, yalnızca bir deneye atanabilir, ikinci küme ayrılamaz (seed seçimi
sonuca göre kaydırılamaz). Final koşusu donmuş `--ah-config` ve
`--confirm-final` ister, `--variant` kabul etmez.

**Önerilen ön-kayıt (sonuçları görmeden yazın):**

* H1 (birincil): AH-MPC skoru H8 ve H10'a göre *eşdeğerlik-altı değil*
  (güven aralığı alt sınırı > −%3). Raporda `non_inferior` alanı.
* H2 (birincil): ortalama gecikme ve bütçe aşım oranı H10 ve H16'dan düşük.
* H3 (keşifsel): skorda üstünlük. Güç hesabı için dev koşusundaki eşleştirilmiş
  fark standart sapmasını kullanın; %2–3'lük farklar için gereken seed sayısı
  genellikle yüzleri bulur. **10 seed'de H8/H10/H16 arasındaki farklar büyük
  olasılıkla gürültü düzeyindedir.**
* İki birincil karşılaştırma için Holm düzeltmesini raporda elle uygulayın;
  `summary.json` karşılaştırmaları düzeltilmemiştir ve `n < 8` için hüküm
  vermez (`insufficient_n`).

**Ayar kuralı (önceden):** `tune` seed'lerinde, p95 gecikmesi `0,85·B`'yi
aşmayan varyantlar arasında ortalama skoru en yüksek olanı seç; eşitlikte
(skor farkı bir standart hatadan küçükse) düşük gecikmeliyi seç. Seçilen
parametreleri `ah_frozen.json` olarak dondurun.

## 10. Varsayılan parametreler (tümü a priori, ayarlanmamış)

`horizons=(4,6,8,10)`, `margin=10`, `softness=8`, `latent_weight=0,3`,
`fruit_baseline=1`, `conflict_window=12`, `lead_steps=3`, `urgency_scale=0,5`,
`risk_weight=complexity_weight=1`, `latency_weight=6`, `latency_barrier=400`,
`headroom=0,8`, `quantile_z=1,64`, `switch_cost=0,3`, `down_patience=2`.

## 11. Bilinen sınırlılıklar

1. **Hiperparametreler öğrenilmiş değil**; ufuk dağılımı `latency_weight`,
   `lead_steps`, `switch_cost` değerlerine duyarlıdır (geliştirmede doğrudan
   gözlendi: `latency_weight` 6 → 30 iken seçim H8-ağırlıklıdan H4-ağırlıklıya
   kaydı). Varsayılanların iyi olduğu **kanıtlanmadı**.
2. **AH-MPC'nin sabit ufuktan iyi çıkacağı varsayılmamalı.** Seçici H4'e
   yatkındır; H4/H8 farkı gerçek oyunda ölçülecektir.
3. Nesne olayları bağımsız varsayılır; çok nesneli manevralar yalnızca `φ`
   ile yaklaşık temsil edilir. `μ_i` nesneleri tek tek ele alır.
4. Gecikme modeli doğrusaldır; CUDA'da çekirdek başlatma maliyeti nedeniyle
   küçük `h` için sapma olabilir. `measured` modu çalıştırmalar arasında
   birebir tekrarlanamaz (zamanlama gürültüsü); `fixed` modu tekrarlanabilir.
5. Başka işlemler GPU'yu kullanırken gecikme ölçümü ve dolayısıyla seçim
   etkilenir.
6. Sepet genişliği ve hızı senaryo sabitlerinden alınır (`normal`,
   `high_speed`, `trash_rain`, `chaos` için aynı). `narrow_basket` ve
   `slow_player` için gözlemde bu bilgi yoktur.
7. World Model yalnızca `normal` senaryosunda eğitildi; diğer senaryolar
   dağılım dışıdır, sonuçlar World Model başarısızlığını da yansıtabilir.
8. Her ufuk aynı CEM bütçesini (64 aday, 2 iterasyon) kullanır; kısa ufukta
   arama daha yoğundur. Bu, ufuk etkisi ile arama yoğunluğunu karıştırabilir.
9. Seçicinin davranışı geliştirme sırasında reaktif ajanın ürettiği
   durumlarda ve kısa bir checkpoint ile incelendi; sizin modelinizdeki ve
   MPC oyunundaki dağılım farklı olabilir.
10. Bütçe aşım oranı ve p99 raporlanır; **gerçek zaman garantisi yoktur**.
