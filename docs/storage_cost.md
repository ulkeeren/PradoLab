# Uzun vadeli depolama maliyeti

Tarih: 5 Ekim 2026. Ölçüm betiği: `research/storage_probe.py`, sonuç: `research/storage_probe.json`. Biçim ve karar gerekçesi: `docs/db_decision.md`.

## Sonuç

- **Ham tick saklanabilir.** Tüm Binance USDT-M perp evreni (737 sembol, TradFi dahil) günde yaklaşık 51 milyon aggTrade üretiyor. Parquet (zstd, delta) ile **~0,52 GB/gün**, yıllık ~190 GB.
- **Bar'lar önemsiz boyutta:** 737 sembol × 6 bar türü × günde 50 bar = 7,9 MB/gün. Günde 500 bar ile bile 79 MB/gün.
- **Asıl belirsizlik borsa sayısı.** Anketteki diğer borsaların bildirilen hacimlerinden tahminle toplam **~1,5–3,4 GB/gün** (Parquet delta). Bunun büyük kısmı tahmin hatası ve her borsanın işlem granülaritesine bağlı.
- **C: diskin (~135 GB boş) çok borsada birkaç ayda dolar.** Bulut ise ucuz: 1 TB ayda **~7–23 $** (B2'den S3'e). Zor olan para değil, yükleme ve yerel temizlik düzeni.

## Ölçüm (gerçek veri)

600 sn, 737 sembol, 303.431 aggTrade, 5 Ekim 2026 akşamı.

| Biçim | Bayt / aggTrade | Tüm Binance perp evreni, GB/gün |
|---|---|---|
| CSV + zstd | 16,7 | 0,85 |
| Parquet zstd 3 | 12,6 | 0,65 |
| Parquet delta + zstd 3 | 10,3 | 0,52 |
| Özel kolon + delta + zstd 3 | 5,1 | 0,26 |

Günlük hacim = borsanın bildirdiği 24 saatlik işlem sayısı (147 milyon) ÷ ölçülen işlem/aggTrade oranı (2,88) = 51 milyon aggTrade/gün.

## Çoklu borsa tahmini

Anketteki (A/B seviyesi, canlı akışı olan) borsaların bildirilen toplam spot+swap hacimlerinden toplam hacim ~115 milyar $/gün (Binance hariç, mantık testini geçenler). Binance perp'te ölçülen oran: 0,84 milyon aggTrade / milyar $. Bu oranla:

| Senaryo | Satır/gün | Parquet delta | Özel kolon | 3 ay | 6 ay | 12 ay (Parquet delta) | 135 GB dolma süresi |
|---|---|---|---|---|---|---|---|
| Alt sınır (diğer borsalar da aggTrade gibi birleşik) | 148 M | 1,5 GB/gün | 0,75 GB/gün | 138 GB | 277 GB | 555 GB | ~89 gün |
| Üst sınır (diğerleri tek tek işlem, ×2,9 satır) | 331 M | 3,4 GB/gün | 1,7 GB/gün | 309 GB | 618 GB | 1,24 TB | ~40 gün |

Çok kaba tahmin: hacim başına işlem sayısı borsadan borsaya çok değişir, bildirilen hacimler doğrulanmadı ve wash trading içerebilir. 2–3 kat sapma beklenmeli. Gerçek rakam için her borsada bir saatlik kısa kayıt yap ve ölçülen oranı kullan.

## Bulut maliyeti (resmi fiyat sayfalarından, 5 Ekim 2026)

| Hizmet | Depolama | Çıkış (indirme) | Not |
|---|---|---|---|
| Backblaze B2 | 6,95 $/TB-ay | Depolananın 3 katına kadar ücretsiz, sonra 0,01 $/GB | Minimum saklama süresi yok |
| Cloudflare R2 (Standard) | 0,015 $/GB-ay (15 $/TB) | Ücretsiz | 10 GB ücretsiz, Class A işlem 4,50 $/milyon |
| AWS S3 Standard | 0,023 $/GB-ay (23 $/TB) | 0,09 $/GB (ilk 100 GB/ay ücretsiz) | |
| AWS S3 Glacier Instant Retrieval | 0,004 $/GB-ay | 0,09 $/GB + geri alma ücreti olabilir | 90 gün minimum saklama (resmi sayfada özetlenmedi, kontrol et) |
| AWS S3 Glacier Deep Archive | 0,00099 $/GB-ay | geri alma saatler sürer | Replay için uygun değil |
| Hetzner Object Storage | Fiyat sayfadan okunamadı | 1 TB trafik dahil (sayfada) | |

Aylık maliyet (depolama):

| Boyut | B2 | R2 | S3 Std | S3 Glacier IR |
|---|---|---|---|---|
| 0,25 TB | 1,74 $ | 3,75 $ | 5,75 $ | 1,00 $ |
| 0,5 TB | 3,48 $ | 7,50 $ | 11,50 $ | 2,00 $ |
| 1 TB | 6,95 $ | 15,00 $ | 23,00 $ | 4,00 $ |
| 2 TB | 13,90 $ | 30,00 $ | 46,00 $ | 8,00 $ |

Sadece Binance perp, 12 ay (~190 GB): B2 ~1,3 $/ay, R2 ~2,9 $/ay. Çok borsa üst senaryosu 12 ay (~1,24 TB): B2 ~8,6 $/ay, R2 ~18,6 $/ay.

Çıkış ücretsiz olan hizmetler (R2, B2'nin ilk 3 katı) replay için önemli, çünkü veriyi tekrar tekrar okuyacaksın. S3 Standard'ta her tam okuma GB başına 0,09 $ çıkış maliyeti getirir.

## Öneri

1. Yazma: yerel `C:\tgdata` (OneDrive dışında). WAL + saatlik Parquet segmentleri.
2. Sıcak katman: son 30–60 gün yerelde (~15–30 GB Binance, çok borsada 45–200 GB).
3. Soğuk katman: kapanan günlük segmentleri Cloudflare R2 veya Backblaze B2'ye yükle (çıkış ücretsiz/ucuz), yükleme doğrulanınca yerelden sil. Bu adım otomatik script olmalı (henüz yazılmadı).
4. Bar'ları saklamak zorunlu değil, ham veriden üretilir. İstersen bar tablosunu ayrıca tut (<100 MB/gün).
5. Emir defteri (L1/L2) kaydetmeyi düşünürsen ayrıca ölç: bu rakamlar 10–100 kat büyüyebilir.

## Sınırlar

- Tek bir 10 dakikalık örnek, sadece Binance Futures aggTrade. Emir defteri ölçülmedi.
- Diğer borsaların boyutu hacimden tahmin, doğrudan ölçülmedi.
- Bulut fiyatları sayfa özetlerinden. Satın almadan önce güncel fiyat ve bölge kontrolü yap.
- Hetzner fiyatı okunamadı. S3 Glacier IR için minimum saklama ve geri alma ücretleri sayfa özetinde yoktu.
