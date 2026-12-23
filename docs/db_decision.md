# Depolama kararı: tick/bar verisi ve replay engine

Tarih: 5 Ekim 2026. Hazırlayan: Claude (Sonnet 5.5). Sonraki adım (replay engine) bu dokümana göre yazıldı.

## 1. Karar

**Veritabanı sunucusu kullanma. Dosya tabanlı iki katman kullan:**

1. **Yazma katmanı (satır bazlı, append-only):** Canlı akıştan gelen ham aggTrade'ler, zstd ile sıkıştırılmış çerçevelerden oluşan bir günlük dosyasına (WAL) eklenir. Çökmeye dayanıklı, ekleme dışında hiçbir şey yapmaz.
2. **Depolama katmanı (kolon bazlı):** Her saat dolunca günlük, `exchange=…/date=…/hour=…` altında tek bir **Parquet (zstd, delta kodlamalı)** segmentine çevrilir. Parquet'i DuckDB, pandas, Polars ve Arrow C++ okur. Segmentler aynen bulut nesne depolamaya (S3 uyumlu) yüklenir.

Replay engine segmentleri saat sırasıyla okuyup sembolleri zaman damgasına göre birleştirir.

Kullanıcının "row bazlı, güçlü sıkıştırmalı append-only veritabanı" isteği şöyle karşılandı: satır bazlı kısım yazma günlüğü, güçlü sıkıştırma ise segmentlerde. Tek bir veritabanı iki işi birden iyi yapmıyor ve bu iş yükü (yaz, sonra sırayla oku) bir sunucu gerektirmiyor.

**Ham tick saklanabilir.** Kullanıcı ham tick'in saklanamayacağını varsaymıştı. Ölçüm tersini gösteriyor (bölüm 2): tüm Binance USDT-M perp evreni (737 sembol) günde yaklaşık 51 milyon aggTrade, Parquet ile ~0,5 GB/gün. Bar'lar ham veriden her zaman yeniden üretilebilir. Özellikle run bar'lar (EWMA durumu var) ve eşik değişiklikleri için ham veri saklamak daha esnek. Bar'lar ayrıca saklanabilir ama boyutu önemsiz (bölüm 2).

KARAR NET: evet

## 2. Kendi ölçümüm (gerçek Binance verisi)

Betik: `research/storage_probe.py`. Örnek: 5 Ekim 2026 ~22:46–22:56 (UTC+3), 600 sn, 737 sembol (TradFi dahil), **303.431 aggTrade** (875.192 gerçek işlem, aggTrade başına ortalama 2,88).

| Biçim | Bayt / aggTrade (zstd 3) | Not |
|---|---|---|
| CSV + zstd | 16,7 | |
| Sabit satır (51 B) + zstd | 16,0 | satır bazlı günlük bu |
| Parquet (zstd 3) | 12,6 | düz float/int |
| Parquet (zstd 3, delta + byte-stream-split) | 10,3 | önerilen |
| Kolon + delta + ölçekli tamsayı + zstd 3 | 5,1 | özel biçim, zstd 19 ile 4,1 |

- Günlük hacim, borsanın kendi 24 saatlik işlem sayısından (147 milyon işlem) ve ölçülen oran (2,88 işlem/aggTrade) ile hesaplandı: **~51 milyon aggTrade/gün**. 10 dakikalık örnek ×144 = 43,7 milyon, yani uyumlu (akşam saati biraz düşük).
- Günlük boyut (tüm evren): Parquet delta **~0,52 GB**, düz Parquet 0,65 GB, özel kolon biçimi 0,26 GB, CSV+zstd 0,85 GB.
- Özel kolon biçimi Parquet'ten 2 kat küçük ama mutlak fark küçük: bir yılda ~95 GB'a karşı ~190 GB. Bulutta bu fark ayda yaklaşık 0,7 $ (B2). Bu yüzden özel biçim yazmaya değmiyor, açık format avantajı daha değerli. Gerekirse sonradan eklenir.
- Replay okuma: DuckDB ile Parquet'ten zaman sırasıyla (`ORDER BY ts, agg_id`) 303 bin satır 0,049 sn (yaklaşık 6 milyon satır/sn). Özel kolon biçiminin zstd çözme süresi 0,012 sn (yaklaşık 25 milyon satır/sn). İkisi de replay için yeterli: canlı akış ~600 satır/sn.
- Bar satırı: Parquet'te ~36 bayt/satır (ham 120). 737 sembol × 6 bar türü × günde 50 bar = 221 bin satır = **7,9 MB/gün**.

Sınırlar: Tek bir 10 dakikalık örnek. Sembol başına bloklar küçük (ortalama ~400 satır), tam gün blokları delta+zstd için daha iyi sıkışır, yani gerçek boyutlar büyük ihtimalle biraz daha küçük (ölçülmedi). Sadece Binance Futures aggTrade. Emir defteri (L1/L2) hiç ölçülmedi, o 10–100 kat daha büyük olabilir.

## 3. Dış kaynaklar ve güven seviyeleri

Reddit'e erişemedim (araç engelli, Chrome eklentisi bağlı değildi). Bu bölümde Reddit kanıtı yok. Kaynaklar blog, forum ve resmi doküman.

| İddia | Kaynak | Güven |
|---|---|---|
| 163,59 milyar satır alım-satım/teklif verisi ClickHouse'ta, ZSTD(9), ReplacingMergeTree, tarihe göre bölümlü, tek 7950X + 128 GB iş istasyonunda, SPY için 1,89 milyar satırı ~1,35 sn'de tarıyor. Sıkıştırma oranı yazılmamış | [rafalkwasny.com](https://rafalkwasny.com/clickhouse-tick-store) | Orta (bireysel blog, ölçüm sayıları var, boyut yok) |
| Çoğu durumda Parquet öneriliyor. Küçük veri ve backtest için düz dosyalar, üretim için ClickHouse, QuestDB, kdb+. Sıkıştırma ya da hız sayısı yok | [timestored.com](https://www.timestored.com/data/store-market-tick-data) | Orta-düşük (rehber, sayı yok) |
| Parquet'te ekleme = yeni dosya eklemek. 500 GB CSV yaklaşık 50 GB Parquet. DuckDB günde 600 GB+ Parquet işliyor. Çok tarih alanı olan veride bölümleme zor | [Hacker News](https://news.ycombinator.com/item?id=43890324) | Düşük (anekdot) |
| TimescaleDB sıkıştırma açıkken tick için yeterli ve sağlam (i7, 16 GB). Zerodha'dan biri ClickHouse öneriyor. 500 enstrüman, günlük L2 ≈ 1,2–1,6 GB | [Kite forum](https://kite.trade/forum/discussion/2078/suggest-me-a-database-to-store-tick-data) | Düşük (anekdot) |
| ClickHouse, InfluxDB, kdb+, TimescaleDB için yüksek frekanslı veri benchmark'ı. Özet: kdb+ en yüksek performans. Sıkıştırma sayıları arama özetlerinde çelişkili (ClickHouse için "100%'e yakın" ile "1:10"), PDF metnini okuyamadım | [arXiv 2301.12561](https://arxiv.org/abs/2301.12561) | Düşük (sayılar doğrulanamadı) |
| ClickHouse için fiyat sütununa Gorilla+ZSTD, zaman damgasına DoubleDelta+ZSTD öneriliyor (zaman damgası 10–50×, fiyat 5–15× iddiası) | [oneuptime blog özeti](https://oneuptime.com/blog/post/2026-03-31-clickhouse-compression-codecs-comparison/view) | Düşük (üçüncü taraf özeti) |
| ClickHouse yerel Windows kurulumu listelenmiyor, Docker yolu var | [ClickHouse kurulum](https://clickhouse.com/docs/install) | Yüksek (resmi doküman) |
| QuestDB: ZFS ile LZ4/zstd sıkıştırma. Parquet'e dönüştürüp nesne depolamaya koyma (arama özeti). Windows durumu okunamadı | [QuestDB sıkıştırma](https://questdb.com/docs/guides/compression-zfs/) | Orta (kısmi) |
| ArcticDB: quant odaklı, istemci tarafı veritabanı, sürümleme ve ekleme destekli. Lisans: kaynak açık (ücretsiz), Pro ve Enterprise kademeli. Windows ve S3 durumu sayfada yok | [arcticdb.io](https://arcticdb.io/) | Orta (kısmi) |
| kdb+ topluluk lisansı koşulları | Okunamadı (sayfa 404) | Yok |
| TimescaleDB sıkıştırma dokümanı | Okunamadı (bağlantı koptu) | Yok |

Not: Dış kaynakların hiçbiri bu proje (çok sembollü kripto aggTrade, Windows, bulut yedek) için doğrudan ölçüm vermiyor. Karar ağırlıklı olarak kendi ölçümüme ve bir kısıta (sunucu işletmeye gerek yok) dayanıyor.

## 4. Karşılaştırma

| Aday | Sıkıştırma | Append-only | Replay (sıralı okuma) | Windows | İşletme yükü | Bulut taşıma | C++ okuma |
|---|---|---|---|---|---|---|---|
| **Parquet + DuckDB (seçilen)** | Ölçüldü: 10,3 B/aggTrade | Yeni dosya = ekleme | Ölçüldü: ~6 M satır/sn | Evet | Sunucu yok | Dosyalar olduğu gibi | Arrow C++ (ağır bağımlılık ama standart) |
| Özel kolon + delta + zstd | Ölçüldü: 5,1 B | Segment ekleme | Ölçüldü: ~25 M satır/sn | Evet | Kendi kodum | Dosyalar | Çok kolay (zstd + toplam) |
| Satır WAL (zstd çerçeve) | Ölçüldü: 16 B | Doğası gereği | Ölçüldü değil, sıralı | Evet | Çok düşük | Dosya | Çok kolay |
| ClickHouse | Üçüncü taraf, çelişkili | Evet | Hızlı tarama | Yerel değil (Docker/WSL) | Sunucu | Kendi biçimi | İstemci kütüphanesi |
| TimescaleDB | Üçüncü taraf: iyi ama ClickHouse/Influx'tan zayıf | Sıkıştırılmış chunk'a ekleme kısıtlı olabilir (doğrulanamadı) | Orta | Docker/WSL | Sunucu (Postgres) | Dump | libpq |
| QuestDB | ZFS ya da Parquet | Evet | Hızlı | Okunamadı | Sunucu | Parquet (arama özeti) | Var |
| kdb+ / KDB-X | Güçlü (üçüncü taraf) | Evet | En hızlı (arXiv özeti) | Okunamadı | Sunucu, q dili | Kendi biçimi | C API |
| ArcticDB | Okunamadı | Evet | Orta | Okunamadı | İstemci tarafı | Nesne depolama | Python odaklı |
| SQLite | Sıkıştırma yok | Evet | Yavaş | Evet | Yok | Dosya | Evet |

## 5. Reddedilenler

- **ClickHouse, TimescaleDB, QuestDB, kdb+:** Hepsi sunucu işletmeyi gerektiriyor. Windows'ta ClickHouse ve Timescale için Docker/WSL şart. Ölçülen hacim (günde yarım GB) bu ölçekte bir sunucuyu haklı çıkarmıyor. Veri bir gün 100 kat artarsa (emir defteri, çok borsa) tekrar değerlendir: o zaman ClickHouse ya da QuestDB mantıklı.
- **ArcticDB:** Quant'lara özel ve ilgi çekici ama lisans, Windows ve S3 desteğini doğrulayamadım. Python'a bağımlı olması C++ planıyla çelişebilir.
- **SQLite:** Sıkıştırma yok, satır başına bayt maliyeti yüksek.
- **Özel kolon biçimi (şimdilik):** 2 kat küçük ama mutlak kazanç küçük, bakım yükü var. Replay C++'a taşınınca ve okuma hızı darboğaz olunca yeniden bak.

## 6. Replay engine arayüz gereksinimleri

- **Veri düzeni:** `data/trades/exchange=<id>/date=YYYY-MM-DD/hour=HH/part-0.parquet`. UTC. Her segment kapalı bir saat aralığı. Segment içinde `symbol, agg_id` sıralı.
- **Şema:** `symbol` (string, sözlük), `agg_id` (int64), `price` (float64), `qty` (float64), `first_id` (int64), `last_id` (int64), `ts` (int64, ms), `is_sell` (bool). Çoklu borsa için `exchange` bölüm anahtarı. Aggregate olmayan borsalarda `agg_id` işlem kimliği, `first_id = last_id = agg_id`.
- **Sıralama garantisi:** Replay çıktısı `(ts, agg_id, symbol)` sırasına göre deterministik olmalı. Segmentler saat sırasıyla işlenir, saat içinde seçilen semboller zaman damgasına göre sıralanır.
- **Okuma API'si:** `read_trades(path, symbols, start_ms, end_ms)` üreteci. Sembol ve zaman filtresi Parquet satır grubu istatistiklerine itilir.
- **Çıktı:** Canlı feed ile aynı tuple (`symbol, agg_id, price, qty, first_id, last_id, ts, is_sell`), Worker kuyruğuna basılır. Böylece `pradolab/workers.py` ve bar builder'lar değişmeden çalışır.
- **Hız modları:** olabildiğince hızlı; gerçek zaman 1×; N×. Zaman ölçeği `ts` farklarından hesaplanır.
- **Bozuk/eksik veri:** `agg_id` boşluğu mevcut davranışı tetikler (yarım bar atılır). Eksik saat segmenti uyarı loglar ve atlar, replay durmaz. Bozuk günlük çerçevesi (CRC hatası) atlanır ve sayılır.
- **Kayıt (recorder):** Hata canlı akışı bloklamamalı. Toplu yaz, çökmeye dayanıklı: önce geçici dosya, sonra yeniden adlandırma.
- **Doğruluk testi:** Canlı çıktı ile aynı veriden replay edilen bar'lar bire bir aynı olmalı.

## 7. Riskler

- **OneDrive:** Proje klasörü `C:\Users\ulkee\OneDrive\...` altında. Veri klasörünü OneDrive dışına koy (örn. `C:\tgdata`), yoksa GB'larca veri OneDrive'a senkronize olmaya çalışır.
- **C: alanı:** ~135 GB boş. Sadece Binance Parquet ile yaklaşık 260 gün, çok borsada aylar. Bulut yüklemesi ve yerel temizlik (hot/cold) gerekli, bkz. `docs/storage_cost.md`.
- **Küçük dosya sorunu:** Saatlik segment ve günlük birleştirme bunu çözer. Çok sembol ve çok borsa için dosya sayısını izle.
- **Şema değişimi:** Başka borsalar farklı alan verir (ccxt işlem kimliği string olabilir). `exchange` bölümü ve ayrı şema sürümü ekle.
- **Zaman damgası güvenilirliği:** Bazı borsalarda saat birimi bozuk ya da saniyeye yuvarlı (anket raporuna bak). Kayıtta hem borsa `ts` hem yerel alım zamanı sakla.
- **Ölçüm temsil gücü:** Tek bir 10 dakikalık örnek.
- **Reddit boşluğu:** Reddit görüşleri okunamadı. Chrome eklentisi bağlanırsa bu doküman Reddit kanıtıyla güncellenebilir.
