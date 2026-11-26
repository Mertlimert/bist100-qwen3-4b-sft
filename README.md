# BIST 100 analiz ajanı modeli (Qwen3-4B, QLoRA ince ayar)

Bu repo, BIST 100 hisseleri için kanıta dayalı, eğitim amaçlı bir finansal analiz ajanında kullanılan **yerel dil
modelini** içerir. Model, `Qwen/Qwen3-4B-Instruct-2507` üzerine QLoRA ile ince ayar yapılmış halidir. CSE-481
Mühendislik Ekonomisi dönem projesi için geliştirilmiştir.

> Bu model yatırım tavsiyesi vermez ve fiyat tahmini yapmaz. Çıktıları eğitim amaçlıdır.

## Modelin amacı

Sistemin temel ilkesi: **LLM yorumlar ve açıklar, Python araçları hesaplar, harness denetler, backtest doğrular,
model yerel çalışır.** Bu model sistemin "hesaplayıcısı" değil, "yorumcusudur". Görevleri:

- kullanıcının Türkçe (ya da İngilizce) sorusunu anlamak ve analiz tarihini (`as_of`) belirlemek;
- hangi analiz adımlarının gerektiğini planlamak (JSON plan);
- doğru aracı doğru parametrelerle çağırmak (`rank_sector_relative_strength`, `test_weekday_pattern`,
  `detect_reversal_events`, `calculate_fundamental_change`, `run_backtest` ...);
- yalnızca araçların döndürdüğü sayılara atıf yaparak (E1, E2, ...) Türkçe açıklama yazmak;
- sonucu sınırlı bir eylem kümesinden vermek: `HOLD`, `WATCH`, `INVESTIGATE`, `POTENTIAL_CATCH_UP_CANDIDATE`,
  `TECHNICAL_REVERSAL_CANDIDATE`, `FUNDAMENTAL_IMPROVEMENT_CANDIDATE`, `REJECT_SIGNAL`, `ANALYSIS_UNSAFE`.

Model tek başına değil, araçları ve denetçileri olan bir harness (durum makinesi) içinde çalışmak üzere eğitildi.
Araçlar olmadan sorulan sorularda verdiği sayılara güvenilmemelidir. Sistemin kodu ve verisi bu repoda yoktur.

## Dosyalar

| Dosya | Boyut | Ne |
|---|---|---|
| `bistlab-q4b-sft-Q4_K_M.gguf.part0` | 1,36 GB | Hazır model (GGUF, Q4_K_M), 1. parça |
| `bistlab-q4b-sft-Q4_K_M.gguf.part1` | 1,13 GB | Hazır model, 2. parça |
| `adapter_model.safetensors`, `adapter_config.json` | 132 MB | LoRA ağırlıkları (PEFT), temel modele birleştirmek için |
| `SHA256SUMS` | | Sağlama özetleri |

GitHub'ın ücretsiz planında tek dosya en fazla 2 GB olabildiği için 2,5 GB'lık GGUF dosyası iki parçaya bölündü
(`split -b 1300M`). Kullanmadan önce birleştirin:

```bash
# Linux / macOS
cat bistlab-q4b-sft-Q4_K_M.gguf.part0 bistlab-q4b-sft-Q4_K_M.gguf.part1 > bistlab-q4b-sft-Q4_K_M.gguf
sha256sum bistlab-q4b-sft-Q4_K_M.gguf   # 524216ce1260da4f369031c0de658b20c0d818b77af6cddbf4343a3262694d31
```

```powershell
# Windows
cmd /c copy /b bistlab-q4b-sft-Q4_K_M.gguf.part0 + bistlab-q4b-sft-Q4_K_M.gguf.part1 bistlab-q4b-sft-Q4_K_M.gguf
Get-FileHash bistlab-q4b-sft-Q4_K_M.gguf -Algorithm SHA256
```

Dosyalar Git LFS ile saklanır; klonlamadan önce `git lfs install` çalıştırın.

## Çalıştırma (llama.cpp)

```bash
llama-server -m bistlab-q4b-sft-Q4_K_M.gguf -ngl 99 -c 16384 --jinja --port 8090
```

OpenAI uyumlu bir uç nokta açar (`http://127.0.0.1:8090/v1`). Projede sıcaklık 0 ve sabit tohum (42) kullanıldı;
Qwen3'ün düşünme modu kapalıdır (instruct modeli). Projede AMD RX 6650 XT (8 GB) üzerinde llama.cpp Vulkan ile
saniyede yaklaşık 85 token üretti.

LoRA ağırlıklarını kullanmak için: `Qwen/Qwen3-4B-Instruct-2507` (bf16) + PEFT ile birleştirin
(`merge_and_unload`), ardından llama.cpp'nin `convert_hf_to_gguf.py` ve `llama-quantize` (Q4_K_M) araçlarıyla GGUF'a
çevirin. Adaptör 4-bit `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit` kopyası üzerinde eğitildi ve bf16 asıl modele
birleştirildi.

## Eğitim

| | Değer |
|---|---|
| Temel model | `Qwen/Qwen3-4B-Instruct-2507` |
| Yöntem | QLoRA: 4-bit NF4 (çift nicemleme), bf16 hesap |
| LoRA | r = 16, alpha = 32, dropout 0; q/k/v/o/gate/up/down; 33 milyon eğitilebilir parametre (%0,8) |
| Eniyileyici | AdamW, öğrenme oranı 2e-4, kosinüs, %5 ısınma, gradyan kırpma 1,0 |
| Yığın | 1 örnek × gradyan biriktirme 8, 1 tur, 114 adım |
| En uzun örnek | 7.800 token; kayıp yalnız asistan çıktısında |
| Donanım | AMD RX 6650 XT 8 GB, ROCm 7.2, PyTorch 2.14, transformers 5.24, peft 0.22, bitsandbytes 0.50.2 |
| Süre | 519 dakika |
| Doğrulama kaybı | 0,473 → 0,199 |

**Veri: 910 örnek, reddederek örnekleme ile.** Öğretmen model (Qwen3-8B), son sistemle aynı harness içinde 360
eğitim sorusunu çözdü. Yalnız harness denetimlerinden geçen koşulardaki model çağrıları örnek oldu: cevaptaki her
sayı bir araç çıktısıyla eşleşti, politika denetimi geçti, beklenen araçlar çağrıldı, hatalı araç çağrısı yoktu.
Örnek türleri: START 200, PLAN 220, araç çağrısı 200, kapanış notu 30, açıklama 260. Sorular dört zorunlu senaryoyu
(sektör geride kalma, haftanın günü ve çok günlü örüntüler, teknik dönüşler, çeyreklik temel veri ve fiyat tepkisi)
ve makro, haber, değerleme, kural/güvenlik sorularını kapsar. Eğitim verisi bu repoda yoktur.

**Neden bu temel model?** İnce ayarsız 4 modelin aynı harness'te 30 soruyla yarışında Qwen3-4B-Instruct-2507 en az
hatalı araç çağrısını yaptı (koşuların %10'u; diğer Qwen modellerinde %27-43) ve en hızlısıydı (medyan 38 sn).
Ayrıca 8 GB kartta eğitilebilecek boydaydı.

## Sonuçlar

Eğitimden önce dondurulmuş 276 soruluk test seti, aynı harness kodu ile:

| Metrik | Temel model | İnce ayarlı |
|---|---|---|
| Cevapta beklenen anahtar sayılar | %63,0 | **%70,0** |
| ... eğitimde hiç görülmeyen soru tipleri | %42,9 | **%60,7** |
| Beklenen araçlar çağrıldı | %89,1 | %89,5 |
| ... eğitimde hiç görülmeyen soru tipleri | %85,7 | **%100** |
| İlk denemede denetimden geçen cevap | %69,6 | **%73,2** |
| Hatalı araç çağrısı (çağrıların payı) | **%3,9** | %5,6 |
| Sayısal halüsinasyon / ileri tarihli bilgi | 0 / 0 | 0 / 0 |

Aynı model, sonradan iyileştirilen harness ile aynı 276 soruda anahtar sayılarda %84,0'a ulaştı. Kodu görmemiş 75
soruluk bir sette 161/179 anahtar sayıyı buldu. Bu ikinci artış modelden değil, harness'teki düzeltmelerden gelir.

## Bilinen sınırlamalar

- Test turlarında modelden kaynaklanan 39 hata türü kaydedildi: araç ya da argüman uydurma, doğru sayıyı yanlış
  metrik/dönem adıyla yazma, kendi kanıtıyla çelişen sonuç (ör. p ≥ 0,05 iken "fark var"), sayı yazımı ve işaret
  hataları, veri varken "hesaplanamaz" deme. Sistemde bunların çoğu deterministik denetçilerle yakalanır; model tek
  başına bu korumalara sahip değildir.
- Eğitim verisi öğretmen modelin davranışıdır; öğretmenin zayıf olduğu soru tiplerinde (ör. piyasa rejimi) model de
  zayıftır.
- 8 GB kartta en uzun 36 açıklama örneği eğitilemedi.
- Veri 18.11.2026'da biten BIST verisiyle eğitildi; model piyasa bilgisi içermez, sayıları araçlardan alması gerekir.

## Lisans

Temel model Qwen3-4B-Instruct-2507, Apache License 2.0 ile yayımlanmıştır. Bu repodaki ince ayarlı ağırlıklar da
Apache License 2.0 ile paylaşılır (`LICENSE`).
