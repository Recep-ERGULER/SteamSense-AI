# SteamSense AI

**Steam oyuncu yorumlarını analiz eden, güncelleme etkisini inceleyen ve doğal dilde soruları yanıtlayan bir destek uygulaması.**

<p align="center">
  <img src="docs/screenshots/steamsense-dashboard.png" alt="SteamSense AI genel bakış paneli" width="100%">
  <br>
  <sub>Genel bakış: güncelleme öncesi ve sonrası olumlu oran, haftalık değişim ve oyuncu memnuniyeti</sub>
</p>

<p align="center">
  <img src="docs/screenshots/steamsense-assistant.png" alt="SteamSense Asistan cevabı" width="70%">
  <br>
  <sub>Asistan: sayılar doğrudan veriden hesaplanır, Gemma yalnızca kısa bir yorum ekler</sub>
</p>

SteamSense AI, bir oyun güncellemesi çevresindeki Steam değerlendirmelerini inceler. Varsayılan oyun *No Man’s Sky* (**Worlds Part I**, 17 Temmuz 2024); ayrıca *Counter-Strike 2* (**The Armory**, 2 Ekim 2024), *Helldivers 2* (**Escalation of Freedom**, 6 Ağustos 2024) ile 02.12.2026'da eklenen 7 oyun daha (toplam 10 oyun, aşağıdaki tablo) desteklenir. Uygulama; oyuncu yorumlarını temizler, güncelleme öncesi ve sonrası dönemleri karşılaştırır, oyuncuları oynama süresine göre gruplar ve analiz sonuçlarını Streamlit arayüzünde sunar.

## Araştırma sorusu

> Worlds Part I güncellemesi oyuncu tepkilerini nasıl etkiledi? Tepkiler oyuncu gruplarına ve yorum konularına göre nasıl değişti?

## Öne çıkan özellikler

- Steam’den belirlenen tarih aralığı için oyun yorumlarını indirme
- Yorumları temizleme ve dilini belirleme
- Oyuncuları oynama süresine göre üç yaklaşık eşit gruba ayırma
- Güncelleme öncesi ve sonrası yorumları karşılaştırma
- Steam’in olumlu/olumsuz tavsiye etiketlerini analiz etme
- DistilBERT ile sentiment sınıflandırıcısı eğitme
- Konuları anahtar kelime ve anlamsal benzerlik yöntemleriyle sınıflandırma
- Türkçe doğal dil sorularını kural tabanlı yönlendirme ve çok dilli intent modeliyle yanıtlama
- Genel bakış, segment, konu, yorum ve chatbot ekranları sunma

### Desteklenen oyunlar

| Anahtar | Oyun | Güncelleme | Analiz kümesi (öncesi / sonrası) |
| --- | --- | --- | ---: |
| `nms` (varsayılan) | No Man’s Sky | Worlds Part I (17.07.2024) | 7.469 (651 / 6.818) |
| `cs2` | Counter-Strike 2 | The Armory (02.10.2024) | 8.919 (4.484 / 4.435) |
| `helldivers2` | Helldivers 2 | Escalation of Freedom (06.08.2024) | 9.365 (4.187 / 5.178) |
| `cyberpunk2077` | Cyberpunk 2077 | Update 2.2 (10.12.2024) | 8.468 (3.426 / 5.042) |
| `bg3` | Baldur's Gate 3 | Patch 7 (05.09.2024) | 10.488 (5.182 / 5.306) |
| `eldenring` | Elden Ring | Shadow of the Erdtree (21.06.2024) | 10.065 (4.956 / 5.109) |
| `dota2` | Dota 2 | 7.36 ve Crownfall Act II (23.05.2024) | 6.003 (2.951 / 3.052) |
| `rust` | Rust | The World Update 2.0 (03.10.2024) | 5.629 (2.454 / 3.175) |
| `apex` | Apex Legends | Season 22: Shockwave (06.08.2024) | 8.125 (4.846 / 3.279) |
| `pubg` | PUBG: Battlegrounds | Update 32.1 (09.10.2024) | 2.987 (1.351 / 1.636) |

Her oyunun verisi `data/<anahtar>/` klasöründedir (Git dışı). Analiz kümesi sayıları 06.12.2026 tarihli (etiket kontrolünden sonraki) `processed_reviews.csv` dosyalarındandır.

Oyun kayıtları `config.py` içindeki `GAMES` sözlüğündedir. Uygulamada oyun **kenar çubuğundaki "Oyun" listesinden** seçilir; listede yalnızca işlenmiş verisi (`processed_reviews.csv`) olan oyunlar görünür. Güncelleme tarihleri ve saatleri oyunların Steam duyurularından alındı (`source_url`); Elden Ring'de duyuru çıkıştan saatler sonra yazıldığı için dönem ayrımı gün başına göre yapılır. Chatbot'ta soruda oyunun adı geçerse (ör. *"CS2'de en çok ne şikâyet ediliyor?"*) o soru için o oyunun verisi kullanılır; seçili oyun değişmez.

Chatbot; genel sentiment, dönem karşılaştırması, oyuncu segmentleri, en sık şikâyetler, konu analizi, yorum sayısı ve örnek yorumlar hakkında soruları yanıtlayabilir.

## Teknoloji yığını

| Alan | Teknolojiler |
| --- | --- |
| Arayüz | Streamlit, Plotly |
| Veri işleme | Python, Pandas, NumPy |
| Makine öğrenmesi | scikit-learn, PyTorch |
| Metin modelleri | Hugging Face Transformers, Sentence Transformers |
| Veri kaynağı | Steam oyun yorumları |

## Veri ve yöntem

- Her oyunun veri penceresi güncelleme gününden **±30 gün**dür (`config.py`, `WINDOW_DAYS`). Örneğin No Man’s Sky (`Steam App ID: 275850`) için **17 Haziran – 15 Ağustos 2024**.
- Veriyi yeniden indirirseniz kullandığınız aralığı raporda belirtin.
- Yorum indirme betiğinin varsayılan dili: **İngilizce**
- Steam’in `recommended` alanı `Positive` veya `Negative` etiketi olarak kullanılır.
- Oyuncu segmentleri, veri kümesindeki oynama süresi dağılımının üç yaklaşık eşit gruba ayrılmasıyla oluşturulur: düşük, orta ve yüksek oynama süresi.
- Konu sınıflandırmasında performans, teknik sorunlar, grafikler, dünya üretimi, oynanış, güncelleme içeriği ve arayüz/yaşam kalitesi başlıkları kullanılır (tanımlar ve oyuna özel anahtar kelimeler: `src/topic_model.py`, `TOPIC_CONFIG` ve `GAME_TOPIC_KEYWORDS`).
- Sentiment modeli Steam tavsiye etiketlerinden öğrenir. `steam_sentiment` kaynak etiketi ile modelin `predicted_sentiment` tahmini farklı alanlardır ve sonuçlar yorumlanırken birbirine karıştırılmamalıdır.

### Kayıtlı model değerlendirmeleri

Repodaki `reports/duygu_modeli/sentiment_v2_metrics.json` ve `reports/intent_modeli/intent_metrics.json` dosyalarındaki son kayıtlar:

| Model | Accuracy | Macro F1 | Ek bilgi |
| --- | ---: | ---: | --- |
| Sentiment (DistilBERT, 10 oyun, `sentiment_distilbert_v2`) | 91.11% | 88.21% | Negative F1: 82.36%; Positive F1: 94.06%; test kümesi 8.608 yorum |
| Chatbot intent (çok dilli DistilBERT) | 70.00% | 68.75% | Weighted F1: 68.75% |

Bu değerler kayıtlı eğitim/ölçüm çalışmasının sonuçlarıdır; veri kümesi ve eğitim ayarları değiştiğinde yeniden hesaplanmalıdır. Sınıf dengesizliği nedeniyle accuracy tek başına yeterli bir başarı ölçütü değildir.

**02.12.2026: 10 oyunla yeniden eğitim.** Yalnızca NMS ile eğitilen ilk model diğer oyunlarda zayıftı (aynı test kümesinde NMS dışındaki 9 oyunun 6'sında negatif F1 %65'in altında). `python scripts/model/train_sentiment_multigame.py` 10 oyunun analiz kümesinden (en az 3 kelime, tekrar eden metinler bir kez, etiket `final_sentiment`) 57.384 yorumu %70 eğitim / %15 doğrulama / %15 test olarak ayırır; en iyi epoch doğrulama kümesine göre seçilir, test kümesi yalnızca sonda kullanılır. Yeni model `models/sentiment_distilbert_v2` (config'de seçili); ilk model karşılaştırmadan sonra silindi (`scripts/model/train_sentiment.py` ile yeniden üretilebilir). Test kümesinde (8.608 yorum) macro F1 %78,2 → **%88,2**, negatif F1 %65,1 → **%82,3**; 10 oyunun 9'unda daha iyi, NMS'te daha düşük (eski model NMS test yorumlarının bir kısmını eğitimde görmüştü). Oyun oyun tablo: `reports/duygu_modeli/sentiment_v2_karsilastirma.md`. Model değişince tahminleri yenilemek için `python scripts/model/refresh_sentiment_predictions.py`. Bu model oranlarda kullanılmaz (oranlar `final_sentiment` ile hesaplanır), yalnızca asistanın yanında not olarak gösterilir.

Veri hazırlamada (`src/preprocess.py`) yorumların içine gömülü ASCII/Unicode çizimleri metinden atılır; onay kutulu değerlendirme şablonları ("---{ Graphics }--- ☐ ... ☑ ...") ve oyunla ilgisiz hazır metinler (kedi çizimi, "her beğeniye ...") `sablon` nedeniyle analiz dışına alınır. Duygu modeline giden metinde uzatılmış karakterler ikiye indirilir ("SERVERSSSS" → "SERVERSS"); yorumun kendisi değişmez.

> **Bilinen sınırlama:** Seçili duygu modeli ayrı doğrulama kümesi kullanır, ancak intent eğitimi (`scripts/model/train_intent.py`) ve ilk NMS duygu modeli (`scripts/model/train_sentiment.py`) kullanmaz: test kümesi eğitim sırasında `eval_dataset` olarak da kullanılır, bu yüzden bu skorlar iyimser olabilir. Intent test kümesinde sınıf başına yalnızca 10 örnek vardır.

## Gereksinimler

- Python 3.10 veya üzeri önerilir (proje Python 3.13 ile de denenmiştir).
- Chatbot'un serbest sohbeti ve analiz yorumları için yerel **[Ollama](https://ollama.com)** ve `gemma3:4b` modeli gerekir. **Ollama zorunlu değildir:** kapalıysa veya model yüklü değilse panolar ve sayısal chatbot cevapları yine çalışır; sohbet mesajlarına hazır Türkçe cevap ve kısa bir bilgi notu verilir. Kenar çubuğundaki **"Sohbet modeli"** satırı Ollama'nın durumunu gösterir (hazır / kapalı / model yüklü değil).
- Gemma'nın yorum cümleleri ekrana çıkmadan Python tarafından denetlenir: hesaplanan sonuçta olmayan sayı, uydurma neden, veride olmayan çıkarım ("popülerliğin göstergesi" gibi) veya soruyu tekrar eden cümleler atılır.
- Paket kurulumu ve ilk model indirmeleri için internet bağlantısı gerekir.
- Modelleri eğitmek için yeterli disk alanı gerekir. GPU eğitimi hızlandırır; CPU ile çalışmak da mümkündür.

## Kurulum

Depoyu klonlayıp proje klasöründe PowerShell ile:

```powershell
git clone https://github.com/Recep-ERGULER/SteamSense-AI.git
cd SteamSense-AI
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

`requirements.txt` yalnızca `torch>=2.2.0` ister; doğrudan kurulursa pip genelde CPU sürümünü seçer. Bu yüzden NVIDIA GPU varsa önce CUDA'lı PyTorch kurulur (yukarıdaki komut, yaklaşık 2 GB indirme; proje Python 3.13 + `torch 2.14.1+cu130` ile denenmiştir). GPU yoksa bu satır atlanabilir, CPU sürümü de çalışır. Kurulumu kontrol etmek için:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Proje klasörü taşınır veya yeniden adlandırılırsa `.venv` eski yolu göstermeye devam eder; bu durumda `.venv` silinip yukarıdaki adımlarla yeniden oluşturulmalıdır.

İsteğe bağlı sohbet modeli:

```powershell
ollama pull gemma3:4b
```

Ollama'yı Başlat menüsünden açtıktan sonra modelin yüklü olduğunu kontrol etmek için:

```powershell
ollama list
```

İsteğe bağlı ortam değişkenleri:

| Değişken | Varsayılan | Açıklama |
| --- | --- | --- |
| `STEAMSENSE_OLLAMA_URL` / `STEAMSENSE_OLLAMA_MODEL` | yerel Ollama / `gemma3:4b` | Farklı Ollama adresi veya modeli |
| `STEAMSENSE_OLLAMA_KEEP_ALIVE` | `60m` | Modelin bellekte kalma süresi |
| `STEAMSENSE_OLLAMA_THREADS` | Ollama'nın seçimi | Gemma'nın kullanacağı CPU iş parçacığı sayısı |
| `STEAMSENSE_GEMMA_NARRATES` | `1` | `0` ise analiz cevaplarına Gemma yorumu eklenmez |
| `STEAMSENSE_TRANSLATOR` | `auto` | `gemma` ise yorum çevirisinde Google atlanır, yalnızca Gemma kullanılır |
| `STEAMSENSE_CHAT_LOG` | `1` | `0` ise sohbetler `logs/chat_history.jsonl` dosyasına kaydedilmez |
| `STEAMSENSE_DEBUG` | kapalı | `1` ise Gemma cevap denetiminin ayrıntıları konsola yazılır |

### Kişisel chatbot profili (isteğe bağlı)

Chatbot'un "Ben kimim?" veya "Bu projeyi kim geliştirdi?" gibi sorulara vereceği kişisel cevaplar kaynak kodda tutulmaz. Bunları kullanmak için `local_profile.example.json` dosyasını `local_profile.json` adıyla kopyalayıp düzenleyin. Bu dosya `.gitignore` kapsamındadır; yoksa chatbot kişisel bilgi içermeyen genel cevaplar verir. Dosya bozuksa (geçersiz JSON) uygulama çökmez: bozuk dosyanın bir kopyası `_yedekler\bozuk_profil\` altına alınır, asıl dosyaya dokunulmaz ve varsayılan metinlerle devam edilir.

## Çalıştırma

### 1. Chatbot intent modelini eğitin

Uygulama, intent modelini `models/intent_multilingual_bert/` konumundan ilk ihtiyaç anında yükler. Büyük model dosyaları depoya eklenmediği için modeli yerel olarak oluşturun:

```powershell
python scripts/model/train_intent.py
```

Eğitim verisi `data/intent_training.csv` dosyasında tutulur.

### 2. Steam yorumlarını indirin

Her oyunun veri penceresi güncelleme gününden **±30 gün**dür (`config.py`: `WINDOW_DAYS`, oyun kaydında `window_days`, `start_date`, `end_date`; `config.window_dates("cs2")` aralığı hesaplar). CS2 ve Helldivers 2 verisi 27.11.2026'da günlük üst sınır 185 yorumla yeniden indirildi:

```powershell
python scripts/veri/download_reviews.py --game cs2 --per-day-cap 185 --max-reviews 20000
python scripts/veri/download_reviews.py --game helldivers2 --per-day-cap 185 --max-reviews 20000
```

02.12.2026'da eklenen 7 oyun da aynı ayarlarla indirildi (`--game cyberpunk2077`, `bg3`, `eldenring`, `dota2`, `rust`, `apex`, `pubg`). Bazı oyunlarda günde 185'ten az İngilizce yorum olduğu için yorum sayıları farklıdır (PUBG 3.732, Rust 6.699 ham yorum). Etiket kontrolü bütün oyunlarda aynı yöntemle yapıldı (aşağıya bakın).

Varsayılan oyun No Man's Sky için `python scripts/veri/download_reviews.py` yeterlidir. Özel tarih aralığı örneği:

```powershell
python scripts/veri/download_reviews.py --start 2024-06-17 --end 2024-08-16 --max-reviews 20000 --language english
```

Ham veri `data/<oyun>/raw_reviews.csv` konumuna kaydedilir (NMS: `data/nms/`). Dosya zaten varsa önce `raw_reviews.backup.csv` olarak yedeklenir. Geçici Steam hataları (HTTP 429/5xx, bağlantı kopması) birkaç kez beklenerek yeniden denenir; indirme yine de yarıda kalırsa toplanan yorumlar `raw_reviews.partial.csv` dosyasına yazılır ve mevcut ham veri değiştirilmez. Yerel yorum dosyaları `.gitignore` kapsamındadır ve GitHub’a eklenmez.

### 3. Veriyi hazırlayın

```powershell
python scripts/veri/prepare_data.py
```

Bu işlem boş yorumları ayıklar, dönem ve oyuncu segmentlerini ekler, konu sınıflandırması yapar, DistilBERT tahminini ekler, ardından **duygu etiketlerini metne göre kontrol eder** ve analiz kümesini ayırır. Başka oyun için: `python scripts/veri/prepare_data.py --game helldivers2`.

#### Duygu etiketi düzeltmesi (`final_sentiment`)

Steam'in "tavsiye ediyorum" işareti bazen metinle çelişir (ör. *"I hate this game"* + tavsiye; şaka ya da ironi). `src/label_correction.py`:

1. Her yoruma hazır İngilizce duygu modeli uygulanır (`models/sentiment_roberta_siebert`, `siebert/sentiment-roberta-large-english`; sonuçlar `data/<oyun>/text_sentiment_cache.csv`).
2. Model Steam etiketine ≥ %95 güvenle karşı çıkıyorsa, metinde güçlü bir olumsuz/olumlu ifade etiketle çelişiyorsa (*hate this game, worst game, don't buy, uninstall, refund, waste of money* / *masterpiece, highly recommend, 10/10* …) ya da 1–2 kelimelik yorumun sözlükteki duygusu Steam etiketine tersse, yorum **çelişki adayı** olur.
3. **Yapay zekâ ile etiket kontrolü:** çelişki adayları, analiz dışı kalan yorumlar ve dil filtresinin İngilizce saymadığı yorumlar bir yapay zekâ modeli tarafından tek tek okundu. Kural: metin yazarın Steam seçimiyle açıkça çelişiyorsa (*"i hate this game"* + tavsiye) etiket metne göre çevrilir; karışık veya şakalı yorumlarda yazarın kendi Steam seçimi geçerli kalır; anlamlı bir görüş içeren kısa yorumlar (*"very realistic"*) analize alınır; İngilizce olduğu hâlde dil tespitinin kaçırdığı yorumlar geri eklenir. Kararlar `data/<oyun>/label_review.csv` dosyasındadır (`review_id`, metin özeti `text_hash`, `final_label`, `english`, kontrol türü). Ayrıca her oyundan rastgele 300 yorumluk kör bir örneklem okunarak kalan hata oranı ölçüldü. Kararlar değişirse `python scripts/veri/refinalize.py --game <oyun>` modelleri çalıştırmadan son dosyaları yeniden yazar.
4. `final_sentiment`: yapay zekânın metne göre çevirdiği yorumda yeni etiket (`label_source = yz_duzeltme`), duygusu anlaşılamayan yorumda `Unclear` (`belirsiz`), diğer bütün durumlarda Steam etiketi (`steam`). Yapay zekânın okuduğu satırlarda `label_check = yz` yazar. Orijinal `steam_sentiment` sütunu değişmez. 1–2 kelimelik ve duygu kelimesi içermeyen yorumlar ("space", "meow") doğrudan belirsiz sayılır.

Bütün oranlar, z-testleri, grafikler ve asistan `final_sentiment` kullanır (`config.SENTIMENT_COLUMN`).

#### Analiz dışı bırakılan yorumlar

Şu yorumlar `processed_reviews.csv` dosyasına yazılmaz; silinmeden, `exclude_reason` sütunuyla `data/<oyun>/excluded_reviews.csv` dosyasına ayrılır: 3 harften kısa (`az_harf`: *gg*, *W*, *ok*), hiç harf yok (`harf_yok`: *10/10*), sembol/ASCII çizimi (`sembol`), karakter veya kelime tekrarı (`tekrar_karakter`, `tekrar_kelime`) ve duygusu anlaşılamayan (`belirsiz_duygu`: duygu kelimesi içermeyen 1–2 kelimelik yorumlar ve elle belirsiz denenler). *good game*, *great game* gibi kısa ama duygusu açık yorumlar analizde kalır (önceki 3 kelime kuralı kaldırıldı). Bu yüzden kenar çubuğundaki "Anlamsız yorumları hariç tut" seçeneği de kaldırıldı. Oynama süresi grupları analiz kümesi üzerinde yeniden hesaplanır.

İlk çalıştırmada konu analizi için Sentence Transformers modeli indirilebilir.

### 4. Sentiment modelini isteğe bağlı olarak eğitin

Sentiment eğitimi için önce oyunların `prepare_data.py` adımı tamamlanmış olmalıdır. Seçili model 10 oyunun analiz kümesiyle eğitilir; ardından işlenmiş verideki tahminler yenilenir:

```powershell
python scripts/model/train_sentiment_multigame.py
python scripts/model/refresh_sentiment_predictions.py
```

Yalnızca NMS ile eğitilen ilk model `python scripts/model/train_sentiment.py` ile yeniden üretilebilir. Eğitim ölçümleri `reports/duygu_modeli/` klasörüne kaydedilir. Yorum metni içerebilen tahmin CSV dosyaları GitHub’a eklenmez.

### 5. Uygulamayı başlatın

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Uygulama sanal ortamdaki Streamlit 1.40.2 ile çalışır. Global Python'daki farklı bir Streamlit sürümüyle açılırsa arayüz bozulacağı için (asistan paneli sayfanın üstüne açılır) uygulama başlamaz ve bu komutu gösterir.

Arayüzde genel bakış, oyuncu segmentleri, konu ve şikâyet analizi ve yorumlar sayfaları bulunur. **Asistan** (chatbot) ayrı bir sayfa değildir: her sayfada sağ üst köşedeki *Asistan* tuşu sağda sabit bir sohbet paneli açar. Sohbet geçmişi sayfa değişince korunur; sorular seçili oyunun verisiyle cevaplanır; cevaplar akış hâlinde gelir ve her cevabın altında *Teknik detaylar* bölümü vardır. Çeviri dili seçicisi yalnızca çeviri yapılan bölümlerde (Genel Bakış'taki *Son yorumlar*, *Yorumlar* sonuç tablosu, örnek yorum içeren sohbet) başlığın sağında durur. Bağlantıyla açılış: `http://localhost:8501/?oyun=cs2&asistan=1`. Açık temalı arayüzün renkleri, kart stilleri ve grafik düzeni `src/ui_theme.py` ve `.streamlit/config.toml` dosyalarındadır. Uygulama için seçili oyunun `processed_reviews.csv` dosyası gereklidir; dosya yoksa, bozuksa veya gerekli sütunlar eksikse uygulama çökmek yerine ne yapılacağını Türkçe olarak yazar ve başka bir oyuna geçmeyi önerir. Intent modeli yoksa uygulama yine açılır; chatbot kural tabanlı yönlendirmeyle çalışır ve sınıflandıramadığı analiz sorularında sorulabilecek konuları listeler.

Not: Paneldeki ve asistandaki oranlar düzeltilmiş duygu etiketinden (`final_sentiment`) hesaplanır. Yorumlar tablosunda Steam etiketi ve etiket kaynağı da gösterilir. Eğitilen DistilBERT modelinin tahmini (`predicted_sentiment`) işlenmiş veriye eklenir ancak oranlarda kullanılmaz.

## Testler

Model, Ollama veya internet gerektirmeyen birim testleri (149 test; `tests/test_game_selection.py` 10 oyunun kaydını ve her oyunun cevabının kendi verisinden geldiğini kontrol eder; `tests/test_stability.py` hata yönetimini, düşük bilgili yorum işaretini, oyun geçişini ve her oyun/sayfa için asistan açık/kapalı Streamlit `AppTest` duman testini; `tests/test_label_correction.py` etiket düzeltmeyi ve analiz dışı ayrımı içerir):

```powershell
python -m unittest discover -s tests -t .
```

Chatbot soru yönlendirme testi (işlenmiş veri gerekmez; kural dışı sorular için intent modelini kullanır):

```powershell
python scripts/chatbot/test_chatbot_router.py
```

Gerçekçi kullanıcı sorularından oluşan soru bankası testi (405 soru; `tests/data/chatbot_questions_games.psv` soruda oyun adı geçen 40 soruyu ve beklenen oyunu içerir; işlenmiş veriler gerekir, Ollama çağrıları testte kapatılır):

```powershell
python scripts/chatbot/test_chatbot_questions.py
```

Sorular `tests/data/chatbot_questions.psv` (ana set) ve `tests/data/chatbot_questions_holdout.psv` (kurallar ayarlanırken bakılmayan doğrulama seti) dosyalarındadır. Her satır beklenen intent ve filtreleri (oyuncu grubu, dönem, duygu, konu) içerir.

## Proje yapısı

```text
.
├── app.py                       # Streamlit uygulaması
├── config.py                    # Oyun, tarih ve dosya yolları
├── .streamlit/config.toml       # Streamlit tema ayarları
├── data/
│   ├── intent_training.csv      # Chatbot intent eğitim verisi
│   ├── translations_cache.json  # Yorum çevirisi önbelleği (Git dışı, ilk çeviride oluşur)
│   ├── nms/                     # No Man's Sky verisi (Git dışı): her oyun klasöründe
│   │   ├── raw_reviews.csv          # Steam'den inen ham yorumlar
│   │   ├── processed_reviews.csv    # temizlenmiş analiz kümesi (arayüz ve asistan bunu kullanır)
│   │   ├── excluded_reviews.csv     # analiz dışı bırakılan yorumlar + neden
│   │   ├── text_sentiment_cache.csv # RoBERTa metin duygusu önbelleği
│   │   └── label_review.csv  # Yapay zekâ ile etiket kontrolü kararları
│   ├── cs2/                     # Counter-Strike 2 verisi (Git dışı)
│   └── helldivers2/ ...         # Helldivers 2 ve diğer 7 oyunun verisi (Git dışı)
├── models/                      # Yerel modeller (Git dışı)
│   ├── sentiment_distilbert_v2/     # seçili duygu modeli (10 oyun)
│   ├── intent_multilingual_bert/    # asistanın niyet modeli
│   └── sentiment_roberta_siebert/   # etiket kontrolü için hazır İngilizce model
├── reports/                     # Ölçümler ve raporlar (içerik: reports/README.md)
│   ├── duygu_modeli/            # seçili duygu modelinin test sonuçları ve karşılaştırma
│   └── intent_modeli/           # seçili niyet modelinin ölçümleri
├── scripts/                     # Komut satırı betikleri (içerik: scripts/README.md)
│   ├── veri/                    # indirme, hazırlama, etiket kontrolü
│   ├── model/                   # eğitim ve model ölçümü
│   └── chatbot/                 # asistan testleri ve değerlendirme setleri
├── src/                         # Analiz, modeller ve chatbot mantığı
│   ├── chatbot.py               # ana akış: ask_chatbot, takip soruları, Gemma açıklaması
│   ├── chat_common.py           # ortak sabitler ve seçili oyun bağlamı
│   ├── chat_games.py            # sorudaki oyunu bulma (ad, takma ad, güncelleme adı)
│   ├── chat_parsing.py          # sorudan grup, dönem, duygu, konu, örnek sayısı çıkarma
│   ├── chat_rules.py            # soru türü kuralları (rule_intent)
│   ├── chat_answers.py          # veriden sayı, oran, z-testi ve rapor cevapları
│   ├── chat_extras.py           # oyun karşılaştırma, olmayan oyun, yöntem cevapları
│   ├── conversation.py          # yerel Gemma sohbeti ve filtreleri
│   ├── hybrid_intent.py         # kural + intent modeli birleşimi
│   ├── chat_log.py              # sohbet kaydı (logs/chat_history.jsonl)
│   ├── stream_pacer.py          # cevapların akış hızı
│   ├── local_profile.py         # kişisel chatbot profili okuma
│   ├── steam_fetcher.py         # Steam yorum indirme
│   ├── preprocess.py            # temizleme, dil, dönem, segment, analiz dışı ayrım
│   ├── topic_model.py           # konu tanımları ve sınıflandırma
│   ├── sentiment_model.py       # DistilBERT tahmini ve RoBERTa metin duygusu
│   ├── sentiment_training.py    # duygu modeli eğitiminin ortak parçaları
│   ├── label_correction.py      # final_sentiment ve analiz dışı ayrımı
│   ├── translator.py            # yorum çevirisi (Google / Gemma, önbellekli)
│   ├── text_utils.py            # metin yardımcıları
│   └── ui_theme.py              # arayüz renkleri ve kart stilleri
├── tests/                       # Birim testleri (unittest)
│   └── data/                    # soru bankaları; degerlendirme/ altında 8 ölçüm seti
├── logs/                        # Çalışma kayıtları (Git dışı): veri_hazirlama, egitim, chatbot_testleri ...
├── _yedekler/                   # Taşınan dosyalar, veri yedekleri, GERI_DONUS.md (Git dışı)
├── local_profile.example.json   # Kişisel chatbot profili şablonu
├── requirements.txt
└── README.md
```

Uygulama seçili oyunun `data/<oyun>/processed_reviews.csv` dosyasını bekler; örnek veriye otomatik geçmez.

## GitHub’da izlenmeyen yerel dosyalar

Kök dizindeki `.gitignore`, sanal ortamları, sır/ortam dosyalarını, yerel Steam verilerini, eğitilmiş model ağırlıklarını, yorum içerebilen tahmin çıktılarını ve yorum çevirisi önbelleğini (`data/translations_cache.json`) dışarıda bırakır. Sentetik `data/intent_training.csv`, soru bankaları ve küçük ölçüm dosyaları (`reports/duygu_modeli/`, `reports/intent_modeli/`) depodadır.

## Akademik kullanım notu

Steam’in `recommended` alanı, kullanıcının tavsiye tercihidir; insan tarafından doğrulanmış duygu analizi etiketi olarak değerlendirilmemelidir. DistilBERT bu etiketi tahmin etmeyi öğrenir. Ayrıca güncelleme sonrası hotfix’ler ve diğer oyun değişiklikleri yorumları etkileyebileceğinden, araştırma raporunda veri tarih aralığı açıkça belirtilmelidir.
