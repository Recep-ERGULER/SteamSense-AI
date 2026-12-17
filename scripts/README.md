# Betikler

Hepsi proje klasöründen çalıştırılır, ör. `python scripts/veri/prepare_data.py --game cs2`.

## veri/ — veri toplama ve hazırlama

| Betik | Ne yapar |
| --- | --- |
| `download_reviews.py` | Steam'den bir oyunun İngilizce yorumlarını indirir (`--game`, `--per-day-cap`) |
| `prepare_data.py` | Temizlik, dil filtresi, konu, duygu tahmini, yapay zekâ etiket kararlarının uygulanması (`data/<oyun>/label_review.csv`); `processed_reviews.csv` ve `excluded_reviews.csv` yazar |
| `refinalize.py` | Modelleri çalıştırmadan son etiketleri ve analiz dışı ayrımı yeniden yazar |

## model/ — eğitim ve ölçüm

| Betik | Ne yapar |
| --- | --- |
| `train_sentiment_multigame.py` | Seçili duygu modelini 10 oyunla eğitir (`models/sentiment_distilbert_v2`) |
| `refresh_sentiment_predictions.py` | Model değişince işlenmiş verideki tahminleri yeniler |
| `evaluate_sentiment_games.py` | Seçili duygu modelinin oyun bazlı skoru |
| `train_sentiment.py` | İlk model (yalnızca NMS); ortak eğitim parçaları `src/sentiment_training.py` içinde |
| `train_intent.py` | Asistanın niyet modeli (`data/intent_training.csv`) |

## chatbot/ — asistan testleri

| Betik | Ne yapar |
| --- | --- |
| `test_chatbot_questions.py` | Soru bankası testi; `--files` ile `tests/data/degerlendirme/` setleri |
| `test_chatbot_router.py` | Kural/model yönlendirme testi |
| `test_gemma_intent.py` | Emin olunamayan sorularda Gemma sınıflandırmasının doğruluğu; `--log` ile kayıttaki anlaşılamayan sorular |
| `generate_eval_questions.py` | `tests/data/degerlendirme/` ölçüm setlerini üretir |
| `build_chat_vocabulary.py` | Yazım hatası düzeltici için `src/chat_vocabulary.txt` |
