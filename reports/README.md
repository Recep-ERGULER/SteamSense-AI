# Raporlar

Seçili modellerin güncel ölçümleri. Yorum metni içerebilen tahmin dosyaları
(`*predictions*.csv`) Git'e eklenmez.

| Klasör | İçerik | Üreten betik |
| --- | --- | --- |
| `duygu_modeli/` | 10 oyunla eğitilen DistilBERT: test metrikleri (`sentiment_v2_metrics.json`; asistanın "Model ne kadar doğru?" cevabı bunu okur), eski modelle oyun oyun karşılaştırma (`sentiment_v2_karsilastirma.md`), eğitim/doğrulama/test ayrımı (`sentiment_v2_split.csv`, yalnızca yorum kimliği) | `scripts/model/train_sentiment_multigame.py` |
| `intent_modeli/` | Asistanın seçili niyet modeli (`models/intent_multilingual_bert`) ölçümleri | `scripts/model/train_intent.py` |

Eski raporlar (ilk NMS modeli, intent v2 denemesi, 27 Kasım veri düzeltme
raporu, çalışma notları) yerel arşivde: `_yedekler/2026-12-02_kullanilmayanlar/reports/`.
