# ==========================================================================
# hybrid_intent.py — Soru türü (intent) modeli
# --------------------------------------------------------------------------
# Çok dilli DistilBERT intent modelini ilk ihtiyaçta yükler ve kuralların
# çözemediği soruları sınıflandırır. Güveni düşükse 'anlaşılamadı' döner.
# ==========================================================================

from functools import lru_cache

from config import INTENT_MODEL_DIR
from src.text_utils import normalize_text, contains_any, contains_term


# ==========================================================
# MODEL
# ==========================================================

@lru_cache(maxsize=1)
def get_intent_model():
    """Intent modelini ilk ihtiyaçta bir kez yükler.

    Model import anında yüklenmediği için model klasörü eksik olsa bile
    uygulama açılır; chatbot kural tabanlı yönlendirmeyle çalışmaya devam eder.
    """
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )

    if not INTENT_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Intent modeli bulunamadı: {INTENT_MODEL_DIR}. "
            "Önce scripts/model/train_intent.py çalıştırın."
        )

    tokenizer = AutoTokenizer.from_pretrained(INTENT_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(INTENT_MODEL_DIR)
    model.eval()

    return torch, tokenizer, model


# ==========================================================
# KURAL TABANLI INTENT KONTROLÜ
# ==========================================================

def rule_based_intent(text: str):

    t = normalize_text(text)

    # ======================================================
    # 1. ÖRNEK YORUM
    # ======================================================

    example_patterns = [
        "ornek yorum",
        "yorum goster",
        "yorum getir",
        "yorum ver",
        "yorumlari goster",
        "yorumlari getir",
        "gercek yorum",
        "bir kac yorum",
        "birkac yorum",
    ]

    if contains_any(t, example_patterns):
        return "example_reviews"

    # ======================================================
    # ORTAK KELİME GRUPLARI
    # ======================================================

    segment_words = [
        "az oynayan",
        "cok oynayan",
        "dusuk oynama",
        "orta oynama",
        "yuksek oynama",
        "uzun sure oynayan",
        "yeni oyuncu",
        "deneyimli oyuncu",
        "oyuncu grubu",
        "oyuncu gruplari",
        "segment",
    ]

    specific_topic_words = [
        "performance",
        "performans",
        "fps",
        "lag",
        "stutter",
        "bug",
        "bugs",
        "crash",
        "glitch",
        "teknik sorun",
        "grafik",
        "graphics",
        "visual",
        "gorsel",
        "world generation",
        "dunya uretimi",
        "gezegen uretimi",
        "terrain",
        "biome",
        "gameplay",
        "oynanis",
        "combat",
        "exploration",
        "kesif",
        "content",
        "icerik",
        "expedition",
        "ui",
        "arayuz",
        "interface",
        "inventory",
        "menu",
    ]

    amount_words = [
        "kac",
        "ne kadar",
        "sayisi",
        "orani",
        "yuzde",
    ]

    # ======================================================
    # 2. ÖNCE / SONRA
    # ======================================================

    if (
        (contains_term(t, "once") and contains_term(t, "sonra"))
        or contains_term(t, "oncesi ve sonrasi")
        or contains_term(t, "onceki ve sonraki")
    ):
        return "before_after"

    change_words = [
        "artti mi",
        "azaldi mi",
        "degisti mi",
        "daha memnun",
        "daha olumlu",
        "daha olumsuz",
        "iyilesti mi",
        "kotulesti mi",
    ]

    if (
        (
            contains_term(t, "guncellemeden sonra")
            or contains_term(t, "guncellendikten sonra")
            or contains_term(t, "yamadan sonra")
        )
        and contains_any(t, change_words)
    ):
        return "before_after"

    # ======================================================
    # 3. SEGMENT KARŞILAŞTIRMA
    # ======================================================

    group_comparison_patterns = [
        "hangi oyuncu grubu",
        "hangi grup daha",
        "hangi segment daha",
        "en olumlu oyuncu grubu",
        "en olumsuz oyuncu grubu",
        "en negatif oyuncu grubu",
        "en memnun oyuncu grubu",
        "en az memnun oyuncu grubu",
    ]

    if contains_any(t, group_comparison_patterns):
        return "segment_comparison"

    comparison_words = [
        "karsilastir",
        "kiyasla",
        "hangisi daha",
        "gruplar arasinda",
        "segmentler arasinda",
    ]

    if (contains_any(t, comparison_words) and contains_any(t, segment_words)):
        return "segment_comparison"

    # ======================================================
    # 4. BELİRLİ BİR KONU HAKKINDA SAYI SORUYORSA
    #
    # Örn:
    # "Güncellemeden sonra buglardan şikayet eden kaç yorum var?"
    # ======================================================

    if (
        contains_any(t, specific_topic_words)
        and contains_any(t, amount_words)
    ):
        return "topic_analysis"

    # ======================================================
    # 5. ŞİKAYET ANALİZİ
    #
    # Örn:
    # "Yüksek oynama süreli oyuncular en çok neden
    # şikayet etmiş?"
    # ======================================================

    complaint_words = [
        "sikayet",
        "neden sikayet",
        "rahatsiz",
        "elestiri",
        "neden negatif",
        "neden olumsuz",
        "neden memnun degil",
        "neyi sevmemis",
        "en buyuk problem",
        "en buyuk sorun",
        "hangi sorunlar",
    ]

    if contains_any(t, complaint_words):
        return "top_complaints"

    # ======================================================
    # 6. GENEL KONU ANALİZİ
    # ======================================================

    topic_words = [
        "hangi konu",
        "hangi konular",
        "konu dagilimi",
        "topic",
        "tema",
        "temalar",
        "ne hakkinda",
        "nelerden bahsediyor",
        "neler konusulmus",
        "en cok ne konusulmus",
    ]

    if contains_any(t, topic_words):
        return "topic_analysis"

    # ======================================================
    # 7. SEGMENT SENTIMENT
    # ======================================================

    if contains_any(t, segment_words):
        return "segment_sentiment"

    # ======================================================
    # 8. GENEL SENTIMENT
    # ======================================================

    overall_words = [
        "genel olarak",
        "genel gorus",
        "sevildi mi",
        "begenildi mi",
        "iyi karsilandi",
        "iyi karsilanmis",
        "memnun mu",
        "genel tepki",
        "olumlu mu",
        "olumsuz mu",
        "nasil degerlendiriyorsun",
        "nasil degerlendirildi",
        "nasil degerlendirilmis",
        "iyi degerlendirildi",
        "iyi olarak degerlendirildi",
        "iyi olarak degerlendirilmis",
        "olumlu degerlendirildi",
        "olumlu olarak degerlendirildi",
        "iyi mi kotu mu",
        "basarili mi",
        "basarili olmus mu",
        "guncelleme nasil",
        "guncelleme iyi mi",
        "guncelleme kotu mu",
        "update nasil",
        "genel degerlendirme",
        "guncellemeyi nasil bulmuslar",
        "oyuncular guncellemeyi nasil bulmus",
    ]

    if contains_any(t, overall_words):
        return "overall_sentiment"

    # Hiçbir güçlü kural yoksa DistilBERT karar verecek.
    return None


# ==========================================================
# DISTILBERT TAHMİNİ
# ==========================================================

# Transformer modelini kullanarak metnin hangi niyete (intent) ait olduğunu tahmin eder.
def model_intent(text: str):

    torch, tokenizer, model = get_intent_model()

    # Metni modelin anlayabileceği sayısal tokenlara dönüştürür.
    # PyTorch formatında çıktı üretir ve metni en fazla 128 token ile sınırlar.
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)

    # Tahmin sırasında gradyan hesaplamasını kapatarak bellek kullanımını azaltır.
    with torch.no_grad():
        # Tokenları modele göndererek tahmin çıktılarını alır.
        outputs = model(**inputs)

    # Modelin ham çıktılarını (logits) olasılık değerlerine dönüştürür.
    probabilities = torch.softmax(outputs.logits, dim=-1)[0]

    # En yüksek olasılığa sahip sınıfın indeksini belirler.
    predicted_id = int(torch.argmax(probabilities))

    # Tahmin edilen sınıfın güven skorunu alır.
    confidence = float(probabilities[predicted_id])

    # Sınıf indeksini modelde tanımlanan niyet etiketine dönüştürür.
    intent = model.config.id2label[predicted_id]

    # Tahmin edilen niyeti ve güven skorunu döndürür.
    return intent, confidence


# ==========================================================
# HİBRİT TAHMİN
# ==========================================================

# Kural tabanlı sistem ile Transformer modelini birlikte kullanarak niyet tahmini yapar.
def predict_intent(text: str):

    # Metni önceden tanımlanmış kurallarla kontrol eder.
    rule_intent = rule_based_intent(text)

    # Kural tabanlı sistem bir niyet bulursa model hiç çalıştırılmaz.
    # Böylece gereksiz çıkarım yapılmaz ve model yoksa da kural çalışır.
    if rule_intent is not None:
        return {
            "intent": rule_intent,
            "source": "rule",
            "model_intent": None,
            "model_confidence": None,
        }

    # Kural eşleşmesi bulunamazsa Transformer modelinin tahminini kullanır.
    model_prediction, model_confidence = model_intent(text)

    return {
        "intent": model_prediction,
        "source": "distilbert",
        "model_intent": model_prediction,
        "model_confidence": round(model_confidence, 4),
    }
