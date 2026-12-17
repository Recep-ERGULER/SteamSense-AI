# ==========================================================================
# gemma_intent.py — Emin olunamayan sorularda Gemma ile soru türü tahmini
# --------------------------------------------------------------------------
# Kurallar soruyu tanımazsa ve intent modeli eşiğin altında kalırsa
# classify_question bu modüle başvurur. Gemma yalnızca soru türünü
# (intent) seçer; sayıları yine Python hesaplar.
# Gemma'nın cevabı JSON şemasıyla sınırlanır ve izin verilen türlerden
# biri değilse kullanılmaz. Kapatmak için: STEAMSENSE_GEMMA_INTENT=0
# ==========================================================================

import json
import os
from typing import Optional

import requests

from src.conversation import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_KEEP_ALIVE, _ollama_options

GEMMA_INTENT_ENABLED = os.environ.get("STEAMSENSE_GEMMA_INTENT", "1") != "0"
UNCLEAR = "belirsiz"

# Gemma'ya gösterilen soru türleri. Anahtarlar chat_common.ANALYSIS_INTENTS ile aynı.
INTENT_DESCRIPTIONS = {
    "overall_sentiment": "Oyuncuların genel olarak memnun olup olmadığı, olumlu/olumsuz oranı, genel tepki.",
    "before_after": "Güncellemeden önce ve sonra olumlu oranın nasıl değiştiği, güncellemenin etkisi.",
    "comparison_report": "Güncelleme öncesi-sonrası değişimin oyuncu gruplarıyla birlikte ayrıntılı raporu.",
    "segment_sentiment": "Sadece TEK bir oyuncu grubunun (az, orta veya çok oynayanlar) durumu ya da memnuniyeti; soruda bir grup adı geçer.",
    "segment_comparison": "Oyuncu gruplarının birbiriyle karşılaştırılması: hangi grup daha memnun, oynama süresine göre fark var mı.",
    "top_complaints": "Oyuncuların en çok neden şikâyet ettiği, neyi sevmediği, ana sorunlar.",
    "topic_analysis": "Belirli bir konunun (performans, grafik, hatalar, oynanış vb.) ne kadar konuşulduğu ve nasıl değerlendirildiği.",
    "example_reviews": "Gerçek oyuncu yorumlarından örnek gösterme.",
    "review_count": "Kaç yorum olduğu, yorum sayısı.",
}

EXAMPLES = [
    ("güncellemeden sonra işler nasıl gitti", "before_after"),
    ("oyuncular oyunu beğenmiş mi", "overall_sentiment"),
    ("insanları en çok ne rahatsız etmiş", "top_complaints"),
    ("yeni başlayanlarla eski oyuncular arasında fark var mı", "segment_comparison"),
    ("grafikler hakkında ne düşünülüyor", "topic_analysis"),
    ("birkaç kötü yorum okuyabilir miyim", "example_reviews"),
    ("güncelleme sorunları çözmüş mü", "before_after"),
    ("orta seviye oyuncuların durumu ne", "segment_sentiment"),
    ("en memnun oyuncu grubu hangisi", "segment_comparison"),
    ("oyunun fiyatı ne kadar", UNCLEAR),
    ("veriyi hangi tarihlerden topladınız", UNCLEAR),
    ("az önce istediğimi neden vermedin", UNCLEAR),
]


def _schema():
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": list(INTENT_DESCRIPTIONS) + [UNCLEAR]},
        },
        "required": ["intent"],
    }


def build_messages(question: str):
    kinds = "\n".join(f"- {key}: {text}" for key, text in INTENT_DESCRIPTIONS.items())
    examples = "\n".join(
        f'Soru: "{q}" -> {{"intent": "{i}"}}' for q, i in EXAMPLES
    )
    system = (
        "Bir Steam yorum analizi asistanı için soru sınıflandırıcısısın. "
        "Kullanıcının Türkçe sorusunu aşağıdaki türlerden TEK birine ata. "
        "Soru bu türlerden hiçbirine açıkça uymuyorsa veya emin değilsen "
        f'"{UNCLEAR}" yaz. Projenin yöntemi, veri kaynağı, tarih aralığı ya da '
        "önceki mesaja yapılan itiraz gibi sorular bu türlere girmez, onlar da "
        f'"{UNCLEAR}". Sadece JSON döndür, açıklama yazma.\n\n'
        f"Türler:\n{kinds}\n\nÖrnekler:\n{examples}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f'Soru: "{question.strip()}"'},
    ]


def parse_reply(content: str) -> Optional[str]:
    """Gemma'nın JSON cevabından izin verilen bir intent çıkarır, yoksa None."""
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    intent = data.get("intent")
    if intent in INTENT_DESCRIPTIONS or intent == UNCLEAR:
        return intent
    return None


def classify_with_gemma(question: str, timeout=(2, 30)) -> Optional[str]:
    """Soru türünü Gemma'ya sorar.

    Dönüş: INTENT_DESCRIPTIONS anahtarlarından biri, "belirsiz" ya da
    Gemma kapalı/ulaşılamaz/geçersiz cevap verdiyse None.
    """
    if not GEMMA_INTENT_ENABLED or not question or len(question) > 600:
        return None
    payload = {
        "model": OLLAMA_MODEL,
        "messages": build_messages(question),
        "stream": False,
        "format": _schema(),
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": _ollama_options(temperature=0, num_predict=40, num_ctx=2048),
    }
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(OLLAMA_URL, json=payload, timeout=timeout)
            response.raise_for_status()
            content = response.json().get("message", {}).get("content", "")
    except (requests.exceptions.RequestException, ValueError, AttributeError):
        return None
    return parse_reply(content)
