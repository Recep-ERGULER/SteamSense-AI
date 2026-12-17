# ==========================================================================
# chat_common.py — Asistanın ortak sabitleri ve durumu
# --------------------------------------------------------------------------
# Oyuncu grubu ve konu adları, sohbet kalıpları, intent adları, seçili oyunu
# tutan bağlam değişkeni (active_game) ve veri hatası sınıfı.
# Diğer bütün chat_* modülleri buradan alır; kendisi hiçbirini almaz.
# ==========================================================================

import contextvars
import os
import re
from config import DEFAULT_GAME, EXCLUDE_NONINFORMATIVE, SENTIMENT_COLUMN, get_game


# ==========================================================
# SABİTLER
# ==========================================================

SEGMENTS = {
    "low": "Düşük Oynama Süresi",
    "medium": "Orta Oynama Süresi",
    "high": "Yüksek Oynama Süresi",
}


TOPIC_NAMES = [
    "Gameplay",
    "Content & Update Features",
    "Bugs & Technical Issues",
    "Graphics & Visuals",
    "UI & Quality of Life",
    "World Generation",
    "Performance",
]


GENERAL_TOPIC = "General / Other"


# Konu etiketleri veride İngilizce tutulur (model ve testler bu adları
# kullanır); arayüzde yalnızca Türkçe karşılıkları gösterilir.
TOPIC_TR = {
    "Gameplay": "Oynanış",
    "Content & Update Features": "İçerik ve Güncelleme Özellikleri",
    "Bugs & Technical Issues": "Hatalar ve Teknik Sorunlar",
    "Graphics & Visuals": "Grafik ve Görsellik",
    "UI & Quality of Life": "Arayüz ve Kullanım Kolaylığı",
    "World Generation": "Dünya Oluşturma",
    "Performance": "Performans",
    GENERAL_TOPIC: "Genel / Diğer",
}


def topic_tr(topic) -> str:
    """Konu etiketinin Türkçe adı (bilinmeyen etiket olduğu gibi döner)."""
    return TOPIC_TR.get(str(topic), str(topic))


# ==========================================================
# METİN NORMALİZASYONU
# ==========================================================

# Günlük konuşmalar modele gönderilmeden karşılanır.
SMALL_TALK = {
    "greeting": ["merhaba", "merhabalar", "selam", "selamlar", "slm", "mrb", "hey", "hello", "hi", "gunaydin", "iyi aksamlar", "iyi gunler", "selamun aleykum", "sa"],
    "how_are_you": ["nasilsin", "nasilsiniz", "naber", "nbr", "ne haber", "nasil gidiyor"],
    "thanks": ["tesekkurler", "tesekkur ederim", "cok tesekkur ederim", "cok tesekkurler", "sag ol", "sagol", "cok sag ol", "cok sagol", "eyvallah", "thanks"],
    "goodbye": ["gorusuruz", "hosca kal", "hoscakal", "bay bay", "bye", "iyi geceler", "gorusmek uzere", "gorusuruz sonra"],
    "help": ["yardim", "yardim et", "ne yapabilirsin", "neler yapabilirsin", "nasil kullanilir", "hangi sorulari sorabilirim", "neler sorabilirim", "ne sorabilirim", "ne sorayim", "ne tur sorular sorabilirim", "hangi sorular sorulabilir", "bu asistan ne ise yariyor", "ne ise yariyorsun", "ne ise yarar"],
    "identity": ["kimsin", "sen kimsin", "sen nesin", "adin ne", "ismin ne"],
    "acknowledge": ["tamam", "tamamdir", "peki", "anladim", "olur", "ok", "okey", "yeterli", "bu kadar yeter"],
}


HELP_TEXT = (
    "Steam yorumlarını, oyuncu gruplarını ve güncelleme öncesi/sonrası tepkileri inceleyebilirim. "
    "Örneğin:\n\n- Toplam kaç yorum var?\n- Olumsuz yorumları göster."
    "\n- Oyuncu gruplarını karşılaştır.\n- Güncelleme öncesi ve sonrası tepkiler nasıl değişti?"
)


SOCIAL_ANSWERS = {
    "greeting": "Merhaba! Ben SteamSense AI. " + HELP_TEXT,
    "how_are_you": "Teşekkürler, yardımcı olmaya hazırım! Hangi oyuncu tepkilerini inceleyelim?",
    "thanks": "Rica ederim! Başka bir analiz yapmak istersen buradayım.",
    "goodbye": "Görüşürüz! İstediğinde analizlere devam edebiliriz.",
    "help": HELP_TEXT,
    "identity": "Ben SteamSense AI, Steam oyuncu yorumlarını analiz etmene yardımcı olan bir asistanım. " + HELP_TEXT,
    "acknowledge": "Tamam! Başka bir sorunu yazabilir veya yeni bir analiz isteyebilirsin.",
    "fallback": "Bu mesajla hangi analizi istediğini anlayamadım. " + HELP_TEXT,
}


ANALYSIS_INTENTS = {
    "review_count", "overall_sentiment", "before_after", "segment_sentiment",
    "segment_comparison", "top_complaints", "topic_analysis", "example_reviews",
    "comparison_report",
}


NOTES_MARKER = "\n<!--steamsense-notes-->\n"

GEMMA_NARRATES = os.environ.get("STEAMSENSE_GEMMA_NARRATES", "1") != "0"

NARRATED_INTENTS = ANALYSIS_INTENTS - {"example_reviews"}


def split_notes(text):
    """Hesaplanan cevabı (gövde, sabit notlar) olarak ikiye ayırır."""
    if NOTES_MARKER in text:
        body, notes = text.split(NOTES_MARKER, 1)
        return body.rstrip(), notes.strip()
    return text, ""


# Analiz bağlamı olan ama güvenle sınıflandırılamayan sorular.
# Bu intent SOCIAL_ANSWERS içinde olmadığı için Ollama'ya gitmez.
UNCLASSIFIED_ANALYSIS = "unclassified_analysis"

MIN_MODEL_CONFIDENCE = 0.65


# ==========================================================
# VERİYİ YÜKLE
# ==========================================================

# Soru cevaplanırken seçili oyun. ask_chatbot bunu ayarlar; load_data,
# analysis_scope ve proje/tarih cevapları varsayılan olarak bunu kullanır.
_ACTIVE_GAME = contextvars.ContextVar("steamsense_active_game", default=DEFAULT_GAME)

SENT = SENTIMENT_COLUMN


def sent_col(df) -> str:
    """Tabloda kullanılacak duygu sütunu: final_sentiment, yoksa steam_sentiment."""
    return SENT if SENT in df.columns else "steam_sentiment"


def _share(labels, label: str) -> float:
    # Oran yalnızca Positive/Negative etiketli satırlar üzerinden hesaplanır;
    # Unclear veya boş etiket paydaya girmez. Geçerli satır yoksa 0.0.
    labels = labels.astype(str)
    valid = labels[labels.isin(["Positive", "Negative"])]
    return float(valid.eq(label).mean() * 100) if len(valid) else 0.0


def positive_share(labels) -> float:
    """Duygu etiketi serisindeki olumlu yorum yüzdesi."""
    return _share(labels, "Positive")


def negative_share(labels) -> float:
    """Duygu etiketi serisindeki olumsuz yorum yüzdesi."""
    return _share(labels, "Negative")


def positive_rate(frame) -> float:
    """Tablodaki olumlu yorum yüzdesi (sent_col sütunundan)."""
    return positive_share(frame[sent_col(frame)])


def negative_rate(frame) -> float:
    """Tablodaki olumsuz yorum yüzdesi (sent_col sütunundan)."""
    return negative_share(frame[sent_col(frame)])


# Varsayılan config.EXCLUDE_NONINFORMATIVE; arayüzdeki seçenek ask_chatbot'a geçer.
_EXCLUDE_NONINFORMATIVE = contextvars.ContextVar(
    "steamsense_exclude_noninformative", default=EXCLUDE_NONINFORMATIVE
)


class DataUnavailableError(RuntimeError):
    """Seçili oyunun işlenmiş verisi yok, okunamıyor veya eksik sütunlu."""


def active_game() -> dict:
    """Şu an cevaplanan sorunun oyun kaydı (config.GAMES)."""
    return get_game(_ACTIVE_GAME.get())


# Bu modülün dışa açtığı adlar (chatbot.py hepsini yeniden dışa aktarır).
__all__ = [
    "SEGMENTS",
    "TOPIC_NAMES",
    "GENERAL_TOPIC",
    "SMALL_TALK",
    "HELP_TEXT",
    "SOCIAL_ANSWERS",
    "ANALYSIS_INTENTS",
    "NOTES_MARKER",
    "GEMMA_NARRATES",
    "NARRATED_INTENTS",
    "split_notes",
    "UNCLASSIFIED_ANALYSIS",
    "MIN_MODEL_CONFIDENCE",
    "_ACTIVE_GAME",
    "SENT",
    "sent_col",
    "positive_share",
    "negative_share",
    "positive_rate",
    "negative_rate",
    "_EXCLUDE_NONINFORMATIVE",
    "DataUnavailableError",
    "active_game",
]



# ==========================================================
# ÖRNEK YORUM LİSTESİNİ PARÇALARA AYIRMA
# ==========================================================

_REVIEW_ITEM = re.compile(r"(?m)^(?=\d+\. \[review_id:\s*\d+\])")
_REVIEW_ITEM_HEAD = re.compile(r"^(\d+)\. \[review_id:\s*(\d+)\]\s*")


def split_review_list(content):
    """Örnek yorum cevabını (başlık, [(sıra, review_id, metin)], son not) olarak böler.

    Yorum listesi yoksa ``None`` döner. Yorum metni boş satır içermez; ilk
    boş satırdan sonrası (ör. "Veri: ...") son not sayılır.
    """
    parts = _REVIEW_ITEM.split(str(content))
    if len(parts) < 2:
        return None

    header, items, footer = parts[0], [], ""
    for index, part in enumerate(parts[1:]):
        body = part
        if index == len(parts) - 2:
            body, _, rest = part.partition("\n\n")
            footer = rest.strip()
        match = _REVIEW_ITEM_HEAD.match(body.strip())
        if not match:
            return None
        items.append((int(match.group(1)), match.group(2), body.strip()[match.end():]))
    return header.strip(), items, footer
