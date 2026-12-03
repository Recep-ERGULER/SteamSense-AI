# ==========================================================================
# chat_common.py — Asistanın ortak sabitleri ve durumu
# --------------------------------------------------------------------------
# Oyuncu grubu ve konu adları, sohbet kalıpları, intent adları, seçili oyunu
# tutan bağlam değişkeni (active_game) ve veri hatası sınıfı.
# Diğer bütün chat_* modülleri buradan alır; kendisi hiçbirini almaz.
# ==========================================================================

import contextvars
import os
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


# ==========================================================
# METİN NORMALİZASYONU
# ==========================================================

# normalize_text ve kelime sınırlı eşleştirme src/text_utils.py içindedir.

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


# Hesaplanan cevabın her soruda aynı kalan uyarı/kaynak bölümü bu işaretten
# sonra gelir. Bu bölüm cevapta değil, arayüzde "Teknik detaylar" altında gösterilir.
NOTES_MARKER = "\n<!--steamsense-notes-->\n"


# 1 (varsayılan): Gemma hesaplanan sonucu yorumlayarak soruyu cevaplar.
# 0: eski düzen; Python cevabı önce gelir, Gemma açıklaması altta durur.
GEMMA_NARRATES = os.environ.get("STEAMSENSE_GEMMA_NARRATES", "1") != "0"


# Gemma'nın yorumlayarak anlattığı analizler (örnek yorum listeleri hariç).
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


# Başlangıç eşiğidir; gerçek doğrulama verileriyle ayarlanmalıdır.
MIN_MODEL_CONFIDENCE = 0.65


# ==========================================================
# VERİYİ YÜKLE
# ==========================================================

# Soru cevaplanırken seçili oyun. ask_chatbot bunu ayarlar; load_data,
# analysis_scope ve proje/tarih cevapları varsayılan olarak bunu kullanır.
_ACTIVE_GAME = contextvars.ContextVar("steamsense_active_game", default=DEFAULT_GAME)


# Soru cevaplanırken düşük bilgili ("anlamsız") yorumlar hariç mi tutulsun?
# Analizlerde kullanılan duygu sütunu (config.SENTIMENT_COLUMN = "final_sentiment").
# Eski veri dosyasında yoksa load_data Steam etiketinden kopyalar.
SENT = SENTIMENT_COLUMN


def sent_col(df) -> str:
    """Tabloda kullanılacak duygu sütunu: final_sentiment, yoksa steam_sentiment."""
    return SENT if SENT in df.columns else "steam_sentiment"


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
    "_EXCLUDE_NONINFORMATIVE",
    "DataUnavailableError",
    "active_game",
]

