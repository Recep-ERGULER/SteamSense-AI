# ==========================================================================
# chat_parsing.py — Sorudan anlam çıkarma
# --------------------------------------------------------------------------
# Selamlaşma ayırma, analiz sorusu olup olmadığı, oyuncu grubu, dönem, duygu,
# konu, istenen örnek sayısı, çeviri isteği ve İngilizce soru tespiti.
# ==========================================================================

import re
from difflib import get_close_matches
from typing import Optional
from config import GAMES
from src.text_utils import normalize_text, contains_any
from src.chat_common import GENERAL_TOPIC, SEGMENTS, SMALL_TALK


# ==========================================================
# METİN NORMALİZASYONU
# ==========================================================

def conversation_text(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", normalize_text(text)).strip()


def split_small_talk(question: str):
    """Tam mesaj veya ardışık sosyal ifadeler; kalan analiz sorusunu korur."""
    text = " ".join(conversation_text(question).split())
    phrases = {phrase: intent for intent, items in SMALL_TALK.items() for phrase in items}
    ordered = sorted(phrases, key=len, reverse=True)
    remaining = text
    detected = None
    while remaining:
        phrase = next((p for p in ordered if remaining == p or remaining.startswith(p + " ")), None)
        if phrase is None:
            break
        detected = phrases[phrase]
        remaining = remaining[len(phrase):].strip()
    if detected and not remaining:
        return detected, ""
    # Yalnızca tek sözcüklü, uzun selamlaşmalarda sınırlı yazım toleransı.
    # Kısa kısaltmalara ve analiz cümlelerine bulanık eşleşme uygulanmaz.
    if not detected and len(text.split()) == 1 and len(text) >= 5:
        candidates = [p for p in phrases if " " not in p and len(p) >= 5]
        matches = get_close_matches(text, candidates, n=1, cutoff=0.86)
        if matches:
            return phrases[matches[0]], ""
    return None, remaining if detected else question


def has_analysis_context(question: str) -> bool:
    t = normalize_text(question)

    # "Uzun süredir oynayanların görüşü ne?" gibi oyuncu grubu anan sorular.
    if extract_segment(question) is not None:
        return True

    # Yorumlar, veri, oyuncu grupları veya güncelleme
    # açıkça belirtilmişse analiz adayı kabul et.
    explicit_analysis = re.search(
        r"\b(?:"
        r"yorum\w*|inceleme\w*|veri\w*|oyuncu\w*|segment\w*|"
        r"guncelle\w*|yama\w*|update\w*|worlds\s+part\w*|"
        r"sikayet\w*|hangi\s+konu\w*|konu\s+dagilim\w*|"
        # "Kısaca özet geçer misin?", "En önemli bulgu ne?"
        r"ozet\w*|bulgu\w*|sonuclar\w*|rapor\w*|sunum\w*|"
        # "Fark istatistiksel olarak anlamlı mı?", "p değeri kaç?"
        r"istatistik\w*|anlamli\w*|p\s+deger\w*"
        r")\b",
        t,
    )

    if explicit_analysis:
        return True

    # "Orta oynayanlar ne düşünüyor?" gibi, oyuncu grubu adı geçen sorular.
    if extract_segment(question) is not None:
        return True

    # "Önce ve sonra arasında ne fark var?" dönem karşılaştırmasıdır.
    if re.search(r"\bonce\w*\b", t) and re.search(r"\bsonra\w*\b", t):
        return True

    # Açık analiz bağlamı yoksa kişisel sohbeti
    # analiz modeline gönderme.
    personal_chat = re.search(
        r"\b(?:"
        r"ben|benim|bana|sence|seviyorum|severim|"
        r"hoslaniyorum|yoruldum|musun|misin"
        r")\b",
        t,
    )

    if personal_chat:
        return False

    # Oyunun bir konusu (performans, bug, grafik...) soruluyorsa
    # analiz sorusudur: "Lag sorunu var mı?", "Oynanış hakkında ne diyorlar?"
    if extract_topic(question) not in (None, GENERAL_TOPIC):
        return True

    # Duygu, oran, grup veya dönem karşılaştırması gibi analiz kavramları.
    analysis_terms = re.search(
        r"\b(?:"
        r"olumlu\w*|olumsuz\w*|pozitif\w*|negatif\w*|memnun\w*|hosnut\w*|"
        r"tavsiye\w*|tepki\w*|duygu\w*|sentiment\w*|gozlem\w*|orneklem\w*|"
        r"degerlendirme\w*|kayit\w*|yakin(?:iyor|mis|ma)\w*|hoslan\w*|"
        r"oneriyor\w*|onermis\w*|genel\s+kani\w*|"
        r"hisset\w*|nefret\w*|berbat\w*|ise\s+yara\w*|sonuc\w*|ozet\w*|bulgu\w*|"
        r"oran|oranlar|ornek|ornekler|"
        r"orani\w*|oranlari\w*|yuzde\w*|dagilim\w*|"
        r"karsilastir\w*|kiyasla\w*|analiz\w*|"
        r"grup\w*|grub\w*|donem\w*|konu\w*|tema\w*|"
        r"elestir\w*|problem\w*|kizgin\w*|"
        # "sevdiğin" (günlük sohbet) yakalanmasın diye yalnızca soru kalıpları.
        r"sevildi\w*|sevdi\s+mi|sevdiler\w*|sevmis\w*|"
        r"begenil\w*|begendi\s+mi|begenmis\w*|"
        r"karsilandi\w*|karsilanmis\w*|"
        # "Oyuncular güncellemeyi nasıl buldu?"
        r"nasil\s+bul(?:du|dular|mus|muslar)\w*"
        r")\b",
        t,
    )

    if analysis_terms:
        return True

    # "sorun değil" gibi günlük ifadeler hariç "en büyük sorun ne?"
    return bool(re.search(r"\bsorun\w*\b(?!\s+degil)", t))


# ==========================================================
# SORUDAN FİLTRELERİ ÇIKAR
# ==========================================================

def extract_segment(text: str) -> Optional[str]:
    t = normalize_text(text)

    high_patterns = [
        "yuksek oynama",
        "yuksek oyun suresi",
        "cok oynayan",
        "uzun sure oynayan",
        "en cok oynayan",
        "deneyimli oyuncu",
        "deneyimli oyuncular",
        "veteran oyuncu",
        "veteran oyuncular",
        "yuksek oynayan",
        "fazla oynayan",
        "uzun oynayan",
    ]

    medium_patterns = [
        "orta oynama",
        "orta oyun suresi",
        "orta oynayan",
        "orta seviyede oynayan",
        "orta seviye",
        "orta deneyimli",
    ]

    low_patterns = [
        "dusuk oynama",
        "dusuk oyun suresi",
        "az oynayan",
        "yeni oyuncu",
        "yeni oyuncular",
        "az sure oynayan",
        "acemi oyuncu",
        "acemi oyuncular",
        "dusuk oynayan",
        "kisa sure oynayan",
    ]

    if contains_any(t, medium_patterns):
        return SEGMENTS["medium"]

    if contains_any(t, high_patterns):
        return SEGMENTS["high"]

    if contains_any(t, low_patterns):
        return SEGMENTS["low"]

    # Ters sırayla veya "grup" kelimesiyle anılan gruplar:
    # "oynama süresi yüksek olan grup", "orta grubun görüşü", "üst grup".
    if re.search(r"\borta\s+grub?\w*|\boynama\s+sure\w*\s+orta\b"
                 r"|\borta\s+(?:duzey|seviye|derece)\w*\s+oyna\w*", t):
        return SEGMENTS["medium"]
    if re.search(r"\boynama\s+sure\w*\s+(?:yuksek|fazla|uzun|cok)\b"
                 r"|\b(?:yuksek|ust)\s+grub?\w*"
                 # "çok saat oynamış", "uzun süredir oynayanlar", "fazla oynamış"
                 r"|\b(?:cok|uzun|fazla)\s+(?:saat\w*\s+|sure\w*\s+)?oyna\w*"
                 r"|\b(?:cok|uzun|fazla)\s+(?:vakit|zaman)\s+gecir\w*"
                 r"|\b(?:yuzlerce|binlerce)\s+saat", t):
        return SEGMENTS["high"]
    if re.search(r"\boynama\s+sure\w*\s+(?:dusuk|az|kisa)\b"
                 r"|\b(?:dusuk|alt)\s+grub?\w*"
                 # "az oynamış", "yeni başlayanlar", "kısa süre oynamış"
                 r"|\b(?:az|kisa)\s+(?:saat\w*\s+|sure\w*\s+)?oyna\w*"
                 r"|\byeni\s+(?:basla|dene)\w*"
                 r"|\b(?:az|kisa)\s+(?:vakit|zaman)\s+gecir\w*", t):
        return SEGMENTS["low"]

    return None


def count_segment_mentions(text: str) -> int:
    """Soruda kaç farklı oyuncu grubunun anıldığını sayar."""
    t = normalize_text(text)
    groups = [
        ["dusuk oynama", "az oynayan", "yeni oyuncu", "acemi oyuncu",
         "dusuk oynayan", "kisa sure oynayan"],
        ["orta oynama", "orta seviye", "orta deneyimli", "orta oynayan"],
        ["yuksek oynama", "cok oynayan", "uzun sure oynayan",
         "deneyimli oyuncu", "veteran oyuncu", "yuksek oynayan",
         "fazla oynayan", "uzun oynayan"],
    ]
    return sum(contains_any(t, patterns) for patterns in groups)


def extract_period(text: str) -> Optional[str]:
    t = normalize_text(text)

    before_patterns = [
        "guncellemeden once",
        "guncelleme oncesi",
        "yama oncesi",
        "yamadan once",
        "update oncesi",
        "update'ten once",
    ]

    after_patterns = [
        "guncellemeden sonra",
        "guncelleme sonrasi",
        "yama sonrasi",
        "yamadan sonra",
        "update sonrasi",
        "update'ten sonra",
    ]

    if contains_any(t, before_patterns):
        return "Güncelleme Öncesi"

    if contains_any(t, after_patterns):
        return "Güncelleme Sonrası"

    # "Güncelleme gelmeden önce", "güncelleme çıktıktan sonra".
    if re.search(r"\b(?:guncelleme|yama|update)\w*\s+(?:(?:gelmeden|cikmadan|yayinlanmadan)\s+once|evvel)", t):
        return "Güncelleme Öncesi"
    if re.search(r"\b(?:guncelleme|yama|update)\w*\s+(?:(?:geldikten|ciktiktan|yayinlandiktan)\s+sonra"
                 r"|ardindan|akabinde)", t):
        return "Güncelleme Sonrası"

    # Güncellemenin adı sorudan çıkarıldıysa ("Shadow of the Erdtree
    # sonrasında ..." -> "sonrasında ...") soru dönem kelimesiyle başlar.
    lead = re.match(r"\s*(?:['’]\w*\s+)?(once\w*|sonra\w*)\b", t)
    if lead:
        return "Güncelleme Öncesi" if lead.group(1).startswith("once") else "Güncelleme Sonrası"

    # Güncellemenin adıyla sorulan dönem: "Patch 7 sonrası",
    # "Update 32.1'den önce", "Shockwave sonrasında".
    match = _NAMED_UPDATE_PERIOD.search(t)
    if match:
        return "Güncelleme Öncesi" if match.group(1).startswith("once") else "Güncelleme Sonrası"

    return None


def _update_name_terms():
    """Oyun kayıtlarındaki güncelleme adlarından aranacak ifadeler.

    "Season 22: Shockwave" -> season 22: shockwave, season 22, shockwave;
    "7.36 ve Crownfall Act II" -> ..., 7.36, crownfall act ii.
    """
    terms = set()
    for info in GAMES.values():
        name = normalize_text(info["update_name"])
        terms.add(name)
        for part in re.split(r"\s+ve\s+|[():]", name):
            part = re.sub(r"^the\s+", "", part.strip())
            if len(part) >= 3:
                terms.add(part)
            # Oyuncular adın ilk kelimesini kullanır: "Crownfall", "Armory".
            first = part.split(" ")[0] if part else ""
            if len(first) >= 5 and not first[0].isdigit():
                terms.add(first)
    return sorted(terms, key=len, reverse=True)


_NAMED_UPDATE_PERIOD = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(term) for term in _update_name_terms())
    # Adı geçmeyen sürüm numaraları: "update 2.2", "patch 7", "yama 32.1".
    + r"|(?:update|patch|yama|guncelleme|sezon|season)\s+\d+(?:\.\d+)*[a-z]?"
    + r")(?:['’]?\w*)?\s+(once\w*|sonra\w*)"
)


def extract_sentiment(text: str) -> Optional[str]:
    t = normalize_text(text)

    negative_patterns = [
        "negatif",
        "olumsuz",
        "kotu yorum",
        "kotu yorumlar",
        "sikayet",
        "memnun degil",
        "beğenmedi",
        "begenmedi",
        "tavsiye etmeyen",
        "not recommended",
    ]

    positive_patterns = [
        "pozitif",
        "olumlu",
        "iyi yorum",
        "iyi yorumlar",
        "memnun",
        "begendi",
        "beğendi",
        "tavsiye eden",
        "recommended",
    ]

    if contains_any(t, negative_patterns):
        return "Negative"

    if contains_any(t, positive_patterns):
        return "Positive"

    return None


def extract_topic(text: str) -> Optional[str]:
    t = normalize_text(text)

    # General / Other da doğrudan sorulabilsin.
    general_patterns = [
        "general other",
        "general / other",
        "diger",
        "siniflandirilamayan",
        "konu etiketi olmayan",
        "belirgin konu etiketi olmayan",
    ]

    # "Diğer oyuncu grupları", "diğer dönem" gibi ifadeler konu değildir.
    t_general = re.sub(
        r"\bdiger\s+(?:oyuncu|grup|segment|donem|yorum)\w*",
        " ",
        t,
    )

    if contains_any(t_general, general_patterns):
        return GENERAL_TOPIC

    topic_patterns = {
        "Performance": [
            "performance",
            "performans",
            "fps",
            "donma",
            "takilma",
            "kasma",
            "gecikme",
            "frame rate",
            "framerate",
            "lag",
            "stutter",
            "stuttering",
            "optimizasyon",
            "optimization",
            "frame drop",
            "frame drops",
        ],
        "Bugs & Technical Issues": [
            "bug",
            "bugs",
            "hata",
            "hatalar",
            "crash",
            "crashes",
            "glitch",
            "glitches",
            "teknik sorun",
            "teknik sorunlar",
            "cokme",
            "çökme",
            "cokuyor",
            "coktu",
            "cokmesi",
            # Çok oyunculu oyunlarda hile ve sunucu sorunları bu konuya girer
            # (src/topic_model.py GAME_TOPIC_KEYWORDS: cheater, server).
            "hile",
            "hileci",
            "hileciler",
            "sunucu",
            "sunucular",
        ],
        "Graphics & Visuals": [
            "grafik",
            "grafikler",
            "graphics",
            "visual",
            "visuals",
            "gorsel",
            "gorseller",
            "texture",
            "lighting",
            "isiklandirma",
        ],
        "World Generation": [
            "world generation",
            "dunya uretimi",
            "gezegen uretimi",
            "terrain",
            "biome",
            "biomes",
            "flora",
            "fauna",
            "planet generation",
        ],
        "Gameplay": [
            "gameplay",
            "oynanis",
            "oyun mekanigi",
            "oyun mekanikleri",
            "combat",
            "exploration",
            "kesif",
            "crafting",
            "building",
            "movement",
        ],
        "Content & Update Features": [
            "content",
            "icerik",
            "yeni ozellik",
            "yeni ozellikler",
            "update features",
            "expedition",
            "expeditions",
            "yeni icerik",
            "yeni gemi",
            "yeni yarat",
        ],
        "UI & Quality of Life": [
            "ui",
            "arayuz",
            "interface",
            "inventory",
            "envanter",
            "menu",
            "qol",
            "quality of life",
            "hud",
            "navigation",
        ],
    }

    for topic, patterns in topic_patterns.items():
        if contains_any(t, patterns):
            return topic

    return None


MAX_SAMPLE_COUNT = 10


_COUNT_WORDS = {
    "bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5,
    "alti": 6, "yedi": 7, "sekiz": 8, "dokuz": 9, "on": 10,
}


_COUNT_TOKEN = r"(10|[1-9]|bir|iki|uc|dort|bes|alti|yedi|sekiz|dokuz|on)"


def extract_sample_count(text: str, default=3):
    """Yalnızca yorum adedine bağlı sayıları kabul et.

    "5 olumsuz yorum" kalıbının yanında "yorumlardan 5 tanesi",
    "yorumların 5 tanesini" gibi ters sıralı istekler de yakalanır.
    """
    t = normalize_text(text)
    match = (
        re.search(
            rf"\b{_COUNT_TOKEN}\s+(?:(?:adet|tane|ornek|gercek|olumsuz|olumlu|negatif|pozitif|steam)\s+)*yorum\w*", t
        )
        or re.search(
            rf"\byorum\w*\s+(?:\w+\s+){{0,2}}?{_COUNT_TOKEN}\s+(?:tane|adet)\w*", t
        )
        or re.search(rf"\b{_COUNT_TOKEN}\s+(?:tane|adet)\w*", t)
    )
    if not match:
        return default
    value = match.group(1)
    count = int(value) if value.isdigit() else _COUNT_WORDS[value]
    return min(max(count, 1), MAX_SAMPLE_COUNT)


# Normalleştirilmiş dil adı kökü -> dil kodu (src/translator.py LANGUAGES ile aynı).
_LANGUAGE_STEMS = {
    "turkce": "tr", "ingilizce": "en", "almanca": "de", "fransizca": "fr",
    "ispanyolca": "es", "italyanca": "it", "portekizce": "pt",
    "felemenkce": "nl", "hollandaca": "nl", "lehce": "pl", "rusca": "ru",
    "ukraynaca": "uk", "arapca": "ar", "farsca": "fa", "azerbaycanca": "az",
    "azerice": "az", "japonca": "ja", "korece": "ko", "cince": "zh-CN",
}


def wants_translation(text: str):
    """Kullanıcı yorumların çevirisini istiyor mu? İstiyorsa dil kodu döner.

    "Almancaya çevir" → "de", "İngilizcesini ver" → "en",
    dil belirtmeden "çevir/tercüme et" → "tr". İstemiyorsa None.
    """
    t = normalize_text(text)
    for stem, code in _LANGUAGE_STEMS.items():
        if re.search(rf"\b{stem}\w*", t):
            return code
    if re.search(r"\bcevir\w*|\bceviri\w*|\btercume\w*", t):
        return "tr"
    return None


def _translation_language_in(content: str):
    """Önceki cevapta hangi dile çeviri yapılmıştı? (yoksa None)"""
    from src.translator import LANGUAGES

    match = re.search(r"\*\*Çeviri \(([^)]+)\):\*\*", content)
    if match:
        for code, (name, _english, _flag) in LANGUAGES.items():
            if name == match.group(1):
                return code
    return "tr" if "Türkçesi:**" in content else None


# ==========================================================
# HESAPLANAN CEVAP + GEMMA AÇIKLAMASI (TEK AKIŞ)
# ==========================================================

MAX_QUESTION_CHARS = 2000


_ENGLISH_HINT_WORDS = {
    "the", "how", "what", "did", "do", "does", "is", "are", "players",
    "update", "reviews", "after", "before", "why", "which", "many",
}


# ==========================================================
# ANA GİRİŞ: ask_chatbot
# ==========================================================

def looks_english(question: str) -> bool:
    """Soru Türkçe değil de İngilizce mi görünüyor? (kaba kontrol)"""
    text = str(question)
    if re.search(r"[çğıöşüÇĞİÖŞÜ]", text):
        return False
    words = re.findall(r"[a-z]+", text.lower())
    return len(words) >= 3 and sum(w in _ENGLISH_HINT_WORDS for w in words) >= 2


# Bu modülün dışa açtığı adlar (chatbot.py hepsini yeniden dışa aktarır).
__all__ = [
    "conversation_text",
    "split_small_talk",
    "has_analysis_context",
    "extract_segment",
    "count_segment_mentions",
    "extract_period",
    "_update_name_terms",
    "_NAMED_UPDATE_PERIOD",
    "extract_sentiment",
    "extract_topic",
    "MAX_SAMPLE_COUNT",
    "_COUNT_WORDS",
    "_COUNT_TOKEN",
    "extract_sample_count",
    "_LANGUAGE_STEMS",
    "wants_translation",
    "_translation_language_in",
    "MAX_QUESTION_CHARS",
    "_ENGLISH_HINT_WORDS",
    "looks_english",
]

