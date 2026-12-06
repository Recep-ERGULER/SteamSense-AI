# ==========================================================================
# chatbot.py — Asistanın beyni: soruyu anlar, cevabı veriden hesaplar
# --------------------------------------------------------------------------
# 1) Sorudaki oyunu bulur (ad, takma ad veya güncelleme adı).
# 2) Soruyu türüne ayırır: kurallar önce, emin olunamazsa intent modeli.
# 3) Filtreleri çıkarır: oyuncu grubu, dönem, duygu, konu.
# 4) Cevabı işlenmiş veriden pandas ile hesaplar; sayılar asla modelden gelmez.
# Ana fonksiyon: ask_chatbot(soru, history, game). Kullanan: app.py
# --------------------------------------------------------------------------
# Alt modüller: chat_common (sabitler) · chat_games (oyun bulma) ·
#   chat_parsing (filtre çıkarma) · chat_rules (soru türü kuralları) ·
#   chat_answers (veriden cevaplar) · chat_extras (karşılaştırma, kapsam).
# Bu dosyadaki bölümler: VERİYİ YÜKLE · SORUDA OYUN ADI · INTENT ROUTER ·
#   KİMLİK, GRUP TANIMI, PROJE VE OYUN BİLGİSİ CEVAPLARI · VERİNİN TARİH ARALIĞI ·
#   HESAPLANAN CEVAP + GEMMA AÇIKLAMASI · SOHBET CEVABI DENETİMİ · ANA GİRİŞ: ask_chatbot
# ==========================================================================

import queue
import re
import threading
import time
from typing import Optional, Dict, Any
from src.conversation import generate_reply, explain_analysis, narrate_analysis
import pandas as pd
from config import GAMES, DEFAULT_GAME, get_game
from src.hybrid_intent import predict_intent
from src.text_utils import normalize_text, correct_typos
from src import chat_extras
from src.local_profile import load_profile

# Alt modüller. Testler ve eski kod chatbot.<ad> biçiminde eriştiği için
# bütün adlar burada da kullanılabilir (yeniden dışa aktarım).
from src.chat_common import *  # noqa: F401,F403
from src.chat_games import *  # noqa: F401,F403
from src.chat_parsing import *  # noqa: F401,F403
from src.chat_rules import *  # noqa: F401,F403
from src.chat_answers import *  # noqa: F401,F403


# ==========================================================
# VERİYİ YÜKLE
# ==========================================================

_DATA_CACHE = {}


# ==========================================================
# SORUDA OYUN ADI
# ==========================================================

def load_data(game=None) -> pd.DataFrame:
    info = get_game(game) if game else active_game()
    PROCESSED_REVIEWS_PATH = info["processed_path"]

    if not PROCESSED_REVIEWS_PATH.exists():
        raise FileNotFoundError(
            f"{PROCESSED_REVIEWS_PATH} bulunamadı."
        )

    # Her soruda CSV'yi yeniden okumamak için dosyanın değişim zamanı
    # ve boyutuna göre önbellek kullanılır; dosya değişirse yeniden okunur.
    stat = PROCESSED_REVIEWS_PATH.stat()
    cache_key = (str(PROCESSED_REVIEWS_PATH), stat.st_mtime_ns, stat.st_size)

    cached = _DATA_CACHE.get(str(PROCESSED_REVIEWS_PATH))
    if cached is not None and cached[0] == cache_key:
        return _apply_informative_filter(cached[1])

    try:
        df = pd.read_csv(PROCESSED_REVIEWS_PATH)
    except (OSError, ValueError) as error:
        # Bozuk/yarım CSV (ParserError, UnicodeDecodeError ValueError'dır).
        raise ValueError(
            f"{PROCESSED_REVIEWS_PATH.name} okunamadı: {error}"
        ) from error

    required = {
        "review",
        "period",
        "player_segment",
        "steam_sentiment",
        "topic",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "processed_reviews.csv içinde gerekli sütunlar eksik: "
            + ", ".join(sorted(missing))
        )

    if "game" not in df.columns:
        # Eski NMS dosyasında oyun sütunu yoktur; bellekte eklenir.
        df["game"] = info["key"]

    if SENT not in df.columns:
        # Etiket düzeltmesinden önceki dosya: Steam etiketi kullanılır.
        df[SENT] = df["steam_sentiment"]

    _DATA_CACHE[str(PROCESSED_REVIEWS_PATH)] = (cache_key, df)
    return _apply_informative_filter(df)


def informative_mask(df: pd.DataFrame) -> pd.Series:
    """is_informative sütunundan True/False maskesi (sütun yoksa hepsi True)."""
    if "is_informative" not in df.columns:
        return pd.Series(True, index=df.index)
    return df["is_informative"].astype(str).str.strip().str.lower().eq("true")


def _apply_informative_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Seçenek açıksa düşük bilgili yorumları çıkarır (kopya döner).

    Oynama süresi grupları tüm veriyle oluşturulduğu için grup sınırları
    değişmez; yalnızca hesaba katılan yorumlar azalır.
    """
    if _EXCLUDE_NONINFORMATIVE.get() and "is_informative" in df.columns:
        return df[informative_mask(df)].copy()
    return df.copy()


def excluded_review_count(game=None) -> int:
    """Seçenek açıkken hariç tutulan düşük bilgili yorum sayısı (yoksa 0)."""
    if not _EXCLUDE_NONINFORMATIVE.get():
        return 0
    token = _EXCLUDE_NONINFORMATIVE.set(False)
    try:
        full = load_data(game)
    finally:
        _EXCLUDE_NONINFORMATIVE.reset(token)
    return int((~informative_mask(full)).sum())


# ==========================================================
# GENEL AMAÇLI INTENT ROUTER
# ==========================================================

def classify_question(question: str) -> Dict[str, Any]:
    social_intent, analysis_question = split_small_talk(question)
    result = {
        "intent": social_intent or "fallback", "intent_source": "conversation",
        "model_intent": None, "model_confidence": None,
        "segment": None, "period": None, "sentiment": None,
        "topic": None, "sample_count": 3,
    }
    if social_intent:
        return result
    if not has_analysis_context(analysis_question):
        result["intent_source"] = "fallback"
        return result
    if wants_comparison_report(analysis_question):
        result.update(
            intent="comparison_report", intent_source="rule",
            segment=comparison_segment(analysis_question),
            period=None, sentiment=None, topic=None,
            sample_count=extract_sample_count(analysis_question),
        )
        return result
    result.update(
        segment=extract_segment(analysis_question),
        period=extract_period(analysis_question),
        sentiment=extract_sentiment(analysis_question),
        topic=extract_topic(analysis_question),
        sample_count=extract_sample_count(analysis_question),
    )
    # Yöntem soruları ("Etiketleme hatalarını nasıl azalttınız?") veriden
    # hesaplanamaz; "hata" kelimesi yüzünden konu analizine gitmesin.
    t_method = normalize_text(analysis_question)
    if re.search(r"\b\w+(?:diniz|tiniz|dunuz|tunuz)\b", t_method) and re.search(
        r"\b(?:nasil|neden|niye|nicin|hangi)\b", t_method
    ):
        result.update(intent=UNCLASSIFIED_ANALYSIS, intent_source="method_question")
        return result
    direct_intent = rule_intent(analysis_question)
    if direct_intent is not None:
        result.update(intent=direct_intent, intent_source="rule")
        if (
            direct_intent == "topic_analysis"
            and result["sentiment"] is None
            and asks_positive_reason(analysis_question)
        ):
            result["sentiment"] = "Positive"
        return result
    # Buradan sonra soru analiz bağlamı taşıyor. Güvenilir intent
    # bulunamazsa soru veri görmeyen sohbet modeline gönderilmez;
    # ask_chatbot kullanıcıya sorabileceği analizleri gösterir.
    result["intent"] = UNCLASSIFIED_ANALYSIS
    try:
        model_result = predict_intent(analysis_question)
        if not isinstance(model_result, dict):
            result["intent_source"] = "fallback"
            return result
        result["model_intent"] = model_result.get("model_intent")
        confidence = model_result.get("model_confidence")
        # Arayüzle aynı sözleşme: 0–1 aralığında güven puanı.
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = None
        result["model_confidence"] = confidence
        predicted = model_result.get("intent")
        source = model_result.get("source") or "model"
        trusted = source == "rule" or (
            confidence is not None
            and MIN_MODEL_CONFIDENCE <= confidence <= 1.0
        )
        if predicted in ANALYSIS_INTENTS and trusted:
            result.update(intent=predicted, intent_source=source)
        else:
            result["intent_source"] = "fallback"
    except Exception:
        result["intent_source"] = "model_unavailable"
    return result


# ==========================================================
# KİMLİK, GRUP TANIMI, PROJE VE OYUN BİLGİSİ CEVAPLARI
# ==========================================================

def answer_identity(question, history=None):
    """Yalnızca açık kimlik sorularını, kullanıcı mesajlarına dayanarak cevaplar."""
    normalized = normalize_text(question)
    normalized = re.sub(r"[^\w\s]", "", normalized)
    normalized = " ".join(normalized.split())

    if normalized in {
        "ben kimim",
        "beni taniyor musun",
        "beni hatirliyor musun",
    }:
        # Kişisel metin Git dışı local_profile.json dosyasından gelir.
        return load_profile()["who_am_i_answer"]

    creator_question = (
        any(word in normalized for word in (
            "kim", "kimin",
        ))
        and any(word in normalized for word in (
            "gelistir", "olustur", "yapti", "entegre",
        ))
        and any(word in normalized for word in (
            "seni", "senin", "proje", "uygulama", "steamsense",
        ))
    )

    if creator_question:
        return load_profile()["creator_answer"]

    user_name_questions = {
        "benim adim ne",
        "benim adim neydi",
        "adim ne",
        "adim neydi",
        "benim ismim ne",
        "benim ismim neydi",
        "ismimi hatirliyor musun",
    }

    assistant_name_questions = {
        "senin adin ne",
        "senin ismin ne",
        "adin ne",
        "ismin ne",
    }

    if normalized in assistant_name_questions:
        return "Benim adım SteamSense AI."

    if normalized not in user_name_questions:
        return None

    # Yalnızca kullanıcının açık "adım ..." ifadelerini kabul et.
    # Asistanın daha önce uydurduğu isimler buraya alınmaz.
    pattern = re.compile(
        r"(?:^|[.!?,]\s*)"
        r"(?:(?:selam|merhaba)\s+)?"
        r"(?:benim\s+)?(?:adım|adim|ismim)\s+"
        r"([A-Za-zÇĞİÖŞÜçğıöşü]+"
        r"(?:[ \t]+[A-Za-zÇĞİÖŞÜçğıöşü]+){0,2})"
        r"\s*(?:[.!?,]|$)",
        flags=re.IGNORECASE,
    )

    for message in reversed(list(history or [])):
        if not isinstance(message, dict):
            continue

        if message.get("role") != "user":
            continue

        text = str(message.get("content", "")).strip()
        match = pattern.search(text)

        if not match:
            continue

        name = match.group(1).strip()

        # "Adım neydi?" gibi soruları isim sanma.
        if normalize_text(name) in {
            "ne", "neydi", "nedir", "ne olabilir"
        }:
            continue

        return f"Senin adın {name}."

    return load_profile()["default_name_answer"]


def answer_segment_definition(question):
    t = normalize_text(question)

    group_context = bool(
        re.search(r"\boynama\s+sure\w*\b", t)
        or (
            re.search(r"\b(?:grup|grub)\w*\b", t)
            and re.search(
                r"\b(?:sinir|aralik|olustur|ayril|ayir|belirlen|hesaplan|tanimlan|tanim)\w*\b",
                t,
            )
        )
    )

    if not group_context:
        return None

    # Oran, duygu veya şikâyet soruları tanım değil analiz sorusudur:
    # "Yüksek oynama süreli oyuncuların olumlu oranı nedir?"
    if (
        extract_sentiment(question) is not None
        or re.search(
            r"\b(?:oran\w*|yuzde\w*|memnun\w*|sikayet\w*|"
            r"karsilastir\w*|yorum\w*|dusun\w*)\b",
            t,
        )
    ):
        return None

    # Oynama süresi, beceri ölçümü değildir.
    if (
        any(
            word in t
            for word in ["acemi", "yetenek", "beceri"]
        )
        and any(
            word in t
            for word in [
                "kesin", "soyle", "demek", "goster", "miyiz"
            ]
        )
    ):
        return (
            "Hayır. Düşük oynama süresi, bu veri setinde "
            "göreli olarak daha az oynama süresi bulunan "
            "yorum kayıtlarını belirtir. Oyuncunun acemi "
            "veya daha az yetenekli olduğunu tek başına "
            "kanıtlamaz. Bu gruplarla beceri ölçmüyoruz."
        )

    if "hafta" in t:
        return (
            "Hayır. Bu projedeki gruplar haftalık oynama "
            "süresine göre oluşturulmadı. CSV'deki "
            "playtime_hours değerleri kullanılıyor. "
            "Önceki cevaplarda verilen haftalık saat "
            "aralıkları yanlıştı."
        )

    if (
        "veri" in t
        and any(
            word in t for word in ["yeni", "ekle", "degis"]
        )
        and any(
            word in t for word in ["sinir", "grup"]
        )
    ):
        return (
            "Evet, yeni veri üzerinde gruplama yeniden "
            "hesaplanırsa sınırlar değişebilir. "
            "Gruplama, süre dağılımına göre yaklaşık "
            "eşit sayıda yorum kaydı içeren üç grup oluşturur. "
            "Ham CSV'ye yeni kayıt eklemek tek başına mevcut "
            "grupları değiştirmez; veri hazırlama işleminin "
            "yeniden çalıştırılması gerekir."
        )

    asks_method = (
        any(
            word in t
            for word in ["nasil", "neye gore", "hangi kuralla", "hangi olcut", "hangi kriter"]
        )
        and any(
            word in t
            for word in ["grup", "ayir", "bol", "olustur"]
        )
    )

    if asks_method:
        return (
            "Yorum kayıtlarını oynama süresine (playtime_hours) "
            "göre sıraladık ve üçe böldük: "
            "yaklaşık eşit sayıda yorum kaydı içeren Düşük, "
            "Orta ve Yüksek Oynama Süresi grupları oluşturuldu. "
            "Saat aralığını üç eşit parçaya bölmedik. "
            "Gruplama haftalık süre veya beceri seviyesi değildir. "
            "Ayrıca eşitlenen kayıt sayısıdır; benzersiz oyuncu "
            "sayısının eşit olması garanti edilmez."
        )

    asks_limits = any(
        phrase in t
        for phrase in [
            "kac saat", "sinir", "aralik",
            "ne demek", "nedir", "neyi ifade"
        ]
    )

    if not asks_limits:
        return None

    groups = {
        "dusuk": "Düşük Oynama Süresi",
        "orta": "Orta Oynama Süresi",
        "yuksek": "Yüksek Oynama Süresi",
    }

    selected = [
        name
        for key, name in groups.items()
        if key in t
    ]

    if not selected or "tum" in t or "uc grup" in t:
        selected = list(groups.values())

    try:
        df = load_data()

        if "playtime_hours" not in df.columns:
            return (
                "İşlenmiş veride playtime_hours sütunu yok; "
                "saat aralığı hesaplanamadı."
            )

        lines = [
            "**Güncel veride gözlenen oynama süreleri:**",
            "",
            "| Grup | En düşük saat | En yüksek saat |",
            "|---|---:|---:|",
        ]

        for group in selected:
            hours = pd.to_numeric(
                df.loc[
                    df["player_segment"].eq(group),
                    "playtime_hours",
                ],
                errors="coerce",
            ).dropna()

            hours = hours[
                hours.ge(0) & hours.lt(float("inf"))
            ]

            if hours.empty:
                lines.append(
                    f"| {group} | Veri yok | Veri yok |"
                )
            else:
                lines.append(
                    f"| {group} "
                    f"| {hours.min():.2f} "
                    f"| {hours.max():.2f} |"
                )

        lines.extend([
            "",
            "Bunlar haftalık süreler değil, CSV'deki "
            "playtime_hours değerleridir. Tablo, mevcut "
            "gruplarda gözlenen minimum ve maksimum "
            "süreleri gösterir; grupların kesin sınır "
            "değerlerini göstermez.",
        ])

        return "\n".join(lines)

    except (OSError, ValueError, KeyError):
        return (
            "Gruplama oynama süresine göre yaklaşık eşit üç grupla yapılıyor. "
            "Ancak güncel veri okunamadığı için "
            "saat aralığı veremiyorum."
        )


PROJECT_INFO_PATTERNS = [
    # Oyun
    r"\bhangi\s+oyun\w*",
    r"\boyun\w*\s+adi\w*",
    r"\boyun\w*\s+(?:ne|nedir|hangisi)\s*\??$",
    r"\bne\s+oyun\w*",
    # Güncelleme
    r"\bhangi\s+(?:guncelleme|yama|update)\w*",
    r"\bguncelleme\w*\s+(?:ne\s+zaman|tarihi|adi)\w*",
    r"\bguncelleme\s+(?:ne|nedir|hangisi)\s*\??$",
    # Veri kapsamı
    r"\btarih\s+aralig\w*",
    r"\bveri\w*\s+(?:nereden|nerden|kaynag\w*|hangi\s+tarih\w*|ne\s+zaman\w*)",
    r"\bveri\w*\s+hangi\s+kaynak\w*",
    r"\bhangi\s+kaynak\w*\s+(?:toplan|alin|cek)\w*",
    r"\bveri\w*\s+(?:\w+\s+)?nereden\s+(?:elde|topla|al|cek|bul)\w*",
    # Dil
    r"\byorum\w*\s+hangi\s+dil\w*",
    r"\bhangi\s+dil\w*\s+(?:yorum|yazil)\w*",
    r"\b(?:turkce|ingilizce|\w+ca|\w+ce)\s+yorum\w*\s+(?:da\s+|de\s+)?var\s+m[iu]",
    r"\bveri\w*\s+ne\s+kadar\s+guncel",
    r"\bveri\w*\s+(?:en\s+son\s+)?ne\s+zaman\s+guncellen\w*",
    r"\b(?:guncel|bugunku|yeni|son)\s+yorum\w*\s+(?:mi|da|de|dahil)\b",
    # "2025 yorumları var mı?": veri aralığı sorusu.
    r"\b20\d\d\w*\s+(?:yili\w*\s+)?yorum\w*\s+(?:da\s+|de\s+)?(?:var|dahil)",
    r"\b(?:guncel|bugunku)\s+yorum\w*\b.*\b(?:kullan|dahil)\w*",
    r"\bproje\w*\s+(?:\w+\s+){0,2}ne\s+(?:yap|ise\s+yar)\w*",
    r"\b(?:kac|hangi)\s+oyun\w*\s+(?:incele|analiz|var)\w*",
    r"\bhangi\s+oyunlar\b",
    r"\b(?:neyi|ne)\s+(?:inceliyor|analiz\s+ediyor|arastiriyor)\w*",
    r"\bproje\w*\s+(?:ne|nedir|neyi|ne\s+hakkinda|amaci\w*|konusu\w*)",
    r"\barastirma\s+soru\w*",
]


GAME_INFO_PATTERNS = [
    r"\b(?:nasil|ne\s+tur|ne\s+cesit|hangi\s+tur)\s+(?:bir\s+)?oyun\w*",
    r"\boyun\w*\s+(?:hakkinda|ile\s+ilgili)\s+(?:bilgi|anlat|ne\s+biliyor)\w*",
    r"\boyun\w*\s+(?:\w+\s+)?(?:anlat|tanit|acikla)\w*",
    r"\b(?:anlat|tanit)\w*\s+(?:bana\s+)?(?:bu\s+)?oyun\w*",
    r"\boyun\w*\s+(?:turu|tarzi|turunde)\w*",
    r"\boyun\w*\s+(?:hangi\s+tur\w*|yapimci\w*|gelistirici\w*|yayinci\w*)",
    r"\bbu\s+oyun\w*\s+hangi\s+tur\w*",
    # "Bu oyunu kim geliştirdi?" ("Bu projeyi kim geliştirdi?" kişisel profil sorusudur).
    r"\boyun\w*\s+(?:kim|hangi\s+(?:sirket|studyo|firma))\w*\s+(?:gelistir|yap|yayin)\w*",
    r"\boyun\w*\s+ne\s+zaman\s+(?:cikti|cikmis|yayin)\w*",
    r"\bneyle\s+ilgili\s+bir\s+oyun\w*",
]


def answer_game_info(question: str) -> Optional[str]:
    """"PUBG nasıl bir oyun?" gibi soruları config'teki tanıtımla cevaplar.

    Sohbet modeli (Gemma 4B) bu sorularda yanlış oyundan söz edip
    uydurabildiği için bu cevap modele bırakılmaz.
    """
    named = detect_game(question) is not None
    t = normalize_text(strip_game_mentions(question) if named else question)
    # Oyunun adı geçiyorsa "PUBG'yi kim geliştirdi?", "Rust ne zaman çıktı?"
    # da oyun tanıtımı sorusudur.
    named_question = named and re.search(
        r"\b(?:kim|hangi\s+(?:sirket|studyo|firma))\w*\s+(?:gelistir|yap|yayin)\w*"
        r"|\bne\s+zaman\s+(?:cikti|cikmis|yayinlan)\w*"
        r"|\b(?:yapimci|gelistirici|yayinci)\w*\s+kim"
        r"|\bhangi\s+tur(?:de|den|u)?\b"
        r"|^(?:nedir|ne)\s*\??$",
        t,
    ) and not re.search(r"\b(?:guncelleme|yama|update)\w*", t)
    # "Güncelleme ne zaman yayınlandı?" oyun değil, güncelleme bilgisidir.
    if not named_question and not any(re.search(p, t) for p in GAME_INFO_PATTERNS):
        return None
    # "Hangi oyunu inceliyoruz?" proje bilgisidir.
    if re.search(r"\bhangi\s+oyun\w*\s+(?:incele|analiz)", t):
        return None

    game = active_game()
    date = pd.to_datetime(game["update_date"])
    lines = [
        f"**{game['name']}**: {game.get('description', '')}",
        "",
        f"Bu projede {game['name']} için **{game['update_name']}** "
        f"({date:%d.%m.%Y}) güncellemesi öncesi ve sonrasındaki İngilizce Steam "
        "yorumlarını inceliyoruz.",
    ]
    try:
        df = load_data()
        sentiment = df[sent_col(df)].astype(str)
        valid = sentiment.isin(["Positive", "Negative"])
        positive = sentiment[valid].eq("Positive").mean() * 100
        lines.append(
            f"Analiz edilen {len(df):,} yorumun %{positive:.1f}'i olumlu."
        )
    except (DataUnavailableError, OSError, ValueError, KeyError):
        pass
    lines += [
        "",
        "Oyun hakkındaki bilgi genel tanıtımdır; ayrıntılar için oyunun Steam "
        "sayfasına bakılabilir. Oyuncu tepkileri için \"En çok ne şikâyet "
        "ediliyor?\" veya \"Güncelleme sevildi mi?\" diye sorabilirsin.",
    ]
    return "\n".join(lines)


def answer_project_info(question: str) -> Optional[str]:
    """Oyun, güncelleme ve veri kapsamı sorularını config ve veriden cevaplar.

    Bu sorular yorum analizi değil, projenin kendisiyle ilgilidir; intent
    modelinin sınıfları arasında olmadıkları için kuralla yakalanır.
    """
    t = normalize_text(question)

    if not any(re.search(pattern, t) for pattern in PROJECT_INFO_PATTERNS):
        return None

    # "Hangi oyuncu grubu ..." gibi analiz sorularını yakalama.
    if re.search(r"\bhangi\s+oyuncu", t):
        return None

    # "En sevdiğin oyun ne?" gibi günlük sohbet soruları proje bilgisi değildir.
    if re.search(r"\b(?:sevdigin\w*|senin|sence)\b", t):
        return None

    game = active_game()

    # "Türkçe yorumlar da var mı?", "Yorumlar hangi dilde?": doğrudan cevap.
    if re.search(r"\b(?:dil\w*|turkce|ingilizce)\b", t):
        # Evet/hayır sorusuna "Hayır" ile, "hangi dilde?" sorusuna doğrudan başla.
        opening = "Hayır, analizde" if re.search(r"\bvar\s+m[iu]\b", t) else "Analizde"
        return (
            f"{opening} yalnızca **İngilizce** Steam yorumları var. Yorumlar "
            "Steam'den İngilizce etiketiyle indirildi ve metnin dili ayrıca "
            "kontrol edildi; Türkçe ya da başka dildeki yorumlar analize alınmadı.\n\n"
            "Arayüzdeki **\"Çeviri: Türkçe\"** seçeneği, bu İngilizce yorumların "
            "makine çevirisini gösterir; Türkçe yazılmış yorum değildir."
        )

    lines = [
        f"Şu an **{game['name']}** (Steam App ID: "
        f"{game['app_id']}) oyununun Steam yorumlarını inceliyoruz.",
        "",
        f"- İncelenen güncelleme: **{game['update_name']}** "
        f"({pd.to_datetime(game['update_date']):%d.%m.%Y})",
    ]

    try:
        df = load_data()
        dates = pd.to_datetime(df.get("review_date"), errors="coerce").dropna()
        before = int((df["period"] == "Güncelleme Öncesi").sum())
        after = int((df["period"] == "Güncelleme Sonrası").sum())

        if not dates.empty:
            lines.append(
                f"- Veri aralığı: {dates.min():%d.%m.%Y} – {dates.max():%d.%m.%Y}"
            )

        lines.append(
            f"- Analiz edilen yorum: {len(df):,} "
            f"(güncelleme öncesi {before:,}, sonrası {after:,})"
        )
    except (OSError, ValueError, KeyError):
        lines.append("- İşlenmiş veri okunamadığı için yorum sayısı gösterilemedi.")

    lines += [
        "- Yorum dili: İngilizce (Steam tavsiye etiketleri olumlu/olumsuz olarak kullanılıyor)",
        "",
        "Amaç, güncelleme öncesi ve sonrasındaki oyuncu tepkilerini oynama süresi "
        "gruplarına ve yorum konularına göre karşılaştırmak.",
    ]

    others = [
        f"{info['name']} ({info['update_name']})"
        for key, info in GAMES.items()
        if key != game["key"] and info["processed_path"].exists()
    ]
    if others:
        lines += [
            "",
            "Diğer analiz edilebilen oyunlar: " + ", ".join(others) + ". "
            "Oyunu kenar çubuğundan seçebilir ya da soruda oyunun adını "
            "geçirebilirsin (örn. \"CS2'de en çok ne şikayet ediliyor?\").",
        ]

    return "\n".join(lines)


# ==========================================================
# VERİNİN TARİH ARALIĞI
# ==========================================================

DATE_RANGE_PATTERNS = [
    r"\bkac\s*(?:gun|hafta|ay)\w*",
    r"\bne\s+kadar\s*(?:sure|zaman)\w*",
    r"\b(?:tarih|zaman|gun)\s+aralig\w*",
    # "gun" önekiyle "güncelleme" yakalanmasın ("Hangi güncelleme inceleniyor?").
    r"\bhangi\s+(?:tarih\w*|gun(?!celle)\w*)",
    r"\bne\s+zaman(?:dan|a)\b",
    r"\b(?:baslangic|bitis|ilk|son)\s+(?:tarih|gun)\w*",
    r"\btarihleri\w*",
]


def _period_span(dates):
    """Tarih serisinin ilk/son günü ve kapsadığı takvim günü sayısı."""
    start, end = dates.min(), dates.max()
    days = (end.normalize() - start.normalize()).days + 1
    return start, end, days


def answer_date_range(question: str) -> Optional[str]:
    """"Güncelleme öncesi kaç günlük yorum var?" gibi soruları cevaplar.

    Bu sorular yorum sayısı değil, verinin kapsadığı zaman aralığıdır.
    Önceden "kaç" kelimesi yüzünden yorum sayısı olarak cevaplanıyor ya da
    sınıflandırılamıyordu. Tarihler işlenmiş verideki gerçek yorum
    tarihlerinden hesaplanır.
    """
    t = normalize_text(question)
    t = " ".join(re.sub(r"[^\w\s]", " ", t).split())

    if not any(re.search(pattern, t) for pattern in DATE_RANGE_PATTERNS):
        return None

    # "Kaç saat oynamış?" gibi oynama süresi soruları bu kapsamda değil.
    if re.search(r"\b(?:saat|oynama|oynanma)\w*", t):
        return None

    # Dönem ya da süre sorulmayan genel "Verinin tarih aralığı nedir?"
    # sorusu proje bilgisi cevabına bırakılır (o cevap da aralığı verir).
    if re.search(r"\btarih\s+aralig\w*", t) and not re.search(
        r"\b(?:kac|kadar|once\w*|sonra\w*|baslangic\w*|bitis\w*)\b", t
    ):
        return None

    try:
        df = load_data()
    except (OSError, ValueError):
        return None

    dates = pd.to_datetime(df.get("review_date"), errors="coerce")
    if dates is None or dates.dropna().empty:
        return None

    game = active_game()
    update_day = pd.to_datetime(game["update_date"])

    wants_before = bool(re.search(r"\b(?:once|oncesi|onceki|oncesin\w*)\b", t))
    wants_after = bool(re.search(r"\b(?:sonra|sonrasi|sonraki|sonrasin\w*)\b", t))
    if wants_before == wants_after:
        wants_before = wants_after = True

    lines = [
        f"Güncelleme tarihi: **{update_day:%d.%m.%Y}** "
        f"({game['name']} — {game['update_name']})",
        "",
    ]

    for period, wanted in (
        ("Güncelleme Öncesi", wants_before),
        ("Güncelleme Sonrası", wants_after),
    ):
        if not wanted:
            continue
        period_dates = dates[df["period"] == period].dropna()
        if period_dates.empty:
            lines.append(f"- **{period}:** bu dönemde yorum yok.")
            continue
        start, end, days = _period_span(period_dates)
        lines.append(
            f"- **{period}:** {days} günlük veri, "
            f"{start:%d.%m.%Y} – {end:%d.%m.%Y} "
            f"({len(period_dates):,} yorum)"
        )

    if wants_before and wants_after:
        start, end, days = _period_span(dates.dropna())
        lines.append(
            f"- **Toplam:** {days} gün, {start:%d.%m.%Y} – {end:%d.%m.%Y} "
            f"({int(dates.notna().sum()):,} yorum)"
        )

    lines += [
        "",
        "Gün sayıları, işlenmiş verideki ilk ve son yorum tarihleri "
        "arasındaki takvim günleridir (iki uç gün dahil).",
    ]
    return "\n".join(lines)


# ==========================================================
# HESAPLANAN CEVAP + GEMMA AÇIKLAMASI (TEK AKIŞ)
# ==========================================================

EXPLANATION_HEADER = "\n\n**Gemma’nın açıklaması:**\n\n"


TYPING_DELAY = 0  # Eski sürümle uyumluluk için duruyor; artık bekleme yok.


def _type_out(on_chunk, prefix, text, delay=TYPING_DELAY):
    """prefix + text'i on_chunk'a hemen verir.

    Yazma efekti artık arayüzde (app.watch_chat_job + src/stream_pacer.py)
    sabit hızda yapılır; burada yapay bekleme olsaydı Gemma'lı cevaplar
    Gemma'sız cevaplardan farklı hızda akardı.
    """
    on_chunk(prefix + text)
    if delay:
        time.sleep(delay)
    return prefix + text


def answer_with_explanation(question, calculated_answer, on_chunk=None):
    """
    Hesaplanan cevabı ve Gemma açıklamasını tek bir akış olarak üretir.

    Gemma açıklaması arka planda hemen başlar. Bu sırada Python'ın
    hesapladığı sonuç kelime kelime ekrana yazılır; ardından Gemma'nın
    kontrolden geçen her cümlesi aynı cevabın devamı olarak akar.
    "Açıklama hazırlanıyor" gibi ara bir mesaj gösterilmez.
    """
    if on_chunk is None:
        explanation, notice = explain_analysis(question, calculated_answer)
        return _join_explanation(calculated_answer, explanation, notice)

    sentences = queue.Queue()
    outcome = {}

    def worker():
        try:
            outcome["value"] = explain_analysis(
                question,
                calculated_answer,
                on_sentence=sentences.put,
            )
        except Exception as error:  # Arayüz hiçbir durumda takılmasın.
            outcome["value"] = (None, f"Ek model açıklaması alınamadı ({error!r}).")
        finally:
            sentences.put(None)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    shown = _type_out(on_chunk, "", calculated_answer)
    streamed = []

    while True:
        try:
            sentence = sentences.get(timeout=180)
        except queue.Empty:
            break
        if sentence is None:
            break
        prefix = shown if streamed else shown + EXPLANATION_HEADER
        separator = " " if streamed else ""
        shown = _type_out(on_chunk, prefix + separator, sentence)
        streamed.append(sentence)

    thread.join(timeout=1)
    explanation, notice = outcome.get("value", (None, None))

    if streamed:
        # Ekranda görünen metinle kayıttaki metin aynı olsun.
        explanation = " ".join(streamed)

    return _join_explanation(calculated_answer, explanation, notice)


def _join_explanation(calculated_answer, explanation, notice):
    if explanation:
        return calculated_answer + EXPLANATION_HEADER + explanation
    if notice:
        return calculated_answer + "\n\n_Not: " + notice + "_"
    return calculated_answer


RESULTS_HEADER = "\n\n---\n\n**Hesaplanan sonuçlar**\n\n"


def analysis_scope(intent, segment=None, period=None, sentiment=None, topic=None):
    """Gemma'ya analizin kapsamını açıkça söyler (takip sorularında önemli)."""
    game = active_game()
    parts = [
        f"oyun: {game['name']}",
        f"incelenen güncelleme: {game['update_name']} "
        f"({pd.to_datetime(game['update_date']):%d.%m.%Y})",
        f"analiz türü: {intent}",
    ]
    parts.append(f"oyuncu grubu: {segment or 'tüm gruplar'}")
    parts.append(f"dönem: {period or 'tüm dönemler'}")
    if sentiment:
        parts.append("duygu: " + ("olumlu" if sentiment == "Positive" else "olumsuz"))
    if topic:
        parts.append(f"konu: {topic}")
    return "; ".join(parts)


def narrated_answer(question, calculated_answer, on_chunk=None, scope=None):
    """
    Gemma, Python'ın hesapladığı sonucu yorumlayarak soruyu cevaplar.

    Akış: Gemma'nın kontrolden geçen cümleleri hemen ekrana akar; ardından
    hesaplanan tablo/sonuçlar "Hesaplanan sonuçlar" başlığı altında gelir.
    Gemma'nın yazdığı her sayı hesaplanan sonuçla doğrulanır (bkz.
    conversation.narrate_analysis). Gemma yanıt veremezse Python cevabı
    tek başına gösterilir.

    Dönüş: (ekrandaki cevap, Teknik detaylar notları)
    """
    body, notes = split_notes(calculated_answer)
    facts = body + ("\n\n" + notes if notes else "")

    if on_chunk is None:
        narration, notice = narrate_analysis(question, facts, scope=scope)
    else:
        sentences = queue.Queue()
        outcome = {}

        def worker():
            try:
                outcome["value"] = narrate_analysis(
                    question, facts, on_sentence=sentences.put, scope=scope
                )
            except Exception as error:  # Arayüz hiçbir durumda takılmasın.
                outcome["value"] = (None, f"Gemma yorumu alınamadı ({error!r}).")
            finally:
                sentences.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        shown = ""
        streamed = []
        while True:
            try:
                sentence = sentences.get(timeout=180)
            except queue.Empty:
                break
            if sentence is None:
                break
            shown = _type_out(on_chunk, shown + (" " if streamed else ""), sentence)
            streamed.append(sentence)

        thread.join(timeout=1)
        narration, notice = outcome.get("value", (None, None))
        if streamed:
            narration = " ".join(streamed)

    if narration:
        final = narration + RESULTS_HEADER + body
        if on_chunk is not None:
            _type_out(on_chunk, narration + RESULTS_HEADER, body)
        return final, notes

    final = body + (f"\n\n_Not: {notice}_" if notice else "")
    if on_chunk is not None:
        _type_out(on_chunk, "", final)
    return final, notes


# ==========================================================
# SOHBET CEVABI DENETİMİ (Gemma uydurursa gösterme)
# ==========================================================

# Serbest sohbette Gemma'nın uydurduğu bilgiler: oran/yüzde, "anket/rapor"
# gibi olmayan kaynaklar ve seçili oyunun dışındaki oyun/güncelleme adları
# (ör. PUBG sorulurken "The World Update 2.0" veya "M416 %35").
_CHAT_NUMBER_CLAIM = re.compile(r"%\s*\d|\d\s*%|\byüzde\s*\d", re.IGNORECASE)


_CHAT_SOURCE_CLAIM = re.compile(
    r"\b(?:anket|rapor|araştırma|istatistik|veriler(?:e)?\s+göre|verilere\s+göre)\w*",
    re.IGNORECASE,
)


def unsupported_chat_claim(reply: str) -> bool:
    """Sohbet cevabı veride olmayan bir bilgi uyduruyor mu?"""
    text = str(reply)
    if _CHAT_NUMBER_CLAIM.search(text) or _CHAT_SOURCE_CLAIM.search(text):
        return True
    current = active_game()["key"]
    for key, info in GAMES.items():
        if key == current:
            continue
        for name in [info["name"], info["update_name"]]:
            if len(name) >= 5 and name.lower() in text.lower():
                return True
    return False


def safe_chat_answer() -> str:
    game = active_game()
    return (
        f"Bu soruya {game['name']} yorum verisinden bir cevap çıkaramıyorum; "
        "tahmin yürütüp yanlış bilgi vermek istemem. Yorumlardan hesaplayarak "
        "cevaplayabileceğim sorular şunlar gibi:\n\n"
        "- Güncelleme genel olarak sevildi mi?\n"
        "- En çok ne şikâyet ediliyor?\n"
        "- Hangi oyuncu grubu daha olumlu?\n"
        f"- {game['name']} nasıl bir oyun?"
    )


# ==========================================================
# ANA GİRİŞ: ask_chatbot
# ==========================================================

def _simple_result(question, answer, intent, source):
    return {
        "question": question, "answer": answer, "intent": intent,
        "intent_source": source, "model_intent": None, "model_confidence": None,
        "segment": None, "period": None, "sentiment": None, "topic": None,
    }


def ask_chatbot(question: str, history=None, on_chunk=None, game=None,
                exclude_noninformative=None):
    """Soruyu seçili oyunun verisiyle cevaplar.

    game: config.GAMES anahtarı (arayüzde seçili oyun). Soru bir oyunun
    adını geçiriyorsa ("CS2'de ...", "Helldivers ...") o oyun kullanılır.
    exclude_noninformative: True ise düşük bilgili yorumlar (is_informative
    False) hesaba katılmaz; None ise config.EXCLUDE_NONINFORMATIVE kullanılır.
    """
    question = "" if question is None else str(question)
    if not question.strip():
        result = _simple_result(
            question,
            "Boş bir mesaj geldi. Bir soru yazabilirsin; örneğin "
            "\"Toplam kaç yorum var?\" veya \"Güncelleme öncesi ve sonrası "
            "tepki nasıl değişti?\"",
            "empty_input", "input_check",
        )
        result.update(game=resolve_game("", game), game_from_question=False)
        return result

    if len(question) > MAX_QUESTION_CHARS:
        result = _simple_result(
            question[:200],
            f"Mesaj çok uzun ({len(question):,} karakter). Lütfen soruyu "
            f"{MAX_QUESTION_CHARS:,} karakterden kısa yaz.",
            "too_long", "input_check",
        )
        result.update(game=resolve_game("", game), game_from_question=False)
        return result

    named = detect_game(question)
    selected = get_game(game)["key"] if game else DEFAULT_GAME

    # Birden çok oyun ya da "hangi oyun en ..." : oyunlar arası karşılaştırma.
    named_games = detect_games(question)
    if chat_extras.is_game_comparison(correct_typos(question), named_games):
        result = _simple_result(
            question,
            chat_extras.answer_game_comparison(
                named_games if len(named_games) >= 2 else [], lambda key: load_data(key),
                # "Hangi oyunda performans şikâyeti daha çok?": konuya göre sırala.
                topic=_comparison_topic(question),
            ),
            "game_comparison", "local_game_comparison",
        )
        result.update(game=selected, game_from_question=False, selected_game=selected)
        return result

    # Projede olmayan oyun ("Minecraft oyuncuları memnun mu?"). Projedeki
    # bir oyunun adını taşıyan başka oyun ("Baldur's Gate 2") da buraya girer.
    # "CS2 mi Valorant mı daha iyi?" de olmayan oyunu içerdiği için buraya girer.
    other_game = chat_extras.other_game_with_known_name(question) or chat_extras.unsupported_game(question)
    if other_game is not None:
        result = _simple_result(
            question, chat_extras.answer_unsupported_game(other_game),
            "unsupported_game", "local_unsupported_game",
        )
        result.update(game=selected, game_from_question=False, selected_game=selected,
                      other_game=other_game)
        return result

    # Olmayan oyundan sonra "ver bir şey olmaz", "yine de tahmin et": ısrar.
    last_meta = _last_assistant_metadata(history)
    if (
        named is None
        and last_meta.get("intent") == "unsupported_game"
        and chat_extras.is_insistence(question)
    ):
        result = _simple_result(
            question, chat_extras.answer_insistence(last_meta.get("other_game")),
            "unsupported_game", "local_insistence",
        )
        result.update(game=selected, game_from_question=False, selected_game=selected,
                      other_game=last_meta.get("other_game"))
        return result

    # Desteklenen oyunun kapsamda olup olmadığı ("PUBG incelendi mi?").
    if named is not None and chat_extras.is_scope_question(question):
        try:
            count = len(load_data(named))
        except (OSError, ValueError, KeyError, DataUnavailableError):
            count = None
        result = _simple_result(
            question, chat_extras.answer_scope(named, count), "project_info", "local_scope",
        )
        result.update(game=named, game_from_question=True, selected_game=selected)
        return result

    # Steam dışı kaynak ("Reddit yorumları da var mı?").
    source = chat_extras.other_source(question)
    if source is not None:
        result = _simple_result(
            question, chat_extras.answer_other_source(source), "project_info", "local_other_source",
        )
        result.update(game=selected, game_from_question=False, selected_game=selected)
        return result

    game_key = resolve_game(question, game)
    # "PUBG nasıl bir oyun?" -> "En çok ne şikâyet ediliyor?": oyun adı
    # geçmeyen takip sorusu, sohbette son konuşulan oyunla devam eder.
    selected_key = get_game(game)["key"] if game else DEFAULT_GAME
    context_game = conversation_game(history, selected_key) if named is None else None
    if context_game is not None and context_game != game_key:
        game_key = context_game
    else:
        context_game = None
    analysis_question = question
    if named is not None:
        stripped = strip_game_mentions(question)
        # Soruda oyun adından başka bir şey yoksa ("CS2?") metni koru.
        if re.search(r"[^\W\d_]", stripped):
            analysis_question = stripped
    # Tek harflik yazım hataları ("sikayt", "yorumar") kurallardan önce düzeltilir.
    analysis_question = correct_typos(analysis_question)
    question_for_info = correct_typos(question)

    token = _ACTIVE_GAME.set(game_key)
    exclude_token = None
    if exclude_noninformative is not None:
        exclude_token = _EXCLUDE_NONINFORMATIVE.set(bool(exclude_noninformative))
    try:
        # Oyun tanıtımı soruları oyun adıyla birlikte değerlendirilir
        # ("Rust ne zaman çıktı?" adı çıkarılınca anlamını kaybeder).
        game_answer = answer_game_info(question_for_info) if named is not None else None
        if game_answer is not None:
            result = _simple_result(question, game_answer, "game_info", "local_game_info")
        else:
            result = _ask_chatbot_for_game(analysis_question, history, on_chunk)
    except DataUnavailableError as error:
        info = get_game(game_key)
        print(f"[SteamSense] Veri okunamadı ({game_key}): {error}", flush=True)
        result = _simple_result(
            analysis_question,
            f"**{info['name']}** için işlenmiş yorum verisi okunamadı; bu "
            "yüzden bu soruyu hesaplayamıyorum.\n\n"
            "Veriyi yeniden oluşturmak için `python scripts/veri/prepare_data.py "
            f"--game {game_key}` komutunu çalıştırabilir veya "
            "`_yedekler` klasöründeki yedeği geri koyabilirsin.",
            "data_unavailable", "data_error",
        )
    finally:
        if exclude_token is not None:
            _EXCLUDE_NONINFORMATIVE.reset(exclude_token)
        _ACTIVE_GAME.reset(token)

    result["question"] = question
    result["game"] = game_key
    result["game_from_question"] = named is not None
    result["game_from_context"] = context_game is not None
    result["selected_game"] = selected_key
    # Not yalnızca zincirin ilk takip sorusunda yazılır (her cevapta tekrar etmesin).
    last_meta = next(
        (m.get("metadata") or {} for m in reversed(list(history or []))
         if isinstance(m, dict) and m.get("role") == "assistant"),
        {},
    )
    if context_game is not None and result.get("answer") and not last_meta.get("game_from_context"):
        result["answer"] += (
            f"\n\n_Önceki soruda **{get_game(game_key)['name']}** konuşulduğu için "
            "bu cevap da onun verisinden. Seçili oyuna dönmek için sorunda "
            "oyunun adını yazabilir veya \"Yeni sohbet\" başlatabilirsin._"
        )
    return result


def _last_assistant_metadata(history) -> dict:
    """Sohbetteki son asistan cevabının metadata'sı (yoksa boş sözlük)."""
    for message in reversed(list(history or [])):
        if isinstance(message, dict) and message.get("role") == "assistant":
            return message.get("metadata") or {}
    return {}


def _comparison_topic(question: str) -> Optional[str]:
    topic = extract_topic(strip_game_mentions(question))
    return None if topic in (None, GENERAL_TOPIC) else topic


def conversation_game(history, selected_game=None) -> Optional[str]:
    """Sohbette son cevap adıyla anılan (veya ondan devam eden) bir oyun içinse o oyun.

    Yalnızca en son asistan cevabına bakılır: kullanıcı araya oyun adı
    geçmeyen sorular sorsa da zincir sürer, çünkü o cevaplar da
    game_from_context ile işaretlenir. Kullanıcı arada kenar çubuğundan
    başka bir oyun seçtiyse zincir kopar.
    """
    for message in reversed(list(history or [])):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        meta = message.get("metadata") or {}
        if meta.get("selected_game", selected_game) != selected_game:
            return None
        if meta.get("game_from_question") or meta.get("game_from_context"):
            game = meta.get("game")
            return game if game in GAMES else None
        return None
    return None


def _ask_chatbot_for_game(question: str, history=None, on_chunk=None):
    definition_answer = answer_segment_definition(question)

    if definition_answer is not None:
        return {
            "question": question,
            "answer": definition_answer,
            "intent": "segment_definition",
            "intent_source": "local_definition",
            "model_intent": None,
            "model_confidence": None,
            "segment": None,
            "period": None,
            "sentiment": None,
            "topic": None,
        }

    identity_answer = answer_identity(question, history)

    if identity_answer is not None:
        return {
            "question": question,
            "answer": identity_answer,
            "intent": "identity",
            "intent_source": "local_identity",
            "model_intent": None,
            "model_confidence": None,
            "segment": None,
            "period": None,
            "sentiment": None,
            "topic": None,
        }

    date_answer = answer_date_range(question)

    if date_answer is not None:
        return {
            "question": question,
            "answer": date_answer,
            "intent": "date_range",
            "intent_source": "local_date_range",
            "model_intent": None,
            "model_confidence": None,
            "segment": None,
            "period": None,
            "sentiment": None,
            "topic": None,
        }

    game_answer = answer_game_info(question)

    if game_answer is not None:
        return {
            "question": question,
            "answer": game_answer,
            "intent": "game_info",
            "intent_source": "local_game_info",
            "model_intent": None,
            "model_confidence": None,
            "segment": None,
            "period": None,
            "sentiment": None,
            "topic": None,
        }

    project_answer = answer_project_info(question)

    if project_answer is not None:
        return {
            "question": question,
            "answer": project_answer,
            "intent": "project_info",
            "intent_source": "local_project_info",
            "model_intent": None,
            "model_confidence": None,
            "segment": None,
            "period": None,
            "sentiment": None,
            "topic": None,
        }

    # Yöntem/model soruları ("Modelin ne kadar doğru?"): sabit, ölçüme dayalı cevap.
    if chat_extras.is_method_question(question):
        return _simple_result(
            question, chat_extras.answer_method_info(question), "method_info", "local_method_info"
        )

    parsed = classify_question(question)

    # Tüm yorumların olumlu/olumsuz oranını açıkça soruyorsa
    # önceki konuşmadan bağımsız olarak bütün dönemleri kullan.
    t = normalize_text(question)
    t = re.sub(r"[^\w\s]", " ", t)
    t = " ".join(t.split())

    asks_all_reviews = bool(
        re.search(r"\b(?:tum|butun|um)\s+yorum\w*\b", t)
    )

    asks_sentiment_rate = (
        any(word in t for word in ("olumlu", "olumsuz"))
        and any(word in t for word in ("yuzde", "oran", "kaci"))
    )

    mentions_segment = any(
        word in t for word in ("dusuk", "orta", "yuksek")
    )

    mentions_period = any(
        word in t for word in ("oncesi", "sonrasi", "once", "sonra")
    )

    if (
        asks_all_reviews
        and asks_sentiment_rate
        and not mentions_segment
        and not mentions_period
    ):
        parsed.update({
            "intent": "overall_sentiment",
            "intent_source": "explicit_all_reviews_rule",
            "model_intent": None,
            "model_confidence": None,
            "segment": None,
            "period": None,
            "sentiment": None,
            "topic": None,
        })

    # Önceki cevap örnek yorum listesiyse ve bu mesaj sınıflandırılamadıysa
    # ("önceki 5 tane yorumu istemiştim" gibi), önceki isteğe göre devam et.
    follow_up = None
    if parsed["intent"] in {UNCLASSIFIED_ANALYSIS, "fallback"}:
        follow_up = example_follow_up(question, history)
        if follow_up is not None:
            parsed.update({
                "intent": "example_reviews",
                "intent_source": "example_follow_up",
                "segment": follow_up["segment"],
                "period": follow_up["period"],
                "sentiment": follow_up["sentiment"],
                "topic": follow_up["topic"],
                "sample_count": follow_up["sample_count"],
            })
        elif wants_translation(question) and re.search(
            r"\byorum\w*", normalize_text(question)
        ) and not re.search(
            # "Neden sadece İngilizce yorumlar kullanıldı?" çeviri isteği değil.
            r"\b(?:neden|niye|nicin|kullanil\w*|secil\w*|hangi\s+dil\w*)\b"
            r"|\bvar\s+m[iu]\b",
            normalize_text(question),
        ):
            # "Yorumları Türkçeye çevir" = çevirili örnek yorum isteği.
            parsed.update({
                "intent": "example_reviews",
                "intent_source": "translation_rule",
            })

    # Takip sorusu: "Peki düşük oynayanlar?", "Güncelleme sonrası?"
    # Model veya geniş bir kural bu kısa mesajı başka bir analize
    # yönlendirse bile önceki analiz yeni filtreyle tekrarlanır.
    if follow_up is None and parsed["intent_source"] not in (
        "example_follow_up", "translation_rule",
    ):
        carried = analysis_follow_up(question, history)
        if carried is not None and (
            parsed["intent_source"] != "rule" or is_bare_follow_up(question)
        ):
            parsed.update({
                "intent": carried["intent"],
                "intent_source": "follow_up",
                "segment": carried["segment"],
                "period": carried["period"],
                "sentiment": carried["sentiment"],
                "topic": carried["topic"],
            })

    intent = parsed["intent"]
    segment = parsed["segment"]
    period = parsed["period"]
    sentiment = parsed["sentiment"]
    topic = parsed["topic"]
    sample_count = parsed["sample_count"]

    # Günlük sohbet: Ollama yanıtını üretirken ekrana aktar.
    if intent in SOCIAL_ANSWERS:
        reply, notice = generate_reply(
            question,
            history=history,
            on_chunk=on_chunk,
            game=active_game(),
        )

        if reply and unsupported_chat_claim(reply):
            # Gemma veride olmayan sayı/kaynak/oyun bilgisi uydurdu: gösterme.
            answer = safe_chat_answer()
            parsed["intent_source"] = "ollama_filtered"
        elif reply:
            answer = reply
            parsed["intent_source"] = "ollama"
        else:
            # Ollama kapalı/model yok: hazır Türkçe cevap ve kullanım ipucu.
            # Veri soruları Ollama olmadan da hesaplanır.
            answer = SOCIAL_ANSWERS.get(intent) or SOCIAL_ANSWERS["fallback"]
            parsed["intent_source"] = "ollama_unavailable"
            if notice:
                notice += (
                    " Sohbet modeli olmadan da veri sorularını "
                    "(sayılar, oranlar, şikâyetler) cevaplayabilirim."
                )

        if notice:
            answer += "\n\n_Not: " + notice + "_"

        return {
            "question": question,
            "answer": answer,
            **{
                key: value
                for key, value in parsed.items()
                if key != "sample_count"
            },
        }

    # Analiz soruları: İşlenmiş CSV üzerinden hesapla.
    try:
        df = load_data()
    except (OSError, ValueError, KeyError) as error:
        raise DataUnavailableError(str(error)) from error

    if intent == "comparison_report":
        answer = answer_comparison_report(
            df,
            question,
            segment=segment,
        )

    elif intent == "review_count":
        answer = answer_review_count(
            df,
            segment=segment,
            period=period,
            sentiment=sentiment,
            topic=topic,
        )
    elif intent == "overall_sentiment":
        t = normalize_text(question)

        # Güncellemenin beğenilmesini soruyorsa,
        # açık bir dönem belirtilmediğinde sonrasını değerlendir.
        asks_update_reception = (
            "guncelleme" in t
            and any(word in t for word in (
                "begen", "sevil", "memnun", "basarili",
            ))
        )

        if period is None and asks_update_reception:
            period = "Güncelleme Sonrası"
            parsed["period"] = period

        if segment is not None:
            # Genel oran fonksiyonu segment filtresi uygulamaz;
            # segment belirtilmişse kapsamı korumak için segment cevabı kullanılır.
            answer = answer_segment_sentiment(
                df,
                segment=segment,
                period=period,
            )
        else:
            answer = answer_overall_sentiment(
                df,
                period=period,
            )

    elif intent == "before_after":
        answer = answer_before_after(df, segment=segment)

    elif intent == "segment_sentiment" and segment is None:
        # Belirli bir grup adı yoksa ("oyuncu grupları arasında fark var mı?")
        # kullanıcıya geri soru sormak yerine üç grubu birlikte göster.
        intent = "segment_comparison"
        answer = answer_segment_comparison(
            df,
            period=period,
        )

    elif intent == "segment_sentiment":
        answer = answer_segment_sentiment(
            df,
            segment=segment,
            period=period,
            requested_sentiment=sentiment,
        )

    elif intent == "segment_comparison":
        answer = answer_segment_comparison(
            df,
            period=period,
        )

    elif intent == "top_complaints":
        answer = answer_top_complaints(
            df,
            segment=segment,
            period=period,
        )

    elif intent == "topic_analysis":
        answer = answer_topic_analysis(
            df,
            segment=segment,
            period=period,
            sentiment=sentiment,
            topic=topic,
        )

    elif intent == "example_reviews":
        answer = answer_example_reviews(
            df,
            segment=segment,
            period=period,
            sentiment=sentiment,
            topic=topic,
            count=sample_count,
            translate=(
                follow_up["translate"] if follow_up is not None
                else wants_translation(question)
            ),
            exclude_ids=follow_up["exclude_ids"] if follow_up is not None else None,
        )

    else:
        answer = (
            "Sorunu güvenilir biçimde sınıflandıramadım. "
            "Toplam yorum sayısı, güncelleme öncesi-sonrası, "
            "oyuncu segmentleri, olumlu/olumsuz oranlar, "
            "şikâyet konuları, belirli bir konu veya örnek yorumlar "
            "hakkında soru sorabilirsin."
        )
        if looks_english(question):
            answer += (
                "\n\nSoruları şimdilik Türkçe anlıyorum; örneğin "
                "\"Güncellemeden sonra oyuncular nasıl tepki verdi?\" "
                "diye sorabilirsin."
            )

    # Önce Python'ın hesapladığı cevabı göster.
    explanation_intents = {
        "overall_sentiment",
        "before_after",
        "segment_sentiment",
        "segment_comparison",
        "top_complaints",
        "topic_analysis",
        "comparison_report",
    }

    footer = game_footer(_ACTIVE_GAME.get())
    if intent in ANALYSIS_INTENTS and _EXCLUDE_NONINFORMATIVE.get():
        excluded = excluded_review_count()
        if excluded:
            footer += (
                f"\n\n_Düşük bilgili {excluded:,} yorum (3 kelimeden kısa, "
                "sembol veya tekrar) hesaba katılmadı._"
            )
    if footer and intent in ANALYSIS_INTENTS:
        body, answer_notes = split_notes(answer)
        answer = body + footer + (NOTES_MARKER + answer_notes if answer_notes else "")

    notes = ""
    if GEMMA_NARRATES and intent in NARRATED_INTENTS:
        scope = analysis_scope(intent, segment, period, sentiment, topic)
        if intent == "comparison_report":
            scope = analysis_scope(intent, segment)
        answer, notes = narrated_answer(question, answer, on_chunk, scope=scope)
    elif intent in explanation_intents:
        body, notes = split_notes(answer)
        answer = answer_with_explanation(question, body, on_chunk)
    else:
        answer, notes = split_notes(answer)

    return {
        "question": question,
        "answer": answer,
        "intent": intent,
        "intent_source": parsed["intent_source"],
        "model_intent": parsed["model_intent"],
        "model_confidence": parsed["model_confidence"],
        "segment": segment,
        "period": period,
        "sentiment": sentiment,
        "topic": topic,
        "notes": notes,
    }
