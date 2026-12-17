# ==========================================================================
# chat_rules.py — Soru türü kuralları
# --------------------------------------------------------------------------
# rule_intent: sorunun türünü (yorum sayısı, şikâyet, karşılaştırma...) kurallarla
# belirler. Ayrıca rapor isteği ve 'Peki düşük oynayanlar?' gibi takip soruları.
# ==========================================================================

import re
from typing import Optional
from src.text_utils import normalize_text, contains_any
from src.chat_common import ANALYSIS_INTENTS, GENERAL_TOPIC
from src.chat_parsing import _translation_language_in, count_segment_mentions, extract_period, extract_sample_count, extract_segment, extract_sentiment, extract_topic, wants_evaluation, wants_translation


# ==========================================================
# SORUDAN FİLTRELERİ ÇIKAR
# ==========================================================

def _last_example_request(history):
    """Son asistan cevabı örnek yorum listesiyse onun filtrelerini döndürür."""
    for message in reversed(list(history or [])):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        metadata = message.get("metadata") or {}
        if metadata.get("intent") != "example_reviews":
            return None
        return {
            "segment": metadata.get("segment"),
            "period": metadata.get("period"),
            "sentiment": metadata.get("sentiment"),
            "topic": metadata.get("topic"),
            "translated": _translation_language_in(str(message.get("content", ""))),
            "shown_ids": re.findall(r"review_id:\s*(\d+)", str(message.get("content", ""))),
        }
    return None


def example_follow_up(question, history):
    
    previous = _last_example_request(history)
    if previous is None:
        return None

    t = normalize_text(question)
    count = extract_sample_count(question, default=None)
    requested_language = wants_translation(question)
    cue = (
        count is not None
        or requested_language
        or re.search(r"\b(?:yorum\w*|daha|tane\w*|istemis\w*|istedi\w*|bunlar\w*|onlar\w*)\b", t)
        or wants_evaluation(question)
    )
    if not cue:
        return None

    return {
        **{key: previous[key] for key in ("segment", "period", "sentiment", "topic")},
        "sample_count": count or len(previous["shown_ids"]) or 3,
        # Yeni bir dil istendiyse o dil, yoksa önceki cevabın dili.
        "translate": requested_language or previous["translated"],
        # "2 tane daha" → daha önce gösterilenleri tekrar gösterme.
        "exclude_ids": previous["shown_ids"] if re.search(r"\bdaha\b|\bbaska\w*|\byeni\w*", t) else [],
        # "Neden değerlendirmedin?": yeni yorum değil, gösterilen yorumlar değerlendirilir.
        "only_ids": (
            previous["shown_ids"]
            if wants_evaluation(question) and count is None
            and not re.search(r"\bdaha\b|\bbaska\w*|\byeni\w*", t) else []
        ),
    }


def is_playtime_trend_question(normalized: str) -> bool:
   
    return bool(
        re.search(r"\boynama\s+sure\w*\s+(?:art|azal|uzadik|kisal)\w*", normalized)
        or (
            re.search(r"\boynama\s+sure\w*\s+gore\b|\bgrup\w*\s+aras\w*", normalized)
            and re.search(r"\b(?:degis|fark|karsilastir|kiyasla)\w*", normalized)
        )
    )


def wants_comparison_report(question: str) -> bool:
    t = normalize_text(question)

    before = bool(
        re.search(r"\b(?:once|oncesi)\w*\b", t)
    )
    after = bool(
        re.search(r"\b(?:sonra|sonrasi)\w*\b", t)
    )

    explicit_comparison = bool(
        re.search(
            r"\b(?:karsilastir\w*|kiyasla\w*|"
            r"degis\w*|fark\w*)\b",
            t,
        )
    )

    # "Güncellemeden sonra yorumlar daha mı olumlu?"
    more_or_less = bool(
        re.search(
            r"\bdaha\s+mi\s+(?:olumlu|olumsuz|memnun|iyi|kotu)\w*"
            r"|\bdaha\s+(?:olumlu|olumsuz|memnun)\w*\s+mi\b",
            t,
        )
    )

    # "Güncellemenin etkisi ne oldu?"
    update_effect = bool(
        re.search(r"\bguncelleme\w*\b", t)
        and re.search(r"\betki\w*\b", t)
    )

    mentions_reviews = bool(re.search(r"\byorum\w*\b", t))

    change = bool(
        re.search(
            r"\b(?:artti|artmis|artiyor|"
            r"azaldi|azalmis|azaliyor|"
            r"yukseldi|yukselmis|"
            r"dustu|dusmus|dusuyor)\b",
            t,
        )
    )

    groups = bool(
        re.search(r"\b(?:grup\w*|segment\w*)\b",t,)
        or "oynama suresi" in t
        or "oynama sureleri" in t
    )

    metrics = bool(re.search(r"\b(?:oran\w*|yuzde\w*|duygu\w*|" r"memnun\w*|olumlu|olumsuz)\b",t,))

    one_period = before or after

    # "Sonuçlar ne gösteriyor?", "Kısaca özet geçer misin?", "En önemli bulgune?"
    #  dönem ve grup özetini veren karşılaştırma raporu.
    if re.search(r"\bsonuclar\w*\s+(?:\w+\s+)?ne\s+goster\w*|\bozet\w*|\bbulgu\w*" r"|\brapor\w*\s+(?:hazirla|olustur|yaz|cikar|ver)\w*|\bsunum\w*", t):
        return True

    
    if is_playtime_trend_question(t) and not one_period:
        return False

    return (
        (before and after and (explicit_comparison or change or metrics))
        or (groups and metrics and explicit_comparison)
        or (one_period and (change or more_or_less)
            and (metrics or mentions_reviews or more_or_less))
        or (one_period and explicit_comparison
            and (metrics or mentions_reviews))
        or update_effect
    )


def comparison_segment(question: str):
    t = normalize_text(question)
    if re.search(r"(?:her|butun|tum|uc)\s+(?:oyuncu\s+)?grup", t):
        return None
    # 'düşük, orta ve yüksek oynama süresi' gibi ortak isimli sıralamalar.
    mentions = [bool(re.search(rf"\b{word}\b", t)) for word in ("dusuk", "orta", "yuksek")]
    if sum(mentions) > 1:
        return None
    return extract_segment(question)


# ==========================================================
# GENEL AMAÇLI INTENT ROUTER
# ==========================================================

def _contains_any(text: str, patterns) -> bool:
    return contains_any(text, patterns)


_POSITIVE_REASON = re.compile(r"\b(?:neden|niye|nicin|sebep\w*|sebeb\w*)\b"
)


_POSITIVE_WORDS = re.compile(
    r"\b(?:memnun\w*|begen\w*|sev\w*|olumlu\w*|pozitif\w*|"
    r"tavsiye\s+ed\w*)\b"
)


def asks_positive_reason(question: str) -> bool:
    """'Oyuncular neden memnun?', 'Neyi beğenmişler?' gibi olumlu neden soruları."""
    t = normalize_text(question)
    if re.search(r"memnun\s+degil|begenme|sevme|olumsuz|negatif|sikayet", t):
        return False
    # "Oyuncular en çok neyi övüyor?" kendi başına olumlu neden sorusudur.
    if re.search(r"\b(?:neyi|neleri)\s+(?:ov|takdir)\w*|\bovul(?:en|uyor)\w*", t):
        return True
    asks = bool(_POSITIVE_REASON.search(t)) or bool(
        re.search(r"\bneyi\s+(?:begen|sev)\w*", t)
    )
    return asks and bool(_POSITIVE_WORDS.search(t))


def rule_intent(question: str) -> Optional[str]:
    
    t = normalize_text(question)

    # Tek kelimelik sorular: "oran?", "örnek?", "gruplar?"
    bare = re.sub(r"[^\w\s]", " ", t).strip()
    if bare in {"oran", "oranlar", "olumlu oran", "olumsuz oran"}:
        return "overall_sentiment"
    if bare in {"ornek", "ornekler", "ornek yorum"}:
        return "example_reviews"
    if bare in {"gruplar", "segmentler", "oyuncu gruplari"}:
        return "segment_comparison"

    # Önce açık örnek yorum isteğini yakala.
    has_review = bool(
        re.search(r"\byorum\w*\b", t)
    )

    sample_quantity = bool(
        re.search(
            r"\b(?:[1-5]|bir|iki|uc|dort|bes)\s+"
            r"(?:(?:tane|adet|olumsuz|olumlu|negatif|"
            r"pozitif|gercek|ornek)\s+)*yorum\w*\b",
            t,
        )
    )

    sample_action = bool(
        re.search(
            r"\b(?:goster\w*|getir\w*|listele\w*|"
            r"paylas\w*|ver|oku\w*|gormek)\b",
            t,
        )
    )

    sample_detail = bool(
        re.search(
            r"\b(?:ornek\w*|kimlik\w*|id\w*)\b",
            t,
        )
    )

    if (
        has_review
        and sample_action
        and (sample_quantity or sample_detail)
    ):
        return "example_reviews"

    # "Olumsuz bir yorum okumak istiyorum" gibi doğal istekler.
    if re.search(r"\byorum\w*\s+(?:okumak|gormek)\b", t):
        return "example_reviews"

    # Konu sorusunu, segmentin duygu oranından önce yakala.
    asks_topics = bool(
        re.search(
            r"\bhangi\s+(?:konu|baslik|tema)\w*\b",
            t,
        )
        or "neyden bahsed" in t
        or "nelerden bahsed" in t
        or "ne hakkinda" in t
        or "konu dagilimi" in t
        or re.search(r"\bkonu\w*\s+(?:neler|nedir|ne)\b", t)
        or re.search(r"\bkonu\w*\b.*\bdagilim\w*", t)
        # "En çok konuşulan 3 konu"
        or re.search(r"\bkonusulan\b.*\bkonu\w*|\bkonu\w*\b.*\bkonusul\w*", t)
    )

    negative_context = bool(
        re.search(
            r"\b(?:olumsuz\w*|negatif\w*|"
            r"sikayet\w*|elestir\w*|sorun\w*|problem\w*)\b",
            t,
        )
    )

    if asks_topics:
        if negative_context:
            return "top_complaints"

        return "topic_analysis"

    # Olumsuz yorumların nedenini/konusunu soran mesajlar.
    asks_reason = bool(
        re.search(
            r"\b(?:neden\w*|sebep\w*|sebeb\w*|niye|neyden|nelerden|neyi)\b",
            t,
        )
        or "ne hakkinda" in t
        or "ne anlatil" in t
        or "neyi elestir" in t
    )

    negative_context = bool(
        re.search(
            r"\b(?:olumsuz\w*|negatif\w*|sikayet\w*|"
            r"elestir\w*|kotu\w*|kizgin\w*)\b",
            t,
        )
        or "memnun degil" in t
        or "begenme" in t
        or "sevme" in t
        or "tavsiye etm" in t
    )

    if asks_reason and negative_context:
        return "top_complaints"

    # "Güncelleme sonrası oyuncuların sevmediği taraf nedir?"
    if re.search(r"\b(?:sevme|begenme|hoslanma)\w*", t) and re.search(
        r"\b(?:nedir|neler\w*|ne|hangi\w*|taraf\w*|yon\w*|kisim\w*)\b", t
    ):
        return "top_complaints"

    # "Olumlu oran neden düştü?": düşüşün nedeni = şikâyet konuları.
    if asks_reason and re.search(r"\b(?:dustu|dusmus|azaldi|azalmis|geriledi|kotulesti)\b", t):
        return "top_complaints"

    # "Fark istatistiksel olarak anlamlı mı?", "p değeri kaç?": dönem testi.
    if re.search(r"\bistatistiksel\w*|\banlamli\s+m[iu]\b|\bp\s+deger\w*", t):
        return "before_after"

    # "Oyuncular neden memnun?" = olumlu yorumların konu dağılımı.
    if asks_positive_reason(question):
        return "topic_analysis"

    # 1) Örnek yorum isteme açıkça olmalı.
    example_actions = [
        "yorum goster",
        "yorumlari goster",
        "yorum getir",
        "yorumlari getir",
        "yorum ver",
        "yorumlari ver",
        "yorumlardan goster",
        "yorumlarindan goster",
        "yorumu goster",
        "yorumu ver",
        "ornek yorum",
        "gercek yorum",
        "bir kac yorum",
        "birkac yorum",
        "ornegi",
        "ornekleri",
    ]

    if _contains_any(t, example_actions):
        return "example_reviews"

    # "Oyun çöküyor mu, bu konuda yorum var mı?": sayı değil, konunun
    # yorumlarda nasıl geçtiğini soruyor.
    if (
        extract_topic(question) not in (None, GENERAL_TOPIC)
        and re.search(r"\byorum\w*\s+var\s+m[iu]\b", t)
        and not re.search(r"\bkac\b|\bsayi\w*", t)
    ):
        return "topic_analysis"

    # 2) Sayım soruları. "Kaç yorum var?" asla örnek yoruma gitmez.
    count_patterns = [
        "kac yorum",
        "kac tane yorum",
        "yorum sayisi",
        "yorum sayısı",
        "ne kadar yorum",
        "toplam kac",
        "toplamda kac",
        "yorum hacmi",
        "kac oyuncu",
        "kac adet",
        "yorum bulunuyor",
        "yorum bulunmakta",
        "yorum var",
    ]

    if (
        _contains_any(t, count_patterns)
        # "kaç olumsuz yorumu var", "kaç kişi yorum yapmış", "kaç gözlem var",
        # "örneklem büyüklüğü ne kadar"
        or re.search(r"\bkac\s+(?:\w+\s+){0,2}(?:yorum|inceleme|gozlem|degerlendirme|kayit)\w*", t)
        or re.search(r"\b(?:yorum|inceleme|degerlendirme)\w*\s+(?:sayi|adedi|adet)\w*", t)
        or re.search(r"\b(?:gozlem|orneklem)\w*\s+(?:sayi|buyuklu)\w*", t)
        or re.search(r"\borneklem\w*\b.*\bne\s+kadar\b", t)
        or re.search(r"\bveri\s+seti\w*\s+(?:buyuklu|boyut|hacm)\w*", t)
        or re.search(r"\b(?:yorum|inceleme)\w*\s+sayi\w*", t)
        or re.search(r"\bkac\s+kisi\b", t)
    ):
        return "review_count"

    # "Oynama süresi arttıkça memnuniyet değişiyor mu?"
    if is_playtime_trend_question(t):
        return "segment_comparison"

    # "Dönemler arasında fark var mı?", "Güncelleme memnuniyeti artırdı mı
    # azalttı mı?": iki dönemin karşılaştırması.
    if re.search(r"\bdonem\w*\s+aras\w*", t) and re.search(
        r"\b(?:fark\w*|degis\w*|karsilastir\w*|kiyasla\w*)", t
    ):
        return "before_after"
    # "Güncelleme oyuncuları daha mutlu etti mi?": öncesine göre karşılaştırma.
    if re.search(r"\b(?:guncelleme|yama|update)\w*", t) and re.search(
        r"\bdaha\s+(?:mutlu|memnun|olumlu|olumsuz|mutsuz)\s+(?:et|yap|kil)\w*", t
    ):
        return "before_after"

    # "Güncellemeyle birlikte olumlu oran nasıl değişti?" (grup anılmadan).
    if (
        re.search(r"\b(?:guncelleme|yama|update)\w*", t)
        and re.search(r"\bdegis(?:ti|mis|ir|iyor|ecek)\w*", t)
        and extract_segment(question) is None
        and not re.search(r"\bgrup\w*|\bsegment\w*", t)
    ):
        return "before_after"
    if re.search(r"\b(?:guncelleme|yama|update)\w*", t) and re.search(
        # Soru eki ünlü uyumuna göre "mı/mi/mu/mü" (normalize: mi/mu).
        r"\b(?:artir|azalt|iyilestir|kotulestir|dusur|yukselt|etkile)\w*\s+m[iu]\b", t
    ):
        return "before_after"

    # "Güncellemeden sonra ne oldu?", "Oyuncular nasıl tepki gösterdi?":
    # güncellemenin etkisi = önce/sonra karşılaştırması.
    if re.search(r"\bnasil\s+(?:bir\s+)?tepki\w*|\btepki\w*\s+(?:nasil|ne)\b", t) or (
        re.search(r"\bne\s+(?:oldu|olmus|degisti)\b", t)
        and re.search(r"\b(?:guncelleme|yama|update|sonra|sonrasi)\w*", t)
    ):
        return "before_after"

    # "Güncelleme sonrası oynanabilirlik arttı mı?": dönem karşılaştırması.
    if re.search(r"\bsonra\w*", t) and re.search(
        r"\b(?:artti|azaldi|iyilesti|kotulesti|dustu|yukseldi|artmis|azalmis|iyilesmis|kotulesmis)\w*\s+m[iu]\b", t
    ):
        return "before_after"

    # 3) Önce / sonra karşılaştırması
    before_words = [
        "once",
        "oncesi",
    ]
    after_words = [
        "sonra",
        "sonrasi",
    ]
    comparison_words = [
        "degisti",
        "degisim",
        "fark",
        "karsilastir",
        "artti",
        "azaldi",
        "yukseldi",
        "dustu",
        "tepki",
    ]

    if (
        _contains_any(t, before_words)
        and _contains_any(t, after_words)
        and _contains_any(t, comparison_words)
    ):
        return "before_after"

    # "Güncelleme sonrası olumlu oran arttı mı?" gibi sorular
    # önce kelimesini yazmasa bile geçmiş dönemle karşılaştırma ister.
    if (
        extract_period(question) == "Güncelleme Sonrası"
        and _contains_any(
            t,
            ["artti", "azaldi", "yukseldi", "dustu", "degisti",
             "cogaldi", "cogalmis", "artmis", "azalmis"]
        )
    ):
        return "before_after"

    # 4) Şikâyet dağılımı / neden şikâyet
    complaint_patterns = [
        "en cok neden sikayet",
        "en cok neyden sikayet",
        "en fazla neden sikayet",
        "neden sikayet etmis",
        "nelerden sikayet",
        "neyden sikayet",
        "sikayet konulari",
        "en buyuk sikayet",
        "ne uzuyor",
        "neyden yakin",
        "nelerden yakin",
        "en cok yakin",
        "ne rahatsiz ediyor",
        "neye kiziyor",
        "ne sinirlendiriyor",
        "temel problem",
        "temel sorun",
    ]

    if _contains_any(t, complaint_patterns):
        return "top_complaints"

    # 5) Segmentleri birbirleriyle karşılaştırma
    segment_compare_patterns = [
        "hangi oyuncu grubu",
        "hangi oynama suresi grub",
        "hangi grup en",
        "hangi grubun",
        "hangi oyuncu grubunun",
        "hangi oyuncu grubu en",
        "en mutsuz oyuncu grub",
        "en mutsuz grup",
        "hangi grup daha",
        "en memnun grup",
        "en olumlu grup",
        "en olumsuz grup",
        "en memnun oyuncu grub",
        "en olumlu oyuncu grub",
        "en olumsuz oyuncu grub",
        "oyuncu gruplarini karsilastir",
        "segmentleri karsilastir",
        "segmentlerini karsilastir",
        "oyuncu gruplarinin",
        "segmentlerin",
        "gruplara gore",
        "segmentlere gore",
        "gruplarin",
        "gruplari karsilastir",
    ]

    if _contains_any(t, segment_compare_patterns):
        return "segment_comparison"

    # İki farklı oyuncu grubu birlikte anılıyorsa karşılaştırma isteniyordur:
    # "Yeni oyuncular mı yoksa deneyimli oyuncular mı daha memnun?"
    if count_segment_mentions(question) >= 2:
        return "segment_comparison"

    segment = extract_segment(question)
    sentiment = extract_sentiment(question)
    topic = extract_topic(question)

    # 6) Belirli segmentin duygu durumu
    if segment is not None and topic is None:
        segment_sentiment_patterns = [
            "ne dusunuyor",
            "ne diyor",
            "nasil bulmus",
            "nasil buldu",
            "nasil degerlendirmis",
            "memnun",
            "olumlu",
            "olumsuz",
            "oran",
            "tepki",
            "gorusu",
            "gorusleri",
            "sevmis",
            "sevdi",
            "begen",
            "dusun",
        ]

        if _contains_any(t, segment_sentiment_patterns):
            return "segment_sentiment"

    # 7) Belirli konu analizi
    if topic is not None:
        return "topic_analysis"

    topic_patterns = [
        "hangi konular",
        "konu dagilimi",
        "konular neler",
        "nelerden bahsetmis",
        "nelerden bahsediyor",
        "en cok hangi konu",
    ]

    if _contains_any(t, topic_patterns):
        return "topic_analysis"

    # Belirli bir konu adı geçmeyen genel sorun soruları şikâyet analizidir.
    problem_patterns = [
        "en buyuk sorun",
        "en buyuk problem",
        "en cok sorun",
        "sorun var",
        "problem var",
        "sorunlar neler",
        "problemler neler",
    ]

    if (
        _contains_any(t, problem_patterns)
        or re.search(r"\b(?:sorun|problem)\w*\s+(?:neler|nedir|ne)\b", t)
    ):
        return "top_complaints"

    # 8) Genel sentiment
    overall_patterns = [
        "genel olarak",
        "sevildi mi",
        "begenildi mi",
        "basarili olmus mu",
        "nasil karsilandi",
        "nasil karsilamis",
        "oyuncular nasil bulmus",
        "nasil buldu",
        "nasil buldular",
        "nasil bulmus",
        "nasil bulmuslar",
        "oyuncular memnun mu",
        "memnun etti mi",
        "iyi gelmis mi",
        "iyi geldi mi",
        "ise yaramis mi",
        "ise yaradi mi",
        "ne hissetti",
        "ne hissetmis",
        "nefret etmis",
        "nefret etti",
        "berbat",
        "berbatti",
        "genel kani",
        "memnun gorunuyor",
        "begenmiyor",
        "begenmiyorlar",
        "memnun etmis mi",
        "memnun kaldi mi",
        "memnun kalmis mi",
        "ne kadari olumlu",
        "ne kadari olumsuz",
        "tavsiye orani",
        "hoslanmis mi",
        "hoslandi mi",
        "hoslanmislar mi",
        "seviyor mu",
        "seviyorlar mi",
        "genel tonu",
        "genel ton",
        "oneriyor mu",
        "oneriyorlar mi",
        "tavsiye ediyor mu",
        "tavsiye ediyorlar mi",
        "genel tepki",
        "genel gorus",
        "genel duygu",
        "duygu durumu",
        "genel sonuc",
        "genel memnuniyet",
        "geneli nasil",
        "sevdi mi",
        "sevdiler mi",
        "sevmis mi",
        "sevmisler mi",
        "begendi mi",
        "begenmis mi",
        "nasil karsilan",
        "ne dusunuyor",
        "tavsiye ediyor mu",
        "tavsiye edilmis mi",
        "tavsiye ediliyor mu",
        "memnuniyet orani",
        "ne kadar begenil",
        "ne kadar sevil",
        "basarili mi",
        "basarili ol",
        "hosnut",
    ]

    if _contains_any(t, overall_patterns):
        return "overall_sentiment"

    # "Olumlu yorum oranı nedir?", "Yorumların yüzde kaçı olumsuz?"
    if sentiment is not None and re.search(r"\b(?:oran\w*|yuzde\w*)\b", t):
        return "overall_sentiment"

    # Period + sentiment sorusu, örn: "Güncelleme sonrasında olumlu oran ne?"
    if extract_period(question) is not None and sentiment is not None:
        return "overall_sentiment"

    return None


# ==========================================================
# TAKİP SORULARI ("Peki düşük oynayanlar?")
# ==========================================================

_FOLLOW_UP_START = re.compile(r"^(?:peki|ya|bir de|birde|o zaman|ayni|aynisi|bunu|bu sefer)\b")

_ALL_GROUPS = re.compile(r"\b(?:tum|butun|her|uc)\s+(?:oyuncu\s+)?(?:grup|segment)\w*")

def _last_analysis_metadata(history):
    """Son asistan cevabı bir veri analiziyse onun intent ve filtrelerini döndürür."""
    for message in reversed(list(history or [])):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        metadata = message.get("metadata")
        if not isinstance(metadata, dict):
            metadata = message
        if metadata.get("intent") in ANALYSIS_INTENTS:
            return metadata
        # Yalnızca en son asistan cevabına bakılır; daha eski bağlam taşınmaz.
        return None
    return None


def is_bare_follow_up(question: str) -> bool:
   
    t = normalize_text(question)
    t = " ".join(re.sub(r"[^\w\s]", " ", t).split())
    if len(t.split()) > 4:
        return False
    return not re.search(
        r"\b(?:goster\w*|getir\w*|listele\w*|ver|kac|karsilastir\w*|"
        r"kiyasla\w*|neden|niye|oran\w*|yuzde\w*|sayi\w*|ornek\w*|"
        # "Oyuncular memnun mu?" kendi başına bir analiz isteğidir.
        r"memnun\w*|sikayet\w*|begen\w*|sevil\w*|tepki\w*)\b",
        t,
    )


def analysis_follow_up(question, history):

    # Kısa takip sorularında önceki analizin intent'ini ve filtrelerini korur.

    # Örn. "Yüksek oynama süreli oyuncular memnun mu?" cevabından sonra
    # "Peki düşük oynayanlar?" sorusu aynı analizi Düşük grup için yapar.
    # Yeni soruda geçen filtre eskisinin yerine geçer; geçmeyenler aynen kalır.
    previous = _last_analysis_metadata(history)
    if previous is None:
        return None

    t = normalize_text(question)
    t = " ".join(re.sub(r"[^\w\s]", " ", t).split())
    starts_like_follow_up = bool(_FOLLOW_UP_START.match(t))

    # Uzun ve bağımsız görünen cümleler yeni soru sayılır.
    # "Peki/Ya" ile başlamayan mesaj yalnızca çok kısa bir filtre ifadesiyse
    # ("Düşük oynayanlar?") takip sayılır; "Oyuncular neden memnun?" yeni sorudur.
    if starts_like_follow_up:
        if len(t.split()) > 8:
            return None
    elif len(t.split()) > 3 or re.search(
        r"\b(?:neden|niye|nasil|kac|hangi|ne|nedir)\b", t
    ):
        return None

    new_filters = {
        "segment": extract_segment(question),
        "period": extract_period(question),
        "sentiment": extract_sentiment(question),
        "topic": extract_topic(question),
    }
    clear_segment = bool(_ALL_GROUPS.search(t))

    if not any(new_filters.values()) and not clear_segment:
        return None

    merged = {
        key: previous.get(key)
        for key in ("segment", "period", "sentiment", "topic")
    }
    merged.update({k: v for k, v in new_filters.items() if v is not None})

    intent = previous["intent"]

    if clear_segment:
        merged["segment"] = None
        if intent in ("segment_sentiment", "overall_sentiment"):
            intent = "segment_comparison"
    elif new_filters["segment"] is not None and intent == "segment_comparison":
        intent = "segment_sentiment"

    # Öncesi/sonrası karşılaştırmasından sonra tek dönem istenirse
    # ("Güncelleme sonrası?") aynı tabloyu tekrarlamak yerine o dönemi göster.
    if new_filters["period"] is not None and intent in ("comparison_report", "before_after"):
        intent = "segment_sentiment" if merged["segment"] else "segment_comparison"

    return {"intent": intent, **merged}


# Bu modülün dışa açtığı adlar (chatbot.py hepsini yeniden dışa aktarır).
__all__ = [
    "_last_example_request",
    "example_follow_up",
    "is_playtime_trend_question",
    "wants_comparison_report",
    "comparison_segment",
    "_contains_any",
    "_POSITIVE_REASON",
    "_POSITIVE_WORDS",
    "asks_positive_reason",
    "rule_intent",
    "_FOLLOW_UP_START",
    "_ALL_GROUPS",
    "_last_analysis_metadata",
    "is_bare_follow_up",
    "analysis_follow_up",
]

