# ==========================================================================
# preprocess.py — Yorum verisinin ön işlenmesi
# --------------------------------------------------------------------------
# Metin temizliği (URL, ASCII çizim), dil filtresi, güncelleme öncesi/sonrası
# dönem, oynama süresi grupları ve düşük bilgili/şablon yorum tespiti.
# Kullanan: scripts/veri/prepare_data.py
# ==========================================================================

import re
import pandas as pd

from langdetect import detect_langs, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException


# Aynı metne her çalıştırmada aynı dil sonucunu vermesi için
DetectorFactory.seed = 42


# ASCII/Unicode çizimlerinde kullanılan karakterler: kutu çizgileri, bloklar,
# geometrik şekiller, Braille, CJK noktalama, katakana ve tam/yarım genişlik
# biçimleri ("／＞　フ", "⣿⣿"). İngilizce yorumlarda bunlar yalnızca çizimde
# geçer; metinden atılınca yazının kendisi kalır.
_ART_CHARS = re.compile(
    "[─-◿⠀-⣿　-〿゠-ヿ＀-￯]+"
)
def _is_art_token(token: str) -> bool:
    # Çizimden kalan parça: harf/rakam içermeyen ("|", "_", "/`") ya da
    # tek harflik ("l", "x") parça. Rakamlar ("9 / 10") çizim sayılmaz.
    return (len(token) == 1 and not token.isdigit()) or not re.search(r"[^\W_]", token)


def _is_symbol_token(token: str) -> bool:
    return not re.search(r"[^\W_]", token)


def strip_ascii_art(text: str) -> str:
    """Yorumun içine gömülü çizimi atar, yazılı kısmı bırakır.

    Çizim karakterleri silinir; geriye kalan, içinde en az 3 sembol parçası
    olan ardışık çizim parçaları ("| _ _ l ` x") da atılır. "A : B",
    "9 / 10 - great" gibi normal yazıya dokunulmaz.
    """
    tokens = _ART_CHARS.sub(" ", str(text)).split()
    keep = [True] * len(tokens)
    start = 0
    while start < len(tokens):
        end = start
        while end < len(tokens) and _is_art_token(tokens[end]):
            end += 1
        if sum(_is_symbol_token(t) for t in tokens[start:end]) >= 3:
            keep[start:end] = [False] * (end - start)
        start = max(end, start + 1)
    return " ".join(t for t, k in zip(tokens, keep) if k)


def clean_text(text: str) -> str:
    """
    Yorum metnindeki URL'leri, gömülü çizimleri ve gereksiz boşlukları temizler.
    """
    text = strip_ascii_art(text)

    text = re.sub(
        r"https?://\S+",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def detect_review_language(text: str) -> str:
    """
    Yoruma dil etiketi verir.

    Çok kısa yorumlarda dil tespiti güvenilir olmadığı için
    'uncertain' olarak işaretlenir ve yorum korunur.
    """

    text = str(text).strip()

    # Çok kısa yorumlar için detector güvenilir olmayabilir.
    if len(text.split()) < 5:
        return "uncertain"

    try:
        results = detect_langs(text)

        if not results:
            return "uncertain"

        best = results[0]

        # Güven yüksekse tespit edilen dili döndür.
        if best.prob >= 0.90:
            return best.lang

        return "uncertain"

    except LangDetectException:
        return "uncertain"


# ==========================================================
# DÜŞÜK BİLGİLİ ("ANLAMSIZ") YORUM İŞARETİ
# ==========================================================
# is_informative sütunu metnin kendisinin anlamlı olup olmadığını söyler.
# 27.11.2026'dan itibaren analiz kümesi bu işarete ve duygu netliğine göre
# ayrılır (src/label_correction.py): düşük bilgili yorumlar ve duygusu
# anlaşılamayan yorumlar data/<oyun>/excluded_reviews.csv dosyasına taşınır.

# Toplam harf sayısı bundan azsa yorum anlamsız sayılır ("gg", "W", "10").
# Önceki kural (3 kelimeden az = anlamsız) "good game" gibi duygusu açık
# kısa yorumları da dışarıda bırakıyordu; kısa yorumların duygu netliği
# artık src/label_correction.py içinde ayrıca kontrol edilir.
MIN_LETTERS = 3
# Geriye dönük uyumluluk için tutulur; artık bir eleme kuralı değildir.
MIN_INFORMATIVE_WORDS = 3
# Boşluk dışı karakterlerde harf oranı bunun altındaysa (ASCII/Braille
# çizimleri, yalnızca sembol veya rakam) yorum anlamsız sayılır. Oran
# hesaplanmadan önce "!!!!!!" gibi noktalama tekrarları tek karaktere iner.
MIN_LETTER_RATIO = 0.5
# Aynı harf/rakamın art arda bu kadar ya da daha çok tekrarı ("aaaaaaa")...
REPEATED_CHAR_RUN = 6
# ...yorumun boşluk dışı karakterlerinin en az bu payını kaplıyorsa anlamsız.
REPEATED_RUN_SHARE = 0.6
# En az bu kadar kelimeli yorumlarda farklı kelime oranı bunun altındaysa
# ("16, 16, 16, 16, 16, 16") yorum tekrar sayılır.
REPEAT_CHECK_MIN_TOKENS = 6
MIN_UNIQUE_TOKEN_RATIO = 0.3

_BBCODE_TAG = re.compile(r"\[/?[a-z0-9*]+(?:=[^\]]*)?\]", re.IGNORECASE)
_PUNCT_RUN = re.compile(r"([^\w\s])\1+")
_TOKEN_EDGE = re.compile(r"^[^\w]+|[^\w]+$")


# Steam'de elden ele dolaşan hazır metinler. Onay kutulu değerlendirme
# şablonu ("---{ Graphics }--- ☐ Beautiful ☑ Good ...") bütün seçenekleri
# yazdığı için konu ve duygu modellerini yanıltır; "kedi" ve "her beğeniye
# ..." metinleri oyunla ilgili değildir.
_TEMPLATE_BOXES = re.compile("[☐☑☒✅✔✓\U0001F532\U0001F533⬜⬛]")
_TEMPLATE_HEADER = re.compile(r"-{2,}\s*\{[^{}]{1,40}\}\s*-{2,}")
_TEMPLATE_PHRASES = re.compile(
    r"got a cat here|click like to pet|like to pet (?:her|him|it) once"
    r"|for every (?:like|thumbs?\s*up|upvote|award) (?:this|my|i)",
    re.IGNORECASE,
)
MIN_TEMPLATE_BOXES = 4


def is_template_review(text) -> bool:
    """Onay kutulu şablon veya oyunla ilgisiz hazır metin mi?"""
    text = str(text)
    return bool(
        len(_TEMPLATE_BOXES.findall(text)) >= MIN_TEMPLATE_BOXES
        or len(_TEMPLATE_HEADER.findall(text)) >= 2
        or _TEMPLATE_PHRASES.search(text)
    )


def low_information_reason(text) -> str:
    """Yorum düşük bilgili ise nedenini, değilse boş metin döndürür.

    Nedenler: "sablon", "harf_yok", "az_harf", "sembol", "tekrar_karakter",
    "tekrar_kelime". Eşikler yukarıdaki sabitlerdedir.
    """
    if text is None or (isinstance(text, float) and text != text):
        text = ""  # None / NaN: boş yorum
    text = _BBCODE_TAG.sub(" ", str(text))
    text = " ".join(text.split())

    if is_template_review(text):
        return "sablon"

    if not re.search(r"[^\W\d_]", text):
        return "harf_yok"

    words = text.split()
    if len(re.findall(r"[^\W\d_]", text)) < MIN_LETTERS:
        return "az_harf"

    compact = _PUNCT_RUN.sub(r"\1", text.replace(" ", ""))
    letters = len(re.findall(r"[^\W\d_]", compact))
    if letters / max(len(compact), 1) < MIN_LETTER_RATIO:
        return "sembol"

    raw_compact = text.replace(" ", "")
    longest_run = max(
        (len(m.group(0)) for m in re.finditer(r"(\w)\1*", raw_compact)),
        default=0,
    )
    if (
        longest_run >= REPEATED_CHAR_RUN
        and longest_run / max(len(raw_compact), 1) >= REPEATED_RUN_SHARE
    ):
        return "tekrar_karakter"

    tokens = [_TOKEN_EDGE.sub("", w.lower()) for w in words]
    tokens = [t for t in tokens if t]
    if len(tokens) >= 2 and len(set(tokens)) == 1:
        return "tekrar_kelime"
    if (
        len(tokens) >= REPEAT_CHECK_MIN_TOKENS
        and len(set(tokens)) / len(tokens) < MIN_UNIQUE_TOKEN_RATIO
    ):
        return "tekrar_kelime"

    return ""


def is_informative_review(text) -> bool:
    """Yorum analiz için yeterli bilgi taşıyor mu? (bkz. low_information_reason)"""
    return low_information_reason(text) == ""


def add_informative_flag(df: pd.DataFrame, text_column: str = "review") -> pd.DataFrame:
    """is_informative sütununu ekler (satır silmez) ve aynı tabloyu döndürür."""
    df["is_informative"] = df[text_column].map(is_informative_review).astype(bool)
    return df


SEGMENT_LABELS = [
    "Düşük Oynama Süresi",
    "Orta Oynama Süresi",
    "Yüksek Oynama Süresi",
]


def assign_playtime_segments(playtime_hours: pd.Series) -> pd.Series:
    """
    Oynama süresini qcut(q=3) ile üç yaklaşık eşit gruba ayırır.

    Aynı süre değeri çok tekrar ederse (örn. çok sayıda 0 saat)
    qcut kesim noktalarını birleştirir ve üç etiket kullanılamaz.
    Bu durumda süreler sıralanıp (rank) bölünür; eşit süreler
    farklı gruplara düşebilir ve bu durum ekrana yazdırılır.
    """
    if playtime_hours.empty:
        return pd.Series(pd.Categorical([], categories=SEGMENT_LABELS),
                         index=playtime_hours.index)

    try:
        return pd.qcut(
            playtime_hours,
            q=3,
            labels=SEGMENT_LABELS,
        )
    except ValueError:
        print(
            "Uyarı: Oynama süresinde çok fazla tekrar eden değer var; "
            "segmentler sıralamaya göre oluşturuldu."
        )

    ranks = playtime_hours.rank(method="first")

    if len(ranks) < 3:
        raise ValueError(
            "Oynama süresi segmentleri için en az 3 yorum gerekir."
        )

    return pd.qcut(ranks, q=3, labels=SEGMENT_LABELS)


def prepare_reviews(
    df: pd.DataFrame,
    update_date: str,
    keep_ids=None,
) -> pd.DataFrame:

    required = {
        "review_id",
        "review",
        "review_date",
        "recommended",
        "playtime_hours",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Eksik sütunlar: {sorted(missing)}"
        )

    out = df.copy()

    # -------------------------------------------------
    # TARIH VE SAYISAL VERİ
    # -------------------------------------------------

    out["review_date"] = pd.to_datetime(
        out["review_date"],
        errors="coerce"
    )

    out["playtime_hours"] = pd.to_numeric(
        out["playtime_hours"],
        errors="coerce"
    )

    out = out.dropna(
        subset=[
            "review",
            "review_date",
            "playtime_hours"
        ]
    )

    # -------------------------------------------------
    # METİN TEMİZLİĞİ
    # -------------------------------------------------

    out["review"] = (
        out["review"]
        .astype(str)
        .map(clean_text)
    )

    # Temizlikten sonra boş kalan yorumları kaldır.
    # Örneğin yalnızca URL içeren yorumlar boş kalabilir.
    before_empty_filter = len(out)

    out = out[
        out["review"].str.strip().ne("")
    ].copy()

    print(
        "Metin temizliğinden sonra boş kaldığı için çıkarılan yorum: "
        f"{before_empty_filter - len(out)}"
    )

    # Tekrar eden yorumları kaldır
    out = out.drop_duplicates(
        subset=["review_id"]
    )

    # -------------------------------------------------
    # DİL KONTROLÜ
    # -------------------------------------------------

    print(
        f"Dil filtresinden önce yorum sayısı: {len(out)}"
    )

    out["detected_language"] = (
        out["review"]
        .apply(detect_review_language)
    )

    print("\nTespit edilen diller:")

    print(
        out["detected_language"]
        .value_counts()
        .head(15)
    )

    before_language_filter = len(out)

    # İngilizce olanları koru.
    #
    # 'uncertain' yorumları da koruyoruz.
    # Çünkü "Great game!" gibi kısa İngilizce yorumların
    # yanlışlıkla silinmesini istemiyoruz.
    # Dil algılayıcının İngilizce saymadığı ama yapay zekâ kontrolünde İngilizce
    # çıkan yorumlar (keep_ids, bkz. label_correction.language_keep_ids) korunur.
    keep_ids = {str(i) for i in (keep_ids or ())}
    out = out[
        out["detected_language"].isin(
            [
                "en",
                "uncertain"
            ]
        )
        | out["review_id"].astype(str).isin(keep_ids)
    ].copy()

    removed_languages = (
        before_language_filter
        - len(out)
    )

    print(
        "\nİngilizce dışı olarak tespit edilip çıkarılan yorum: "
        f"{removed_languages}"
    )

    print(
        f"Dil filtresinden sonra yorum sayısı: "
        f"{len(out)}"
    )

    # -------------------------------------------------
    # GÜNCELLEME ÖNCESİ / SONRASI
    # -------------------------------------------------

    update_dt = pd.to_datetime(
        update_date
    )

    out["period"] = (
        out["review_date"]
        .apply(
            lambda date:
            "Güncelleme Öncesi"
            if date < update_dt
            else "Güncelleme Sonrası"
        )
    )

    # -------------------------------------------------
    # OYNAMA SÜRESİ SEGMENTASYONU
    # -------------------------------------------------

    # Final veri setindeki oynama süresine göre
    # üç yaklaşık eşit grup oluşturulur.

    out["player_segment"] = assign_playtime_segments(
        out["playtime_hours"]
    )

    # -------------------------------------------------
    # STEAM SENTIMENT
    # -------------------------------------------------

    out["steam_sentiment"] = (
        out["recommended"]
        .map(
            {
                True: "Positive",
                False: "Negative"
            }
        )
    )

    # -------------------------------------------------
    # GÜNCELLEMEDEN KAÇ GÜN UZAKLIKTA?
    # -------------------------------------------------

    out["days_from_update"] = (
        out["review_date"].dt.normalize()
        - update_dt.normalize()
    ).dt.days

    # -------------------------------------------------
    # DÜŞÜK BİLGİLİ YORUM İŞARETİ (satır silinmez)
    # -------------------------------------------------

    add_informative_flag(out)
    print(
        "Düşük bilgili olarak işaretlenen yorum: "
        f"{int((~out['is_informative']).sum())} / {len(out)}"
    )

    return out.reset_index(
        drop=True
    )