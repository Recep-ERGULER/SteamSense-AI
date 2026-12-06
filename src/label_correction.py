# ==========================================================================
# label_correction.py — Duygu etiketinin metne göre kontrolü (final_sentiment)
# --------------------------------------------------------------------------
# Steam'in 'tavsiye ediyorum' işareti metinle çelişebilir. Hazır İngilizce
# model (RoBERTa) ve kurallar şüpheli yorumları bulur; yapay zekâ bu yorumları ve
# kurallarla analiz dışı kalan yorumları okuyarak son etiketi belirler.
# ==========================================================================

"""
Yorum duygu etiketlerinin metne göre kontrolü ve analiz kümesinin ayrılması.

Sorun: Steam'deki "tavsiye ediyorum" (recommended) işareti bazen yorum
metniyle çelişir ("I hate this game" + recommended=True gibi). Ayrıca çok
kısa yorumlar ("Very realistic", "Ruined") kurallarla anlamsız sayılabilir.
Orijinal etiket `steam_sentiment` sütununda hiç değişmeden kalır; bu modül
şu sütunları ekler:

    text_sentiment / text_confidence  Hazır İngilizce duygu modeli
                                      (models/sentiment_roberta_siebert).
    conflict_reason                   Yorum neden şüpheli sayıldı
                                      ("" = şüpheli değil).
    final_sentiment                   Analizlerde kullanılan etiket:
                                      Positive / Negative / Unclear.
    label_source                      "steam" (Steam etiketi korundu),
                                      "yz_duzeltme" (metin etiketle açıkça
                                      çelişiyor) veya "belirsiz".
    label_check                       "yz" = yorum yapay zekâ tarafından
                                      okunup karara bağlandı.
    exclude_reason                    Analiz dışı bırakılma nedeni
                                      ("" = analizde).

Şüpheli yorumlar:
  * metin modeli Steam etiketine güvenle (>= TEXT_CONFLICT_CONFIDENCE) karşı
    çıkıyorsa,
  * metinde güçlü olumsuz/olumlu bir ifade Steam etiketiyle çelişiyorsa
    ("hate this game" + tavsiye, "masterpiece" + tavsiye etmiyor),
  * 1-2 kelimelik yorumun sözlükteki duygusu Steam etiketine ters ise.

Etiket kontrolü (data/<oyun>/label_review.csv): şüpheli yorumlar ve
kurallarla analiz dışı kalan yorumlar yapay zekâ tarafından okunur. Kural:
şaka, ironi, abartı ve "eskiden kötüydü" anlatımları Steam seçimiyle uyumlu
sayılır; yalnızca oyuna açıkça ters hüküm veren metinde etiket çevrilir.
Oyun hakkında görüş içermeyen metin "Unclear" olur ve analiz dışı kalır;
uzunluğu ne olursa olsun görüş bildiren yorum analize alınır. Şüpheli
sayılmayan yorumlardan oyun başına 300 rastgele örnek, Steam etiketi
görülmeden okunarak filtrenin kaçırdığı hata oranı ölçülür.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from src.preprocess import low_information_reason

# ----------------------------------------------------------
# Eşikler
# ----------------------------------------------------------
# Metin modeli Steam etiketine bu güvenle karşı çıkıyorsa yorum şüphelidir.
TEXT_CONFLICT_CONFIDENCE = 0.95
# Bu kadar (veya daha az) kelimeli yorumlar "kısa" sayılır.
MAX_SHORT_WORDS = 2

LABEL_SOURCES = ("steam", "yz_duzeltme", "belirsiz")
REVIEW_LABELS = ("Positive", "Negative", "Unclear")

EXCLUDE_REASON_LABELS = {
    "harf_yok": "Harf içermiyor (yalnızca sayı/sembol)",
    "az_harf": "3 harften kısa",
    "sembol": "Sembol/ASCII çizimi",
    "tekrar_karakter": "Aynı karakterin tekrarı",
    "tekrar_kelime": "Aynı kelimenin tekrarı",
    "belirsiz_duygu": "Olumlu/olumsuz anlaşılamıyor",
    "sablon": "Hazır şablon veya oyunla ilgisiz metin",
}

# ----------------------------------------------------------
# Güçlü ifadeler (kelime sınırlarıyla, büyük/küçük harf duyarsız)
# ----------------------------------------------------------
_NEG = r"(?:do\s*n[o']?t|dont|never)"
STRONG_NEGATIVE_PATTERNS = [
    r"\bi\s+(?:really\s+|fucking\s+|just\s+)?hate\s+(?:this|the|playing)\b",
    r"\bhate\s+this\s+game\b",
    r"\bworst\s+(?:game|purchase|update|experience)\b",
    rf"\b{_NEG}\s+(?:buy|purchase|get)\b",
    rf"\b(?:{_NEG}|can'?t|cannot|can\s+not|would\s+not|wouldn'?t)\s+recommend\b",
    r"\bnot\s+recommended?\b",
    r"\buninstall(?:ed|ing)?\b",
    r"\brefund(?:ed|ing)?\b",
    r"\bwaste\s+of\s+(?:money|time)\b",
    r"\bnot\s+worth\b",
    r"\b(?:trash|garbage|dogshit|shit)\s+game\b",
    r"\bunplayable\b",
    r"\bdead\s+game\b",
    r"\bscam\b",
    r"\bstay\s+away\b",
    r"\bavoid\s+(?:this|it|at\s+all)\b",
]
STRONG_POSITIVE_PATTERNS = [
    r"\bi\s+(?:really\s+|absolutely\s+|just\s+)?love\s+(?:this|the|it|playing)\b",
    r"\blove\s+this\s+game\b",
    r"\bbest\s+(?:game|games|purchase|update|experience)\b",
    r"\bhighly\s+recommend(?:ed)?\b",
    r"\bmust\s+(?:buy|have|play)\b",
    r"\bmasterpiece\b",
    r"\bworth\s+every\s+(?:penny|cent|dollar)\b",
    r"\b10\s*/\s*10\b",
    r"\b(?:great|amazing|awesome|fantastic|excellent|perfect)\s+game\b",
]
_STRONG_NEG_RE = [re.compile(p, re.IGNORECASE) for p in STRONG_NEGATIVE_PATTERNS]
_STRONG_POS_RE = [re.compile(p, re.IGNORECASE) for p in STRONG_POSITIVE_PATTERNS]

# Kısa yorumlar için küçük duygu sözlüğü. Kısa yorum bu kelimelerden birini
# içeriyor, olumsuzluk/ters kelime içermiyor ve Steam etiketiyle aynı yönde ise
# duygusu açık sayılır ("good game", "fun", "trash").
SHORT_POSITIVE_WORDS = {
    "good", "great", "fun", "love", "loved", "lovely", "nice", "amazing",
    "awesome", "awsome", "best", "excellent", "perfect", "perfection", "peak",
    "goated", "masterpiece", "recommend", "recommended", "cool", "epic",
    "fantastic", "wonderful", "beautiful", "enjoyable", "addictive",
    "addicting", "solid", "gud", "gut", "brilliant", "incredible",
    "outstanding", "superb", "fire", "banger", "gem", "goat", "favorite",
    "favourite", "glorious",
    # Argo onay ifadeleri ("yes", "W game", "noice", "pog").
    "yes", "yess", "yeah", "yea", "yep", "yup", "yay", "w", "dope", "noice",
    "kewl", "pog", "poggers", "based", "like", "liked", "enjoy", "enjoyed",
    "wow", "lit", "tite", "sick", "bussin", "ggwp", "legendary", "classic",
    "decent", "alright", "aight", "ight", "ok", "okay", "worth", "better",
    # Helldivers 2 topluluğunun olumlu sloganları.
    "democracy", "democratic", "freedom", "liberty", "liber-tea",
}
SHORT_NEGATIVE_WORDS = {
    "bad", "trash", "garbage", "boring", "worst", "awful", "terrible", "shit",
    "crap", "sucks", "suck", "broken", "unplayable", "dead", "refund", "scam",
    "horrible", "mid", "dogshit", "cheaters", "cheater", "hacker", "hackers",
    "laggy", "lag", "rubbish", "disappointing", "overpriced", "meh", "l",
    "bugs", "bug", "buggy", "toxic", "cancer", "cringe", "worse", "pain",
    "gambling", "uninstall", "uninstalled", "nerfdivers",
}
SHORT_NEGATORS = {"not", "no", "never", "dont", "don't", "isnt", "isn't", "aint", "ain't"}
# Olumsuzluk içeren kalıplaşmış kısa ifadeler.
SHORT_PHRASES = {
    "not bad": "Positive", "not too bad": "Positive", "no complaints": "Positive",
    "not good": "Negative", "not great": "Negative", "not fun": "Negative",
    "not worth": "Negative", "no fun": "Negative",
}
_SCORE_RE = re.compile(r"^(\d{1,2})\s*/\s*10$")


def strong_phrase(text, direction: str) -> str:
    """Metindeki ilk güçlü ifadeyi döndürür (yoksa ""). direction: pos/neg."""
    patterns = _STRONG_NEG_RE if direction == "neg" else _STRONG_POS_RE
    text = str(text or "")
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            return match.group(0).lower()
    return ""


def _short_tokens(text) -> list[str]:
    tokens = re.findall(r"[a-z0-9'-]+(?:/\d+)?", str(text or "").lower())
    out = []
    for token in tokens:
        out.append(token)
        # "goood" -> "good", "freeeedom" -> "freedom", "yesss" -> "yes"
        out.append(re.sub(r"(.)\1{2,}", r"\1\1", token))
        out.append(re.sub(r"(.)\1+", r"\1", token))
    return out


def short_review_lexicon_label(text) -> str:
    """Kısa yorumun sözlükten okunan duygusu: Positive / Negative / ""."""
    raw = str(text or "").strip().lower()
    score = _SCORE_RE.match(re.sub(r"\s+", "", raw).rstrip(".!"))
    if score:
        value = int(score.group(1))
        if value >= 7:
            return "Positive"
        if value <= 4:
            return "Negative"
        return ""
    phrase = re.sub(r"[^a-z' ]", "", raw).strip()
    if phrase in SHORT_PHRASES:
        return SHORT_PHRASES[phrase]
    tokens = set(_short_tokens(raw))
    if tokens & SHORT_NEGATORS:
        return ""
    pos = bool(tokens & SHORT_POSITIVE_WORDS)
    neg = bool(tokens & SHORT_NEGATIVE_WORDS)
    if pos and not neg:
        return "Positive"
    if neg and not pos:
        return "Negative"
    return ""


def word_count(text) -> int:
    return len(str(text or "").split())


def conflict_reason(row) -> str:
    """Yorumun şüpheli sayılma nedeni ("" = şüpheli değil).

    row: review, steam_sentiment, text_sentiment, text_confidence alanları.
    """
    text = row.get("review", "")
    steam = row.get("steam_sentiment", "")
    reasons = []

    # Zaten anlamsız sayılan yorumlar (ör. 3 harften kısa) analiz dışı
    # kalacağı için şüpheli sayılmaz (analiz dışı yorumlar ayrıca okunur).
    if low_information_reason(text):
        return ""

    if word_count(text) <= MAX_SHORT_WORDS:
        lex = short_review_lexicon_label(text)
        if lex != steam:
            reasons.append("kisa_belirsiz" if not lex else "kisa_celiski")
        # Kısa yorumlarda metin modeli güvenilir değil; başka kontrol yok.
        return ";".join(reasons)

    text_label = row.get("text_sentiment", "")
    try:
        text_conf = float(row.get("text_confidence", 0) or 0)
    except (TypeError, ValueError):
        text_conf = 0.0
    if (
        text_label in ("Positive", "Negative")
        and steam in ("Positive", "Negative")
        and text_label != steam
        and text_conf >= TEXT_CONFLICT_CONFIDENCE
    ):
        reasons.append("model_celiski")

    if steam == "Positive" and strong_phrase(text, "neg"):
        reasons.append("olumsuz_ifade")
    if steam == "Negative" and strong_phrase(text, "pos"):
        reasons.append("olumlu_ifade")
    return ";".join(reasons)


# ----------------------------------------------------------
# Yapay zekâ ile etiket kontrolü
# ----------------------------------------------------------


def text_hash(text) -> str:
    return hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()[:16]


def load_label_review(path) -> dict:
    """(review_id, text_hash) -> yapay zekânın metni okuyarak verdiği son etiket."""
    path = Path(path) if path else None
    if path is None or not path.exists():
        return {}
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {
        (str(r.review_id), str(r.text_hash)): r.final_label
        for r in table.itertuples(index=False)
        if r.final_label in REVIEW_LABELS
    }


def language_keep_ids(path) -> set:
    """Dil algılayıcının yanlışlıkla İngilizce saymadığı yorumların kimlikleri."""
    path = Path(path) if path else None
    if path is None or not path.exists():
        return set()
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "english" not in table.columns:
        return set()
    return set(table.loc[table["english"].eq("1"), "review_id"])


def finalize_labels(df: pd.DataFrame, review=None) -> pd.DataFrame:
    """final_sentiment, label_source ve label_check sütunlarını ekler.

    Varsayılan etiket Steam etiketidir. 1-2 kelimelik, duygu kelimesi
    içermeyen yorumlar belirsiz sayılır. Yapay zekânın okuduğu yorumlarda
    (review sözlüğü) onun kararı geçerlidir.
    """
    out = df.drop(columns=["gemma_verdict", "manual_check"], errors="ignore")
    review = review or {}
    steam = out["steam_sentiment"].astype(str)
    final = steam.copy()
    check = pd.Series("", index=out.index, dtype=object)

    short_unclear = out["conflict_reason"].fillna("").eq("kisa_belirsiz")
    final[short_unclear] = "Unclear"

    if review:
        for idx in out.index:
            key = (str(out.at[idx, "review_id"]), text_hash(out.at[idx, "review"]))
            if key in review:
                final.at[idx] = review[key]
                check.at[idx] = "yz"

    source = pd.Series("steam", index=out.index, dtype=object)
    source[final.isin(["Positive", "Negative"]) & final.ne(steam)] = "yz_duzeltme"
    source[final.eq("Unclear")] = "belirsiz"

    out["final_sentiment"] = final
    out["label_source"] = source
    out["label_check"] = check
    return out


def exclusion_reason(row) -> str:
    # Yapay zekâ metni okuyup görüş bulduysa kısa/az harf kuralları uygulanmaz.
    if row.get("label_check") == "yz":
        if row.get("final_sentiment") == "Unclear":
            return low_information_reason(row.get("review", "")) or "belirsiz_duygu"
        return ""
    reason = low_information_reason(row.get("review", ""))
    if reason:
        return reason
    if row.get("final_sentiment") == "Unclear":
        return "belirsiz_duygu"
    return ""


def add_exclusion_reason(df: pd.DataFrame) -> pd.DataFrame:
    df["exclude_reason"] = [exclusion_reason(r) for r in df.to_dict("records")]
    return df


def split_analysis_set(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(analiz kümesi, dışarıda bırakılanlar) döndürür. Hiçbir satır kaybolmaz."""
    excluded_mask = df["exclude_reason"].fillna("").ne("")
    kept = df.loc[~excluded_mask].reset_index(drop=True)
    excluded = df.loc[excluded_mask].reset_index(drop=True)
    return kept, excluded


def correction_summary(df: pd.DataFrame) -> dict:
    """Sayılar: şüpheli, yapay zekânın okuduğu, çevrilen (yön), belirsiz, dışarıda kalan."""
    flipped = df["label_source"].eq("yz_duzeltme")
    return {
        "total": int(len(df)),
        "suspicious": int(df["conflict_reason"].fillna("").ne("").sum()),
        "yz_reviewed": int(df["label_check"].eq("yz").sum()),
        "pos_to_neg": int((flipped & df["steam_sentiment"].eq("Positive")).sum()),
        "neg_to_pos": int((flipped & df["steam_sentiment"].eq("Negative")).sum()),
        "unclear": int(df["final_sentiment"].eq("Unclear").sum()),
        "excluded_by_reason": {
            k: int(v) for k, v in
            df.loc[df["exclude_reason"].ne(""), "exclude_reason"].value_counts().items()
        },
        "kept": int(df["exclude_reason"].eq("").sum()),
    }


def summary_json(summary: dict) -> str:
    return json.dumps(summary, ensure_ascii=False, indent=2)
