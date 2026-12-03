# ==========================================================================
# label_correction.py — Duygu etiketinin metne göre kontrolü (final_sentiment)
# --------------------------------------------------------------------------
# Steam'in 'tavsiye ediyorum' işareti metinle çelişebilir. Hazır İngilizce
# model (RoBERTa) ve Gemma şüpheli yorumları bulur, öneriler elle onaylanır.
# Ayrıca anlamsız/belirsiz yorumları analiz dışına ayırır.
# ==========================================================================

"""
Yorum duygu etiketlerinin metne göre düzeltilmesi ve analiz kümesinin ayrılması.

Sorun: Steam'deki "tavsiye ediyorum" (recommended) işareti bazen yorum
metniyle çelişir ("I hate this game" + recommended=True gibi şaka/ironi ya da
yanlış tıklama). Orijinal etiket `steam_sentiment` sütununda hiç değişmeden
kalır; bu modül şu sütunları ekler:

    text_sentiment / text_confidence  Hazır İngilizce duygu modeli
                                      (models/sentiment_roberta_siebert).
    conflict_reason                   Yorum neden Gemma'ya soruldu
                                      ("" = sorulmadı).
    gemma_verdict                     Gemma'ya göre metnin duygusu: Positive /
                                      Negative / Unclear ("" = sorulmadı).
    final_sentiment                   Analizlerde kullanılan etiket:
                                      Positive / Negative / Unclear.
    label_source                      "steam" (Steam etiketi korundu),
                                      "gemma_duzeltme" (Gemma metne göre
                                      değiştirdi) veya "belirsiz".
    exclude_reason                    Analiz dışı bırakılma nedeni
                                      ("" = analizde).

Gemma'ya yalnızca şüpheli yorumlar sorulur:
  * metin modeli Steam etiketine güvenle (>= TEXT_CONFLICT_CONFIDENCE) karşı
    çıkıyorsa,
  * metinde güçlü olumsuz/olumlu bir ifade Steam etiketiyle çelişiyorsa
    ("hate this game" + tavsiye, "masterpiece" + tavsiye etmiyor),
  * 1-2 kelimelik yorumun sözlükteki duygusu Steam etiketine ters ise
    ("bad" + tavsiye).

Gemma'ya yazarın Steam seçimi de verilir ve "metin bu seçimle açıkça çelişiyor
mu?" diye sorulur (AGREES / CONTRADICTS / UNCLEAR). İlk denemede (seçim
verilmeden "metnin duygusu ne?" diye sorulduğunda) küçük model şaka ve
övgü dolu küfürleri olumsuz saydı; NMS'de rastgele 25 düzeltmenin çoğu
yanlıştı. Seçimi bilen, örnekli istem test setinde 34'te 28 doğru verdi.

1-2 kelimelik ve duygu kelimesi içermeyen yorumlar ("space", "russians",
"meow") Gemma'ya sorulmadan "belirsiz" sayılır (Gemma bu tür kısa metinlerde
tutarsızdı). Cevaplar CSV önbelleğine yazılır; işlem yarıda kalırsa kaldığı
yerden devam eder.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.preprocess import low_information_reason

# ----------------------------------------------------------
# Eşikler
# ----------------------------------------------------------
# Metin modeli Steam etiketine bu güvenle karşı çıkıyorsa Gemma'ya sorulur.
TEXT_CONFLICT_CONFIDENCE = 0.95
# Bu kadar (veya daha az) kelimeli yorumlar "kısa" sayılır.
MAX_SHORT_WORDS = 2
# Gemma'ya gönderilen metnin en fazla uzunluğu (karakter).
GEMMA_MAX_CHARS = 1500

LABEL_SOURCES = ("steam", "gemma_duzeltme", "belirsiz")
GEMMA_LABELS = ("Positive", "Negative", "Unclear")
# İstem değişince önbellek anahtarı da değişir (eski cevaplar karışmaz).
GEMMA_PROMPT_VERSION = "v3"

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
    """Yorumun Gemma'ya sorulma nedeni ("" = sorulmaz).

    row: review, steam_sentiment, text_sentiment, text_confidence alanları.
    """
    text = row.get("review", "")
    steam = row.get("steam_sentiment", "")
    reasons = []

    # Zaten anlamsız sayılan yorumlar (ör. 3 harften kısa) analiz dışı
    # kalacağı için Gemma'ya sorulmaz.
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
# Gemma (Ollama)
# ----------------------------------------------------------
GEMMA_PROMPT = 'You check whether a Steam review\'s TEXT contradicts the author\'s own Steam click ("Recommended" or "Not Recommended").\n\nSteam reviews are full of jokes, memes, sarcasm, insults to other players, fake low scores ("0/10 no robot girlfriend"), hyperbole and stories about how bad the game USED to be. Those almost always still AGREE with the click. Only answer CONTRADICTS when the author seriously and clearly gives the opposite overall verdict about the game as it is now.\n\nAnswer with one word: AGREES, CONTRADICTS or UNCLEAR (UNCLEAR = the text contains no opinion about the game at all).\n\nExamples:\nRecommended | "please take all my money hello games" -> AGREES\nRecommended | "if you hate this game you are wrong" -> AGREES\nRecommended | "I hate this game, 2000 hours and I still can\'t stop" -> AGREES\nRecommended | "hated it at launch, now I love it" -> AGREES\nRecommended | "my wife left me 0/10" -> AGREES\nRecommended | "the enemies hate me lol" -> AGREES\nRecommended | "Cyberpunk devs should take notes" -> AGREES\nRecommended | "the combat is awful but exploring is great" -> AGREES\nRecommended | "yes" -> AGREES\nRecommended | "W game" -> AGREES\nRecommended | "lit" -> AGREES\nRecommended | "my hours speak for themselves" -> AGREES\nRecommended | "potato" -> UNCLEAR\nRecommended | "I clicked the wrong button. Don\'t buy this, it\'s broken trash, refunded." -> CONTRADICTS\nRecommended | "Great game if you like crashing every 5 minutes. Avoid." -> CONTRADICTS\nNot Recommended | "fun game but the new update broke everything" -> AGREES\nNot Recommended | "I love this game but too many cheaters" -> AGREES\nNot Recommended | "best game ever, everyone should play it, 10/10" -> CONTRADICTS\nNot Recommended | "masterpiece" -> CONTRADICTS\nNot Recommended | "hmm" -> UNCLEAR\n\n{label} | """{review}""" ->'

GEMMA_CACHE_COLUMNS = [
    "review_id", "text_hash", "gemma_verdict", "raw_answer", "model", "created_at",
]


def text_hash(text) -> str:
    return hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()[:16]


def gemma_key_hash(text, steam_label) -> str:
    """Önbellek anahtarı: istem sürümü + Steam etiketi + metin."""
    return text_hash(f"{GEMMA_PROMPT_VERSION}|{steam_label}|{text}")


def parse_gemma_answer(answer, steam_label) -> str:
    """AGREES/CONTRADICTS/UNCLEAR cevabını metnin duygusuna çevirir.

    AGREES -> Steam etiketi, CONTRADICTS -> ters etiket, aksi -> "Unclear".
    """
    opposite = {"Positive": "Negative", "Negative": "Positive"}
    for word in re.findall(r"[A-Za-z]+", str(answer or ""))[:5]:
        word = word.upper()
        if word.startswith("AGREE"):
            return steam_label
        if word.startswith("CONTRADICT"):
            return opposite.get(steam_label, "Unclear")
        if word.startswith("UNCLEAR"):
            return "Unclear"
    return "Unclear"


def _ollama_generate_url() -> str:
    chat_url = os.environ.get(
        "STEAMSENSE_OLLAMA_URL", "http://127.0.0.1:11434/api/chat"
    )
    return chat_url.rsplit("/api/", 1)[0] + "/api/generate"


def ask_gemma(review, steam_label, model=None, timeout=120, retries=2) -> tuple[str, str]:
    """Tek yorumu Gemma'ya sorar; (metnin duygusu, ham cevap) döndürür."""
    model = model or os.environ.get("STEAMSENSE_OLLAMA_MODEL", "gemma3:4b")
    text = str(review or "")[:GEMMA_MAX_CHARS].replace('"""', '"')
    click = "Recommended" if steam_label == "Positive" else "Not Recommended"
    payload = {
        "model": model,
        "prompt": GEMMA_PROMPT.replace("{label}", click).replace("{review}", text),
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0, "num_predict": 4, "seed": 42},
    }
    last_error = None
    for attempt in range(retries + 1):
        try:
            response = requests.post(_ollama_generate_url(), json=payload, timeout=timeout)
            response.raise_for_status()
            answer = response.json().get("response", "")
            return parse_gemma_answer(answer, steam_label), answer.strip()
        except (requests.RequestException, ValueError) as error:
            last_error = error
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Gemma isteği başarısız: {last_error}")


def unload_gemma(model=None) -> None:
    """Gemma'yı bellekten boşaltır (sonraki istekte Ollama yeniden yükler)."""
    model = model or os.environ.get("STEAMSENSE_OLLAMA_MODEL", "gemma3:4b")
    try:
        requests.post(
            _ollama_generate_url(), json={"model": model, "keep_alive": 0}, timeout=30
        )
    except requests.RequestException:
        pass


def load_gemma_cache(path: Path) -> dict:
    """(review_id, text_hash) -> gemma_verdict sözlüğü."""
    path = Path(path)
    if not path.exists():
        return {}
    cache = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {
        (str(r.review_id), str(r.text_hash)): r.gemma_verdict
        for r in cache.itertuples(index=False)
        if r.gemma_verdict in GEMMA_LABELS
    }


def run_gemma_on_candidates(
    df: pd.DataFrame,
    cache_path: Path,
    ask=ask_gemma,
    allow_requests: bool = True,
    progress_every: int = 100,
) -> pd.Series:
    """conflict_reason dolu satırlar için Gemma etiketini döndürür (önbellekli).

    allow_requests=False ise yalnızca önbellek kullanılır; önbellekte olmayan
    satırlar "" kalır.
    """
    cache_path = Path(cache_path)
    cache = load_gemma_cache(cache_path)
    # Aynı metin (ör. "yes", "w game") için Gemma'nın cevabı aynıdır
    # (temperature 0); metin özetine göre de yeniden kullanılır.
    by_text = {h: v for (_, h), v in cache.items()}
    verdicts = pd.Series("", index=df.index, dtype=object)
    todo = []
    asked = df["conflict_reason"].ne("") & df["conflict_reason"].ne("kisa_belirsiz")
    for idx, row in df.loc[asked].iterrows():
        key = (str(row["review_id"]), gemma_key_hash(row["review"], row["steam_sentiment"]))
        if key in cache:
            verdicts.at[idx] = cache[key]
        elif key[1] in by_text:
            verdicts.at[idx] = by_text[key[1]]
        else:
            todo.append((idx, key, row["review"], row["steam_sentiment"]))

    if todo and allow_requests:
        print(f"Gemma'ya sorulacak yorum: {len(todo)} (önbellekte: {len(cache)})")
        new_file = not cache_path.exists()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        with open(cache_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(GEMMA_CACHE_COLUMNS)
            for n, (idx, key, review, steam_label) in enumerate(todo, start=1):
                if key[1] in by_text:
                    verdicts.at[idx] = by_text[key[1]]
                    continue
                label, raw = ask(review, steam_label)
                verdicts.at[idx] = label
                by_text[key[1]] = label
                writer.writerow([
                    key[0], key[1], label, raw[:40],
                    os.environ.get("STEAMSENSE_OLLAMA_MODEL", "gemma3:4b")
                    + "|" + GEMMA_PROMPT_VERSION,
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ])
                if n % 20 == 0:
                    handle.flush()
                if n % progress_every == 0:
                    rate = n / max(time.time() - started, 1e-6)
                    print(f"  Gemma {n}/{len(todo)} ({rate:.2f} yorum/sn)", flush=True)
    elif todo:
        print(f"Uyarı: {len(todo)} şüpheli yorumun Gemma etiketi önbellekte yok.")
    return verdicts


# ----------------------------------------------------------
# Son etiket ve analiz dışı bırakma
# ----------------------------------------------------------
def load_manual_review(path) -> dict:
    """(review_id, text_hash) -> elle verilen son etiket."""
    path = Path(path) if path else None
    if path is None or not path.exists():
        return {}
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {
        (str(r.review_id), str(r.text_hash)): r.manual_final
        for r in table.itertuples(index=False)
        if r.manual_final in GEMMA_LABELS
    }


def finalize_labels(df: pd.DataFrame, manual=None, require_manual=True) -> pd.DataFrame:
    """final_sentiment, label_source ve manual_check sütunlarını ekler.

    Gemma'nın Steam etiketinden farklı cevabı (ters etiket veya Unclear) bir
    "öneri"dir. require_manual=True iken öneri ancak elle onaylanırsa
    (manual sözlüğü) uygulanır; onay yoksa Steam etiketi kalır
    (manual_check = "bekliyor"). 1-2 kelimelik, duygu kelimesi içermeyen
    yorumlar her zaman belirsiz sayılır.
    """
    out = df
    manual = manual or {}
    steam = out["steam_sentiment"].astype(str)
    verdict = out["gemma_verdict"].fillna("").astype(str)
    final = steam.copy()
    check = pd.Series("", index=out.index, dtype=object)

    proposals = verdict.ne("") & verdict.ne(steam)
    for idx in out.index[proposals]:
        key = (str(out.at[idx, "review_id"]), text_hash(out.at[idx, "review"]))
        if key in manual:
            final.at[idx] = manual[key]
            check.at[idx] = "onaylandi" if manual[key] == verdict.at[idx] else (
                "reddedildi" if manual[key] == steam.at[idx] else "elle_degistirildi")
        elif require_manual:
            check.at[idx] = "bekliyor"
        else:
            final.at[idx] = verdict.at[idx]

    # 1-2 kelimelik, duygu kelimesi içermeyen yorumlar Gemma'ya sorulmadan
    # belirsiz sayılır.
    short_unclear = out["conflict_reason"].fillna("").eq("kisa_belirsiz")
    final[short_unclear] = "Unclear"

    source = pd.Series("steam", index=out.index, dtype=object)
    source[final.isin(["Positive", "Negative"]) & final.ne(steam)] = "gemma_duzeltme"
    source[final.eq("Unclear")] = "belirsiz"

    out["final_sentiment"] = final
    out["label_source"] = source
    out["manual_check"] = check
    return out


def exclusion_reason(row) -> str:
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
    """Sayılar: Gemma'ya sorulan, düzeltilen (yön), belirsiz, dışarıda kalan."""
    flipped = df["label_source"].eq("gemma_duzeltme")
    return {
        "total": int(len(df)),
        "gemma_checked": int(df["gemma_verdict"].fillna("").ne("").sum()),
        "gemma_proposals": int(df["manual_check"].fillna("").ne("").sum()),
        "manual_confirmed": int(df["manual_check"].eq("onaylandi").sum()),
        "manual_rejected": int(df["manual_check"].eq("reddedildi").sum()),
        "manual_pending": int(df["manual_check"].eq("bekliyor").sum()),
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
