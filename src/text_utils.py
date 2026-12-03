# ==========================================================================
# text_utils.py — Ortak metin yardımcıları
# --------------------------------------------------------------------------
# Türkçe karakterleri düzleştirme, kelime sınırlı eşleştirme, duygu modeli
# girdisi ve asistan için tek harflik yazım hatası düzeltme.
# ==========================================================================

"""Chatbot kurallarında ortak kullanılan metin yardımcıları."""

import re
import unicodedata
from functools import lru_cache
from pathlib import Path


def normalize_text(text: str) -> str:
    """Küçük harfe çevirir, Türkçe karakterleri ve aksanları düzleştirir."""
    text = str(text).lower().strip()

    replacements = {
        "ş": "s",
        "ı": "i",
        "ğ": "g",
        "ü": "u",
        "ö": "o",
        "ç": "c",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # â, î, û gibi aksanlı karakterleri düzleştirir.
    # Örn: şikâyet -> sikayet
    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        char
        for char in text
        if not unicodedata.combining(char)
    )

    return re.sub(r"\s+", " ", text)


# Türkçe kelimelerin başında da geçebilen kısa İngilizce terimler.
# Örn: "bug" -> "bugün", "lag" -> "olağan" içinde yanlış eşleşmemeli.
# Bu terimlere yalnızca çoğul eki (s, lar, ler) veya kesme işaretinden
# sonra gelen ek izin verilir: "bugs", "buglardan", "fps'i".
SHORT_TERMS = {"bug", "bugs", "lag", "ui", "hud", "qol", "fps"}


@lru_cache(maxsize=None)
def _term_regex(term: str):
    if term in SHORT_TERMS:
        tail = r"(?:s|['’]\w*|lar\w*|ler\w*)?"
    else:
        # Türkçe ekler için kelime başından eşleşir: "grafik" -> "grafikler".
        tail = r"\w*"

    return re.compile(r"(?<!\w)" + re.escape(term) + tail + r"(?!\w)")


def contains_term(normalized_text: str, term: str) -> bool:
    """Terim kelime başında geçiyorsa True döner (metin normalize edilmiş olmalı)."""
    return bool(_term_regex(term).search(normalized_text))


def contains_any(normalized_text: str, terms) -> bool:
    return any(contains_term(normalized_text, term) for term in terms)


_ELONGATED = re.compile(r"(.)\1{2,}")


def model_input_text(text) -> str:
    """Duygu modeline giden metin: uzatılmış karakterler ikiye iner.

    "SERVERSSSSSS!!!!!!" -> "SERVERSS!!". Yorumun kendisi değişmez; yalnızca
    DistilBERT'in eğitiminde ve tahmininde kullanılır (alt kelime bölmesi
    uzatılmış harflerde anlamsız parçalar üretiyordu).
    """
    return _ELONGATED.sub(r"\1\1", str(text))


# ----------------------------------------------------------
# Yazım hatası düzeltme ("sikayt" -> "sikayet", "yorumar" -> "yorumlar")
# ----------------------------------------------------------
# Kelime listesi scripts/chatbot/build_chat_vocabulary.py ile soru bankası, intent
# eğitim verisi ve kural kelimelerinden üretilir. Yalnızca listede olmayan,
# en az 5 harfli kelimeler; listede tek harf farkla (eksik/fazla/yanlış/yer
# değiştirmiş harf) karşılığı olan kelimeye çevrilir.
_VOCABULARY_PATH = Path(__file__).with_name("chat_vocabulary.txt")
MIN_TYPO_WORD_LENGTH = 5


@lru_cache(maxsize=1)
def _vocabulary():
    # Satır biçimi: "kelime sayı" (sayı = kaynaklarda kaç kez geçtiği).
    counts = {}
    try:
        for line in _VOCABULARY_PATH.read_text(encoding="utf-8").splitlines():
            word, _, count = line.partition(" ")
            if word:
                counts[word] = int(count or 1)
    except (OSError, ValueError):
        return {}, ()
    return counts, tuple(counts)


def _one_edit_apart(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(diff) == 1:
            return True
        return (len(diff) == 2 and diff[1] == diff[0] + 1
                and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    short, long = (a, b) if len(a) < len(b) else (b, a)
    for i in range(len(long)):
        if long[:i] + long[i + 1:] == short:
            return True
    return False


@lru_cache(maxsize=4096)
def _correct_word(word: str) -> str:
    known, ordered = _vocabulary()
    if not known or len(word) < MIN_TYPO_WORD_LENGTH or word in known:
        return word
    from difflib import get_close_matches
    # Aday kelimeden kısa olamaz ("amacı" -> "amac" gibi ekli doğru kelimeler
    # kısaltılmasın) ve aynı harfle başlar. Birden çok aday varsa en sık geçen.
    # Harf değişikliği ("yariyor" -> "yasiyor") iki gerçek kelimeyi
    # karıştırabildiği için yalnızca çok sık geçen bir kelimeye yapılır.
    candidates = [
        c for c in get_close_matches(word, ordered, n=10, cutoff=0.8)
        if len(c) >= len(word) and c[0] == word[0] and _one_edit_apart(word, c)
        and (len(c) > len(word) or sorted(c) == sorted(word) or known[c] >= 10)
    ]
    if not candidates:
        return word
    return max(candidates, key=lambda c: known[c])


def correct_typos(text: str) -> str:
    """Bilinmeyen kelimelerdeki tek harflik yazım hatalarını düzeltir.

    Değişmeyen kelimeler olduğu gibi kalır; düzeltilen kelime küçük harfli
    ve Türkçe karaktersiz yazılır (kurallar zaten bu biçimle çalışır).
    """
    parts = re.split(r"(\W+)", str(text))
    out = []
    for part in parts:
        if part.isalpha() and len(part) >= MIN_TYPO_WORD_LENGTH:
            plain = normalize_text(part)
            fixed = _correct_word(plain)
            out.append(fixed if fixed != plain else part)
        else:
            out.append(part)
    return "".join(out)
