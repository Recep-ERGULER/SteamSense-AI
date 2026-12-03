# ==========================================================================
# chat_games.py — Sorudaki oyunu bulma
# --------------------------------------------------------------------------
# Oyun adı, takma adı veya güncelleme adından ('Patch 7') oyunu bulur,
# oyun adını sorudan çıkarır ve cevabın altına 'Veri: ...' notunu yazar.
# ==========================================================================

import re
from typing import Optional
import pandas as pd
from config import GAMES, DEFAULT_GAME, get_game
from src.chat_common import active_game


# ==========================================================
# SORUDA OYUN ADI
# ==========================================================

def _game_patterns():
    patterns = []
    for key, info in GAMES.items():
        for alias in sorted(info["aliases"], key=len, reverse=True):
            words = [re.escape(w) for w in re.split(r"[\s\-']+", alias) if w]
            body = r"[\s\-']*".join(words)
            # Kısa adlar (nms, cs2, hd2) ek almadan ya da kesmeyle ek alır;
            # uzun adlar Türkçe eki doğrudan alabilir ("helldiversta").
            if len(alias) <= 4:
                tail = r"(?:['’]\w*)?(?!\w)"
            else:
                tail = r"\w*(?:['’]\w*)?"
            patterns.append(
                (key, re.compile(r"(?<!\w)" + body + tail, re.IGNORECASE))
            )
    return patterns


_GAME_PATTERNS = _game_patterns()


# Güncellemenin adından oyun ("Patch 7 sevildi mi?" -> bg3). Tek başına
# oyun ayırt etmeyen kelimeler (update, patch, season...) ve yalın sayılar
# kullanılmaz; "Update 2.2", "Season 22" gibi sayılı adlar kullanılır.
_GENERIC_UPDATE_WORDS = {"update", "patch", "season", "world", "worlds", "shadow", "act"}


def _update_name_game_patterns():
    patterns = []
    for key, info in GAMES.items():
        name = info["update_name"].lower()
        terms = {name}
        for part in re.split(r"\s+ve\s+|[():]", name):
            part = re.sub(r"^the\s+", "", part.strip())
            if part:
                terms.add(part)
                first = part.split(" ")[0]
                if len(first) >= 5 and first not in _GENERIC_UPDATE_WORDS and not first[0].isdigit():
                    terms.add(first)
        for term in sorted(terms, key=len, reverse=True):
            if term in _GENERIC_UPDATE_WORDS or re.fullmatch(r"[\d.\s]+", term):
                continue
            words = [re.escape(w) for w in re.split(r"[\s\-']+", term) if w]
            body = r"[\s\-']*".join(words)
            tail = r"(?![\d.])(?:['’]\w*)?" if term[-1].isdigit() else r"\w*(?:['’]\w*)?"
            patterns.append((key, re.compile(r"(?<!\w)" + body + tail, re.IGNORECASE)))
    return patterns


_UPDATE_GAME_PATTERNS = _update_name_game_patterns()


def detect_games(question: str) -> list:
    """Soruda adı (veya güncellemesinin adı) geçen bütün oyunlar, geçiş sırasıyla."""
    t = _game_search_text(question)
    found = {}
    for key, pattern in _GAME_PATTERNS + _UPDATE_GAME_PATTERNS:
        for match in pattern.finditer(t):
            found[key] = min(found.get(key, match.start()), match.start())
    return [key for key, _ in sorted(found.items(), key=lambda item: item[1])]


def detect_game(question: str) -> Optional[str]:
    """Soru bir oyunun adını geçiriyorsa o oyunun anahtarını döndürür.

    Birden fazla oyun adı geçerse soruda ilk geçen oyun seçilir.
    """
    # Oyun adlarında Türkçe karakter yok; desenler büyük/küçük harfe
    # duyarsız olarak doğrudan sorunun kendisinde aranır.
    t = _game_search_text(question)
    found = []
    for key, pattern in _GAME_PATTERNS:
        match = pattern.search(t)
        if match:
            found.append((match.start(), key))
    if not found:
        # Oyunun adı yoksa güncellemenin adı ("Shockwave sonrası ...").
        for key, pattern in _UPDATE_GAME_PATTERNS:
            match = pattern.search(t)
            if match:
                found.append((match.start(), key))
    if not found:
        return None
    return min(found)[1]


def strip_game_mentions(question: str) -> str:
    """Oyun adını sorudan çıkarır ("Helldivers 2'de 3 yorum" -> "3 yorum").

    Böylece oyun adındaki rakam yorum sayısı gibi okunmaz ve intent
    kuralları oyun adından etkilenmez.
    """
    text = _game_search_text(question)
    for _, pattern in _GAME_PATTERNS:
        text = pattern.sub(" ", text)
    # "PUBG: Battlegrounds'ta ..." adından kalan baştaki ":" atılır.
    return " ".join(text.split()).lstrip(":;,- ")


def _game_search_text(question: str) -> str:
    # "İ" küçük harfe çevrilince iki karaktere dönüşür; eşleşmeyi bozmasın.
    return str(question).replace("İ", "I")


def game_label(game=None) -> str:
    info = get_game(game) if game else active_game()
    date = pd.to_datetime(info["update_date"])
    return f"{info['name']} — {info['update_name']} ({date:%d.%m.%Y})"


# ==========================================================
# HESAPLANAN CEVAP + GEMMA AÇIKLAMASI (TEK AKIŞ)
# ==========================================================

def resolve_game(question: str, game=None) -> str:
    """Soruda oyun adı geçiyorsa o oyun, yoksa seçili (veya varsayılan) oyun."""
    named = detect_game(question)
    if named is not None:
        return named
    return get_game(game)["key"] if game else DEFAULT_GAME


def game_footer(game_key: str) -> str:
    """Varsayılan dışındaki oyunlarda cevabın hangi veriye dayandığını yazar."""
    if game_key == DEFAULT_GAME:
        return ""
    return f"\n\n_Veri: {game_label(game_key)}_"


# Bu modülün dışa açtığı adlar (chatbot.py hepsini yeniden dışa aktarır).
__all__ = [
    "_game_patterns",
    "_GAME_PATTERNS",
    "_GENERIC_UPDATE_WORDS",
    "_update_name_game_patterns",
    "_UPDATE_GAME_PATTERNS",
    "detect_games",
    "detect_game",
    "strip_game_mentions",
    "_game_search_text",
    "game_label",
    "resolve_game",
    "game_footer",
]

