# ==========================================================================
# translator.py — Yorum çevirisi
# --------------------------------------------------------------------------
# İngilizce yorumları seçilen dile çevirir (Google çeviri uç noktası) ve
# sonucu data/translations_cache.json önbelleğinde tutar.
# ==========================================================================

"""Steam yorumlarını istenen dile çeviren küçük yardımcı.

Sıra:
1. Önbellek (bellek + data/translations_cache.json). Dosya bir kez okunur;
   aynı yorum aynı dile ikinci kez çevrilmez. Yeni çeviriler arka planda,
   birkaç tanesi birlikte dosyaya yazılır (her çeviride dosya yazılmaz).
2. Google (ücretsiz JSON uç noktası, client=gtx). İş parçacığı başına
   kalıcı bağlantı (keep-alive) ve kısa zaman aşımı: Google
   yanıt vermezse en çok ~4 sn beklenir, sonra Gemma'ya geçilir ve Google
   bir süre (GOOGLE_COOLDOWN) denenmez.
3. Yerel Gemma (Ollama). İnternetsiz de çalışır, daha yavaştır. Kısa istem,
   metin uzunluğuna göre sınırlı num_predict ve sohbetle aynı keep_alive.

Birden çok yorum translate_many ile paralel çevrilir.
İstenirse STEAMSENSE_TRANSLATOR=gemma ile doğrudan Gemma'ya geçilir.
Yeni dil eklemek için LANGUAGES sözlüğüne bir satır eklemek yeterlidir.
"""

import atexit
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from config import DATA_DIR
from src.conversation import (
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_URL,
    _ollama_options,
)

# kod: (Türkçe adı, İngilizce adı – Gemma istemi için, bayrak)
LANGUAGES = {
    "tr": ("Türkçe", "Turkish", "🇹🇷"),
    "en": ("İngilizce", "English", "🇬🇧"),
    "de": ("Almanca", "German", "🇩🇪"),
    "fr": ("Fransızca", "French", "🇫🇷"),
    "es": ("İspanyolca", "Spanish", "🇪🇸"),
    "it": ("İtalyanca", "Italian", "🇮🇹"),
    "pt": ("Portekizce", "Portuguese", "🇵🇹"),
    "nl": ("Felemenkçe", "Dutch", "🇳🇱"),
    "pl": ("Lehçe", "Polish", "🇵🇱"),
    "ru": ("Rusça", "Russian", "🇷🇺"),
    "uk": ("Ukraynaca", "Ukrainian", "🇺🇦"),
    "ar": ("Arapça", "Arabic", "🇸🇦"),
    "fa": ("Farsça", "Persian", "🇮🇷"),
    "az": ("Azerbaycanca", "Azerbaijani", "🇦🇿"),
    "ja": ("Japonca", "Japanese", "🇯🇵"),
    "ko": ("Korece", "Korean", "🇰🇷"),
    "zh-CN": ("Çince", "Simplified Chinese", "🇨🇳"),
}
DEFAULT_LANGUAGE = "tr"

CACHE_PATH = DATA_DIR / "translations_cache.json"
TRANSLATOR = os.environ.get("STEAMSENSE_TRANSLATOR", "auto").lower()
MAX_CHARS = 4500  # Google ücretsiz uç noktası 5000 karakter sınırı koyar.

GOOGLE_URL = "https://translate.googleapis.com/translate_a/single"
GOOGLE_TIMEOUT = (2.0, 4.0)  # (bağlanma, okuma) saniye
GOOGLE_COOLDOWN = 60.0       # başarısızlıktan sonra Google'ı bu kadar atla
FAILURE_TTL = 30.0           # başarısız çeviriyi bu süre yeniden deneme
MAX_WORKERS = 6
SAVE_DELAY = 0.8             # önbellek dosyasına toplu yazma gecikmesi

_lock = threading.Lock()
_cache = None
_failures = {}               # anahtar -> son başarısızlık zamanı
_google_down_until = 0.0
_save_timer = None
_local = threading.local()


def language_name(code):
    return LANGUAGES.get(code, LANGUAGES[DEFAULT_LANGUAGE])[0]


def language_flag(code):
    return LANGUAGES.get(code, LANGUAGES[DEFAULT_LANGUAGE])[2]


def _key(text, target):
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    # Türkçe anahtarları eski önbellekle uyumlu kalsın.
    return digest if target == "tr" else f"{target}:{digest}"


# ==========================================================
# ÖNBELLEK (data/translations_cache.json)
# ==========================================================

def _load_cache():
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _cache = {}
    return _cache


def _save_cache():
    with _lock:
        if _cache is None:
            return
        data = json.dumps(_cache, ensure_ascii=False)
    # Önce geçici dosyaya yazıp sonra yer değiştir: yazım yarıda kalırsa
    # mevcut önbellek bozulmaz.
    try:
        tmp = CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(CACHE_PATH)
    except OSError as error:
        print(f"[SteamSense çeviri] Önbellek yazılamadı: {error!r}", flush=True)


def _schedule_save():
    """Dosyaya yazmayı kısa süre erteler: art arda gelen çeviriler tek seferde yazılır."""
    global _save_timer
    with _lock:
        if _save_timer is not None:
            return
        timer = threading.Timer(SAVE_DELAY, _flush_save)
        timer.daemon = True
        _save_timer = timer
    timer.start()


def _flush_save():
    global _save_timer
    with _lock:
        _save_timer = None
    _save_cache()


def flush():
    """Bekleyen önbellek yazımını hemen yapar (çıkışta ve testlerde)."""
    global _save_timer
    with _lock:
        timer, _save_timer = _save_timer, None
    if timer is not None:
        timer.cancel()
        _save_cache()


atexit.register(flush)


# ==========================================================
# ÇEVİRİ
# ==========================================================

def get_cached_translation(text, target=DEFAULT_LANGUAGE):
    """Çeviri önbellekte varsa döndürür; yoksa None (ağ isteği yapmaz)."""
    text = str(text or "").strip()
    if not text:
        return None
    with _lock:
        return _load_cache().get(_key(text, target))


def _session():
    """İş parçacığı başına kalıcı HTTP oturumu (TLS el sıkışması bir kez)."""
    session = getattr(_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers["User-Agent"] = "Mozilla/5.0"
        _local.session = session
    return session


def _translate_google(text, target):
    """Google'ın herkese açık JSON uç noktası (client=gtx).

    deep-translator'ın kullandığı translate.google.com/m sayfası sık sık
    "429 Too Many Requests" verip boşa ~1 sn harcıyordu; bu uç nokta hem
    daha hızlı hem de satır sonlarını korur. Metin POST gövdesinde gider
    (uzun yorumlarda adres uzunluğu sınırı yok).
    """
    global _google_down_until
    if TRANSLATOR == "gemma" or time.monotonic() < _google_down_until:
        return None
    try:
        response = _session().post(
            GOOGLE_URL,
            params={"client": "gtx", "sl": "auto", "tl": target, "dt": "t"},
            data={"q": text[:MAX_CHARS]},
            timeout=GOOGLE_TIMEOUT,
        )
        response.raise_for_status()
        parts = response.json()[0] or []
        result = "".join(part[0] for part in parts if part and part[0]).strip()
        if not result:
            raise ValueError("Google cevabında çeviri yok")
        return result
    except (requests.exceptions.RequestException, ValueError, TypeError, IndexError) as error:
        # Bağlantı/zaman aşımı/kota: bir süre Google'ı deneme, doğrudan Gemma.
        _google_down_until = time.monotonic() + GOOGLE_COOLDOWN
        print(f"[SteamSense çeviri] Google çevirisi başarısız: {error!r}", flush=True)
        return None


def _translate_gemma(text, target):
    english_name = LANGUAGES.get(target, LANGUAGES[DEFAULT_LANGUAGE])[1]
    text = text[:MAX_CHARS]
    # Çeviri, kaynakla yaklaşık aynı uzunlukta: ~3 karakter/jeton + pay.
    num_predict = min(1024, len(text) // 2 + 64)
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    f"Translate the Steam review into natural {english_name}. "
                    "Keep tone and slang. Output only the translation."
                ),
            },
            {"role": "user", "content": text},
        ],
        "stream": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": _ollama_options(temperature=0, num_predict=num_predict, num_ctx=2048),
    }
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(OLLAMA_URL, json=payload, timeout=(5, 180))
            response.raise_for_status()
            content = response.json()["message"]["content"].strip()
        return content or None
    except (requests.exceptions.RequestException, ValueError, KeyError, TypeError) as error:
        print(f"[SteamSense çeviri] Gemma çevirisi başarısız: {error!r}", flush=True)
        return None


def translate(text, target=DEFAULT_LANGUAGE):
    """Metni hedef dile çevirir (ör. "tr", "en", "de"). Başarısız olursa None."""
    text = str(text or "").strip()
    if not text:
        return None
    if target not in LANGUAGES:
        target = DEFAULT_LANGUAGE

    key = _key(text, target)
    with _lock:
        cached = _load_cache().get(key)
        failed_at = _failures.get(key)
    if cached:
        return cached
    # Az önce başarısız olduysa her yeniden çizimde tekrar bekletme.
    if failed_at is not None and time.monotonic() - failed_at < FAILURE_TTL:
        return None

    translated = _translate_google(text, target) or _translate_gemma(text, target)
    with _lock:
        if not translated:
            _failures[key] = time.monotonic()
            return None
        _failures.pop(key, None)
        _load_cache()[key] = translated
    _schedule_save()
    return translated


def translate_many(texts, target=DEFAULT_LANGUAGE, max_workers=MAX_WORKERS):
    """Birden çok metni çevirir; önbellekte olmayanlar paralel istenir.

    Sonuç listesi girişle aynı sıradadır (başarısız olanlar None).
    """
    texts = [str(t or "").strip() for t in texts]
    unique = [t for t in dict.fromkeys(texts) if t and not get_cached_translation(t, target)]
    if len(unique) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(unique))) as pool:
            list(pool.map(lambda t: translate(t, target), unique))
    elif unique:
        translate(unique[0], target)
    return [translate(t, target) if t else None for t in texts]
