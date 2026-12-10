# ==========================================================================
# local_profile.py — Kişisel profil
# ==========================================================================

"""Kullanıcıya özel kimlik bilgilerini yerel ve Git dışı bir dosyadan okur.

Kişisel bilgiler (ad, okul vb.) kaynak kodda tutulmaz. Proje kökündeki
``local_profile.json`` dosyası varsa chatbot bu metinleri kullanır; yoksa
kişisel bilgi içermeyen genel cevaplar verir. Dosya ``.gitignore`` kapsamındadır;
biçimi için ``local_profile.example.json`` dosyasına bakın.
"""

import hashlib
import json
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Optional

from config import LOCAL_PROFILE_PATH


DEFAULT_PROFILE = {
    # Sohbet modelinin sistem istemine eklenen kullanıcı/geliştirici bölümü.
    "system_prompt_section": (
        "GELİŞTİRİCİ BİLGİSİ:\n"
        "Kullanılan Gemma temel modelini Google geliştirdi.\n"
        "Ollama, bu modeli bilgisayarda çalıştırmak için kullanılıyor.\n"
        "Kullanıcı hakkında kişisel bilgi uydurma."
    ),
    # "Ben kimim?" sorusunun cevabı.
    "who_am_i_answer": (
        "Kayıtlı bir kullanıcı profili yok. "
        "Adını yazarsan bu sohbette kullanabilirim."
    ),
    # "Bu projeyi kim geliştirdi?" sorusunun cevabı.
    "creator_answer": (
        "SteamSense AI, Veri Madenciliği ve Derin Öğrenme dersleri "
        "kapsamında geliştirilen bir projedir. "
        "Kullandığımız Gemma temel modelini ise Google geliştirdi."
    ),
    # Sohbette ad geçmediğinde "Adım ne?" sorusunun cevabı.
    "default_name_answer": "Adını henüz bu sohbette söylemedin.",
}


def backup_corrupt_profile(path: Path = None) -> Optional[Path]:
   
    path = Path(path or LOCAL_PROFILE_PATH)
    try:
        content = path.read_bytes()
    except OSError:
        return None

    backup_dir = Path(path).resolve().parent / "_yedekler" / "bozuk_profil"
    digest = hashlib.sha1(content).hexdigest()[:10]
    target = backup_dir / f"{path.stem}_{digest}{path.suffix}"
    try:
        if not target.exists():
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    except OSError:
        return None
    return target


@lru_cache(maxsize=1)
def load_profile() -> dict:
    
    profile = dict(DEFAULT_PROFILE)

    try:
        with open(LOCAL_PROFILE_PATH, encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError:
        return profile
    except (OSError, ValueError) as error:
        saved = backup_corrupt_profile(LOCAL_PROFILE_PATH)
        print(
            f"[SteamSense] local_profile.json okunamadı ({error}); "
            "varsayılan profil kullanılıyor."
            + (f" Bozuk dosyanın kopyası: {saved}" if saved else ""),
            flush=True,
        )
        return profile

    if isinstance(data, dict):
        for key in DEFAULT_PROFILE:
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                profile[key] = value.strip()

    return profile
