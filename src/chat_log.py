# ==========================================================================
# chat_log.py — Asistana sorulan soruları kaydeder
# --------------------------------------------------------------------------
# Her soru-cevap logs/chat_history.jsonl dosyasına bir satır olarak yazılır;
# kaçan soruları sonradan bulup kuralları iyileştirmek için kullanılır.
# ==========================================================================

"""Chatbot soru/cevaplarını yerel bir JSONL dosyasına kaydeder.

Amaç, gerçek kullanımdaki zayıf cevapları sonradan inceleyip kuralları
iyileştirmektir. Dosya (logs/chat_history.jsonl) .gitignore kapsamındadır ve
yalnızca bu bilgisayarda tutulur. Kaydı kapatmak için ortam değişkeni:
STEAMSENSE_CHAT_LOG=0
"""

import json
import os
from datetime import datetime

from config import PROJECT_ROOT

CHAT_LOG_PATH = PROJECT_ROOT / "logs" / "chat_history.jsonl"

# Kaydedilen alanlar: soru, bulunan soru türü ve kaynağı (kural/model),
# çıkarılan filtreler ve cevap. Kaçan soruları incelemek için yeterli.
FIELDS = [
    "question",
    "intent",
    "intent_source",
    "model_intent",
    "model_confidence",
    "segment",
    "period",
    "sentiment",
    "topic",
    "answer",
]


def log_interaction(result: dict, seconds: float, path=None) -> None:
    """Bir chatbot cevabını kaydeder; hata olursa uygulamayı durdurmaz."""
    if os.environ.get("STEAMSENSE_CHAT_LOG", "1") == "0":
        return

    target = path or CHAT_LOG_PATH
    record = {"time": datetime.now().isoformat(timespec="seconds"), "seconds": round(seconds, 2)}
    record.update({key: result.get(key) for key in FIELDS})

    # Kayıt yazılamazsa (izin, disk) sohbet etkilenmesin; yalnızca uyarı basılır.
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError as error:
        print(f"[SteamSense] Sohbet kaydı yazılamadı: {error}", flush=True)
