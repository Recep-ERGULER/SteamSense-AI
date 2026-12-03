# ==========================================================================
# test_chatbot_router.py — Kural/model yönlendirme testi
# --------------------------------------------------------------------------
# Kurallar ve intent modeli birlikte doğru yöne mi gönderiyor, hızlı kontrol.
# ==========================================================================

"""
SteamSense AI chatbot intent stress test.

Kullanım:
    python scripts/chatbot/test_chatbot_router.py
"""

import sys
from pathlib import Path

# scripts/ klasöründen çalıştırıldığında proje kökünü Python yoluna ekler.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot import classify_question


TESTS = [
    ("Toplam kaç yorum var?", "review_count"),
    ("Güncelleme öncesi kaç yorum var?", "review_count"),
    ("Güncelleme sonrası kaç tane yorum bulunuyor?", "review_count"),
    ("Kaç olumsuz yorum var?", "review_count"),
    ("Kaç olumlu yorum var?", "review_count"),
    ("Güncellemeden sonra kaç olumsuz yorum var?", "review_count"),
    ("Buglardan bahseden kaç yorum var?", "review_count"),
    ("Güncellemeden sonra buglardan şikâyet eden kaç yorum var?", "review_count"),
    ("Yüksek oynama süreli oyunculardan kaç yorum var?", "review_count"),
    ("Düşük oynama süreli oyuncuların olumsuz yorum sayısı kaç?", "review_count"),
    ("General / Other kaç yorum var?", "review_count"),

    ("Bana üç tane olumsuz yorum göster.", "example_reviews"),
    ("Buglarla ilgili iki örnek yorum göster.", "example_reviews"),
    ("Güncelleme sonrası 5 yorum getir.", "example_reviews"),
    ("Yüksek oynama süreli oyunculardan birkaç gerçek yorum göster.", "example_reviews"),

    # Önce/sonra + değişim soruları ayrıntılı karşılaştırma raporuna gider
    # (src/chatbot.py: wants_comparison_report).
    ("Güncellemeden önce ve sonra tepki nasıl değişti?", "comparison_report"),
    ("Yama öncesi ve sonrası arasındaki fark ne?", "comparison_report"),
    ("Güncelleme sonrası olumlu oran arttı mı?", "comparison_report"),
    ("Düşük oynama süreli oyuncular güncellemeden önce ve sonra nasıl tepki verdi?", "before_after"),

    ("Hangi oyuncu grubu daha olumlu?", "segment_comparison"),
    ("En memnun oyuncu grubu hangisi?", "segment_comparison"),
    ("Oyuncu segmentlerini karşılaştır.", "segment_comparison"),

    ("Yüksek oynama süreli oyuncular ne düşünüyor?", "segment_sentiment"),
    ("Düşük oynama süreli oyuncuların olumsuz oranı kaç?", "segment_sentiment"),
    ("Orta oynama süreli oyuncular güncellemeyi nasıl bulmuş?", "segment_sentiment"),

    ("Yüksek oynama süreli oyuncular en çok neden şikâyet etmiş?", "top_complaints"),
    ("Oyuncuların en büyük şikâyeti ne?", "top_complaints"),
    ("Güncelleme sonrası şikâyet konuları neler?", "top_complaints"),

    ("Performans hakkında ne kadar yorum var?", "review_count"),
    ("Buglar hakkında oyuncular ne diyor?", "topic_analysis"),
    ("Hangi konular en çok konuşulmuş?", "topic_analysis"),

    ("Güncelleme genel olarak sevildi mi?", "overall_sentiment"),
    ("Oyuncular güncellemeyi nasıl karşılamış?", "overall_sentiment"),
    ("Oyuncular memnun mu?", "overall_sentiment"),

    # "bugün" içindeki "bug" bir konu filtresi sayılmamalı.
    ("Bugün kaç yorum geldi?", "review_count"),
    ("Merhaba", "greeting"),
]

# Bu sorularda sorudan çıkarılan konu filtresi de kontrol edilir.
TOPIC_EXPECTATIONS = {
    "Bugün kaç yorum geldi?": None,
    "Buglarla ilgili iki örnek yorum göster.": "Bugs & Technical Issues",
    "Buglardan bahseden kaç yorum var?": "Bugs & Technical Issues",
}


def main():
    passed = 0

    print("=" * 90)
    print("STEAMSENSE AI - CHATBOT ROUTER STRESS TEST")
    print("=" * 90)

    for index, (question, expected) in enumerate(TESTS, start=1):
        result = classify_question(question)
        actual = result["intent"]

        ok = actual == expected

        if question in TOPIC_EXPECTATIONS:
            ok = ok and result["topic"] == TOPIC_EXPECTATIONS[question]

        if ok:
            passed += 1

        status = "OK" if ok else "HATA"

        print(
            f"\n{index:02d}. [{status}] {question}\n"
            f"    Beklenen : {expected}\n"
            f"    Gelen    : {actual}\n"
            f"    Kaynak   : {result['intent_source']}\n"
            f"    Segment  : {result['segment']}\n"
            f"    Dönem    : {result['period']}\n"
            f"    Sentiment: {result['sentiment']}\n"
            f"    Konu     : {result['topic']}"
        )

    total = len(TESTS)
    percentage = passed / total * 100

    print("\n" + "=" * 90)
    print(f"SONUÇ: {passed}/{total} doğru (%{percentage:.1f})")
    print("=" * 90)

    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
