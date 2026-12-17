# ==========================================================================
# test_gemma_intent.py — Gemma soru türü yedeğini gerçek gibi sorularla ölçer
# --------------------------------------------------------------------------
# Ollama açıkken çalıştırın:  python scripts/chatbot/test_gemma_intent.py
# 1) Aşağıdaki etiketli doğal sorularda Gemma'nın doğruluğunu ve süresini yazar.
# 2) --log ile logs/chat_history.jsonl içindeki "anlayamadım" sorularını
#    Gemma'ya sorar ve ne seçtiğini listeler (etiket yok, gözle kontrol için).
# ==========================================================================

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gemma_intent import classify_with_gemma, UNCLEAR  # noqa: E402

# Kurallarla değil, insanların yazdığı gibi yazılmış sorular.
LABELED = [
    ("güncellemeden sonra ne oldu", "before_after"),
    ("yama oyunu düzeltmiş mi", "before_after"),
    ("update sonrası tepkiler iyileşti mi kötüleşti mi", "before_after"),
    ("güncelleme işe yaradı mı sence", "before_after"),
    ("oyuncular nasıl tepkiler gösterdi", "overall_sentiment"),
    ("millet oyundan memnun mu", "overall_sentiment"),
    ("genel hava nasıl, seven mi çok sevmeyen mi", "overall_sentiment"),
    ("oyun beğenilmiş mi", "overall_sentiment"),
    ("güncelleme sonrası oyuncuların sevmediği taraf nedir oyunda", "top_complaints"),
    ("insanlar neye kızıyor", "top_complaints"),
    ("en büyük dert ne", "top_complaints"),
    ("oyunda neler eksik bulunmuş", "top_complaints"),
    ("çok oynayanlar ne düşünüyor", "segment_sentiment"),
    ("yeni başlayanlar oyunu sevmiş mi", "segment_sentiment"),
    ("az saat oynamış olanların durumu nasıl", "segment_sentiment"),
    ("eski oyuncularla yeniler arasında fark var mı", "segment_comparison"),
    ("hangi oyuncu grubu daha mutlu", "segment_comparison"),
    ("oynama süresine göre memnuniyet değişiyor mu", "segment_comparison"),
    ("performans nasıl bulunmuş, fps şikayeti var mı", "topic_analysis"),
    ("grafikler hakkında ne denmiş", "topic_analysis"),
    ("buglardan ne kadar bahsedilmiş", "topic_analysis"),
    ("birkaç gerçek yorum okuyabilir miyim", "example_reviews"),
    ("kötü yorumlardan örnek at", "example_reviews"),
    ("oyuncuların yazdıklarından bir kaç tane göster", "example_reviews"),
    ("kaç kişinin yorumuna bakıldı", "review_count"),
    ("veride ne kadar yorum var", "review_count"),
    ("öncesi ve sonrasını gruplarla beraber detaylı raporla", "comparison_report"),
    ("oyunun fiyatı ne kadar", UNCLEAR),
    ("yarın hava nasıl olacak", UNCLEAR),
    ("bu oyunun yapımcısı kim", UNCLEAR),
]


def run_labeled():
    hits, times, wrong = 0, [], []
    for question, expected in LABELED:
        start = time.perf_counter()
        got = classify_with_gemma(question)
        times.append(time.perf_counter() - start)
        if got is None:
            print("Gemma cevap vermedi. Ollama açık mı? (ollama serve)")
            return
        ok = got == expected
        hits += ok
        if not ok:
            wrong.append((question, expected, got))
    total = len(LABELED)
    print(f"Doğru: {hits}/{total} (%{100 * hits / total:.0f})")
    print(f"Ortalama süre: {sum(times) / len(times):.2f} sn, en uzun: {max(times):.2f} sn")
    if wrong:
        print("\nYanlışlar:")
        for question, expected, got in wrong:
            print(f"  - {question!r}: beklenen {expected}, Gemma {got}")


def run_log(path):
    records = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    pending = [r["question"] for r in records if r.get("intent") in ("unclassified_analysis", "fallback")
               and r.get("intent_source") == "fallback"]
    print(f"\nKayıtta anlaşılamayan {len(pending)} soru:")
    counts = Counter()
    for question in pending:
        got = classify_with_gemma(question)
        counts[got] += 1
        print(f"  - {question.strip()[:90]!r} -> {got}")
    print("Dağılım:", dict(counts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", action="store_true", help="Sohbet kaydındaki anlaşılamayan soruları da dene.")
    args = parser.parse_args()
    run_labeled()
    if args.log:
        log_path = PROJECT_ROOT / "logs" / "chat_history.jsonl"
        if log_path.exists():
            run_log(log_path)
        else:
            print("logs/chat_history.jsonl bulunamadı.")


if __name__ == "__main__":
    main()
