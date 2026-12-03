# ==========================================================================
# evaluate_sentiment_games.py — Duygu modelinin oyun bazlı skoru
# --------------------------------------------------------------------------
# Seçili modelin her oyundaki accuracy/F1 değerini tablo olarak yazar.
# ==========================================================================

"""
DistilBERT duygu modelinin her oyundaki başarısını ölçer (model eğitmez).

Seçili model (config.SENTIMENT_MODEL_DIR) için çalışır. Bu betik, prepare_data.py'nin
processed_reviews.csv dosyasına yazdığı predicted_sentiment tahminini
final_sentiment etiketiyle karşılaştırır. Karşılaştırma için hazır RoBERTa
modelinin (text_sentiment) aynı etiketlere göre başarısı da verilir.

Bütün satırlar kullanıldığı için modelin eğitimde gördüğü yorumlar da skora
girer. 10 oyunla eğitilen model (sentiment_distilbert_v2) yorumların %70'ini
gördü; tarafsız skor için reports/duygu_modeli/sentiment_v2_karsilastirma.md (test kümesi).

Kullanım:
    python scripts/model/evaluate_sentiment_games.py
Çıktı: reports/duygu_modeli/sentiment_oyunlar.json, reports/duygu_modeli/sentiment_oyunlar.md
"""

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import GAMES, SENTIMENT_MODEL_DIR, SENTIMENT_REPORTS_DIR as REPORTS_DIR  # noqa: E402

LABELS = ["Negative", "Positive"]
# Kayıtlı test skorunun (macro F1 0,85, negatif F1 0,72) belirgin altı
# "düşük" sayılır; bu oyunlar için yeniden eğitim önerilir.
LOW_MACRO_F1 = 0.80
LOW_NEGATIVE_F1 = 0.65


def scores(truth, pred):
    return {
        "accuracy": round(accuracy_score(truth, pred), 4),
        "macro_f1": round(f1_score(truth, pred, labels=LABELS, average="macro",
                                   zero_division=0), 4),
        "negative_f1": round(f1_score(truth, pred, labels=["Negative"], average="macro",
                                      zero_division=0), 4),
        "positive_f1": round(f1_score(truth, pred, labels=["Positive"], average="macro",
                                      zero_division=0), 4),
    }


def evaluate_game(info):
    df = pd.read_csv(info["processed_path"], low_memory=False)
    df = df[df["final_sentiment"].isin(LABELS)]
    row = {
        "game": info["key"],
        "name": info["name"],
        "reviews": int(len(df)),
        "negative_share": round(float(df["final_sentiment"].eq("Negative").mean()), 4),
        "distilbert": scores(df["final_sentiment"], df["predicted_sentiment"]),
    }
    if "text_sentiment" in df:
        text = df["text_sentiment"].str.capitalize()
        row["roberta"] = scores(df["final_sentiment"], text)
    d = row["distilbert"]
    row["low"] = bool(d["macro_f1"] < LOW_MACRO_F1 or d["negative_f1"] < LOW_NEGATIVE_F1)
    return row


def pct(value):
    return f"%{value * 100:.1f}"


def to_markdown(rows):
    lines = [
        "# Duygu modelinin oyunlara göre başarısı",
        "",
        f"DistilBERT (`models/{SENTIMENT_MODEL_DIR.name}`) "
        "tahmini `predicted_sentiment`, analizde kullanılan `final_sentiment` etiketiyle "
        "karşılaştırıldı. RoBERTa sütunu hazır `siebert/sentiment-roberta-large-english` "
        "modelinin aynı etiketlere göre skorudur. Bütün yorumlar sayıldığı için modelin "
        "eğitimde gördüğü yorumlar da dahildir; skor iyimserdir. Tarafsız test skoru: "
        "`reports/duygu_modeli/sentiment_v2_karsilastirma.md`.",
        "",
        f"Düşük sayılan: macro F1 < {LOW_MACRO_F1:.2f} veya negatif F1 < {LOW_NEGATIVE_F1:.2f}.",
        "",
        "| Oyun | Yorum | Olumsuz pay | Accuracy | Macro F1 | Negatif F1 | RoBERTa macro F1 | Durum |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        d = r["distilbert"]
        rob = pct(r["roberta"]["macro_f1"]) if "roberta" in r else "—"
        lines.append(
            f"| {r['name']} | {r['reviews']:,} | {pct(r['negative_share'])} | "
            f"{pct(d['accuracy'])} | {pct(d['macro_f1'])} | {pct(d['negative_f1'])} | "
            f"{rob} | {'düşük' if r['low'] else 'yeterli'} |".replace(",", ".")
        )
    return "\n".join(lines) + "\n"


def main():
    rows = [
        evaluate_game(info)
        for info in GAMES.values()
        if info["processed_path"].exists()
    ]
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "sentiment_oyunlar.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = to_markdown(rows)
    (REPORTS_DIR / "sentiment_oyunlar.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
