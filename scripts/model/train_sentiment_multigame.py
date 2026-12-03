# ==========================================================================
# train_sentiment_multigame.py — Duygu modelini 10 oyunla eğit
# --------------------------------------------------------------------------
# %70/%15/%15 eğitim/doğrulama/test; çıktı models/sentiment_distilbert_v2
# ve reports/duygu_modeli/. Süre: GTX 1650'de yaklaşık 1,5 saat.
# ==========================================================================

"""
DistilBERT duygu modelini 10 oyunun verisiyle yeniden eğitir.

Eski betikten (train_sentiment.py, yalnızca NMS) farkları:
  * Bütün oyunların analiz kümesi (processed_reviews.csv) kullanılır.
  * Etiket olarak elle düzeltilmiş final_sentiment kullanılır.
  * En az 3 kelimelik yorumlar alınır; aynı metin bir kez sayılır.
  * Veri %70 eğitim / %15 doğrulama / %15 test olarak, oyun ve etiket
    oranları korunarak ayrılır. En iyi epoch doğrulama kümesine göre seçilir;
    test kümesi yalnızca en sonda bir kez kullanılır.
  * Benzer uzunluktaki yorumlar aynı partiye konur (group_by_length): GTX 1650'de
    eğitim yaklaşık 4 kat hızlanır.

Yeni model models/sentiment_distilbert_v2 klasörüne yazılır. Eski model
(models/arsiv/sentiment_distilbert_v1, train_sentiment.py ile üretilir)
varsa test kümesinde iki model oyun oyun karşılaştırılır; 02.12.2026'daki
karşılaştırmanın sonucu reports/duygu_modeli/sentiment_v2_karsilastirma.md
dosyasındadır (eski model sonra silindi).

Kullanım:
    python scripts/model/train_sentiment_multigame.py
Çıktılar:
    models/sentiment_distilbert_v2/
    reports/duygu_modeli/sentiment_v2_metrics.json
    reports/duygu_modeli/sentiment_v2_karsilastirma.md
    reports/duygu_modeli/sentiment_v2_split.csv   (yorum kimliği -> küme; metin içermez)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (ARCHIVE_MODELS_DIR, GAMES, MODELS_DIR, SENTIMENT_COLUMN,
                    SENTIMENT_REPORTS_DIR as REPORTS_DIR)  # noqa: E402
from src.sentiment_model import SentimentPredictor  # noqa: E402
from src.text_utils import model_input_text  # noqa: E402
from src.sentiment_training import (  # noqa: E402
    BASE_MODEL,
    ID2LABEL,
    LABEL2ID,
    WeightedTrainer,
    compute_metrics,
)

OUTPUT_DIR = MODELS_DIR / "sentiment_distilbert_v2"
OLD_MODEL_DIR = ARCHIVE_MODELS_DIR / "sentiment_distilbert_v1"
CHECKPOINT_DIR = ARCHIVE_MODELS_DIR / "sentiment_v2_checkpoints"
MIN_WORDS = 3
SEED = 42


def load_reviews() -> pd.DataFrame:
    frames = []
    for key, info in GAMES.items():
        df = pd.read_csv(info["processed_path"], usecols=["review_id", "review", SENTIMENT_COLUMN])
        df["game"] = key
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[df[SENTIMENT_COLUMN].isin(LABEL2ID)].dropna(subset=["review"])
    df["text"] = df["review"].astype(str).map(model_input_text)
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    # Aynı metin (kopyala-yapıştır) eğitim ve test kümesine birlikte düşmesin.
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["label"] = df[SENTIMENT_COLUMN].map(LABEL2ID).astype(int)
    return df


def split(df: pd.DataFrame):
    strata = df["game"] + "_" + df["label"].astype(str)
    train, rest = train_test_split(df, test_size=0.30, random_state=SEED, stratify=strata)
    rest_strata = rest["game"] + "_" + rest["label"].astype(str)
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest_strata)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def scores(truth, pred) -> dict:
    labels = ["Negative", "Positive"]
    return {
        "n": int(len(truth)),
        "accuracy": round(float(accuracy_score(truth, pred)), 4),
        "macro_f1": round(float(f1_score(truth, pred, labels=labels, average="macro",
                                         zero_division=0)), 4),
        "negative_f1": round(float(f1_score(truth, pred, labels=["Negative"],
                                            average="macro", zero_division=0)), 4),
    }


def predict_with(model_dir: Path, texts) -> list:
    predictor = SentimentPredictor(model_dir)
    preds = [p["predicted_sentiment"] for p in predictor.predict(list(texts), batch_size=64)]
    del predictor
    torch.cuda.empty_cache()
    return preds


def compare(test: pd.DataFrame) -> list:
    """Eski ve yeni modeli test kümesinde oyun oyun karşılaştırır."""
    test = test.copy()
    test["truth"] = test["label"].map(ID2LABEL)
    test["old"] = predict_with(OLD_MODEL_DIR, test["review"])
    test["new"] = predict_with(OUTPUT_DIR, test["review"])
    rows = []
    for game, part in [("Tümü", test)] + list(test.groupby("game", sort=False)):
        rows.append({
            "game": game,
            "name": GAMES[game]["name"] if game in GAMES else game,
            "old": scores(part["truth"], part["old"]),
            "new": scores(part["truth"], part["new"]),
        })
    return rows


def pct(value):
    return f"%{value * 100:.1f}"


def num(value):
    return f"{value:,}".replace(",", ".")


def write_markdown(rows, sizes):
    lines = [
        "# Duygu modeli: eski (yalnızca NMS) ve yeni (10 oyun) karşılaştırması",
        "",
        f"Veri: {num(sizes['total'])} yorum (en az {MIN_WORDS} kelime, tekrar eden metinler bir kez). "
        f"Eğitim {num(sizes['train'])} · doğrulama {num(sizes['val'])} · test {num(sizes['test'])}. "
        "Skorlar yalnızca hiçbir modelin eğitimde ya da model seçiminde görmediği "
        "test kümesinden hesaplandı (eski modelin NMS satırlarının bir kısmını "
        "eğitimde görmüş olabileceğini unutmayın).",
        "",
        "| Oyun | Test yorumu | Eski macro F1 | Yeni macro F1 | Eski negatif F1 | Yeni negatif F1 | Eski accuracy | Yeni accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        o, n = r["old"], r["new"]
        lines.append(
            f"| {r['name']} | {num(n['n'])} | {pct(o['macro_f1'])} | **{pct(n['macro_f1'])}** | "
            f"{pct(o['negative_f1'])} | **{pct(n['negative_f1'])}** | "
            f"{pct(o['accuracy'])} | {pct(n['accuracy'])} |"
        )
    text = "\n".join(lines) + "\n"
    (REPORTS_DIR / "sentiment_v2_karsilastirma.md").write_text(text, encoding="utf-8")
    return text


def main():
    # 1) Veri: 10 oyunun yorumları, oyun ve etiket oranı korunarak üçe ayrılır.
    df = load_reviews()
    train, val, test = split(df)
    sizes = {"total": len(df), "train": len(train), "val": len(val), "test": len(test)}
    print(f"Yorum: {sizes}")
    print(train.groupby("game")["label"].agg(["count", "mean"]).round(3))

    # Hangi yorumun hangi kümede olduğu kaydedilir (sonuç tekrar üretilebilsin).
    REPORTS_DIR.mkdir(exist_ok=True)
    pd.concat([
        part[["review_id", "game"]].assign(split=name)
        for name, part in (("train", train), ("val", val), ("test", test))
    ]).to_csv(REPORTS_DIR / "sentiment_v2_split.csv", index=False, encoding="utf-8")

    # 2) Metinleri modele uygun parçalara (token) çevir.
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def to_dataset(part):
        data = Dataset.from_pandas(part[["text", "label"]].rename(columns={"text": "review"}))
        return data.map(lambda b: tokenizer(b["review"], truncation=True, max_length=256),
                        batched=True)

    train_ds, val_ds, test_ds = to_dataset(train), to_dataset(val), to_dataset(test)

    # 3) Model ve eğitim ayarları. Olumsuz yorumlar az olduğu için sınıf
    #    ağırlıklı kayıp kullanılır; en iyi tur doğrulama kümesine göre seçilir.
    class_weights = torch.tensor(
        compute_class_weight("balanced", classes=np.array([0, 1]), y=train["label"]),
        dtype=torch.float32,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID,
    )
    args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        group_by_length=True,
        logging_steps=200,
        report_to="none",
        seed=SEED,
        dataloader_num_workers=0,
        fp16=torch.cuda.is_available(),
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )
    # 4) Eğit; sonra doğrulama ve (yalnızca bir kez) test kümesinde ölç, modeli kaydet.
    trainer.train()

    val_metrics = trainer.evaluate(val_ds, metric_key_prefix="val")
    test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    del trainer, model
    torch.cuda.empty_cache()

    # Eski model yoksa karşılaştırma tablosu yazılmaz (mevcut tablo korunur).
    rows = compare(test) if OLD_MODEL_DIR.exists() else []
    (REPORTS_DIR / "sentiment_v2_metrics.json").write_text(
        json.dumps({"sizes": sizes, "validation": val_metrics, "test": test_metrics,
                    "per_game": rows}, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    if rows:
        print(write_markdown(rows, sizes))
    else:
        print(f"Eski model bulunamadı ({OLD_MODEL_DIR}); karşılaştırma atlandı.")


if __name__ == "__main__":
    main()
