# ==========================================================================
# sentiment_model.py — Duygu modelleri
# --------------------------------------------------------------------------
# DistilBERT tahminini (predicted_sentiment) ve hazır RoBERTa modelinin metin
# duygusunu (text_sentiment, önbellekli) yorumlara ekler. GPU varsa kullanır.
# ==========================================================================

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.text_utils import model_input_text


LABELS = {0: "Negative", 1: "Positive"}


class SentimentPredictor:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)

        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Sentiment modeli bulunamadı: {self.model_dir}"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_dir
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, texts, batch_size: int = 32):
        results = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]

            encoded = self.tokenizer(
                [model_input_text(text) for text in batch],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)

            logits = self.model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

            for prob in probs:
                pred_id = int(np.argmax(prob))
                results.append(
                    {
                        "predicted_sentiment": LABELS[pred_id],
                        "sentiment_confidence": float(prob[pred_id]),
                    }
                )

        return results


def add_sentiment_predictions(
    df: pd.DataFrame,
    model_dir,
) -> pd.DataFrame:
    predictor = SentimentPredictor(model_dir)
    out = df.copy()

    predictions = predictor.predict(
        out["review"].astype(str).tolist()
    )

    out["predicted_sentiment"] = [
        p["predicted_sentiment"] for p in predictions
    ]
    out["sentiment_confidence"] = [
        round(p["sentiment_confidence"], 4) for p in predictions
    ]

    return out


# ==========================================================
# HAZIR İNGİLİZCE DUYGU MODELİ (metne göre etiket kontrolü)
# ==========================================================
# models/sentiment_roberta_siebert: siebert/sentiment-roberta-large-english.
# Steam etiketleriyle eğitilmemiştir; bu yüzden etiket-metin çelişkisini
# bulmak için bağımsız bir görüş verir. Sonuçlar önbelleğe yazılır
# (data/<oyun>/text_sentiment_cache.csv) ve tekrar hesaplanmaz.

TEXT_CACHE_COLUMNS = ["review_id", "text_hash", "text_sentiment", "text_confidence"]


def _text_predictor(model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    # GPU varsa orada çalışır; RoBERTa-large işlemcide oyun başına çok uzun sürer.
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    id2label = {
        int(k): ("Positive" if "pos" in str(v).lower() else "Negative")
        for k, v in model.config.id2label.items()
    }
    return tokenizer, model, id2label


def add_text_sentiment(
    df: pd.DataFrame,
    model_dir,
    cache_path,
    batch_size: int = 16,
) -> pd.DataFrame:
    """text_sentiment ve text_confidence sütunlarını ekler (önbellekli)."""
    from src.label_correction import text_hash

    out = df.copy()
    cache_path = Path(cache_path)
    hashes = out["review"].astype(str).map(text_hash)
    keys = list(zip(out["review_id"].astype(str), hashes))

    cache = {}
    if cache_path.exists():
        cached = pd.read_csv(cache_path, dtype=str, keep_default_na=False)
        cache = {
            (r.review_id, r.text_hash): (r.text_sentiment, float(r.text_confidence))
            for r in cached.itertuples(index=False)
        }

    todo = [i for i, key in enumerate(keys) if key not in cache]
    if todo:
        print(f"Metin duygu modeli: {len(todo)} yorum (önbellekte {len(cache)})")
        tokenizer, model, id2label = _text_predictor(Path(model_dir))
        texts = out["review"].astype(str).tolist()
        # Benzer uzunluktaki metinleri birlikte işlemek dolguyu azaltır.
        todo.sort(key=lambda i: len(texts[i]))
        new_rows = []
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        def flush():
            # Önbelleğe parça parça yazılır: işlem kesilirse kaldığı yerden sürer.
            if new_rows:
                pd.DataFrame(new_rows, columns=TEXT_CACHE_COLUMNS).to_csv(
                    cache_path, mode="a", header=not cache_path.exists(),
                    index=False, encoding="utf-8",
                )
                new_rows.clear()

        with torch.inference_mode():
            for start in range(0, len(todo), batch_size):
                chunk = todo[start:start + batch_size]
                encoded = tokenizer(
                    [texts[i] for i in chunk], padding=True, truncation=True,
                    max_length=256, return_tensors="pt",
                ).to(model.device)
                probs = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()
                for i, prob in zip(chunk, probs):
                    pred = int(np.argmax(prob))
                    value = (id2label[pred], round(float(prob[pred]), 4))
                    cache[keys[i]] = value
                    new_rows.append([keys[i][0], keys[i][1], value[0], value[1]])
                if (start // batch_size) % 50 == 0:
                    print(f"  {start + len(chunk)}/{len(todo)}", flush=True)
                    flush()
        flush()
        del model

    out["text_sentiment"] = [cache[k][0] for k in keys]
    out["text_confidence"] = [cache[k][1] for k in keys]
    return out
