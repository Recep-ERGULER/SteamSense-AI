# ==========================================================================
# sentiment_training.py — Duygu modeli eğitiminin ortak parçaları
# --------------------------------------------------------------------------
# Temel model adı, etiket eşlemeleri, metrikler (accuracy, makro ve sınıf bazlı
# F1), rapor skorları/biçimleri ve sınıf ağırlıklı kayıpla eğiten WeightedTrainer.
# Kullanan: scripts/model/train_sentiment.py, train_sentiment_multigame.py
# ve evaluate_sentiment_games.py
# ==========================================================================

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import Trainer

# MODEL
BASE_MODEL = "distilbert-base-uncased"

LABEL2ID = {
    "Negative": 0,
    "Positive": 1,
}

ID2LABEL = {
    0: "Negative",
    1: "Positive",
}

# METRİKLER
def compute_metrics(eval_pred):
    
    logits, labels = eval_pred

    predictions = np.argmax(
        logits,
        axis=-1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=[0, 1],
            zero_division=0
        )
    )

    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)

    return {
        "accuracy": accuracy,

        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,

        "negative_precision": precision[0],
        "negative_recall": recall[0],
        "negative_f1": f1[0],

        "positive_precision": precision[1],
        "positive_recall": recall[1],
        "positive_f1": f1[1],
    }


# RAPOR SKORLARI
def _label_f1(truth, pred, labels) -> float:
    return round(float(f1_score(truth, pred, labels=labels, average="macro", zero_division=0)), 4)


def sentiment_scores(truth, pred, with_count=False, with_positive_f1=False) -> dict:
    """Metin etiketli (Negative/Positive) tahminlerin rapor skorları.

    Anahtar sırası rapor JSON'larında aynı kalsın diye sabittir:
    [n], accuracy, macro_f1, negative_f1, [positive_f1].
    """
    result = {"n": int(len(truth))} if with_count else {}
    result["accuracy"] = round(float(accuracy_score(truth, pred)), 4)
    result["macro_f1"] = _label_f1(truth, pred, list(LABEL2ID))
    result["negative_f1"] = _label_f1(truth, pred, ["Negative"])
    if with_positive_f1:
        result["positive_f1"] = _label_f1(truth, pred, ["Positive"])
    return result


def pct(value):
    """0-1 arası oranı rapor biçiminde yazar: 0.9123 -> %91.2"""
    return f"%{value * 100:.1f}"


def num(value):
    """Binlik ayırıcı olarak nokta: 12345 -> 12.345"""
    return f"{value:,}".replace(",", ".")

# WEIGHTED TRAINER
class WeightedTrainer(Trainer):
    
    def __init__(
        self,
        *args,
        class_weights=None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.class_weights = class_weights


    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None
    ):

        labels = inputs.pop("labels")

        outputs = model(**inputs)

        logits = outputs.logits

        weights = self.class_weights.to(
            logits.device
        )

        loss_function = torch.nn.CrossEntropyLoss(
            weight=weights
        )

        loss = loss_function(
            logits,
            labels
        )

        return (
            (loss, outputs)
            if return_outputs
            else loss
        )
