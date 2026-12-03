# ==========================================================================
# sentiment_training.py — Duygu modeli eğitiminin ortak parçaları
# --------------------------------------------------------------------------
# Temel model adı, etiket eşlemeleri, metrikler (accuracy, makro ve sınıf bazlı
# F1) ve sınıf ağırlıklı kayıpla eğiten WeightedTrainer.
# Kullanan: scripts/model/train_sentiment.py ve train_sentiment_multigame.py
# ==========================================================================

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import Trainer


# ---------------------------------------------------------
# MODEL
# ---------------------------------------------------------

BASE_MODEL = "distilbert-base-uncased"

LABEL2ID = {
    "Negative": 0,
    "Positive": 1,
}

ID2LABEL = {
    0: "Negative",
    1: "Positive",
}


# ---------------------------------------------------------
# METRİKLER
# ---------------------------------------------------------

def compute_metrics(eval_pred):
    """
    Modelin test sonuçlarını hesaplar.

    Accuracy tek başına yeterli olmadığı için
    Positive ve Negative sınıflarını ayrı ayrı
    değerlendiriyoruz.
    """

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


# ---------------------------------------------------------
# WEIGHTED TRAINER
# ---------------------------------------------------------

class WeightedTrainer(Trainer):
    """
    Normal Trainer'dan farkı:

    Negative yorum sayısı az olduğu için
    CrossEntropyLoss içine class weight ekliyoruz.

    Böylece model Negative sınıfındaki hataları
    daha fazla önemser.
    """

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
