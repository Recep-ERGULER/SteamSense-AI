# ==========================================================================
# train_sentiment.py — İlk duygu modeli (yalnızca NMS)
# --------------------------------------------------------------------------
# Eski eğitim betiği. Ortak parçalar (metrikler, ağırlıklı kayıp)
# src/sentiment_training.py dosyasındadır.
# ==========================================================================

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets import Dataset

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
)

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
)

# ---------------------------------------------------------
# PROJE YOLU
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    ARCHIVE_MODELS_DIR,
    PROCESSED_REVIEWS_PATH,
    SENTIMENT_REPORTS_DIR,
)

# İlk sürüm: yalnızca No Man's Sky ile eğitim. Asıl model artık
# train_sentiment_multigame.py ile eğitiliyor; bu betik seçili modeli
# ezmesin diye arşiv klasörüne yazar.
SENTIMENT_MODEL_DIR = ARCHIVE_MODELS_DIR / "sentiment_distilbert_v1"
REPORTS_DIR = SENTIMENT_REPORTS_DIR / "v1_yalnizca_nms"

# Ortak eğitim parçaları (model adı, etiketler, metrikler, ağırlıklı kayıp).
from src.sentiment_training import (  # noqa: E402
    BASE_MODEL,
    ID2LABEL,
    LABEL2ID,
    WeightedTrainer,
    compute_metrics,
)


# ---------------------------------------------------------
# ANA PROGRAM
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("SteamSense AI - Weighted DistilBERT Sentiment Eğitimi")
    print("=" * 65)

    # -----------------------------------------------------
    # VERİYİ OKU
    # -----------------------------------------------------

    if not PROCESSED_REVIEWS_PATH.exists():

        raise FileNotFoundError(
            f"{PROCESSED_REVIEWS_PATH} bulunamadı.\n"
            "Önce prepare_data.py çalıştırılmalıdır."
        )

    print("\nVeri okunuyor...")

    df = pd.read_csv(
        PROCESSED_REVIEWS_PATH
    )

    # -----------------------------------------------------
    # GEREKLİ SÜTUNLAR
    # -----------------------------------------------------

    required_columns = [
        "review",
        "steam_sentiment"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Eksik sütun: {column}"
            )

    df = df[
        [
            "review",
            "steam_sentiment"
        ]
    ].copy()

    df = df.dropna()

    # Çok kısa yorumları kaldır
    df = df[
        df["review"]
        .astype(str)
        .str.len()
        >= 10
    ]

    # -----------------------------------------------------
    # LABEL
    # -----------------------------------------------------

    df["label"] = (
        df["steam_sentiment"]
        .map(LABEL2ID)
    )

    df = df.dropna(
        subset=["label"]
    )

    df["label"] = (
        df["label"]
        .astype(int)
    )

    print(
        f"\nToplam kullanılacak yorum: {len(df)}"
    )

    print("\nSınıf dağılımı:")

    print(
        df["steam_sentiment"]
        .value_counts()
    )

    print("\nSınıf yüzdeleri:")

    print(
        (
            df["steam_sentiment"]
            .value_counts(normalize=True)
            * 100
        ).round(2)
    )

    # -----------------------------------------------------
    # TRAIN / TEST
    # -----------------------------------------------------

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["label"]
    )

    print("\n" + "=" * 65)

    print(
        f"Eğitim verisi : {len(train_df)}"
    )

    print(
        f"Test verisi    : {len(test_df)}"
    )

    print("=" * 65)

    print("\nEğitim sınıf dağılımı:")

    print(
        train_df["steam_sentiment"]
        .value_counts()
    )

    print("\nTest sınıf dağılımı:")

    print(
        test_df["steam_sentiment"]
        .value_counts()
    )

    # -----------------------------------------------------
    # CLASS WEIGHTS
    # -----------------------------------------------------

    classes = np.array(
        [0, 1]
    )

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["label"]
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    )

    print("\nClass Weight değerleri:")

    print(
        f"Negative weight: "
        f"{class_weights[0].item():.4f}"
    )

    print(
        f"Positive weight: "
        f"{class_weights[1].item():.4f}"
    )

    # -----------------------------------------------------
    # TOKENIZER
    # -----------------------------------------------------

    print("\nTokenizer yükleniyor...")

    tokenizer = (
        AutoTokenizer
        .from_pretrained(
            BASE_MODEL
        )
    )

    # -----------------------------------------------------
    # DATASET
    # -----------------------------------------------------

    train_dataset = Dataset.from_pandas(
        train_df[
            [
                "review",
                "label"
            ]
        ].reset_index(drop=True)
    )

    test_dataset = Dataset.from_pandas(
        test_df[
            [
                "review",
                "label"
            ]
        ].reset_index(drop=True)
    )

    # -----------------------------------------------------
    # TOKENIZATION
    # -----------------------------------------------------

    def tokenize(batch):

        return tokenizer(
            batch["review"],
            truncation=True,
            max_length=256
        )

    print("\nYorumlar tokenize ediliyor...")

    train_dataset = train_dataset.map(
        tokenize,
        batched=True
    )

    test_dataset = test_dataset.map(
        tokenize,
        batched=True
    )

    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------

    print("\nDistilBERT modeli yükleniyor...")

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            BASE_MODEL,
            num_labels=2,
            id2label=ID2LABEL,
            label2id=LABEL2ID
        )
    )

    # -----------------------------------------------------
    # GPU KONTROLÜ
    # -----------------------------------------------------

    if torch.cuda.is_available():

        print(
            "\nGPU bulundu:"
        )

        print(
            torch.cuda.get_device_name(0)
        )

        batch_size = 16

    else:

        print(
            "\nGPU bulunamadı."
        )

        print(
            "Eğitim CPU üzerinden yapılacak."
        )

        batch_size = 8

    # -----------------------------------------------------
    # OUTPUT KLASÖRLERİ
    # -----------------------------------------------------

    checkpoints_dir = (
        PROJECT_ROOT
        / "models"
        / "sentiment_checkpoints"
    )

    checkpoints_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------
    # TRAINING ARGUMENTS
    # -----------------------------------------------------

    training_args = TrainingArguments(

        output_dir=str(
            checkpoints_dir
        ),

        learning_rate=2e-5,

        per_device_train_batch_size=(
            batch_size
        ),

        per_device_eval_batch_size=(
            batch_size
        ),

        num_train_epochs=3,

        weight_decay=0.01,

        eval_strategy="epoch",

        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model=(
            "macro_f1"
        ),

        greater_is_better=True,

        save_total_limit=2,

        logging_steps=50,

        report_to="none",

        seed=42,

        dataloader_num_workers=0,

        fp16=(
            torch.cuda.is_available()
        ),
    )

    # -----------------------------------------------------
    # DATA COLLATOR
    # -----------------------------------------------------

    data_collator = (
        DataCollatorWithPadding(
            tokenizer=tokenizer
        )
    )

    # -----------------------------------------------------
    # TRAINER
    # -----------------------------------------------------

    trainer = WeightedTrainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=test_dataset,

        tokenizer=tokenizer,

        data_collator=data_collator,

        compute_metrics=compute_metrics,

        class_weights=class_weights
    )

    # -----------------------------------------------------
    # EĞİTİM
    # -----------------------------------------------------

    print("\n" + "=" * 65)

    print(
        "MODEL EĞİTİMİ BAŞLIYOR"
    )

    print("=" * 65 + "\n")

    trainer.train()

    # -----------------------------------------------------
    # TEST
    # -----------------------------------------------------

    print("\n" + "=" * 65)

    print(
        "MODEL TEST EDİLİYOR"
    )

    print("=" * 65)

    evaluation_results = (
        trainer.evaluate()
    )

    print("\nTEST SONUÇLARI\n")

    important_metrics = [

        "eval_accuracy",

        "eval_macro_precision",
        "eval_macro_recall",
        "eval_macro_f1",

        "eval_negative_precision",
        "eval_negative_recall",
        "eval_negative_f1",

        "eval_positive_precision",
        "eval_positive_recall",
        "eval_positive_f1",
    ]

    for metric in important_metrics:

        if metric in evaluation_results:

            print(
                f"{metric}: "
                f"{evaluation_results[metric]:.4f}"
            )

    # -----------------------------------------------------
    # TEST PREDICTIONS
    # -----------------------------------------------------

    prediction_output = (
        trainer.predict(
            test_dataset
        )
    )

    logits = (
        prediction_output.predictions
    )

    predictions = np.argmax(
        logits,
        axis=-1
    )

    actual_labels = (
        test_df["label"]
        .to_numpy()
    )

    # -----------------------------------------------------
    # CONFUSION MATRIX
    # -----------------------------------------------------

    cm = confusion_matrix(
        actual_labels,
        predictions,
        labels=[0, 1]
    )

    print("\nCONFUSION MATRIX")
    print("------------------------------")

    print(
        pd.DataFrame(
            cm,
            index=[
                "Gerçek Negative",
                "Gerçek Positive"
            ],
            columns=[
                "Tahmin Negative",
                "Tahmin Positive"
            ]
        )
    )

    # -----------------------------------------------------
    # CLASSIFICATION REPORT
    # -----------------------------------------------------

    print("\nCLASSIFICATION REPORT")
    print("------------------------------")

    report_text = classification_report(

        actual_labels,

        predictions,

        target_names=[
            "Negative",
            "Positive"
        ],

        zero_division=0
    )

    print(report_text)

    # -----------------------------------------------------
    # RAPORLARI DOSYAYA KAYDET
    # -----------------------------------------------------

    cm_df = pd.DataFrame(

        cm,

        index=[
            "Actual Negative",
            "Actual Positive"
        ],

        columns=[
            "Predicted Negative",
            "Predicted Positive"
        ]
    )

    cm_path = (
        REPORTS_DIR
        / "sentiment_confusion_matrix.csv"
    )

    cm_df.to_csv(
        cm_path,
        encoding="utf-8-sig"
    )

    report_dict = classification_report(

        actual_labels,

        predictions,

        target_names=[
            "Negative",
            "Positive"
        ],

        output_dict=True,

        zero_division=0
    )

    report_df = (
        pd.DataFrame(report_dict)
        .transpose()
    )

    report_path = (
        REPORTS_DIR
        / "sentiment_classification_report.csv"
    )

    report_df.to_csv(
        report_path,
        encoding="utf-8-sig"
    )

    # -----------------------------------------------------
    # TEST TAHMİNLERİNİ KAYDET
    # -----------------------------------------------------

    probabilities = torch.softmax(
        torch.tensor(logits),
        dim=1
    ).numpy()

    prediction_df = (
        test_df.reset_index(drop=True)
        .copy()
    )

    prediction_df[
        "predicted_label"
    ] = predictions

    prediction_df[
        "predicted_sentiment"
    ] = [
        ID2LABEL[x]
        for x in predictions
    ]

    prediction_df[
        "negative_probability"
    ] = probabilities[:, 0]

    prediction_df[
        "positive_probability"
    ] = probabilities[:, 1]

    predictions_path = (
        REPORTS_DIR
        / "sentiment_test_predictions.csv"
    )

    prediction_df.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig"
    )

    # -----------------------------------------------------
    # MODELİ KAYDET
    # -----------------------------------------------------

    SENTIMENT_MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    trainer.save_model(
        SENTIMENT_MODEL_DIR
    )

    tokenizer.save_pretrained(
        SENTIMENT_MODEL_DIR
    )

    # -----------------------------------------------------
    # METRİK JSON
    # -----------------------------------------------------

    metrics_to_save = {}

    for key, value in (
        evaluation_results.items()
    ):

        if isinstance(
            value,
            (int, float, np.floating)
        ):

            metrics_to_save[key] = float(
                value
            )

    metrics_path = (
        REPORTS_DIR
        / "sentiment_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics_to_save,
            file,
            indent=4,
            ensure_ascii=False
        )

    # -----------------------------------------------------
    # TAMAMLANDI
    # -----------------------------------------------------

    print("\n" + "=" * 65)

    print(
        "EĞİTİM TAMAMLANDI"
    )

    print("=" * 65)

    print(
        f"\nModel:\n{SENTIMENT_MODEL_DIR}"
    )

    print(
        f"\nConfusion Matrix:\n{cm_path}"
    )

    print(
        f"\nClassification Report:\n{report_path}"
    )

    print(
        f"\nTest Tahminleri:\n{predictions_path}"
    )

    print(
        f"\nMetrikler:\n{metrics_path}"
    )


if __name__ == "__main__":
    main()
