# ==========================================================================
# train_intent.py — Asistanın intent modelini eğit
# --------------------------------------------------------------------------
# data/intent_training.csv ile çok dilli DistilBERT eğitir;
# çıktı models/intent_multilingual_bert ve reports/intent_modeli/.
# ==========================================================================


import argparse # Komut satırı seçenekleri (--data, --output-dir, --report-suffix).
import tempfile # Trainer'ın geçici çıktı klasörü için.
import sys # Python yorumlayıcısı ve sistemle ilgili işlemleri yönetir.
import json # JSON formatındaki verileri okumak, yazmak ve işlemek için kullanılır.
from pathlib import Path # Dosya ve klasör yollarını yönetmek için kullanılır.
import numpy as np # Sayısal hesaplamalar ve çok boyutlu diziler üzerinde işlemler yapar.
import pandas as pd # CSV dosyalarını okumak ve tablo şeklindeki verileri işlemek için kullanılır.
import torch # Derin öğrenme modellerini oluşturmak, eğitmek ve çalıştırmak için kullanılır.
from datasets import Dataset # Verileri Hugging Face modellerinin kullanabileceği veri seti formatına dönüştürür.

# Makine öğrenmesi modelinin tahmin başarısını değerlendirmek için kullanılan metrikler.
from sklearn.metrics import (
    accuracy_score,          # Modelin doğru tahmin oranını hesaplar.
    f1_score,                # Precision ve Recall değerlerinin harmonik ortalamasını hesaplar.
    confusion_matrix,        # Doğru ve yanlış sınıflandırmaları matris halinde gösterir.
    classification_report,   # Precision, Recall, F1-score ve Support değerlerini raporlar.
)

# Veri setini eğitim ve test kümelerine ayırmak için kullanılır.
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

# Hugging Face Transformers kütüphanesinden model eğitimi için gerekli bileşenler.
from transformers import (
    AutoModelForSequenceClassification,  # Metin sınıflandırması için önceden eğitilmiş modeli yükler.
    AutoTokenizer,                       # Metinleri modelin anlayabileceği tokenlara dönüştürür.
    DataCollatorWithPadding,             # Aynı batch içindeki metinlerin uzunluklarını padding ile eşitler.
    Trainer,                             # Modelin eğitim ve değerlendirme süreçlerini yönetir.
    TrainingArguments,                   # Epoch, batch size ve learning rate gibi eğitim ayarlarını tanımlar.
)



# ==========================================================
# PROJE YOLLARI
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DATA_DIR,
    INTENT_MODEL_DIR,
    INTENT_REPORTS_DIR,
)


# Türkçe soruları anlayabilmesi için çok dilli DistilBERT
BASE_MODEL = "distilbert-base-multilingual-cased"

# ==========================================================
# METRİKLER
# ==========================================================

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

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


# ==========================================================
# ANA PROGRAM
# ==========================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Chatbot intent modelini eğitir.")
    parser.add_argument(
        "--data", type=Path, default=DATA_DIR / "intent_training.csv",
        help="Eğitim CSV'si (text,intent[,group]).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=INTENT_MODEL_DIR,
        help="Modelin kaydedileceği klasör.",
    )
    parser.add_argument(
        "--report-suffix", default="",
        help="Rapor dosya adlarına eklenecek ek, örn. _v2.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Dolu bir model klasörünün üzerine yazmaya izin ver.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir
    suffix = args.report_suffix

    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(
            f"{output_dir} zaten dolu. Eski modeli korumak için yeni bir klasör "
            "verin (--output-dir) ya da bilerek --overwrite kullanın."
        )

    print("=" * 65)
    print("SteamSense AI - Chatbot Intent Model Eğitimi")
    print("=" * 65)

    dataset_path = args.data

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"{dataset_path} bulunamadı.\n"
            "Eğitim verisi olarak data/intent_training.csv kullanılır."
        )

    # ======================================================
    # VERİYİ OKU
    # ======================================================

    df = pd.read_csv(
        dataset_path
    )

    df = df.dropna(
        subset=[
            "text",
            "intent"
        ]
    )

    df["text"] = (
        df["text"]
        .astype(str)
        .str.strip()
    )

    print(
        f"\nToplam soru: {len(df)}"
    )

    print(
        "\nIntent dağılımı:"
    )

    print(
        df["intent"]
        .value_counts()
        .sort_index()
    )

    # ======================================================
    # LABEL MAPPING
    # ======================================================

    labels = sorted(
        df["intent"].unique()
    )

    label2id = {
        label: index
        for index, label in enumerate(labels)
    }

    id2label = {
        index: label
        for label, index in label2id.items()
    }

    df["label"] = (
        df["intent"]
        .map(label2id)
    )

    print(
        "\nIntent ID eşleştirmesi:"
    )

    for label, idx in label2id.items():
        print(
            f"{idx} -> {label}"
        )

    # ======================================================
    # TRAIN / TEST
    # ======================================================

    if "group" in df.columns:
        # Aynı temel sorudan türeyen yazım varyantları (group) aynı tarafta
        # kalır; test seti eğitimdeki cümlelerin kopyalarıyla şişirilmez.
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42
        )
        train_idx, test_idx = next(
            splitter.split(df, df["label"], groups=df["group"])
        )
        train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    else:
        train_df, test_df = train_test_split(
            df,
            test_size=0.20,
            random_state=42,
            stratify=df["label"]
        )

    print(
        "\n" + "=" * 65
    )

    print(
        f"Eğitim sorusu : {len(train_df)}"
    )

    print(
        f"Test sorusu   : {len(test_df)}"
    )

    print(
        "=" * 65
    )

    # ======================================================
    # TOKENIZER
    # ======================================================

    print(
        "\nMultilingual DistilBERT tokenizer yükleniyor..."
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL
    )

    # ======================================================
    # DATASET
    # ======================================================

    train_dataset = Dataset.from_pandas(
        train_df[
            [
                "text",
                "label"
            ]
        ].reset_index(drop=True)
    )

    test_dataset = Dataset.from_pandas(
        test_df[
            [
                "text",
                "label"
            ]
        ].reset_index(drop=True)
    )

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=128
        )

    print(
        "\nSorular tokenize ediliyor..."
    )

    train_dataset = train_dataset.map(
        tokenize,
        batched=True
    )

    test_dataset = test_dataset.map(
        tokenize,
        batched=True
    )

    # ======================================================
    # MODEL
    # ======================================================

    print(
        "\nMultilingual DistilBERT modeli yükleniyor..."
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            BASE_MODEL,
            num_labels=len(labels),
            id2label=id2label,
            label2id=label2id
        )
    )

    # ======================================================
    # GPU / CPU
    # ======================================================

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
            "Intent modeli CPU üzerinden eğitilecek."
        )

        batch_size = 8

    # ======================================================
    # KLASÖRLER
    # ======================================================

    # TrainingArguments output_dir istiyor.
    # Fakat save_strategy="no" olduğu için burada
    # büyük ara checkpointler oluşturulmayacak.
    # Proje içinde boş "intent_training_temp" klasörü bırakmamak için
    # sistemin geçici klasörü kullanılır.
    training_output_dir = Path(
        tempfile.mkdtemp(prefix="steamsense_intent_")
    )

    INTENT_REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ======================================================
    # TRAINING SETTINGS
    # ======================================================

    training_args = TrainingArguments(

        output_dir=str(
            training_output_dir
        ),

        learning_rate=3e-5,

        per_device_train_batch_size=(
            batch_size
        ),

        per_device_eval_batch_size=(
            batch_size
        ),

        num_train_epochs=5,

        weight_decay=0.01,

        # Her epoch sonunda test verisini değerlendir.
        eval_strategy="epoch",

        # KRİTİK:
        # Eğitim sırasında checkpoint KAYDETME.
        # C diskini dolduran eski ayar buydu.
        save_strategy="no",

        # Checkpoint olmadığı için en iyi modeli
        # diskten tekrar yükleme.
        load_best_model_at_end=False,

        logging_steps=10,

        report_to="none",

        seed=42,

        dataloader_num_workers=0,

        fp16=torch.cuda.is_available(),
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    # ======================================================
    # TRAINER
    # ======================================================

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,

        # Mevcut transformers sürümümüzde çalışır.
        tokenizer=tokenizer,

        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # ======================================================
    # EĞİTİM
    # ======================================================

    print(
        "\n" + "=" * 65
    )

    print(
        "CHATBOT INTENT MODELİ EĞİTİLİYOR"
    )

    print(
        "=" * 65 + "\n"
    )

    trainer.train()

    # ======================================================
    # TEST
    # ======================================================

    print(
        "\n" + "=" * 65
    )

    print(
        "INTENT MODELİ TEST EDİLİYOR"
    )

    print(
        "=" * 65
    )

    evaluation_results = (
        trainer.evaluate()
    )

    print(
        "\nTEST SONUÇLARI\n"
    )

    for metric in [
        "eval_accuracy",
        "eval_macro_f1",
        "eval_weighted_f1"
    ]:

        if metric in evaluation_results:

            print(
                f"{metric}: "
                f"{evaluation_results[metric]:.4f}"
            )

    # ======================================================
    # TEST TAHMİNLERİ
    # ======================================================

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

    # ======================================================
    # CLASSIFICATION REPORT
    # ======================================================

    print(
        "\nCLASSIFICATION REPORT"
    )

    print(
        "-" * 65
    )

    report_text = classification_report(
        actual_labels,
        predictions,

        labels=list(
            range(len(labels))
        ),

        target_names=[
            id2label[i]
            for i in range(len(labels))
        ],

        zero_division=0
    )

    print(
        report_text
    )

    # ======================================================
    # CONFUSION MATRIX
    # ======================================================

    cm = confusion_matrix(
        actual_labels,
        predictions,

        labels=list(
            range(len(labels))
        )
    )

    cm_df = pd.DataFrame(
        cm,

        index=[
            f"Gerçek {id2label[i]}"
            for i in range(len(labels))
        ],

        columns=[
            f"Tahmin {id2label[i]}"
            for i in range(len(labels))
        ]
    )

    print(
        "\nCONFUSION MATRIX"
    )

    print(
        "-" * 65
    )

    print(
        cm_df
    )

    # ======================================================
    # FİNAL MODELİ KAYDET
    # ======================================================

    # Buraya sadece eğitim tamamlandıktan sonra
    # final model kaydedilecek.
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "\nFinal intent modeli kaydediliyor..."
    )

    trainer.save_model(
        output_dir
    )

    tokenizer.save_pretrained(
        output_dir
    )

    # ======================================================
    # RAPORLARI KAYDET
    # ======================================================

    cm_path = (
        INTENT_REPORTS_DIR
        / f"intent_confusion_matrix{suffix}.csv"
    )

    cm_df.to_csv(
        cm_path,
        encoding="utf-8-sig"
    )

    report_dict = classification_report(
        actual_labels,
        predictions,

        labels=list(
            range(len(labels))
        ),

        target_names=[
            id2label[i]
            for i in range(len(labels))
        ],

        output_dict=True,
        zero_division=0
    )

    report_df = (
        pd.DataFrame(
            report_dict
        )
        .transpose()
    )

    report_path = (
        INTENT_REPORTS_DIR
        / f"intent_classification_report{suffix}.csv"
    )

    report_df.to_csv(
        report_path,
        encoding="utf-8-sig"
    )

    # ======================================================
    # TEST TAHMİNLERİNİ KAYDET
    # ======================================================

    prediction_df = (
        test_df
        .reset_index(drop=True)
        .copy()
    )

    prediction_df[
        "predicted_label"
    ] = predictions

    prediction_df[
        "predicted_intent"
    ] = [
        id2label[x]
        for x in predictions
    ]

    prediction_path = (
        INTENT_REPORTS_DIR
        / f"intent_test_predictions{suffix}.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ======================================================
    # METRİKLERİ JSON OLARAK KAYDET
    # ======================================================

    metrics_to_save = {}

    for key, value in evaluation_results.items():

        if isinstance(
            value,
            (int, float, np.floating)
        ):

            metrics_to_save[key] = float(
                value
            )

    metrics_path = (
        INTENT_REPORTS_DIR
        / f"intent_metrics{suffix}.json"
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

    # ======================================================
    # TAMAMLANDI
    # ======================================================

    print(
        "\n" + "=" * 65
    )

    print(
        "CHATBOT INTENT MODELİ HAZIR"
    )

    print(
        "=" * 65
    )

    print(
        f"\nModel:\n{output_dir}"
    )

    print(
        f"\nClassification Report:\n{report_path}"
    )

    print(
        f"\nConfusion Matrix:\n{cm_path}"
    )

    print(
        f"\nTest Tahminleri:\n{prediction_path}"
    )

    print(
        f"\nMetrikler:\n{metrics_path}"
    )


if __name__ == "__main__":
    main()