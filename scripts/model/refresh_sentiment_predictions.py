# ==========================================================================
# refresh_sentiment_predictions.py — Duygu tahminlerini yenile
# --------------------------------------------------------------------------
# Model değişince işlenmiş verideki predicted_sentiment sütununu baştan hazırlık
# yapmadan günceller.
# ==========================================================================

"""
Duygu modelinin tahminlerini (predicted_sentiment, sentiment_confidence)
işlenmiş verilerde yeniler; konu ve etiket adımlarını yeniden çalıştırmaz.

Model değişince (config.SENTIMENT_MODEL_DIR) prepare_data.py'yi baştan
çalıştırmak yerine bu betik yeterlidir.

Kullanım:
    python scripts/model/refresh_sentiment_predictions.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import GAMES, SENTIMENT_MODEL_DIR  # noqa: E402
from src.sentiment_model import add_sentiment_predictions  # noqa: E402


def main():
    print(f"Model: {SENTIMENT_MODEL_DIR}")
    for info in GAMES.values():
        # Analiz dışı yorumlar da güncellenir: ileride analize geri alınırlarsa
        # tahminleri yeni modelle tutarlı olur.
        for path in (info["processed_path"], info["excluded_path"]):
            if not path.exists():
                continue
            df = pd.read_csv(path, low_memory=False)
            if df.empty:
                continue
            df = add_sentiment_predictions(df, SENTIMENT_MODEL_DIR)
            df.to_csv(path, index=False, encoding="utf-8-sig")
            print(f"{info['name']}: {path.name} ({len(df)} satır)")


if __name__ == "__main__":
    main()
