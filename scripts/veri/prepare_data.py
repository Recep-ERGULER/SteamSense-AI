# ==========================================================================
# prepare_data.py — 2. adım: veriyi hazırla
# --------------------------------------------------------------------------
# Temizlik, dil filtresi, konu, duygu tahmini ve etiket kontrolü yapar.
# Örnek: python scripts/veri/prepare_data.py --game cs2 --gemma cache
# Çıktı: data/<oyun>/processed_reviews.csv ve excluded_reviews.csv
# ==========================================================================


#prepare_data.py

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    GAMES,
    DEFAULT_GAME,
    SENTIMENT_MODEL_DIR,
    TEXT_SENTIMENT_MODEL_DIR,
    get_game,
    update_timestamp,
)
from src.preprocess import prepare_reviews
from src.topic_model import assign_topics
from src.sentiment_model import add_sentiment_predictions, add_text_sentiment
from src import label_correction as lc


def main():
    parser = argparse.ArgumentParser()
    # Hangi oyunun ham verisinin işleneceği (config.GAMES). Varsayılan: nms.
    parser.add_argument("--game", default=DEFAULT_GAME, choices=sorted(GAMES))
    parser.add_argument("--skip-topics", action="store_true")
    parser.add_argument("--skip-sentiment-model", action="store_true")
    # Gemma etiket kontrolü: "run" = önbellekte olmayanları Gemma'ya sor,
    # "cache" = yalnızca önbelleği kullan (Ollama gerekmez).
    parser.add_argument("--gemma", choices=["run", "cache"], default="run")
    args = parser.parse_args()

    game = get_game(args.game)
    RAW_REVIEWS_PATH = game["raw_path"]
    PROCESSED_REVIEWS_PATH = game["processed_path"]
    # Güncelleme anı: Steam duyurusunun saati varsa o (UTC), yoksa gün başı.
    UPDATE_DATE = update_timestamp(args.game)
    print(f"Oyun: {game['name']} — güncelleme: {game['update_name']} ({UPDATE_DATE})")

    if not RAW_REVIEWS_PATH.exists():
        raise FileNotFoundError(
            f"{RAW_REVIEWS_PATH} bulunamadı. "
            "Önce download_reviews.py çalıştırın."
        )

    print(f"Okunan dosya: {RAW_REVIEWS_PATH}")

    df = pd.read_csv(RAW_REVIEWS_PATH)
    print(f"Başlangıçtaki yorum sayısı: {len(df)}")

    # Boş veya yalnızca boşluk içeren yorumları çıkar.
    valid_reviews = df["review"].fillna("").str.strip().ne("")
    removed_count = int((~valid_reviews).sum())
    df = df.loc[valid_reviews].copy()

    print(f"Çıkarılan boş yorum sayısı: {removed_count}")

    df = prepare_reviews(df, UPDATE_DATE)
    print(f"Ön işleme sonrası yorum sayısı: {len(df)}")

    if not args.skip_topics:
        print("Transformer embeddingleri ile konu analizi yapılıyor...")
        df = assign_topics(df, game=game["key"])

    if (
        not args.skip_sentiment_model
        and SENTIMENT_MODEL_DIR.exists()
    ):
        print("Fine-tune edilmiş sentiment modeli uygulanıyor...")
        df = add_sentiment_predictions(
            df,
            SENTIMENT_MODEL_DIR,
        )
    else:
        print(
            "Fine-tune edilmiş sentiment modeli yok; "
            "şimdilik Steam recommended etiketi kullanılacak."
        )

    # Çoklu oyun desteği: her satır hangi oyuna ait olduğunu taşır.
    df["game"] = game["key"]

    # -------------------------------------------------
    # METNE GÖRE ETİKET KONTROLÜ (src/label_correction.py)
    # -------------------------------------------------
    print("Hazır metin duygu modeli uygulanıyor (önbellekli)...")
    df = add_text_sentiment(df, TEXT_SENTIMENT_MODEL_DIR, game["text_cache_path"])
    df["conflict_reason"] = [lc.conflict_reason(r) for r in df.to_dict("records")]
    print(f"Gemma'ya sorulacak şüpheli yorum: {int(df['conflict_reason'].ne('').sum())}")
    df["gemma_verdict"] = lc.run_gemma_on_candidates(
        df, game["gemma_cache_path"], allow_requests=(args.gemma == "run"),
    )
    if args.gemma == "run":
        lc.unload_gemma()
    from config import REQUIRE_MANUAL_CONFIRMATION
    df = lc.finalize_labels(
        df,
        manual=lc.load_manual_review(game["manual_review_path"]),
        require_manual=REQUIRE_MANUAL_CONFIRMATION,
    )
    lc.add_exclusion_reason(df)
    summary = lc.correction_summary(df)
    print(lc.summary_json(summary))

    kept, excluded = lc.split_analysis_set(df)
    # Segmentler analiz kümesinde yeniden hesaplanır (üç eşit grup).
    from src.preprocess import assign_playtime_segments
    kept["player_segment"] = assign_playtime_segments(kept["playtime_hours"])

    PROCESSED_REVIEWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(PROCESSED_REVIEWS_PATH, index=False, encoding="utf-8-sig")
    excluded.to_csv(game["excluded_path"], index=False, encoding="utf-8-sig")

    print(f"İşlenmiş veri (analiz kümesi) kaydedildi: {PROCESSED_REVIEWS_PATH}")
    print(f"Analiz dışı yorumlar: {game['excluded_path']} ({len(excluded)})")
    print(f"Satır sayısı: {len(kept)}")


if __name__ == "__main__":
    main()
