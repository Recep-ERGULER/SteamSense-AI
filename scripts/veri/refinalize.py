# ==========================================================================
# refinalize.py — Son etiketleri modelsiz yeniden yaz
# --------------------------------------------------------------------------
# Etiket kontrolü kararları değişince processed/excluded dosyalarını
# modelleri çalıştırmadan günceller. Örnek: python scripts/veri/refinalize.py --all
# ==========================================================================

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import GAMES, get_game  # noqa: E402
from src import label_correction as lc  # noqa: E402
from src.preprocess import assign_playtime_segments  # noqa: E402


def refinalize(key):
    game = get_game(key)

    # Analiz kümesi ile analiz dışı yorumları tekrar tek tabloda birleştir.
    frames = [pd.read_csv(game["processed_path"])]
    if game["excluded_path"].exists():
        frames.append(pd.read_csv(game["excluded_path"]))
    df = pd.concat(frames, ignore_index=True)

    # Aynı yorum iki dosyada birden olamaz (önce analiz kümesindeki kopya kalır).
    df = df.drop_duplicates(subset=["review_id"], keep="first").reset_index(drop=True)
    df["conflict_reason"] = df["conflict_reason"].fillna("")
    df = lc.finalize_labels(df, review=lc.load_label_review(game["label_review_path"]))

    # Analiz dışı ayrımı yenile; oyuncu grupları analiz kümesinde yeniden hesaplanır.
    lc.add_exclusion_reason(df)
    kept, excluded = lc.split_analysis_set(df)
    kept = kept.sort_values("review_date").reset_index(drop=True)
    kept["player_segment"] = assign_playtime_segments(kept["playtime_hours"])

    kept.to_csv(game["processed_path"], index=False, encoding="utf-8-sig")
    excluded.to_csv(game["excluded_path"], index=False, encoding="utf-8-sig")
    print(game["name"], lc.summary_json(lc.correction_summary(df)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", choices=sorted(GAMES))
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    for key in (GAMES if args.all else [args.game]):
        refinalize(key)


if __name__ == "__main__":
    main()
