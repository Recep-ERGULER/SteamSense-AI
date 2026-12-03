# ==========================================================================
# manual_review.py — Gemma etiket önerilerinin elle onayı
# --------------------------------------------------------------------------
# --export ile önerileri listeler, --apply ile kararları
# data/<oyun>/manual_label_review.csv dosyasına yazar.
# ==========================================================================

"""
Gemma'nın değiştirmek istediği etiketlerin elle kontrolü.

Gemma (gemma3:4b) etiket-metin çelişkilerinde yüksek oranda yanlış alarm
verdi (NMS'de 135 öneriden 18'i doğruydu). Bu yüzden Gemma yalnızca aday
bulur; etiket ancak elle onaylanırsa değişir (config.REQUIRE_MANUAL_CONFIRMATION).

Kullanım:
    # 1) İncelenecek listeyi yaz (logs/_inceleme_<oyun>.txt; Git dışı)
    python scripts/veri/manual_review.py --game cs2 --export

    # 2) Kararları kaydet: kararlar dosyası, her satır "review_id,etiket"
    #    etiket: Positive / Negative / Unclear; listede olmayan adaylar
    #    için Steam etiketi korunur (reddedildi).
    python scripts/veri/manual_review.py --game cs2 --apply kararlar.csv --reviewer claude

Sonuç: data/<oyun>/manual_label_review.csv (review_id, text_hash, steam_sentiment,
gemma_verdict, manual_final, reviewer, reviewed_at). Ardından
`python scripts/veri/prepare_data.py --game <oyun> --gemma cache` son etiketleri yazar.
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config import GAMES, get_game  # noqa: E402
from src import label_correction as lc  # noqa: E402


def candidates(game):
    frames = [pd.read_csv(game["processed_path"], dtype={"review_id": str})]
    if game["excluded_path"].exists():
        frames.append(pd.read_csv(game["excluded_path"], dtype={"review_id": str}))
    df = pd.concat(frames, ignore_index=True)
    verdict = df["gemma_verdict"].fillna("")
    mask = verdict.ne("") & verdict.ne(df["steam_sentiment"])
    return df.loc[mask].sort_values("review_id")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", required=True, choices=sorted(GAMES))
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--apply", default=None)
    parser.add_argument("--reviewer", default="claude")
    args = parser.parse_args()
    game = get_game(args.game)
    cand = candidates(game)

    if args.export:
        out = PROJECT_ROOT / "logs" / f"_inceleme_{args.game}.txt"
        out.parent.mkdir(exist_ok=True)
        with open(out, "w", encoding="utf-8") as handle:
            for row in cand.itertuples():
                text = " ".join(str(row.review).split())[:420]
                handle.write(f"{row.review_id}|{row.steam_sentiment[:3]}|{row.gemma_verdict[:3]}|{text}\n")
        print(f"{len(cand)} aday -> {out}")

    if args.apply:
        decisions = pd.read_csv(args.apply, header=None, names=["review_id", "label"],
                                dtype=str, comment="#")
        decisions["review_id"] = decisions["review_id"].str.strip()
        decisions["label"] = decisions["label"].str.strip()
        bad = set(decisions["label"]) - set(lc.GEMMA_LABELS)
        if bad:
            raise SystemExit(f"Geçersiz etiket: {bad}")
        chosen = dict(zip(decisions["review_id"], decisions["label"]))
        unknown = set(chosen) - set(cand["review_id"])
        if unknown:
            raise SystemExit(f"Aday listesinde olmayan review_id: {sorted(unknown)[:5]}")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = []
        for row in cand.itertuples():
            rows.append({
                "review_id": row.review_id,
                "text_hash": lc.text_hash(row.review),
                "steam_sentiment": row.steam_sentiment,
                "gemma_verdict": row.gemma_verdict,
                # Listede yoksa Gemma'nın önerisi reddedildi: Steam etiketi kalır.
                "manual_final": chosen.get(row.review_id, row.steam_sentiment),
                "reviewer": args.reviewer,
                "reviewed_at": now,
            })
        out = pd.DataFrame(rows)
        path = game["manual_review_path"]
        out.to_csv(path, index=False, encoding="utf-8")
        confirmed = (out["manual_final"] != out["steam_sentiment"]).sum()
        print(f"{len(out)} aday incelendi; {confirmed} etiket değişikliği onaylandı -> {path}")


if __name__ == "__main__":
    main()
