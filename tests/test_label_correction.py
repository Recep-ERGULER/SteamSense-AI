# ==========================================================================
# test_label_correction.py — Test: etiket kontrolü ve analiz dışı ayrımı
# ==========================================================================

"""Etiket kontrolü ve analiz kümesi ayrımı testleri."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import config
from src import label_correction as lc


def frame(rows):
    df = pd.DataFrame(rows)
    for column, default in (("text_sentiment", ""), ("text_confidence", 0.0)):
        if column not in df.columns:
            df[column] = default
    df["review_id"] = [str(i) for i in range(len(df))]
    return df


class StrongPhraseTests(unittest.TestCase):
    def test_negative_phrases(self):
        for text in ("I hate this game", "Worst game ever", "Don't buy it",
                     "uninstalled after an hour", "refunded", "total waste of money",
                     "I cannot recommend this"):
            with self.subTest(text=text):
                self.assertTrue(lc.strong_phrase(text, "neg"))

    def test_positive_phrases(self):
        for text in ("I love this game", "a masterpiece", "highly recommend", "10/10",
                     "great game", "worth every penny"):
            with self.subTest(text=text):
                self.assertTrue(lc.strong_phrase(text, "pos"))

    def test_word_boundaries(self):
        self.assertEqual(lc.strong_phrase("I hated the old menu, the new one is fine", "neg"), "")
        self.assertEqual(lc.strong_phrase("the refundable edition", "neg"), "")


class ShortReviewTests(unittest.TestCase):
    def test_clear_short_reviews(self):
        self.assertEqual(lc.short_review_lexicon_label("good game"), "Positive")
        self.assertEqual(lc.short_review_lexicon_label("Great game!"), "Positive")
        self.assertEqual(lc.short_review_lexicon_label("trash"), "Negative")
        self.assertEqual(lc.short_review_lexicon_label("9/10"), "Positive")
        self.assertEqual(lc.short_review_lexicon_label("2/10"), "Negative")

    def test_slang_and_phrases(self):
        self.assertEqual(lc.short_review_lexicon_label("yes"), "Positive")
        self.assertEqual(lc.short_review_lexicon_label("W game"), "Positive")
        self.assertEqual(lc.short_review_lexicon_label("goood"), "Positive")
        self.assertEqual(lc.short_review_lexicon_label("for liberty"), "Positive")
        self.assertEqual(lc.short_review_lexicon_label("not bad"), "Positive")
        self.assertEqual(lc.short_review_lexicon_label("not good"), "Negative")

    def test_unclear_short_reviews(self):
        for text in ("bruh", "space", "never again", "good bad"):
            with self.subTest(text=text):
                self.assertEqual(lc.short_review_lexicon_label(text), "")


class ConflictReasonTests(unittest.TestCase):
    def reason(self, review, steam, text_label="", conf=0.0):
        return lc.conflict_reason({
            "review": review, "steam_sentiment": steam,
            "text_sentiment": text_label, "text_confidence": conf,
        })

    def test_hate_with_positive_label_is_checked(self):
        self.assertIn("olumsuz_ifade", self.reason("I hate this game, 10/10", "Positive"))

    def test_confident_model_disagreement_is_checked(self):
        self.assertEqual(
            self.reason("This update ruined everything for me", "Positive", "Negative", 0.99),
            "model_celiski",
        )

    def test_weak_model_disagreement_is_not_checked(self):
        self.assertEqual(
            self.reason("This update changed a lot of things", "Positive", "Negative", 0.7), ""
        )

    def test_agreeing_long_review_is_not_checked(self):
        self.assertEqual(
            self.reason("The planets look amazing now", "Positive", "Positive", 0.99), ""
        )

    def test_short_reviews(self):
        self.assertEqual(self.reason("good game", "Positive"), "")
        self.assertEqual(self.reason("good game", "Negative"), "kisa_celiski")
        self.assertEqual(self.reason("bruh", "Positive"), "kisa_belirsiz")
        # 3 harften kısa: kurala göre analiz dışı, şüpheli sayılmaz.
        self.assertEqual(self.reason("gg", "Positive"), "")


class PipelineTests(unittest.TestCase):
    def build(self):
        df = frame([
            {"review": "I hate this game. 10/10 can't stop playing", "steam_sentiment": "Positive"},
            {"review": "Best game ever, if you like crashing", "steam_sentiment": "Positive",
             "text_sentiment": "Negative", "text_confidence": 0.99},
            {"review": "good game", "steam_sentiment": "Positive"},
            {"review": "bruh", "steam_sentiment": "Positive"},
            {"review": "gg", "steam_sentiment": "Positive"},
            {"review": "Fun but grindy, combat is great, servers bad", "steam_sentiment": "Negative",
             "text_sentiment": "Positive", "text_confidence": 0.97},
            {"review": "The planets look amazing now", "steam_sentiment": "Positive",
             "text_sentiment": "Positive", "text_confidence": 0.99},
        ])
        df["conflict_reason"] = [lc.conflict_reason(r) for r in df.to_dict("records")]
        return df

    def test_full_flow(self):
        df = self.build()
        # yapay zekânın kararı: yalnızca 1. yorum metinle açıkça çelişiyor.
        review = {(df.loc[1, "review_id"], lc.text_hash(df.loc[1, "review"])): "Negative"}
        df = lc.add_exclusion_reason(lc.finalize_labels(df, review=review))

        # Orijinal Steam etiketi değişmez.
        self.assertEqual(df["steam_sentiment"].tolist()[:3], ["Positive"] * 3)
        self.assertEqual(df.loc[0, "final_sentiment"], "Positive")
        self.assertEqual(df.loc[0, "label_source"], "steam")
        self.assertEqual(df.loc[1, "final_sentiment"], "Negative")
        self.assertEqual(df.loc[1, "label_source"], "yz_duzeltme")
        self.assertEqual(df.loc[1, "label_check"], "yz")
        self.assertEqual(df.loc[2, "final_sentiment"], "Positive")  # "good game" kalır
        self.assertEqual(df.loc[3, "final_sentiment"], "Unclear")
        self.assertEqual(df.loc[3, "label_source"], "belirsiz")
        self.assertEqual(df.loc[5, "final_sentiment"], "Negative")  # karar yok: Steam korunur
        self.assertEqual(df.loc[5, "label_source"], "steam")

        self.assertEqual(df.loc[2, "exclude_reason"], "")
        self.assertEqual(df.loc[3, "exclude_reason"], "belirsiz_duygu")
        self.assertEqual(df.loc[4, "exclude_reason"], "az_harf")

        kept, excluded = lc.split_analysis_set(df)
        self.assertEqual(len(kept) + len(excluded), len(df))
        self.assertEqual(sorted(excluded["exclude_reason"]), ["az_harf", "belirsiz_duygu"])
        self.assertFalse(kept["final_sentiment"].eq("Unclear").any())

        summary = lc.correction_summary(df)
        self.assertEqual(summary["pos_to_neg"], 1)
        self.assertEqual(summary["neg_to_pos"], 0)
        self.assertEqual(summary["yz_reviewed"], 1)
        self.assertEqual(summary["excluded_by_reason"], {"az_harf": 1, "belirsiz_duygu": 1})


class ConfigTests(unittest.TestCase):
    def test_window_is_thirty_days_for_every_game(self):
        import datetime as dt
        for key, info in config.GAMES.items():
            with self.subTest(game=key):
                self.assertEqual(info["window_days"], 30)
                start, end = config.window_dates(key)
                update = dt.date.fromisoformat(info["update_date"])
                self.assertEqual((update - dt.date.fromisoformat(start)).days, 30)
                self.assertEqual((dt.date.fromisoformat(end) - update).days, 30)

    def test_sentiment_column(self):
        self.assertEqual(config.SENTIMENT_COLUMN, "final_sentiment")


@unittest.skipUnless(
    all(info["processed_path"].exists() for info in config.GAMES.values()),
    "Gerçek oyun verisi yok",
)
class RealDataTests(unittest.TestCase):
    def test_processed_files_have_new_columns_and_no_excluded_rows(self):
        for key, info in config.GAMES.items():
            with self.subTest(game=key):
                df = pd.read_csv(info["processed_path"], dtype={"review_id": str})
                for column in ("steam_sentiment", "final_sentiment", "label_source",
                               "text_sentiment", "label_check", "exclude_reason"):
                    self.assertIn(column, df.columns)
                self.assertTrue(df["final_sentiment"].isin(["Positive", "Negative"]).all())
                self.assertTrue(df["label_source"].isin(["steam", "yz_duzeltme"]).all())
                self.assertTrue(df["exclude_reason"].isna().all()
                                or df["exclude_reason"].fillna("").eq("").all())
                excluded = pd.read_csv(info["excluded_path"], dtype={"review_id": str})
                self.assertTrue(excluded["exclude_reason"].notna().all())
                self.assertFalse(set(df["review_id"]) & set(excluded["review_id"]))

    def test_steam_label_matches_recommended(self):
        for key, info in config.GAMES.items():
            with self.subTest(game=key):
                df = pd.read_csv(info["processed_path"])
                expected = df["recommended"].map({True: "Positive", False: "Negative"})
                self.assertTrue(df["steam_sentiment"].eq(expected).all())


class LabelReviewTests(unittest.TestCase):
    def _df(self):
        df = frame([
            {"review": "Very Realistic", "steam_sentiment": "Positive",
             "conflict_reason": "kisa_belirsiz"},
            {"review": "this game is bad", "steam_sentiment": "Positive",
             "conflict_reason": "olumsuz_ifade"},
            {"review": "potato potato salad", "steam_sentiment": "Positive",
             "conflict_reason": "model_celiski"},
        ])
        return df

    def test_review_overrides_short_rule_and_flips_label(self):
        df = self._df()
        review = {
            ("0", lc.text_hash("Very Realistic")): "Positive",
            ("1", lc.text_hash("this game is bad")): "Negative",
            ("2", lc.text_hash("potato potato salad")): "Unclear",
        }
        out = lc.add_exclusion_reason(lc.finalize_labels(df, review=review))
        self.assertEqual(list(out["final_sentiment"]), ["Positive", "Negative", "Unclear"])
        self.assertEqual(list(out["label_source"]), ["steam", "yz_duzeltme", "belirsiz"])
        self.assertEqual(out.loc[0, "exclude_reason"], "")
        self.assertEqual(out.loc[1, "exclude_reason"], "")
        self.assertNotEqual(out.loc[2, "exclude_reason"], "")

    def test_without_review_file_short_review_stays_unclear(self):
        out = lc.finalize_labels(self._df())
        self.assertEqual(out.loc[0, "final_sentiment"], "Unclear")

    def test_missing_review_file(self):
        self.assertEqual(lc.load_label_review(Path("yok/label_review.csv")), {})
        self.assertEqual(lc.language_keep_ids(Path("yok/label_review.csv")), set())

    def test_review_file_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "label_review.csv"
            pd.DataFrame([
                {"review_id": "7", "text_hash": lc.text_hash("ok"), "final_label": "Positive",
                 "english": "1"},
                {"review_id": "8", "text_hash": lc.text_hash("x"), "final_label": "Unclear",
                 "english": ""},
            ]).to_csv(path, index=False)
            self.assertEqual(lc.load_label_review(path)[("7", lc.text_hash("ok"))], "Positive")
            self.assertEqual(lc.language_keep_ids(path), {"7"})


if __name__ == "__main__":
    unittest.main()
