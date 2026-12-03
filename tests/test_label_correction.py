# ==========================================================================
# test_label_correction.py — Test: etiket kontrolü ve analiz dışı ayrımı
# ==========================================================================

"""Etiket düzeltme ve analiz kümesi ayrımı testleri (Gemma taklit edilir)."""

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
        # 3 harften kısa: zaten analiz dışı, Gemma'ya sorulmaz.
        self.assertEqual(self.reason("gg", "Positive"), "")


class GemmaParsingTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(lc.parse_gemma_answer("AGREES", "Positive"), "Positive")
        self.assertEqual(lc.parse_gemma_answer(" agrees.", "Negative"), "Negative")
        self.assertEqual(lc.parse_gemma_answer("**CONTRADICTS**", "Positive"), "Negative")
        self.assertEqual(lc.parse_gemma_answer("CONTRADICTS", "Negative"), "Positive")
        self.assertEqual(lc.parse_gemma_answer("UNCLEAR", "Positive"), "Unclear")
        self.assertEqual(lc.parse_gemma_answer("I think", "Positive"), "Unclear")
        self.assertEqual(lc.parse_gemma_answer("", "Positive"), "Unclear")

    def test_cache_key_depends_on_label_and_prompt_version(self):
        self.assertNotEqual(lc.gemma_key_hash("x", "Positive"), lc.gemma_key_hash("x", "Negative"))
        self.assertNotEqual(lc.gemma_key_hash("x", "Positive"), lc.text_hash("x"))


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

    def fake_gemma(self, review, steam_label):
        answers = {
            "I hate this game. 10/10 can't stop playing": "AGREES",
            "Best game ever, if you like crashing": "CONTRADICTS",
            "Fun but grindy, combat is great, servers bad": "AGREES",
        }
        raw = answers[review]
        return lc.parse_gemma_answer(raw, steam_label), raw

    def test_full_flow_and_cache_resume(self):
        df = self.build()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "gemma.csv"
            calls = []

            def ask(review, steam_label):
                calls.append(review)
                return self.fake_gemma(review, steam_label)

            df["gemma_verdict"] = lc.run_gemma_on_candidates(df, cache, ask=ask)
            # "bruh" (kısa, duygu kelimesi yok) Gemma'ya sorulmaz.
            self.assertEqual(len(calls), 3)
            self.assertNotIn("bruh", calls)

            # İkinci çalıştırma tamamen önbellekten gelir.
            again = lc.run_gemma_on_candidates(df, cache, ask=ask)
            self.assertEqual(len(calls), 3)
            self.assertEqual(list(again), list(df["gemma_verdict"]))

            # Yalnızca önbellek modu istek atmaz.
            only_cache = lc.run_gemma_on_candidates(
                df, cache, ask=ask, allow_requests=False)
            self.assertEqual(list(only_cache), list(df["gemma_verdict"]))

        # Elle onay şartı varken Gemma önerisi bekler; Steam etiketi kalır.
        pending = lc.finalize_labels(df.copy(), manual={}, require_manual=True)
        self.assertEqual(pending.loc[1, "final_sentiment"], "Positive")
        self.assertEqual(pending.loc[1, "manual_check"], "bekliyor")
        self.assertEqual(pending.loc[3, "final_sentiment"], "Unclear")  # kısa, duygusuz

        # Elle reddedilen öneri uygulanmaz.
        key = (df.loc[1, "review_id"], lc.text_hash(df.loc[1, "review"]))
        rejected = lc.finalize_labels(df.copy(), manual={key: "Positive"})
        self.assertEqual(rejected.loc[1, "final_sentiment"], "Positive")
        self.assertEqual(rejected.loc[1, "manual_check"], "reddedildi")
        self.assertEqual(rejected.loc[1, "label_source"], "steam")

        # Elle onaylanan öneri uygulanır.
        lc.finalize_labels(df, manual={key: "Negative"})
        self.assertEqual(df.loc[1, "manual_check"], "onaylandi")
        lc.add_exclusion_reason(df)

        # Orijinal Steam etiketi değişmez.
        self.assertEqual(df["steam_sentiment"].tolist()[:3], ["Positive"] * 3)
        self.assertEqual(df.loc[0, "final_sentiment"], "Positive")
        self.assertEqual(df.loc[0, "label_source"], "steam")
        self.assertEqual(df.loc[1, "final_sentiment"], "Negative")
        self.assertEqual(df.loc[1, "label_source"], "gemma_duzeltme")
        self.assertEqual(df.loc[2, "final_sentiment"], "Positive")  # "good game" kalır
        self.assertEqual(df.loc[3, "final_sentiment"], "Unclear")
        self.assertEqual(df.loc[3, "label_source"], "belirsiz")
        self.assertEqual(df.loc[5, "final_sentiment"], "Negative")  # AGREES: Steam korunur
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
                               "text_sentiment", "gemma_verdict", "exclude_reason"):
                    self.assertIn(column, df.columns)
                self.assertTrue(df["final_sentiment"].isin(["Positive", "Negative"]).all())
                self.assertTrue(df["label_source"].isin(["steam", "gemma_duzeltme"]).all())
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


if __name__ == "__main__":
    unittest.main()
