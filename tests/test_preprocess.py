# ==========================================================================
# test_preprocess.py — Test: ön işleme, temizlik ve yazım düzeltme
# ==========================================================================

import unittest

import pandas as pd

from src.preprocess import SEGMENT_LABELS, assign_playtime_segments


class PlaytimeSegmentTests(unittest.TestCase):
    def test_distinct_values_match_plain_qcut(self):
        hours = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
        expected = pd.qcut(hours, q=3, labels=SEGMENT_LABELS)
        pd.testing.assert_series_equal(assign_playtime_segments(hours), expected)

    def test_many_ties_do_not_crash(self):
        hours = pd.Series([0, 0, 0, 0, 0, 0, 0, 5, 10], dtype=float)
        segments = assign_playtime_segments(hours)

        self.assertEqual(segments.isna().sum(), 0)
        self.assertEqual(segments.value_counts().tolist(), [3, 3, 3])
        # En yüksek süre yine yüksek grupta olmalı.
        self.assertEqual(segments.iloc[-1], "Yüksek Oynama Süresi")

    def test_too_few_rows_raise_clear_error(self):
        with self.assertRaises(ValueError):
            assign_playtime_segments(pd.Series([0.0, 0.0]))


class ReviewCleaningTests(unittest.TestCase):
    def test_embedded_ascii_art_is_removed(self):
        from src.preprocess import clean_text

        art = "fix your game RESPAWN ／＞ フ | _ _ l ／` ミ＿xノ / | / ヽ ﾉ │ | | |"
        self.assertEqual(clean_text(art), "fix your game RESPAWN")
        self.assertEqual(clean_text("⣿⣿⣿ great game ⣿⣿"), "great game")

    def test_normal_punctuation_is_kept(self):
        from src.preprocess import clean_text

        for text in ("I give it a 9 / 10 - great", "A : B", "rank 1 2 3 - - fun"):
            with self.subTest(text=text):
                self.assertEqual(clean_text(text), text)

    def test_templates_are_flagged(self):
        from src.preprocess import low_information_reason

        checkbox = "---{ Graphics }--- ☐ Beautiful ☑ Good ---{ Gameplay }--- ☐ Bad ☐ Ok"
        self.assertEqual(low_information_reason(checkbox), "sablon")
        self.assertEqual(
            low_information_reason("Got a cat here. Friends passing by can touch her"),
            "sablon",
        )
        self.assertEqual(low_information_reason("good game, fun with friends"), "")

    def test_typo_correction_fixes_single_letter_mistakes_only(self):
        from src.text_utils import correct_typos

        self.assertEqual(correct_typos("oyunclar neye kızıyor"), "oyuncular neye kızıyor")
        self.assertEqual(correct_typos("sikayelerin dağılımı"), "sikayetlerin dağılımı")
        # Doğru yazılmış ekli kelimeler kısaltılmaz veya başka kelimeye dönmez.
        for text in ("Projenin amacı ne?", "Hangi oyunu inceliyoruz?",
                     "Bu asistan ne işe yarıyor?", "Elden Ring"):
            with self.subTest(text=text):
                self.assertEqual(correct_typos(text), text)

    def test_model_input_shortens_elongated_characters(self):
        from src.text_utils import model_input_text

        self.assertEqual(model_input_text("SERVERSSSSSS!!!!!!"), "SERVERSS!!")
        self.assertEqual(model_input_text("good game"), "good game")


if __name__ == "__main__":
    unittest.main()
