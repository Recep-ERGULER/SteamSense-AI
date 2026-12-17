"""Gerçek sorulardan çıkan kural düzeltmeleri (sayı, popüler, içi boş yorum)."""
import unittest

import pandas as pd

from src import chatbot


class RuleFixTests(unittest.TestCase):
    def test_new_rule_patterns(self):
        cases = {
            "güncellemeden sonra ne oldu": "before_after",
            "oyuncular nasıl tepkiler gösterdi": "before_after",
            "güncelleme sonrası oyuncuların sevmediği taraf nedir oyunda": "top_complaints",
            "5 popüler yorum göster": "example_reviews",
        }
        for question, intent in cases.items():
            with self.subTest(question=question):
                self.assertEqual(chatbot.rule_intent(question), intent)

    def test_sample_count_with_adjective(self):
        self.assertEqual(chatbot.extract_sample_count("5 popüler yorum göster"), 5)
        self.assertEqual(chatbot.extract_sample_count("en çok beğenilen 4 yorumu ver"), 4)
        self.assertEqual(chatbot.extract_sample_count("10 saatten fazla oynayanların yorumları"), 3)

    def test_wants_popular(self):
        self.assertTrue(chatbot.wants_popular("en çok beğenilen yorumlar"))
        self.assertTrue(chatbot.wants_popular("popüler yorumları göster"))
        self.assertFalse(chatbot.wants_popular("olumsuz yorum göster"))

    def _frame(self):
        reviews = ["GOAT", "it's cool", "great game, the update fixed my crashes completely",
                   "bad performance after the patch, frame rate dropped a lot",
                   "really fun to explore new planets with friends every weekend"]
        return pd.DataFrame({
            "review_id": [str(i) for i in range(len(reviews))],
            "review": reviews,
            "votes_up": [900, 800, 5, 50, 10],
            "is_informative": ["True"] * len(reviews),
        })

    def test_examples_skip_low_information_and_sort_by_votes(self):
        df = self._frame()
        with unittest.mock.patch.object(chatbot, "filter_data", lambda d, **_: d), \
             unittest.mock.patch("src.chat_answers.filter_data", lambda d, **_: d):
            answer = chatbot.answer_example_reviews(df, count=2, popular=True)
        self.assertNotIn("GOAT", answer)
        self.assertNotIn("it's cool", answer)
        self.assertLess(answer.index("bad performance"), answer.index("really fun"))
        self.assertIn("faydalı", answer)


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()


class SecondRoundTests(unittest.TestCase):
    """15 Aralık ikinci deneme turundaki sorular."""

    def test_all_games_question(self):
        from src import chat_extras
        for q in ["hangi oyunlarda güncelleme genel olarak beğenildi? oranlarıyla birlikte ver",
                  "genel bir soru soruyorum sadece nms için değil"]:
            with self.subTest(q=q):
                self.assertTrue(chat_extras.is_game_comparison(q, []))
        self.assertFalse(chat_extras.is_game_comparison("hangi oyunları inceliyoruz", []))

    def test_help_and_project_purpose(self):
        self.assertIsNotNone(chatbot.answer_help("nms hakkında ne sorabilirim"))
        self.assertIsNone(chatbot.answer_help("güncelleme sevildi mi"))
        from src.text_utils import correct_typos
        self.assertIsNotNone(chatbot.answer_project_info(correct_typos("ne üzerine uğraşıyoruz")))

    def test_triple_letter_typo(self):
        from src.text_utils import correct_typos
        q = correct_typos("güncelllem sonrası oyunun oynanabilirliği arttı mı")
        self.assertEqual(chatbot.rule_intent(q), "before_after")

    def test_evaluation_request(self):
        self.assertTrue(chatbot.wants_evaluation("5 tane yorum verip onları değerlendir"))
        self.assertFalse(chatbot.wants_evaluation("5 tane yorum göster"))

    def test_evaluation_follow_up_keeps_shown_reviews(self):
        history = [{"role": "assistant", "content": "1. [review_id: 11] a\n\n2. [review_id: 22] b",
                    "metadata": {"intent": "example_reviews"}}]
        follow = chatbot.example_follow_up("neden değerlendirmedin değerlendirmeni istemiştim", history)
        self.assertEqual(follow["only_ids"], ["11", "22"])
        self.assertEqual(follow["sample_count"], 2)

    def test_shown_playtime_needs_previous_examples(self):
        q = "önceki mesajında yorumlarını verdiğin oyuncuların ne kadar süre oynadıklarını söyler misin"
        self.assertIsNone(chatbot.answer_shown_playtime(q, []))
