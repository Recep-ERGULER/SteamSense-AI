# ==========================================================================
# test_chat_extras.py — Test: oyun karşılaştırma, olmayan oyun, ısrar, yöntem
# ==========================================================================

import unittest
import pandas as pd
from src import chat_extras, chatbot

def fake_reviews(positive_before, positive_after, n=20):
    rows = []
    for period, share in (("Güncelleme Öncesi", positive_before), ("Güncelleme Sonrası", positive_after)):
        for i in range(n):
            rows.append({"period": period, "final_sentiment": "Positive" if i < share * n else "Negative"})
    return pd.DataFrame(rows)


class GameComparisonTests(unittest.TestCase):
    def test_detection(self):
        self.assertTrue(chat_extras.is_game_comparison("CS2 mi PUBG mi daha olumlu?", ["cs2", "pubg"]))
        self.assertTrue(chat_extras.is_game_comparison("Hangi oyun en çok sevilmiş?", []))
        self.assertTrue(chat_extras.is_game_comparison("Oyunları memnuniyete göre sırala", []))
        # Oyuncu grubu ve proje soruları karşılaştırma değildir.
        self.assertFalse(chat_extras.is_game_comparison("Hangi oyuncu grubu daha olumlu?", []))
        self.assertFalse(chat_extras.is_game_comparison("Hangi oyunu inceliyoruz?", []))
        self.assertFalse(chat_extras.is_game_comparison("Bu oyun hangi türde?", []))

    def test_answer_ranks_games_by_positive_share(self):
        data = {"cs2": fake_reviews(0.5, 0.5), "pubg": fake_reviews(0.9, 0.7)}
        answer = chat_extras.answer_game_comparison(["cs2", "pubg"], lambda key: data[key])
        self.assertIn("**PUBG: Battlegrounds** yorumları daha olumlu: %80.0", answer)
        self.assertIn("-20.0 puan", answer)


class UnsupportedGameTests(unittest.TestCase):
    def test_known_other_games(self):
        self.assertEqual(chat_extras.unsupported_game("Minecraft oyuncuları memnun mu?"), "Minecraft")
        self.assertEqual(chat_extras.unsupported_game("GTA V için kaç yorum var?"), "GTA V")
        self.assertIsNone(chat_extras.unsupported_game("Kaç yorum var?"))
        # "lol" yalnızca tek kelime olarak eşleşir.
        self.assertIsNone(chat_extras.unsupported_game("Bu çok lolipop gibi"))


class InsistenceScopeSourceTests(unittest.TestCase):
    def test_display_name_and_insistence_after_unsupported_game(self):
        first = chatbot.ask_chatbot("bu projede league of legends yorumları analiz ediliyor mu")
        self.assertEqual(first["intent"], "unsupported_game")
        self.assertIn("**League of Legends**", first["answer"])
        history = [{"role": "user", "content": "..."},
                   {"role": "assistant", "content": first["answer"], "metadata": first}]
        second = chatbot.ask_chatbot("ver bir şey olmaz", history=history)
        self.assertEqual(second["intent"], "unsupported_game")
        self.assertIn("uydurma", second["answer"])

    def test_mixed_comparison_with_other_game(self):
        result = chatbot.ask_chatbot("CS2 mi Valorant mı daha iyi?")
        self.assertEqual(result["intent"], "unsupported_game")
        self.assertIn("Valorant", result["answer"])

    def test_scope_and_other_source(self):
        self.assertTrue(chat_extras.is_scope_question("Rust incelendi mi?"))
        self.assertFalse(chat_extras.is_scope_question("Rust'ta kaç yorum var?"))
        self.assertEqual(chat_extras.other_source("Reddit yorumları da var mı?"), "reddit")
        self.assertIsNone(chat_extras.other_source("Kaç yorum var?"))


class MethodQuestionTests(unittest.TestCase):
    def test_method_questions_are_detected(self):
        for question in ("Modelin ne kadar doğru?", "Konuları nasıl belirledin?", "Etiketler nereden geliyor?", 
                        "Yapay zekâ cevapları uyduruyor mu?"):
            with self.subTest(question=question):
                self.assertTrue(chat_extras.is_method_question(question))
        for question in ("Kaç yorum var?", "Oyuncular memnun mu?", "En çok ne şikayet ediliyor?"):
            with self.subTest(question=question):
                self.assertFalse(chat_extras.is_method_question(question))

    def test_answer_does_not_route_through_chat_model(self):
        result = chatbot.ask_chatbot("Modelin ne kadar doğru?")
        self.assertEqual(result["intent"], "method_info")
        self.assertIn("DistilBERT", result["answer"])


if __name__ == "__main__":
    unittest.main()


class SplitReviewListTests(unittest.TestCase):
    def test_splits_header_items_and_footer(self):
        from src.chat_common import split_review_list

        content = (
            "Tüm veri setinden 2 gerçek Steam yorumu:\n\n"
            "1. [review_id: 11] first\n\nsecond line\n\n"
            "2. [review_id: 22] other\n\n*Veri: Test*"
        )
        header, items, footer = split_review_list(content)
        self.assertTrue(header.startswith("Tüm veri"))
        self.assertEqual(items, [(1, "11", "first\n\nsecond line"), (2, "22", "other")])
        self.assertEqual(footer, "*Veri: Test*")

    def test_plain_answer_is_not_a_review_list(self):
        from src.chat_common import split_review_list

        self.assertIsNone(split_review_list("Toplam 100 yorum var."))


class UpdateRankingTests(unittest.TestCase):
    """Farklı "hangi güncelleme" soruları aynı genel bilgi cevabını almamalı."""

    def test_metric_detection(self):
        m = chat_extras.comparison_metric
        self.assertEqual(m("En çok hangi güncellemede yorum yapılmış?"), "reviews_most")
        self.assertEqual(m("En az yorum hangi güncellemede?"), "reviews_least")
        self.assertEqual(m("En eski hangi güncelleme?"), "date_oldest")
        self.assertEqual(m("En son hangi güncelleme?"), "date_newest")
        self.assertEqual(m("Hangi güncellemede en çok şikayet var?"), "negative")
        self.assertEqual(m("Hangi oyun en çok sevilmiş?"), "positive")

    def test_questions_get_different_answers(self):
        questions = ["En çok hangi güncellemede yorum yapılmış?", "En eski hangi güncelleme?",
                     "Hangi güncelleme en kötü?"]
        answers = [chatbot.ask_chatbot(q, game="nms") for q in questions]
        for result in answers:
            self.assertEqual(result["intent"], "game_comparison")
        self.assertEqual(len({r["answer"].splitlines()[0] for r in answers}), 3)
        self.assertIn("en çok yorum", answers[0]["answer"])
        self.assertIn("en eskisi", answers[1]["answer"])

    def test_project_info_still_answers_current_update(self):
        result = chatbot.ask_chatbot("Hangi güncelleme inceleniyor?", game="nms")
        self.assertEqual(result["intent"], "project_info")


class TopicTranslationTests(unittest.TestCase):
    def test_topic_names_are_turkish(self):
        from src.chat_common import TOPIC_NAMES, topic_tr
        self.assertEqual(topic_tr("Gameplay"), "Oynanış")
        self.assertEqual(topic_tr("General / Other"), "Genel / Diğer")
        for name in TOPIC_NAMES:
            self.assertNotEqual(topic_tr(name), name)
