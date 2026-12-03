# ==========================================================================
# test_chatbot_rules.py — Test: asistan kuralları ve hesaplanan cevaplar
# ==========================================================================

"""Chatbot kuralları ve hesaplanan cevaplar için hızlı birim testleri.

Model, Ollama veya gerçek veri dosyası gerektirmez:
    python -m unittest discover -s tests
"""

import unittest
from unittest import mock

import pandas as pd

from src import chatbot

# Testlerde Gemma'ya (Ollama) bağlanılmaz; yorum katmanı ayrı testlerde sınanır.
_NO_NARRATION = mock.patch.object(chatbot, "narrate_analysis", return_value=(None, None))


def setUpModule():
    _NO_NARRATION.start()


def tearDownModule():
    _NO_NARRATION.stop()
from src.text_utils import contains_term, normalize_text


def sample_reviews() -> pd.DataFrame:
    rows = []
    # (dönem, segment, olumlu sayısı, olumsuz sayısı)
    plan = [
        ("Güncelleme Öncesi", "Düşük Oynama Süresi", 1, 1),
        ("Güncelleme Sonrası", "Düşük Oynama Süresi", 3, 1),
        ("Güncelleme Öncesi", "Yüksek Oynama Süresi", 4, 0),
        ("Güncelleme Sonrası", "Yüksek Oynama Süresi", 2, 2),
    ]
    for period, segment, positive, negative in plan:
        for label, count in (("Positive", positive), ("Negative", negative)):
            for _ in range(count):
                rows.append({
                    "review_id": str(len(rows)),
                    "review": "sample review",
                    "period": period,
                    "player_segment": segment,
                    "steam_sentiment": label,
                    "topic": "Gameplay",
                })
    return pd.DataFrame(rows)


class TermMatchingTests(unittest.TestCase):
    def test_short_terms_do_not_match_inside_turkish_words(self):
        self.assertFalse(contains_term(normalize_text("Bugün"), "bug"))
        self.assertFalse(contains_term(normalize_text("olağan dışı"), "lag"))
        self.assertFalse(contains_term(normalize_text("suistimal"), "ui"))

    def test_short_terms_allow_plural_and_apostrophe_suffixes(self):
        for text in ("bug", "bugs", "buglardan", "bug'lar", "Buglarla"):
            self.assertTrue(contains_term(normalize_text(text), "bug"), text)
        self.assertTrue(contains_term(normalize_text("FPS'i düştü"), "fps"))

    def test_long_terms_match_turkish_suffixes(self):
        self.assertTrue(contains_term(normalize_text("grafikler"), "grafik"))
        self.assertTrue(contains_term(normalize_text("performansı"), "performans"))

    def test_extract_topic(self):
        self.assertIsNone(chatbot.extract_topic("Bugün kaç yorum geldi?"))
        self.assertIsNone(chatbot.extract_topic("Olağan dışı bir durum var mı?"))
        self.assertEqual(
            chatbot.extract_topic("Buglardan bahseden kaç yorum var?"),
            "Bugs & Technical Issues",
        )
        self.assertEqual(
            chatbot.extract_topic("UI hakkında kaç yorum var?"),
            "UI & Quality of Life",
        )


class ClassificationTests(unittest.TestCase):
    def test_unclassified_analysis_question_is_not_sent_to_chat_model(self):
        low_confidence = {
            "intent": "topic_analysis",
            "source": "distilbert",
            "model_intent": "topic_analysis",
            "model_confidence": 0.30,
        }
        with mock.patch.object(chatbot, "predict_intent", return_value=low_confidence):
            result = chatbot.classify_question("Yorumlarda ilginç bir şey var mı?")

        self.assertEqual(result["intent"], chatbot.UNCLASSIFIED_ANALYSIS)
        self.assertNotIn(result["intent"], chatbot.SOCIAL_ANSWERS)

    def test_missing_model_falls_back_without_crashing(self):
        with mock.patch.object(
            chatbot, "predict_intent", side_effect=FileNotFoundError("model yok")
        ):
            result = chatbot.classify_question("Yorumlarda ilginç bir şey var mı?")

        self.assertEqual(result["intent"], chatbot.UNCLASSIFIED_ANALYSIS)
        self.assertEqual(result["intent_source"], "model_unavailable")

    def test_hybrid_rule_is_trusted_without_model_confidence(self):
        rule_result = {
            "intent": "topic_analysis",
            "source": "rule",
            "model_intent": None,
            "model_confidence": None,
        }
        with mock.patch.object(chatbot, "predict_intent", return_value=rule_result):
            result = chatbot.classify_question("Yorumların temalarını göster")

        self.assertEqual(result["intent"], "topic_analysis")

    def test_small_talk_without_analysis_context_stays_conversation(self):
        result = chatbot.classify_question("Bugün çok yoruldum")
        self.assertIn(result["intent"], chatbot.SOCIAL_ANSWERS)

    def test_rule_routes(self):
        cases = {
            "Hangi konular en çok konuşulmuş?": "topic_analysis",
            "En memnun oyuncu grubu hangisi?": "segment_comparison",
            "Oyuncu segmentlerini karşılaştır.": "segment_comparison",
            "Oyuncular güncellemeyi nasıl karşılamış?": "overall_sentiment",
            "Bugün kaç yorum geldi?": "review_count",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                with mock.patch.object(
                    chatbot, "predict_intent", side_effect=AssertionError("model çağrılmamalı")
                ):
                    self.assertEqual(
                        chatbot.classify_question(question)["intent"], expected
                    )


class AnswerTests(unittest.TestCase):
    def test_before_after_respects_segment(self):
        df = sample_reviews()
        answer = chatbot.answer_before_after(df, segment="Düşük Oynama Süresi")

        self.assertIn("Düşük Oynama Süresi", answer)
        self.assertIn("Güncelleme öncesinde 2 yorum", answer)
        self.assertIn("Güncelleme sonrasında 4 yorum", answer)
        self.assertIn("25.00 yüzde puan arttı", answer.replace("artmıştır", "arttı"))

    def test_before_after_without_segment_uses_all_reviews(self):
        answer = chatbot.answer_before_after(sample_reviews())
        self.assertIn("Güncelleme öncesinde 6 yorum", answer)
        self.assertIn("Güncelleme sonrasında 8 yorum", answer)

    def test_before_after_handles_empty_period(self):
        df = sample_reviews()
        df = df[df["period"] == "Güncelleme Sonrası"]
        answer = chatbot.answer_before_after(df, segment="Düşük Oynama Süresi")
        self.assertIn("karşılaştırma yapılamadı", answer)

    def test_ask_chatbot_before_after_with_segment(self):
        df = sample_reviews()
        with mock.patch.object(chatbot, "load_data", return_value=df), \
                mock.patch.object(chatbot, "explain_analysis", return_value=(None, None)):
            result = chatbot.ask_chatbot(
                "Düşük oynama süreli oyuncular güncellemeden önce ve sonra nasıl tepki verdi?"
            )

        self.assertEqual(result["intent"], "before_after")
        self.assertIn("Güncelleme öncesinde 2 yorum", result["answer"])

    def test_ask_chatbot_unclassified_returns_help_without_ollama(self):
        with mock.patch.object(
            chatbot, "predict_intent", side_effect=FileNotFoundError("model yok")
        ), mock.patch.object(chatbot, "load_data", return_value=sample_reviews()), \
                mock.patch.object(chatbot, "generate_reply") as generate_reply:
            result = chatbot.ask_chatbot("Yorumlarda ilginç bir şey var mı?")

        generate_reply.assert_not_called()
        self.assertIn("sınıflandıramadım", result["answer"])

    def test_bugun_count_is_not_filtered_by_bug_topic(self):
        df = sample_reviews()
        with mock.patch.object(chatbot, "load_data", return_value=df):
            result = chatbot.ask_chatbot("Bugün kaç yorum geldi?")

        self.assertIsNone(result["topic"])
        self.assertIn(f"toplam {len(df):,} Steam yorumu", result["answer"])

    def test_day_range_questions_are_not_review_counts(self):
        df = pd.DataFrame({
            "review": ["a", "b", "c"],
            "period": ["Güncelleme Öncesi", "Güncelleme Öncesi", "Güncelleme Sonrası"],
            "player_segment": ["Orta Oynama Süresi"] * 3,
            "steam_sentiment": ["Positive"] * 3,
            "topic": ["Gameplay"] * 3,
            "review_date": ["2024-07-10", "2024-07-16", "2024-07-20"],
        })
        with mock.patch.object(chatbot, "load_data", return_value=df):
            for question in (
                "güncelleme öncesi kaçgünlük yorum var",
                "güncellemeden önce kaç günlük bir zaman aralığındaki verileri aldık",
            ):
                result = chatbot.ask_chatbot(question)
                self.assertEqual(result["intent"], "date_range")
                self.assertIn("7 günlük veri", result["answer"])
                self.assertNotIn("Güncelleme Sonrası:", result["answer"])

            result = chatbot.ask_chatbot("Kaç yorum var?")
            self.assertEqual(result["intent"], "review_count")


class FilterExtractionTests(unittest.TestCase):
    def test_short_segment_phrases(self):
        cases = {
            "Yüksek oynayanlar güncellemeyi beğenmiş mi?": "Yüksek Oynama Süresi",
            "Düşük oynayanların olumsuz oranı": "Düşük Oynama Süresi",
            "Orta oynayanlar ne düşünüyor?": "Orta Oynama Süresi",
            "Fazla oynayan oyuncular memnun mu?": "Yüksek Oynama Süresi",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(chatbot.extract_segment(question), expected)

    def test_diger_oyuncu_is_not_general_topic(self):
        self.assertIsNone(chatbot.extract_topic("Diğer oyuncu gruplarıyla karşılaştır"))
        self.assertEqual(
            chatbot.extract_topic("Diğer konulardaki yorumlar"),
            chatbot.GENERAL_TOPIC,
        )


class FollowUpTests(unittest.TestCase):
    def _ask(self, question, history):
        with mock.patch.object(chatbot, "load_data", return_value=sample_reviews()), \
                mock.patch.object(chatbot, "explain_analysis", return_value=(None, None)), \
                mock.patch.object(chatbot, "predict_intent", side_effect=FileNotFoundError("model yok")), \
                mock.patch.object(chatbot, "generate_reply", return_value=("<sohbet>", None)):
            result = chatbot.ask_chatbot(question, history=list(history))
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"], "metadata": result},
        ]
        return result

    def test_follow_up_keeps_intent_and_swaps_segment(self):
        history = []
        first = self._ask("Yüksek oynama süreli oyuncular memnun mu?", history)
        self.assertEqual(first["intent"], "segment_sentiment")

        second = self._ask("Peki düşük oynayanlar?", history)
        self.assertEqual(second["intent"], "segment_sentiment")
        self.assertEqual(second["intent_source"], "follow_up")
        self.assertEqual(second["segment"], "Düşük Oynama Süresi")

        third = self._ask("Ya güncelleme öncesinde?", history)
        self.assertEqual(third["segment"], "Düşük Oynama Süresi")
        self.assertEqual(third["period"], "Güncelleme Öncesi")

        fourth = self._ask("Peki tüm gruplarda?", history)
        self.assertEqual(fourth["intent"], "segment_comparison")
        self.assertIsNone(fourth["segment"])

    def test_no_follow_up_after_small_talk(self):
        history = []
        self._ask("Merhaba", history)
        result = self._ask("Peki düşük oynayanlar?", history)
        self.assertNotEqual(result["intent_source"], "follow_up")

    def test_standalone_question_is_not_treated_as_follow_up(self):
        history = []
        self._ask("Performans hakkında kaç yorum var?", history)
        result = self._ask("Oyuncular neden memnun?", history)
        self.assertNotEqual(result["intent_source"], "follow_up")


class ModelSentimentNoteTests(unittest.TestCase):
    def test_note_reports_model_rate_and_agreement(self):
        df = sample_reviews()
        df["predicted_sentiment"] = df["steam_sentiment"]
        df.loc[df.index[0], "predicted_sentiment"] = (
            "Negative" if df.loc[df.index[0], "steam_sentiment"] == "Positive" else "Positive"
        )
        note = chatbot.model_sentiment_note(df)
        self.assertIn("DistilBERT", note)
        self.assertIn(f"%{(len(df) - 1) / len(df) * 100:.2f}", note)

    def test_note_is_empty_without_prediction_column(self):
        self.assertEqual(chatbot.model_sentiment_note(sample_reviews()), "")


class FollowUpWithModelTests(unittest.TestCase):
    """Uygulamada intent modeli yüklüyken de takip soruları korunmalı."""

    def _ask(self, question, history, model_intent="before_after"):
        model_result = {
            "intent": model_intent,
            "source": "distilbert",
            "model_intent": model_intent,
            "model_confidence": 0.95,
        }
        with mock.patch.object(chatbot, "load_data", return_value=sample_reviews()), \
                mock.patch.object(chatbot, "explain_analysis", return_value=(None, None)), \
                mock.patch.object(chatbot, "predict_intent", return_value=model_result), \
                mock.patch.object(chatbot, "generate_reply", return_value=("<sohbet>", None)):
            result = chatbot.ask_chatbot(question, history=list(history))
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"], "metadata": result},
        ]
        return result

    def test_period_follow_up_keeps_topic_even_if_model_says_before_after(self):
        history = []
        self._ask("Performans hakkında kaç yorum var?", history)
        second = self._ask("Peki grafikler?", history)
        self.assertEqual(second["intent"], "review_count")
        self.assertEqual(second["topic"], "Graphics & Visuals")

        third = self._ask("Güncelleme sonrası?", history)
        self.assertEqual(third["intent_source"], "follow_up")
        self.assertEqual(third["intent"], "review_count")
        self.assertEqual(third["topic"], "Graphics & Visuals")
        self.assertEqual(third["period"], "Güncelleme Sonrası")

    def test_short_message_with_own_action_uses_rule(self):
        history = []
        self._ask("Yüksek oynama süreli oyuncular memnun mu?", history)
        result = self._ask("Peki olumsuz yorumları göster", history)
        self.assertEqual(result["intent"], "example_reviews")


class PositiveReasonTests(unittest.TestCase):
    def test_why_satisfied_is_positive_topic_analysis(self):
        for question in ("Oyuncular neden memnun?", "Oyuncular oyunu neden beğenmiş?"):
            with self.subTest(question=question):
                with mock.patch.object(
                    chatbot, "predict_intent", side_effect=AssertionError("model çağrılmamalı")
                ):
                    result = chatbot.classify_question(question)
                self.assertEqual(result["intent"], "topic_analysis")
                self.assertEqual(result["sentiment"], "Positive")

    def test_why_not_satisfied_stays_complaints(self):
        result = chatbot.classify_question("Oyuncular neden memnun değil?")
        self.assertEqual(result["intent"], "top_complaints")


class StreamedExplanationTests(unittest.TestCase):
    def test_calculated_answer_and_explanation_stream_as_one_answer(self):
        def fake_explain(question, calculated, on_sentence=None):
            for sentence in ("Birinci cümle.", "İkinci cümle."):
                if on_sentence:
                    on_sentence(sentence)
            return "Birinci cümle. İkinci cümle.", None

        frames = []
        with mock.patch.object(chatbot, "explain_analysis", side_effect=fake_explain), \
                mock.patch.object(chatbot, "TYPING_DELAY", 0):
            answer = chatbot.answer_with_explanation(
                "soru", "Hesaplanan sonuç burada.", on_chunk=frames.append
            )

        self.assertFalse(any("hazırlanıyor" in frame for frame in frames))
        self.assertEqual(frames[-1], answer)
        self.assertTrue(answer.startswith("Hesaplanan sonuç burada."))
        self.assertTrue(answer.endswith("Birinci cümle. İkinci cümle."))
        # Her kare bir öncekinin devamıdır: metin geri silinmez.
        for before, after in zip(frames, frames[1:]):
            self.assertTrue(after.startswith(before))

    def test_failed_explanation_keeps_calculated_answer(self):
        with mock.patch.object(
            chatbot, "explain_analysis", return_value=(None, "Açıklama alınamadı.")
        ), mock.patch.object(chatbot, "TYPING_DELAY", 0):
            answer = chatbot.answer_with_explanation(
                "soru", "Sonuç.", on_chunk=lambda text: None
            )
        self.assertEqual(answer, "Sonuç.\n\n_Not: Açıklama alınamadı._")


class NarrationTests(unittest.TestCase):
    def test_number_grounding_accepts_turkish_and_english_formats(self):
        from src.conversation import allowed_numbers, numbers_are_grounded
        facts = allowed_numbers("Önce 665 yorum, %90.83 olumlu; sonra 6,953 yorum, +5.25 puan.")
        for sentence in ("Oran %90,83 idi.", "6.953 yorum var.", "Artış 5,25 puan.", "Yaklaşık %91."):
            self.assertTrue(numbers_are_grounded(sentence, facts), sentence)
        for sentence in ("412 oyuncu fikir değiştirdi.", "Artış 3.24 puan."):
            self.assertFalse(numbers_are_grounded(sentence, facts), sentence)

    def test_narration_leads_and_notes_move_to_details(self):
        def fake_narrate(question, facts, on_sentence=None, **kwargs):
            if on_sentence:
                on_sentence("Evet, olumlu oran arttı.")
            return "Evet, olumlu oran arttı.", None

        calculated = "Tablo burada." + chatbot.NOTES_MARKER + "**Kaynak:** sabit uyarı."
        frames = []
        with mock.patch.object(chatbot, "narrate_analysis", side_effect=fake_narrate), \
                mock.patch.object(chatbot, "TYPING_DELAY", 0):
            answer, notes = chatbot.narrated_answer("soru", calculated, on_chunk=frames.append)

        self.assertTrue(answer.startswith("Evet, olumlu oran arttı."))
        self.assertIn("Tablo burada.", answer)
        self.assertNotIn("Kaynak", answer)
        self.assertEqual(notes, "**Kaynak:** sabit uyarı.")
        self.assertEqual(frames[-1], answer)

    def test_without_gemma_python_answer_is_shown(self):
        with mock.patch.object(
            chatbot, "narrate_analysis", return_value=(None, "Gemma'ya ulaşılamadı.")
        ):
            answer, _ = chatbot.narrated_answer("soru", "Tablo burada.")
        self.assertEqual(answer, "Tablo burada.\n\n_Not: Gemma'ya ulaşılamadı._")


class NarrationGuardTests(unittest.TestCase):
    def test_percentage_point_change_cannot_be_written_as_percent(self):
        from src.conversation import allowed_percentages, percentages_are_grounded
        facts = allowed_percentages("%90.28 olumlu, %95.52 olumlu, değişim +5.25 yüzde puan")
        self.assertFalse(percentages_are_grounded("Bu %5,25'lik bir artış.", facts))
        self.assertTrue(percentages_are_grounded("Oran %90,28'den %95,52'ye çıktı.", facts))

    def test_emphasis_is_softened_and_causal_claims_detected(self):
        from src.conversation import _soften, UNSUPPORTED_INFERENCE
        self.assertEqual(
            _soften("5.25 yüzde puanlık önemli bir artış var."),
            "5.25 yüzde puanlık bir artış var.",
        )
        self.assertTrue(UNSUPPORTED_INFERENCE.search("Güncellemenin olumlu etkisi görüldü."))
        self.assertTrue(UNSUPPORTED_INFERENCE.search("Oyuna daha fazla zaman harcadılar."))


class SignificanceTests(unittest.TestCase):
    def test_before_after_reports_z_test(self):
        answer = chatbot.answer_before_after(sample_reviews())
        self.assertIn("İki oran z-testi", answer)

    def test_p_value_matches_known_example(self):
        before = pd.DataFrame({"steam_sentiment": ["Positive"] * 604 + ["Negative"] * 61})
        after = pd.DataFrame({"steam_sentiment": ["Positive"] * 6541 + ["Negative"] * 412})
        p_value = chatbot.two_proportion_p_value(before, after)
        self.assertAlmostEqual(p_value, 0.000915, places=5)


if __name__ == "__main__":
    unittest.main()
