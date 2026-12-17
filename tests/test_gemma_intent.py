import json
import unittest
from unittest import mock

import requests

from src import gemma_intent
from src import chatbot


class FakeResponse:
    def __init__(self, content, status=200):
        self._content = content
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(str(self.status_code))

    def json(self):
        return {"message": {"content": self._content}}


def fake_session(content=None, error=None):
    session = mock.MagicMock()
    session.__enter__.return_value = session
    if error is not None:
        session.post.side_effect = error
    else:
        session.post.return_value = FakeResponse(content)
    return session


class ParseReplyTests(unittest.TestCase):
    def test_valid_intent(self):
        self.assertEqual(gemma_intent.parse_reply('{"intent": "top_complaints"}'), "top_complaints")

    def test_unclear_is_kept(self):
        self.assertEqual(gemma_intent.parse_reply('{"intent": "belirsiz"}'), "belirsiz")

    def test_unknown_intent_rejected(self):
        self.assertIsNone(gemma_intent.parse_reply('{"intent": "price_info"}'))

    def test_broken_json_rejected(self):
        self.assertIsNone(gemma_intent.parse_reply("top_complaints"))
        self.assertIsNone(gemma_intent.parse_reply('["top_complaints"]'))


class ClassifyWithGemmaTests(unittest.TestCase):
    def test_returns_intent_from_ollama(self):
        with mock.patch("src.gemma_intent.requests.Session",
                        return_value=fake_session('{"intent": "before_after"}')) as factory:
            self.assertEqual(gemma_intent.classify_with_gemma("güncellemeden sonra ne oldu"), "before_after")
        payload = factory.return_value.post.call_args.kwargs["json"]
        self.assertFalse(payload["stream"])
        self.assertIn("enum", json.dumps(payload["format"]))
        self.assertEqual(payload["options"]["temperature"], 0)

    def test_connection_error_returns_none(self):
        with mock.patch("src.gemma_intent.requests.Session",
                        return_value=fake_session(error=requests.exceptions.ConnectionError())):
            self.assertIsNone(gemma_intent.classify_with_gemma("oyuncular nasıl tepki verdi"))

    def test_disabled_returns_none(self):
        with mock.patch.object(gemma_intent, "GEMMA_INTENT_ENABLED", False), \
                mock.patch("src.gemma_intent.requests.Session") as factory:
            self.assertIsNone(gemma_intent.classify_with_gemma("oyuncular nasıl tepki verdi"))
            factory.assert_not_called()


LOW_CONFIDENCE = {"intent": "example_reviews", "source": "distilbert",
                  "model_intent": "example_reviews", "model_confidence": 0.31}


class ClassifyQuestionFallbackTests(unittest.TestCase):
    QUESTION = "oyuncuların havası nasıl"

    def classify(self, gemma_answer, model_result=LOW_CONFIDENCE):
        with mock.patch.object(chatbot, "predict_intent", return_value=model_result), \
                mock.patch.object(chatbot, "classify_with_gemma", return_value=gemma_answer) as gemma:
            return chatbot.classify_question(self.QUESTION), gemma

    def test_low_confidence_uses_gemma(self):
        result, gemma = self.classify("overall_sentiment")
        gemma.assert_called_once()
        self.assertEqual(result["intent"], "overall_sentiment")
        self.assertEqual(result["intent_source"], "gemma_intent")
        self.assertEqual(result["model_intent"], "example_reviews")

    def test_unclear_keeps_fallback(self):
        result, _ = self.classify("belirsiz")
        self.assertEqual(result["intent"], chatbot.UNCLASSIFIED_ANALYSIS)
        self.assertEqual(result["intent_source"], "fallback")
        self.assertEqual(result["gemma_intent"], "belirsiz")

    def test_gemma_unavailable_keeps_fallback(self):
        result, _ = self.classify(None)
        self.assertEqual(result["intent"], chatbot.UNCLASSIFIED_ANALYSIS)

    def test_confident_model_skips_gemma(self):
        confident = dict(LOW_CONFIDENCE, intent="overall_sentiment",
                         model_intent="overall_sentiment", model_confidence=0.92)
        result, gemma = self.classify("top_complaints", model_result=confident)
        gemma.assert_not_called()
        self.assertEqual(result["intent"], "overall_sentiment")

    def test_rule_match_skips_gemma(self):
        with mock.patch.object(chatbot, "classify_with_gemma") as gemma:
            result = chatbot.classify_question("Bana üç tane olumsuz yorum göster.")
        gemma.assert_not_called()
        self.assertEqual(result["intent_source"], "rule")


if __name__ == "__main__":
    unittest.main()
