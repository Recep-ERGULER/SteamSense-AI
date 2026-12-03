# ==========================================================================
# test_translator.py — Test: çeviri ve önbellek
# ==========================================================================

"""Çeviri yardımcısı: önbellek, paralel çeviri, Google -> Gemma geçişi.

Ağ isteği yapılmaz: Google ve Gemma çağrıları sahte fonksiyonlarla değişir.
"""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import requests

from src import translator


class TranslatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()) / "cache.json"
        self.patches = [
            mock.patch.object(translator, "CACHE_PATH", self.tmp),
            mock.patch.object(translator, "_cache", None),
            mock.patch.object(translator, "_failures", {}),
            mock.patch.object(translator, "_google_down_until", 0.0),
            mock.patch.object(translator, "TRANSLATOR", "auto"),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        translator.flush()
        for patch in reversed(self.patches):
            patch.stop()

    def test_translate_many_keeps_order_dedupes_and_runs_in_parallel(self):
        calls, active, peak = [], [0], [0]
        lock = threading.Lock()

        def fake_google(text, target):
            with lock:
                calls.append(text)
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.15)
            with lock:
                active[0] -= 1
            return f"{target}:{text}"

        with mock.patch.object(translator, "_translate_google", side_effect=fake_google):
            start = time.perf_counter()
            result = translator.translate_many(["a", "b", "a", "", "c", "d"], "de")
            elapsed = time.perf_counter() - start
        self.assertEqual(result, ["de:a", "de:b", "de:a", None, "de:c", "de:d"])
        self.assertEqual(sorted(calls), ["a", "b", "c", "d"])  # tekrar eden bir kez
        self.assertGreater(peak[0], 1)                          # paralel
        self.assertLess(elapsed, 0.5)                           # 4 x 0,15 sn sıralı olmazdı

    def test_cache_hit_makes_no_request_and_is_written_once_in_background(self):
        with mock.patch.object(translator, "_translate_google", return_value="merhaba") as google:
            self.assertEqual(translator.translate("hello"), "merhaba")
            self.assertEqual(translator.translate("hello"), "merhaba")
        self.assertEqual(google.call_count, 1)
        translator.flush()
        saved = json.loads(self.tmp.read_text(encoding="utf-8"))
        self.assertIn("merhaba", saved.values())

    def test_google_failure_falls_back_to_gemma_and_skips_google_for_a_while(self):
        session = mock.Mock()
        session.post.side_effect = requests.exceptions.ConnectTimeout("yok")
        with mock.patch.object(translator, "_session", return_value=session), \
                mock.patch.object(translator, "_translate_gemma", return_value="gemma çevirisi") as gemma:
            self.assertEqual(translator.translate("first review"), "gemma çevirisi")
            self.assertEqual(translator.translate("second review"), "gemma çevirisi")
        self.assertEqual(session.post.call_count, 1)  # ikincide Google denenmedi
        self.assertEqual(gemma.call_count, 2)
        # Google isteği kısa zaman aşımıyla yapılır.
        self.assertEqual(session.post.call_args.kwargs["timeout"], translator.GOOGLE_TIMEOUT)

    def test_failed_translation_is_not_retried_on_every_rerun(self):
        with mock.patch.object(translator, "_translate_google", return_value=None) as google, \
                mock.patch.object(translator, "_translate_gemma", return_value=None):
            self.assertIsNone(translator.translate("x"))
            self.assertIsNone(translator.translate("x"))
        self.assertEqual(google.call_count, 1)

    def test_gemma_only_mode_never_calls_google(self):
        session = mock.Mock()
        with mock.patch.object(translator, "TRANSLATOR", "gemma"), \
                mock.patch.object(translator, "_session", return_value=session), \
                mock.patch.object(translator, "_translate_gemma", return_value="g"):
            self.assertEqual(translator.translate("y"), "g")
        session.post.assert_not_called()

    def test_google_json_response_is_joined(self):
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [[["Birinci. ", "First. "], ["İkinci.", "Second."]], None, "en"]
        session = mock.Mock()
        session.post.return_value = response
        with mock.patch.object(translator, "_session", return_value=session):
            self.assertEqual(translator._translate_google("First. Second.", "tr"), "Birinci. İkinci.")

    def test_gemma_prompt_is_short_and_bounded(self):
        captured = {}

        class FakeSession:
            trust_env = True

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, url, json, timeout):
                captured.update(json)
                response = mock.Mock()
                response.json.return_value = {"message": {"content": "çeviri"}}
                return response

        with mock.patch.object(translator.requests, "Session", FakeSession):
            self.assertEqual(translator._translate_gemma("short text", "tr"), "çeviri")
        self.assertLess(captured["options"]["num_predict"], 200)
        self.assertLess(len(captured["messages"][0]["content"]), 140)
        self.assertEqual(captured["keep_alive"], translator.OLLAMA_KEEP_ALIVE)


if __name__ == "__main__":
    unittest.main()
