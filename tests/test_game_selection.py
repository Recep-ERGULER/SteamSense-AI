# ==========================================================================
# test_game_selection.py — Test: 10 oyun kaydı, sorudan oyun seçimi, takip sorusu
# ==========================================================================

"""Çoklu oyun desteği: oyun kaydı, sorudan oyun seçimi ve yönlendirme."""

import unittest
from unittest import mock

import pandas as pd

import config
from src import chatbot


def tiny_reviews(game_key):
    rows = []
    for period in ("Güncelleme Öncesi", "Güncelleme Sonrası"):
        for segment in chatbot.SEGMENTS.values():
            for sentiment in ("Positive", "Negative"):
                rows.append({
                    "review_id": f"{game_key}-{len(rows)}",
                    "review": f"{game_key} review text number {len(rows)}",
                    "period": period,
                    "player_segment": segment,
                    "steam_sentiment": sentiment,
                    "predicted_sentiment": sentiment,
                    "topic": "Gameplay",
                    "playtime_hours": float(len(rows)),
                    "review_date": "2024-08-01",
                    "game": game_key,
                })
    return pd.DataFrame(rows)


class GameRegistryTests(unittest.TestCase):
    def test_default_game_is_nms_and_keeps_existing_paths(self):
        self.assertEqual(config.DEFAULT_GAME, "nms")
        nms = config.get_game()
        self.assertEqual(nms["app_id"], 275850)
        self.assertEqual(nms["processed_path"], config.PROCESSED_REVIEWS_PATH)
        self.assertEqual(nms["update_date"], config.UPDATE_DATE)
        self.assertEqual(config.update_timestamp("nms"), "2024-07-17")

    def test_new_games_are_registered_with_own_data_folder(self):
        for key, app_id in (("cs2", 730), ("helldivers2", 553850)):
            info = config.get_game(key)
            self.assertEqual(info["app_id"], app_id)
            self.assertEqual(info["data_dir"], config.DATA_DIR / key)
            self.assertTrue(str(info["processed_path"]).endswith("processed_reviews.csv"))
            # Steam duyurusundaki saat dönem ayrımında kullanılır.
            self.assertTrue(config.update_timestamp(key).startswith(info["update_date"]))

    def test_unknown_game_raises(self):
        with self.assertRaises(KeyError):
            config.get_game("minecraft")


class DetectGameTests(unittest.TestCase):
    def test_detects_game_names_with_turkish_suffixes(self):
        cases = {
            "CS2'de en çok ne şikayet ediliyor?": "cs2",
            "Counter-Strike 2 oyuncuları memnun mu?": "cs2",
            "cs 2 yorumları": "cs2",
            "Helldivers 2 için olumsuz oran": "helldivers2",
            "helldiversta durum ne": "helldivers2",
            "HELLDIVERS’ta kaç yorum var": "helldivers2",
            "No Man's Sky güncellemesi beğenildi mi?": "nms",
            "NMS'de konular": "nms",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(chatbot.detect_game(question), expected)

    def test_questions_without_game_name(self):
        for question in (
            "Kaç yorum var?",
            "Oyuncular neden kızgın?",
            "Hangi oyunlar var?",
            "Normal oyuncular memnun mu?",
            "csv dosyası nerede?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(chatbot.detect_game(question))

    def test_strip_removes_game_number_so_it_is_not_a_sample_count(self):
        stripped = chatbot.strip_game_mentions("Helldivers 2'den olumsuz yorum göster")
        self.assertNotIn("2", stripped)
        self.assertEqual(chatbot.extract_sample_count(stripped), 3)

    def test_resolve_game_prefers_question_over_selection(self):
        self.assertEqual(chatbot.resolve_game("CS2'de oran ne?", "helldivers2"), "cs2")
        self.assertEqual(chatbot.resolve_game("Oran ne?", "helldivers2"), "helldivers2")
        self.assertEqual(chatbot.resolve_game("Oran ne?"), "nms")


class GameRoutingTests(unittest.TestCase):
    def ask(self, question, game=None):
        calls = []

        def fake_load(game_key=None):
            key = game_key or chatbot.active_game()["key"]
            calls.append(key)
            return tiny_reviews(key)

        with mock.patch.object(chatbot, "load_data", side_effect=fake_load), \
                mock.patch.object(chatbot, "narrate_analysis", return_value=(None, None)), \
                mock.patch.object(chatbot, "explain_analysis", return_value=(None, None)), \
                mock.patch.object(chatbot, "predict_intent", side_effect=FileNotFoundError):
            result = chatbot.ask_chatbot(question, game=game)
        return result, calls

    def test_default_game_has_no_footer_and_uses_nms(self):
        result, calls = self.ask("Kaç yorum var?")
        self.assertEqual(result["game"], "nms")
        self.assertEqual(calls, ["nms"])
        self.assertNotIn("_Veri:", result["answer"])

    def test_selected_game_is_used(self):
        result, calls = self.ask("Kaç yorum var?", game="helldivers2")
        self.assertEqual(result["intent"], "review_count")
        self.assertEqual(result["game"], "helldivers2")
        self.assertEqual(calls, ["helldivers2"])
        self.assertIn("Helldivers 2", result["answer"])
        self.assertIn("Escalation of Freedom", result["answer"])

    def test_game_named_in_question_overrides_selection(self):
        result, calls = self.ask("CS2'de kaç yorum var?", game="nms")
        self.assertEqual(result["game"], "cs2")
        self.assertTrue(result["game_from_question"])
        self.assertEqual(calls, ["cs2"])
        self.assertEqual(result["question"], "CS2'de kaç yorum var?")
        self.assertIn("The Armory", result["answer"])

    def test_game_number_does_not_become_sample_count(self):
        result, _ = self.ask("Helldivers 2'den olumsuz yorum göster")
        self.assertEqual(result["intent"], "example_reviews")
        self.assertEqual(result["game"], "helldivers2")
        self.assertEqual(result["answer"].count("review_id:"), 3)

    def test_active_game_is_reset_after_question(self):
        self.ask("CS2'de kaç yorum var?")
        self.assertEqual(chatbot.active_game()["key"], "nms")

    def test_analysis_scope_names_game_and_update(self):
        token = chatbot._ACTIVE_GAME.set("cs2")
        try:
            scope = chatbot.analysis_scope("overall_sentiment")
        finally:
            chatbot._ACTIVE_GAME.reset(token)
        self.assertIn("Counter-Strike 2", scope)
        self.assertIn("The Armory", scope)
        self.assertIn("02.10.2024", scope)

    def test_project_info_uses_selected_game(self):
        token = chatbot._ACTIVE_GAME.set("helldivers2")
        try:
            with mock.patch.object(chatbot, "load_data", return_value=tiny_reviews("helldivers2")):
                answer = chatbot.answer_project_info("Hangi oyunu inceliyorsun?")
        finally:
            chatbot._ACTIVE_GAME.reset(token)
        self.assertIn("Helldivers 2", answer)
        self.assertIn("553850", answer)
        self.assertNotIn("Worlds Part I** (", answer)


class NewGamesRegistryTests(unittest.TestCase):
    def test_ten_games_with_expected_app_ids(self):
        expected = {
            "nms": 275850, "cs2": 730, "helldivers2": 553850,
            "cyberpunk2077": 1091500, "bg3": 1086940, "eldenring": 1245620,
            "dota2": 570, "rust": 252490, "apex": 1172470, "pubg": 578080,
        }
        self.assertEqual(
            {key: info["app_id"] for key, info in config.GAMES.items()}, expected
        )

    def test_new_games_use_thirty_day_window(self):
        for key in ("cyberpunk2077", "bg3", "eldenring", "dota2", "rust", "apex", "pubg"):
            info = config.GAMES[key]
            self.assertEqual(
                (info["start_date"], info["end_date"]), config.window_dates(key)
            )
            self.assertEqual(info["data_dir"], config.DATA_DIR / key)

    def test_new_game_names_in_questions(self):
        cases = {
            "Cyberpunk'ta şikayetler": "cyberpunk2077",
            "BG3'te olumsuz oran": "bg3",
            "Baldur's Gate 3 yorumları": "bg3",
            "Elden Ring DLC beğenildi mi?": "eldenring",
            "Dota'da konular": "dota2",
            "Rust'ta en çok ne şikayet ediliyor": "rust",
            "Apex Legends oyuncuları": "apex",
            "PUBG'de hile şikayeti": "pubg",
            "Kendine güven (trust) önemli": None,
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(chatbot.detect_game(question), expected)

    def test_update_name_selects_game(self):
        cases = {
            "Patch 7 sevildi mi?": "bg3",
            "Shockwave'den sonra olumsuz oran": "apex",
            "Crownfall öncesi yorumlar": "dota2",
            "Update 32.1 nasıl karşılandı?": "pubg",
            "Patch 72 sevildi mi?": None,
            "Update sonrası kaç yorum var?": None,
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(chatbot.detect_game(question), expected)

    def test_update_name_sets_period(self):
        cases = {
            "Patch 7 sonrası oyuncular memnun mu?": "Güncelleme Sonrası",
            "Update 32.1'den önce kaç yorum var?": "Güncelleme Öncesi",
            "Shockwave sonrasında olumsuz oran": "Güncelleme Sonrası",
            "Crownfall öncesi yorumlar": "Güncelleme Öncesi",
            "Olumsuz yorumlar neler?": None,
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(chatbot.extract_period(question), expected)


@unittest.skipUnless(
    all(info["processed_path"].exists() for info in config.GAMES.values()),
    "Bütün oyunların işlenmiş verisi gerekiyor",
)
class RealDataAnswerTests(unittest.TestCase):
    """Her oyun için cevaptaki sayı o oyunun kendi verisinden mi geliyor?"""

    def ask(self, question, game=None):
        with mock.patch.object(chatbot, "explain_analysis", return_value=(None, None)), \
                mock.patch.object(chatbot, "narrate_analysis", return_value=(None, None)):
            return chatbot.ask_chatbot(question, game=game)

    def test_review_count_matches_each_games_data(self):
        for key, info in config.GAMES.items():
            with self.subTest(game=key):
                expected = len(pd.read_csv(info["processed_path"], usecols=["review_id"]))
                result = self.ask(f"{info['name']} için kaç yorum var?", game="nms")
                self.assertEqual(result["game"], key)
                self.assertIn(f"{expected:,}", result["answer"])

    def test_negative_count_uses_selected_game(self):
        for key, info in config.GAMES.items():
            with self.subTest(game=key):
                df = pd.read_csv(info["processed_path"], usecols=[config.SENTIMENT_COLUMN])
                expected = int(df[config.SENTIMENT_COLUMN].eq("Negative").sum())
                result = self.ask("Kaç olumsuz yorum var?", game=key)
                self.assertEqual(result["game"], key)
                self.assertIn(f"{expected:,}", result["answer"])


class GameInfoAndChatFilterTests(unittest.TestCase):
    def test_game_description_answer_uses_selected_or_named_game(self):
        with mock.patch.object(chatbot, "load_data", side_effect=chatbot.DataUnavailableError("yok")), \
                mock.patch.object(chatbot, "generate_reply") as reply:
            selected = chatbot.ask_chatbot("Bu nasıl bir oyun anlat bana", game="pubg")
            named = chatbot.ask_chatbot("Rust ne zaman çıktı?", game="nms")
        reply.assert_not_called()
        self.assertEqual(selected["intent"], "game_info")
        self.assertIn("PUBG: Battlegrounds", selected["answer"])
        self.assertEqual(named["game"], "rust")
        self.assertIn("Facepunch", named["answer"])

    def test_follow_up_question_continues_with_named_game(self):
        history = [
            {"role": "user", "content": "pubg nasıl bir oyun"},
            {"role": "assistant", "content": "...", "metadata": {
                "game": "pubg", "game_from_question": True, "selected_game": "nms"}},
        ]
        self.assertEqual(chatbot.conversation_game(history, "nms"), "pubg")
        # Kullanıcı arada kenar çubuğundan başka oyun seçtiyse zincir kopar.
        self.assertIsNone(chatbot.conversation_game(history, "cs2"))
        # Son cevap seçili oyunla ilgiliyse taşınacak oyun yok.
        history[-1]["metadata"] = {"game": "nms", "game_from_question": False,
                                   "selected_game": "nms"}
        self.assertIsNone(chatbot.conversation_game(history, "nms"))

    def test_invented_chat_claims_are_replaced(self):
        token = chatbot._ACTIVE_GAME.set("pubg")
        try:
            self.assertTrue(chatbot.unsupported_chat_claim("M416 %35 oranında kullanılıyor."))
            self.assertTrue(chatbot.unsupported_chat_claim("Bir anketimize göre oyuncular memnun."))
            self.assertTrue(chatbot.unsupported_chat_claim("The World Update 2.0 ile yeni haritalar geldi."))
            self.assertFalse(chatbot.unsupported_chat_claim("Ben bir yapay zekâyım, oyun oynamıyorum."))
        finally:
            chatbot._ACTIVE_GAME.reset(token)


class SystemPromptTests(unittest.TestCase):
    def test_system_prompt_lists_all_games(self):
        from src.conversation import SYSTEM_PROMPT

        for info in config.GAMES.values():
            self.assertIn(info["name"], SYSTEM_PROMPT)
            self.assertIn(info["update_name"], SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
