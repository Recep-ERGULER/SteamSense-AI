# ==========================================================================
# test_stability.py — Test: hata yönetimi ve arayüz duman testi (AppTest)
# ==========================================================================

"""Kararlılık testleri: düşük bilgili yorum işareti, hata yönetimi, oyun geçişi.

Ollama'ya gerçek istek atılmaz; sohbet/açıklama çağrıları ya taklit edilir ya da
bağlantı hatası verdirilir.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import requests

import config
from src import chatbot, conversation, local_profile, preprocess


def no_gemma():
    """Analiz cevaplarında Gemma çağrılarını kapatan yamalar."""
    return [
        mock.patch.object(chatbot, "narrate_analysis", return_value=(None, None)),
        mock.patch.object(chatbot, "explain_analysis", return_value=(None, None)),
    ]


def tiny_reviews(segments=None, periods=None, informative=None):
    segments = segments or list(chatbot.SEGMENTS.values())
    periods = periods or ["Güncelleme Öncesi", "Güncelleme Sonrası"]
    rows = []
    for period in periods:
        for segment in segments:
            for sentiment in ("Positive", "Negative"):
                rows.append({
                    "review_id": str(len(rows)),
                    "review": f"this is review number {len(rows)}",
                    "period": period,
                    "player_segment": segment,
                    "steam_sentiment": sentiment,
                    "topic": "Gameplay",
                    "playtime_hours": float(len(rows)),
                    "review_date": "2024-08-01",
                })
    df = pd.DataFrame(rows)
    if informative is not None:
        df["is_informative"] = [informative(i) for i in range(len(df))]
    return df


# ==========================================================
# DÜŞÜK BİLGİLİ YORUM İŞARETİ
# ==========================================================

class InformativeFlagTests(unittest.TestCase):
    def test_meaningful_reviews_are_informative(self):
        for text in (
            "Great game, love it",
            "ships are nice now",
            "I LOVE EXPLORING THE STARS!!!!!!!!!!!!!!!!!!",
            "Nooooooooooo why did they change it",
            "Best $40 i have ever spent! FOR DEMOCRACY!!!!!!!",
        ):
            with self.subTest(text=text):
                self.assertTrue(preprocess.is_informative_review(text))

    def test_short_reviews_with_letters_are_kept(self):
        # 27.11.2026: 3 kelime kuralı kaldırıldı; "good game" anlamlıdır.
        for text in ("good", "good game", "great game", "fun", "yes"):
            with self.subTest(text=text):
                self.assertEqual(preprocess.low_information_reason(text), "")

    def test_low_information_reviews_are_flagged(self):
        cases = {
            "gg": "az_harf",
            "W": "az_harf",
            "ok!": "az_harf",
            "10/10 10/10": "harf_yok",
            "16, 16, 16, 16, 16, 16.......": "harf_yok",
            "[h1]8/10[/h1]": "harf_yok",
            "": "harf_yok",
            "⢸ ⢸ ⢸⡀⠀⠀⣠⣶⣿⣶⣄ Bad Sony! ⢿⣿⣄⠀⠀⠀⣿⣿⣿⣿⣿⠀⠀⣀⣤⣄": "sembol",
            "gun go brrrrrrrrrrrrrrrrrrrrrrrrr": "tekrar_karakter",
            "good good good good": "tekrar_kelime",
            "space space space SPACE SPACE SPACE SPACE": "tekrar_kelime",
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                self.assertEqual(preprocess.low_information_reason(text), reason)
                self.assertFalse(preprocess.is_informative_review(text))

    def test_none_and_nan_do_not_crash(self):
        self.assertFalse(preprocess.is_informative_review(None))
        self.assertFalse(preprocess.is_informative_review(float("nan")))

    def test_prepare_reviews_adds_flag_without_dropping_rows(self):
        raw = pd.DataFrame({
            "review_id": [1, 2, 3, 4],
            "review": ["gg", "Great game, love it", "aaaaaaaaaa", "the planets look amazing now"],
            "review_date": ["2024-07-10", "2024-07-12", "2024-07-20", "2024-07-21"],
            "recommended": [True, True, False, True],
            "playtime_hours": [1, 5, 10, 20],
        })
        with mock.patch("builtins.print"):
            out = preprocess.prepare_reviews(raw, "2024-07-17")
        self.assertEqual(len(out), 4)
        self.assertIn("is_informative", out.columns)
        flags = dict(zip(out["review_id"], out["is_informative"]))
        self.assertEqual(flags, {1: False, 2: True, 3: False, 4: True})

    def test_thresholds_are_named_constants(self):
        self.assertEqual(preprocess.MIN_LETTERS, 3)
        self.assertAlmostEqual(preprocess.MIN_LETTER_RATIO, 0.5)
        self.assertFalse(config.EXCLUDE_NONINFORMATIVE)


class ExcludeNonInformativeTests(unittest.TestCase):
    def setUp(self):
        # Yorumların yarısı düşük bilgili.
        self.df = tiny_reviews(informative=lambda i: i % 2 == 0)

    def ask(self, question, exclude):
        patches = no_gemma() + [mock.patch.object(chatbot, "load_data")]
        with patches[0], patches[1], patches[2] as load:
            def fake_load(game=None):
                return chatbot._apply_informative_filter(self.df)
            load.side_effect = fake_load
            with mock.patch.object(chatbot, "excluded_review_count", return_value=6):
                return chatbot.ask_chatbot(question, exclude_noninformative=exclude)

    def test_default_keeps_all_reviews(self):
        result = self.ask("Toplam kaç yorum var?", exclude=None)
        self.assertIn("12", result["answer"])
        self.assertNotIn("hesaba katılmadı", result["answer"])

    def test_exclusion_uses_only_informative_reviews_and_says_so(self):
        result = self.ask("Toplam kaç yorum var?", exclude=True)
        self.assertIn("toplam 6 Steam yorumu", result["answer"])
        self.assertIn("hesaba katılmadı", result["answer"])

    def test_exclusion_setting_does_not_leak_between_questions(self):
        self.ask("Toplam kaç yorum var?", exclude=True)
        self.assertFalse(chatbot._EXCLUDE_NONINFORMATIVE.get())

    def test_filter_ignores_missing_column(self):
        df = tiny_reviews()
        token = chatbot._EXCLUDE_NONINFORMATIVE.set(True)
        try:
            self.assertEqual(len(chatbot._apply_informative_filter(df)), len(df))
        finally:
            chatbot._EXCLUDE_NONINFORMATIVE.reset(token)


# ==========================================================
# OLLAMA HATALARI
# ==========================================================

class OllamaFailureTests(unittest.TestCase):
    def test_small_talk_without_ollama_gives_turkish_fallback(self):
        with mock.patch.object(
            conversation.requests.Session, "post",
            side_effect=requests.exceptions.ConnectionError("kapalı"),
        ):
            result = chatbot.ask_chatbot("Merhaba nasılsın?")
        self.assertEqual(result["intent_source"], "ollama_unavailable")
        self.assertIn("yardımcı olmaya hazırım", result["answer"])
        self.assertIn("Ollama'ya bağlanılamadı", result["answer"])
        self.assertIn("veri sorularını", result["answer"])

    def test_analysis_without_ollama_still_returns_computed_numbers(self):
        df = tiny_reviews()
        with mock.patch.object(chatbot, "load_data", return_value=df), \
                mock.patch.object(
                    conversation.requests.Session, "post",
                    side_effect=requests.exceptions.ConnectionError("kapalı"),
                ):
            result = chatbot.ask_chatbot(
                "Güncelleme öncesi ve sonrası olumlu oran nasıl değişti?",
                on_chunk=lambda text: None,
            )
        self.assertIn("%50.00", result["answer"])
        self.assertIn("Gemma'ya ulaşılamadı", result["answer"])

    def test_missing_model_message_is_actionable(self):
        response = mock.MagicMock(status_code=404)
        response.__enter__.return_value = response
        with mock.patch.object(conversation.requests.Session, "post", return_value=response):
            answer, notice = conversation.generate_reply("merhaba")
        self.assertIsNone(answer)
        self.assertIn("ollama pull", notice)

    def test_ollama_status_reports_offline_and_missing_model(self):
        with mock.patch.object(
            conversation.requests.Session, "get",
            side_effect=requests.exceptions.ConnectionError("kapalı"),
        ):
            self.assertEqual(conversation.ollama_status()[0], "offline")

        response = mock.MagicMock()
        response.json.return_value = {"models": [{"name": "llama3:8b"}]}
        with mock.patch.object(conversation.requests.Session, "get", return_value=response):
            self.assertEqual(conversation.ollama_status()[0], "no_model")

        response.json.return_value = {"models": [{"name": conversation.OLLAMA_MODEL}]}
        with mock.patch.object(conversation.requests.Session, "get", return_value=response):
            self.assertEqual(conversation.ollama_status()[0], "ready")


# ==========================================================
# EKSİK / BOZUK DOSYALAR
# ==========================================================

class DataFileErrorTests(unittest.TestCase):
    def ask_with_path(self, path, question="Toplam kaç yorum var?"):
        chatbot._DATA_CACHE.clear()
        self.addCleanup(chatbot._DATA_CACHE.clear)
        with mock.patch.dict(config.GAMES["cs2"], {"processed_path": Path(path)}), \
                mock.patch("builtins.print"):
            return chatbot.ask_chatbot(question, game="cs2")

    def test_missing_data_file_gives_turkish_message(self):
        result = self.ask_with_path(Path(tempfile.gettempdir()) / "steamsense-yok.csv")
        self.assertEqual(result["intent"], "data_unavailable")
        self.assertIn("Counter-Strike 2", result["answer"])
        self.assertIn("prepare_data.py --game cs2", result["answer"])
        self.assertEqual(result["game"], "cs2")

    def test_corrupt_data_file_gives_turkish_message(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "processed_reviews.csv"
            path.write_bytes(b"\xff\xfe\x00bozuk\x00\"\n\"a,b\n")
            result = self.ask_with_path(path)
        self.assertEqual(result["intent"], "data_unavailable")

    def test_missing_columns_gives_turkish_message(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "processed_reviews.csv"
            pd.DataFrame({"review": ["x"]}).to_csv(path, index=False)
            result = self.ask_with_path(path)
        self.assertEqual(result["intent"], "data_unavailable")

    def test_missing_intent_model_falls_back_without_crash(self):
        with mock.patch.object(
            chatbot, "predict_intent", side_effect=FileNotFoundError("model yok")
        ):
            result = chatbot.classify_question("oyuncuların genel durumu hakkında bilgi")
        self.assertIn(result["intent_source"], {"model_unavailable", "rule", "fallback"})


class CorruptProfileTests(unittest.TestCase):
    def test_corrupt_profile_is_backed_up_and_defaults_used(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "local_profile.json"
            path.write_text("{bozuk json", encoding="utf-8")
            local_profile.load_profile.cache_clear()
            self.addCleanup(local_profile.load_profile.cache_clear)
            with mock.patch.object(local_profile, "LOCAL_PROFILE_PATH", path), \
                    mock.patch("builtins.print"):
                profile = local_profile.load_profile()
                # İkinci okuma aynı yedeği tekrar oluşturmaz.
                local_profile.backup_corrupt_profile(path)

            backups = list((Path(folder) / "_yedekler" / "bozuk_profil").glob("*.json"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(encoding="utf-8"), "{bozuk json")
            # Asıl dosyaya dokunulmaz.
            self.assertEqual(path.read_text(encoding="utf-8"), "{bozuk json")
        self.assertEqual(profile, local_profile.DEFAULT_PROFILE)


# ==========================================================
# BOŞ FİLTRE SONUÇLARI VE GİRDİ KONTROLLERİ
# ==========================================================

class EmptyResultTests(unittest.TestCase):
    def test_segment_with_zero_reviews_is_reported_without_nan(self):
        df = tiny_reviews(segments=["Düşük Oynama Süresi", "Yüksek Oynama Süresi"])
        orta = "Orta Oynama Süresi"
        answers = [
            chatbot.answer_review_count(df, segment=orta),
            chatbot.answer_before_after(df, segment=orta),
            chatbot.answer_segment_sentiment(df, segment=orta),
            chatbot.answer_top_complaints(df, segment=orta),
            chatbot.answer_topic_analysis(df, segment=orta, topic="Performance"),
            chatbot.answer_example_reviews(df, segment=orta),
            chatbot.answer_comparison_report(df, "öncesi sonrası rapor"),
        ]
        for answer in answers:
            with self.subTest(answer=answer[:60]):
                self.assertNotRegex(answer.lower(), r"\bnan\b|inf\b")
        self.assertIn("0 yorum", answers[0])
        self.assertIn("karşılaştırma yapılamadı", answers[1])

    def test_p_value_is_none_for_empty_or_constant_groups(self):
        empty = tiny_reviews().iloc[0:0]
        self.assertIsNone(chatbot.two_proportion_p_value(empty, tiny_reviews()))
        positive = tiny_reviews()
        positive["steam_sentiment"] = "Positive"
        self.assertIsNone(chatbot.two_proportion_p_value(positive, positive))
        self.assertEqual(chatbot.significance_text(None), "İstatistiksel test yapılamadı.")

    def test_empty_and_whitespace_input(self):
        for text in ("", "   ", None):
            result = chatbot.ask_chatbot(text)
            self.assertEqual(result["intent"], "empty_input")
            self.assertIn("Boş bir mesaj", result["answer"])

    def test_very_long_input_is_rejected_politely(self):
        result = chatbot.ask_chatbot("yorum " * 1000)
        self.assertEqual(result["intent"], "too_long")

    def test_english_question_gets_turkish_hint(self):
        with mock.patch.object(chatbot, "predict_intent", return_value=None):
            result = chatbot.ask_chatbot("How did players react after the update?")
        if result["intent"] == chatbot.UNCLASSIFIED_ANALYSIS:
            self.assertIn("Türkçe", result["answer"])


# ==========================================================
# TAKİP SORULARI VE OYUN GEÇİŞİ
# ==========================================================

class FollowUpAndGameSwitchTests(unittest.TestCase):
    def test_period_follow_up_after_comparison_shows_that_period(self):
        history = [
            {"role": "user", "content": "Güncelleme öncesi ve sonrası olumlu oran nasıl değişti?"},
            {"role": "assistant", "content": "...", "metadata": {
                "intent": "comparison_report", "segment": None, "period": None,
                "sentiment": None, "topic": None}},
        ]
        carried = chatbot.analysis_follow_up("Güncelleme sonrası?", history)
        self.assertEqual(carried["intent"], "segment_comparison")
        self.assertEqual(carried["period"], "Güncelleme Sonrası")

    def test_update_question_is_project_info_not_date_range(self):
        self.assertIsNone(chatbot.answer_date_range("Hangi güncelleme inceleniyor?"))

    def test_game_switch_uses_named_game_data_and_restores_selection(self):
        seen = []

        def fake_load(game=None):
            seen.append(chatbot.active_game()["key"])
            return tiny_reviews()

        with mock.patch.object(chatbot, "load_data", side_effect=fake_load), \
                no_gemma()[0], no_gemma()[1]:
            first = chatbot.ask_chatbot("Kaç yorum var?", game="helldivers2")
            second = chatbot.ask_chatbot("CS2'de kaç yorum var?", game="helldivers2")
            third = chatbot.ask_chatbot("Kaç yorum var?")
        self.assertEqual(first["game"], "helldivers2")
        self.assertEqual(second["game"], "cs2")
        self.assertTrue(second["game_from_question"])
        self.assertEqual(third["game"], config.DEFAULT_GAME)
        self.assertEqual(seen, ["helldivers2", "cs2", config.DEFAULT_GAME])
        self.assertEqual(chatbot._ACTIVE_GAME.get(), config.DEFAULT_GAME)


@unittest.skipUnless(
    all(info["processed_path"].exists() for info in config.GAMES.values()),
    "Gerçek oyun verisi yok",
)
class AppSmokeTests(unittest.TestCase):
    """Uygulama her oyun ve sayfada hata vermeden açılıyor mu? (Streamlit AppTest)"""

    def test_every_page_for_every_game(self):
        from streamlit.testing.v1 import AppTest

        app_path = str(config.PROJECT_ROOT / "app.py")
        pages = ["Genel Bakış", "Oyuncu Segmentleri", "Konu & Şikâyet",
                 "Gerçek Yorumlar"]
        translating_pages = {"Genel Bakış", "Gerçek Yorumlar"}
        for game in config.GAMES:
            for assistant_open in (False, True):
                for page in pages:
                    with self.subTest(game=game, page=page, assistant=assistant_open):
                        at = AppTest.from_file(app_path, default_timeout=120)
                        at.session_state["selected_game"] = game
                        at.session_state["main_page"] = page
                        at.session_state["assistant_open"] = assistant_open
                        at.run()
                        self.assertFalse(at.exception, [e.value for e in at.exception])
                        self.assertFalse(at.error, [e.value for e in at.error])
                        self.assertEqual(at.selectbox(key="selected_game").value, game)
                        sidebar = " ".join(h.proto.body for h in at.sidebar.get("html"))
                        self.assertIn(config.GAMES[game]["update_name"], sidebar)
                        # Kaldırılan kenar çubuğu bölümleri ve sayfa.
                        self.assertNotIn("Sohbet modeli", sidebar)
                        self.assertNotIn("Analiz kapsamı", sidebar)
                        self.assertNotIn("AI Chatbot", [o for o in at.sidebar.radio[0].options])
                        self.assertEqual(len(at.sidebar.toggle), 0)
                        sidebar_selects = [w.label for w in at.sidebar.selectbox]
                        self.assertNotIn("Çeviri dili", sidebar_selects)
                        # Çeviri seçici yalnızca çeviri yapılan sayfalarda.
                        main_selects = [w.label for w in at.main.selectbox]
                        self.assertEqual("Çeviri dili" in main_selects, page in translating_pages)
                        # Asistan tuşu her sayfada; panel açıksa sohbet kutusu var.
                        self.assertEqual(at.button(key="assistant_toggle").label,
                                         "Asistanı kapat" if assistant_open else "Asistan")
                        # Panel her zaman çizilir; kapalıyken ss-closed ile gizlenir.
                        self.assertEqual(len(at.chat_input), 1)
                        panel_html = " ".join(h.proto.body for h in at.main.get("html"))
                        self.assertIn("ss-open" if assistant_open else "ss-closed", panel_html)

    def test_fullscreen_toggle_is_client_side(self):
        """Tam ekran tuşu Streamlit'i yeniden çalıştırmaz (kasma olmasın):
        düz HTML tuştur, tıklamayı üst sayfaya eklenen betik yakalar."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120)
        at.session_state["assistant_open"] = True
        at.session_state["messages"] = [
            {"role": "user", "content": "Kaç yorum var?"},
            {"role": "assistant", "content": "Toplam 10 yorum var.",
             "metadata": {"intent": "count_reviews"}},
        ]
        at.run()

        def html_bodies():
            return " ".join(h.proto.body for h in at.main.get("html")
                            if "<style" not in h.proto.body)

        self.assertIn('class="ss-full-btn"', html_bodies())
        keys = {b.key for b in at.button}
        self.assertNotIn("assistant_full_toggle", keys)
        self.assertNotIn("assistant_fullscreen", at.session_state)
        # Sayfa değişince sohbet ve tuş korunur.
        at.sidebar.radio[0].set_value("Gerçek Yorumlar").run()
        self.assertFalse(at.exception)
        self.assertIn('class="ss-full-btn"', html_bodies())
        self.assertEqual(len(at.chat_input), 1)
        self.assertEqual(len(at.expander), 1)
        # Başlıktaki kapat tuşu paneli kapatır.
        at.button(key="assistant_close").click().run()
        self.assertFalse(at.session_state["assistant_open"])
        self.assertIn("ss-closed", html_bodies())

    def test_fullscreen_animates_only_transform_and_opacity(self):
        import re as _re

        from src import ui_theme

        # Hiçbir CSS geçişi yerleşim özelliği (genişlik/konum/dolgu) canlandırmaz.
        for block in _re.findall(r"transition:\s*([^;]+);", ui_theme.CSS):
            for prop in ("width", "max-width", "top", "right", "bottom", "left", "padding", "inset"):
                self.assertIsNone(_re.search(r"(^|[\s,])" + prop + r"\s", block),
                                  f"geçişte yerleşim özelliği var: {prop} -> {block}")
        # CSS içinde (yorumlar dahil) başka HTML etiketi olmasın: st.html onu
        # etiket sanıp tüm <style> bloğunu düşürür (tema hiç yüklenmez).
        self.assertEqual(_re.findall(r"<[a-zA-Z/][^>]*>", ui_theme.CSS), ["<style>", "</style>"])
        app_src = (config.PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("el.animate(", app_src)
        self.assertIn("data-ss-full", app_src)

    def test_chat_history_survives_page_switch(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120)
        at.session_state["assistant_open"] = True
        at.session_state["messages"] = [
            {"role": "user", "content": "Kaç yorum var?"},
            {"role": "assistant", "content": "Toplam 10 yorum var.",
             "metadata": {"intent": "count_reviews", "notes": "not"}},
        ]
        at.run()
        for page in ("Oyuncu Segmentleri", "Gerçek Yorumlar"):
            at.sidebar.radio[0].set_value(page).run()
            self.assertFalse(at.exception)
            texts = " ".join(m.markdown[0].value for m in at.chat_message if m.markdown)
            self.assertIn("Toplam 10 yorum var.", texts)
            self.assertEqual(len(at.expander), 1)
            self.assertEqual(at.expander[0].label, "Teknik detaylar")


if __name__ == "__main__":
    unittest.main()
