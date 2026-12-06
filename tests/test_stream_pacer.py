# ==========================================================================
# test_stream_pacer.py — Test: cevapların sabit hızda akıcı yazdırılması
# ==========================================================================

import unittest

from src.stream_pacer import (
    BASE_CHARS_PER_SECOND,
    MAX_CATCH_UP_SECONDS,
    next_reveal,
    reconcile,
)


def simulate(target, tick=0.06, limit=10_000):
    """Metin tamamen açılana kadar kaç saniye geçtiğini döndürür."""
    shown, seconds = 0, 0.0
    for _ in range(limit):
        if shown >= len(target):
            return seconds
        shown = next_reveal(shown, target, tick)
        seconds += tick
    raise AssertionError("metin hiç bitmedi")


class StreamPacerTests(unittest.TestCase):
    def test_short_text_streams_at_base_speed(self):
        text = "kelime " * 50  # 350 karakter
        seconds = simulate(text)
        expected = len(text) / BASE_CHARS_PER_SECOND
        self.assertGreater(seconds, expected * 0.6)
        self.assertLess(seconds, expected * 1.6)

    def test_long_text_never_takes_much_longer_than_catch_up_limit(self):
        text = "| a | b |\n" * 800  # 8000 karakterlik tablo
        self.assertLess(simulate(text), MAX_CATCH_UP_SECONDS + 1.0)

    def test_same_speed_whether_text_arrives_at_once_or_in_pieces(self):
        """Python cevabı bir anda, Gemma cümle cümle gelse de hız aynı."""
        full = "Bu bir cümle. " * 30
        at_once = simulate(full)
        shown, seconds, produced = 0, 0.0, 0
        while shown < len(full):
            produced = min(len(full), produced + 40)  # her adımda 40 karakter gelir
            shown = next_reveal(shown, full[:produced], 0.06)
            seconds += 0.06
        self.assertAlmostEqual(seconds, at_once, delta=0.5)

    def test_does_not_cut_words(self):
        text = "merhaba dunya nasilsin bugun"
        shown = next_reveal(0, text, 0.01)
        self.assertTrue(shown == len(text) or text[shown] == " ")

    def test_never_moves_backwards_or_past_end(self):
        text = "abc def"
        self.assertEqual(next_reveal(7, text, 1.0), 7)
        self.assertEqual(next_reveal(50, text, 1.0), 7)

    def test_reconcile_when_text_is_replaced(self):
        self.assertEqual(reconcile("Merhaba dün", "Merhaba dünya"), len("Merhaba dün"))
        self.assertEqual(reconcile("Merhaba yan", "Merhaba doğru"), len("Merhaba "))
        self.assertEqual(reconcile("", "x"), 0)


if __name__ == "__main__":
    unittest.main()
