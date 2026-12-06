# ==========================================================================
# test_yes_no.py — Test: evet/hayır sorusu olmayan sorularda "Evet," silinir
# ==========================================================================

import unittest

from src.conversation import drop_unasked_yes_no, is_yes_no_question


class YesNoTests(unittest.TestCase):
    def test_question_types(self):
        for q in ["Güncelleme genel olarak sevildi mi?", "Oyuncular memnun mu?",
                  "Düşük oynayanlar daha mı olumsuz?"]:
            self.assertTrue(is_yes_no_question(q), q)
        for q in ["Hangi oyuncu grubu daha olumlu?", "Kaç yorum var?",
                  "Peki orta oynayanlarda?", "En çok neden şikâyet ediliyor?",
                  "Güncellemeden sonra oyuncular nasıl tepki verdi?"]:
            self.assertFalse(is_yes_no_question(q), q)

    def test_drops_leading_evet_only_when_not_asked(self):
        s = "Evet, Yüksek Oynama Süresi grubu daha olumlu."
        self.assertEqual(drop_unasked_yes_no(s, "Hangi oyuncu grubu daha olumlu?"),
                         "Yüksek Oynama Süresi grubu daha olumlu.")
        self.assertEqual(drop_unasked_yes_no(s, "Güncelleme sevildi mi?"), s)
        self.assertEqual(drop_unasked_yes_no("Hayır. Fark küçük.", "Hangi grup?"), "Fark küçük.")
        # "Evet" ile başlamayan cümle değişmez.
        self.assertEqual(drop_unasked_yes_no("Evetler köyü", "Hangi?"), "Evetler köyü")


if __name__ == "__main__":
    unittest.main()
