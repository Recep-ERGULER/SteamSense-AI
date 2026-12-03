# ==========================================================================
# build_chat_vocabulary.py — Yazım düzeltici kelime listesi
# --------------------------------------------------------------------------
# Soru bankası, intent verisi ve kural kelimelerinden src/chat_vocabulary.txt üretir.
# ==========================================================================

"""
Asistanın yazım hatası düzeltmesi için kelime listesini üretir.

Kaynaklar: ana soru bankası, kurallar ayarlanırken bakılmayan doğrulama seti,
oyun soruları, intent eğitim verileri ve src/chatbot.py içindeki kural
kelimeleri. Değerlendirme setleri (chatbot_questions_eval*.psv) bilerek
KULLANILMAZ; yoksa ölçüm kendi cevabını görmüş olur.

Kullanım:
    python scripts/chatbot/build_chat_vocabulary.py
Çıktı: src/chat_vocabulary.txt
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.text_utils import normalize_text  # noqa: E402

SOURCES = [
    PROJECT_ROOT / "tests" / "data" / "chatbot_questions.psv",
    PROJECT_ROOT / "tests" / "data" / "chatbot_questions_holdout.psv",
    PROJECT_ROOT / "tests" / "data" / "chatbot_questions_games.psv",
]
INTENT_DATA = [
    PROJECT_ROOT / "data" / "intent_training.csv",
]
OUT = PROJECT_ROOT / "src" / "chat_vocabulary.txt"
# Kaynaklarda geçmeyen ama sorularda sık kullanılabilecek kelimeler.
EXTRA_WORDS = """
olcut olcute olcutu kriter kriteri kriterine deneyen deneyenler deneyenlerin
oynayan oynayanlar oynayanlarin oynamis oynamislar gecirenler kesim kesimi
degerlendirme degerlendirmeler degerlendirmesi inceleme incelemeler yorumcular
memnuniyet memnuniyeti sikayet sikayetler sikayetleri sorun sorunlar sorunlari
olumlu olumsuz pozitif negatif oran orani oranlari yuzde yuzdesi dagilim dagilimi
guncelleme guncellemeden guncellemeyle guncellemenin guncellemesi oncesi sonrasi
sunum sunumda sunumu sunumum rapor raporu hazirla hazirlar istatistiksel anlamli
soylemeliyim anlatmaliyim konusulan konusuluyor yuzlerce binlerce saatlerce
""".split()
MIN_LENGTH = 4


def words_of(text):
    return re.findall(r"[a-z]+", normalize_text(text))


def main():
    vocab = Counter()
    for path in SOURCES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                vocab.update(words_of(line.split("|")[0]))
    vocab.update(EXTRA_WORDS)
    trusted = set(vocab)
    for path in INTENT_DATA:
        if path.exists():
            with path.open(encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    vocab.update(words_of(row["text"]))
    # Kural metinlerindeki kelimeler ("yakiniyor", "hoslanmis" ...).
    source = (PROJECT_ROOT / "src" / "chatbot.py").read_text(encoding="utf-8")
    for literal in re.findall(r'"([^"\n]{2,80})"', source):
        if "\\" not in literal:
            words = words_of(literal)
            vocab.update(words)
            trusted.update(words)
    # Oyun ve güncelleme adları "düzeltilmesin" ("elden" -> "eden" olmasın).
    from config import GAMES
    for info in GAMES.values():
        for name in [info["name"], info["update_name"], *info["aliases"]]:
            vocab.update(words_of(name))
            trusted.update(words_of(name))
    vocab = {w: n for w, n in vocab.items() if len(w) >= MIN_LENGTH}
    # Intent eğitim verisinde bilerek yazım hataları var ("yourmu",
    # "guncellmeden"). Bunlar listeye girmesin: en az 5 kat daha sık geçen bir
    # kelimeden tek harf farklı olan kelime atılır.
    from src.text_utils import _one_edit_apart
    # Soru bankası ve kural kelimeleri doğru yazılmış kabul edilir; yalnızca
    # intent eğitim verisinden gelen kelimeler elenebilir.
    for word, count in sorted(vocab.items(), key=lambda item: item[1]):
        if word in trusted:
            continue
        if any(n >= 5 * count and _one_edit_apart(word, other)
               for other, n in vocab.items() if other != word):
            del vocab[word]
    lines = [f"{w} {n}" for w, n in sorted(vocab.items())]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(vocab)} kelime yazıldı: {OUT}")


if __name__ == "__main__":
    main()
