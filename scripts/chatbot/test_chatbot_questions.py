# ==========================================================================
# test_chatbot_questions.py — Asistan soru bankası testi
# --------------------------------------------------------------------------
# Her sorunun türünü, filtrelerini ve oyununu kontrol eder.
# Örnek: python scripts/chatbot/test_chatbot_questions.py --files tests/data/degerlendirme/*.psv
# ==========================================================================

"""
SteamSense AI chatbot soru bankası testi.

tests/data/chatbot_questions.psv içindeki gerçekçi kullanıcı sorularını
ask_chatbot üzerinden uçtan uca çalıştırır; intent'i ve sorudan çıkarılan
filtreleri (segment, dönem, duygu, konu) kontrol eder.

Ollama çağrıları (sohbet ve Gemma açıklaması) testte devre dışı bırakılır;
sayısal cevaplar data/<oyun>/processed_reviews.csv üzerinden hesaplanır.

Kullanım:
    python scripts/chatbot/test_chatbot_questions.py
    python scripts/chatbot/test_chatbot_questions.py --verbose
"""

import argparse
import sys
import time
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import chatbot  # noqa: E402


DATA_DIR = PROJECT_ROOT / "tests" / "data"
QUESTION_FILES = [
    # Kurallar geliştirilirken kullanılan ana soru bankası.
    DATA_DIR / "chatbot_questions.psv",
    # Kurallar ayarlanırken bakılmayan bağımsız doğrulama seti.
    DATA_DIR / "chatbot_questions_holdout.psv",
    # Oyun adı geçen sorular (10 oyun); 7. sütun beklenen oyun anahtarı.
    DATA_DIR / "chatbot_questions_games.psv",
]

SEGMENTS = {
    "low": "Düşük Oynama Süresi",
    "medium": "Orta Oynama Süresi",
    "high": "Yüksek Oynama Süresi",
}
PERIODS = {
    "before": "Güncelleme Öncesi",
    "after": "Güncelleme Sonrası",
}
SENTIMENTS = {
    "pos": "Positive",
    "neg": "Negative",
}
TOPICS = {
    "perf": "Performance",
    "bugs": "Bugs & Technical Issues",
    "gfx": "Graphics & Visuals",
    "world": "World Generation",
    "gameplay": "Gameplay",
    "content": "Content & Update Features",
    "ui": "UI & Quality of Life",
    "other": "General / Other",
}


def load_cases(path):
    cases = []

    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()

        if not line or line.startswith("#"):
            continue

        parts = line.split("|")
        parts += [""] * (9 - len(parts))
        question, intents, segment, period, sentiment, topic, game, category, previous = parts[:9]

        cases.append({
            "line": line_no,
            "file": path.name,
            "question": question.strip(),
            "intents": {i.strip() for i in intents.split("/") if i.strip()},
            "game": game.strip(),
            "category": category.strip(),
            # 9. sütun: önce sorulan soru (sohbet geçmişi; takip sorusu testi).
            "previous": previous.strip(),
            "checks": {
                "segment": (segment.strip(), SEGMENTS),
                "period": (period.strip(), PERIODS),
                "sentiment": (sentiment.strip(), SENTIMENTS),
                "topic": (topic.strip(), TOPICS),
            },
        })

    return cases


def check_case(case, result):
    problems = []

    if result["intent"] not in case["intents"]:
        problems.append(
            f"intent {result['intent']} (beklenen: {'/'.join(sorted(case['intents']))})"
        )

    if case["game"] not in ("", "-") and result.get("game") != case["game"]:
        problems.append(f"oyun {result.get('game')} (beklenen: {case['game']})")

    for field, (code, mapping) in case["checks"].items():
        if not code:
            continue

        expected = None if code == "-" else mapping[code]

        if result.get(field) != expected:
            problems.append(f"{field} {result.get(field)} (beklenen: {expected})")

    return problems


def run(cases, verbose=False):
    failures = []
    started = time.time()

    with mock.patch.object(
        chatbot, "explain_analysis", return_value=(None, None)
    ), mock.patch.object(
        chatbot, "narrate_analysis", return_value=(None, None)
    ), mock.patch.object(
        chatbot, "generate_reply", return_value=("[sohbet yanıtı]", None)
    ):
        for case in cases:
            try:
                history = []
                if case["previous"]:
                    first = chatbot.ask_chatbot(case["previous"])
                    history = [
                        {"role": "user", "content": case["previous"]},
                        {"role": "assistant", "content": first["answer"], "metadata": first},
                    ]
                result = chatbot.ask_chatbot(case["question"], history=history)
            except Exception as error:  # Test her soruyu çalıştırmaya devam etsin.
                failures.append((case, [f"HATA: {error!r}"], None))
                continue

            problems = check_case(case, result)

            if problems:
                failures.append((case, problems, result))
            elif verbose:
                print(f"OK   {case['question']} -> {result['intent']}")

    return failures, time.time() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    # Başka bir soru dosyası (ör. tests/data/degerlendirme/chatbot_questions_eval1000.psv).
    parser.add_argument("--files", nargs="+", type=Path)
    args = parser.parse_args()

    files = [Path(f).resolve() for f in args.files] if args.files else QUESTION_FILES
    cases = [case for path in files for case in load_cases(path)]
    failures, seconds = run(cases, verbose=args.verbose)

    for path in files:
        total = sum(case["file"] == path.name for case in cases)
        failed = sum(case["file"] == path.name for case, _, _ in failures)
        print(f"{path.name}: {total - failed}/{total}")

    categories = sorted({case["category"] for case in cases if case["category"]})
    for category in categories:
        total = sum(case["category"] == category for case in cases)
        failed = sum(case["category"] == category for case, _, _ in failures)
        print(f"  {category}: {total - failed}/{total}")

    for case, problems, result in failures:
        source = result["intent_source"] if result else "-"
        print(f"HATA {case['file']}:{case['line']}: {case['question']}")
        print(f"     kaynak: {source}; " + "; ".join(problems))

    passed = len(cases) - len(failures)
    print("=" * 80)
    print(
        f"SONUÇ: {passed}/{len(cases)} soru doğru "
        f"(%{passed / len(cases) * 100:.1f}) — {seconds:.1f} sn"
    )

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
