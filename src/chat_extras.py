# ==========================================================================
# chat_extras.py — Asistanın veri analizi dışındaki sabit cevapları
# --------------------------------------------------------------------------

from __future__ import annotations

import json
import re
from typing import Callable, Optional

import pandas as pd

from config import GAMES, SENTIMENT_COLUMN, SENTIMENT_REPORTS_DIR
from src.chat_common import positive_share, topic_tr
from src.text_utils import normalize_text

# ==========================================================
# OYUNLAR ARASI KARŞILAŞTIRMA
# ==========================================================

_ALL_GAMES_PATTERNS = [
    # "oyun" ile başlayıp "oyuncu" olmayan kelimeler (oyun, oyunu, oyunlar...).
    r"\bhangi\s+oyun(?!cu)\w*\b.*\b(?:en|daha)\b",
    r"\b(?:en|daha)\b.*\bhangi\s+oyun(?!cu)\w*",
    r"\b(?:en\s+\w+\s+)?(?:oyun|guncelleme)\s+hangisi\b",
    r"\b(?:tum|butun|10|on)\s+oyun(?!cu)\w*",
    r"\boyunlar\w*\s+(?:\w+\s+){0,3}(?:karsilastir|kiyasla|sirala|siralar)\w*",
    r"\b(?:karsilastir|kiyasla|sirala)\w*\s+(?:\w+\s+)?oyunlar\w*",
    r"\ben\s+basarili\s+guncelleme\w*",
    r"\bhangi\s+guncelleme\w*\b.*\b(?:en|daha)\b",
    # "En çok hangi güncellemede yorum var?", "En eski hangi güncelleme?"
    r"\b(?:en|daha)\s+\w+\b.*\bhangi\s+guncelleme\w*",
    r"\boyunlar\w*\s+aras\w*",
    # "Hangi oyunlarda güncelleme beğenildi?" (çoğul "oyunlar" tüm oyunları sorar)
    r"\bhangi\s+oyunlar\w*",
    # "Genel bir soru soruyorum, sadece NMS için değil"
    r"\bsadece\s+\S+\s+(?:icin\s+)?degil\b",
    r"\b(?:diger|baska)\s+oyunlar\w*",
]
# "Hangi oyunu inceliyoruz?" proje bilgisidir, karşılaştırma değil.
_NOT_COMPARISON = re.compile(r"\b(?:incel|analiz\s+ed|secil|destekle)\w*")


def is_game_comparison(question: str, named_games: list) -> bool:
    if len(named_games) >= 2:
        return True
    if named_games:
        return False
    t = normalize_text(question)
    if _NOT_COMPARISON.search(t):
        return False
    return any(re.search(p, t) for p in _ALL_GAMES_PATTERNS)


def comparison_metric(question: str) -> str:
    """Oyunlar arası soruda neye göre sıralanacağını bulur.

    "positive" (varsayılan), "negative", "reviews_most", "reviews_least",
    "date_oldest" veya "date_newest" döner. Böylece "En çok hangi güncellemede
    yorum var?" ile "En eski güncelleme hangisi?" aynı tabloyla cevaplanmaz.
    """
    t = normalize_text(question)
    if re.search(r"\ben\s+(?:eski|erken|once)\w*|\bilk\s+(?:guncelleme|yama|cikan)\w*", t):
        return "date_oldest"
    if re.search(r"\ben\s+(?:yeni|guncel|gec|son\b)\w*", t):
        return "date_newest"
    if re.search(r"\b(?:sikayet|sikay|olumsuz|kotu|begenilme|sevilme|basarisiz|nefret)\w*", t):
        return "negative"
    if re.search(r"\b(?:olumlu|iyi|begen|sevil|basarili|memnun)\w*", t):
        return "positive"
    if re.search(r"\byorum\w*", t):
        if re.search(r"\b(?:en|daha)\s+az\b", t):
            return "reviews_least"
        if re.search(r"\b(?:en|daha)\s+(?:cok|fazla)\b", t):
            return "reviews_most"
    return "positive"


def _game_row(key: str, load: Callable) -> Optional[dict]:
    try:
        df = load(key)
    except Exception:  # Verisi olmayan oyun tabloda gösterilmez.
        return None
    column = SENTIMENT_COLUMN if SENTIMENT_COLUMN in df.columns else "steam_sentiment"
    labels = df[column].astype(str)
    valid = labels.isin(["Positive", "Negative"])
    if not valid.any():
        return None
    # Geçerli satırı olmayan dönem tabloda "veri yok" görünsün diye NaN döner.
    rate = lambda mask: positive_share(labels[mask]) if (valid & mask).any() else float("nan")
    before = rate(df["period"].eq("Güncelleme Öncesi"))
    after = rate(df["period"].eq("Güncelleme Sonrası"))

    # Olumsuz yorumlarda en sık geçen belirgin konu (General / Other hariç).
    topics = df["topic"] if "topic" in df.columns else pd.Series("General / Other", index=df.index)
    negative_topics = topics[valid & labels.eq("Negative")].astype(str)
    negative_topics = negative_topics[negative_topics.ne("General / Other")]
    top_complaint = negative_topics.value_counts().index[0] if not negative_topics.empty else "—"
    return {
        "key": key, "name": GAMES[key]["name"], "update": GAMES[key]["update_name"],
        "date": pd.to_datetime(GAMES[key]["update_date"]),
        "n": int(valid.sum()), "positive": rate(pd.Series(True, index=df.index)),
        "before": before, "after": after, "change": after - before,
        "top_complaint": top_complaint, "df": df, "labels": labels, "valid": valid,
    }


def _topic_share(row: dict, topic: str) -> float:
    """Konuyu anan yorumların payı ve bunların olumsuz oranı (yüzde)."""
    df, labels, valid = row["df"], row["labels"], row["valid"]
    in_topic = valid & df["topic"].astype(str).eq(topic)
    share = in_topic.sum() / max(int(valid.sum()), 1) * 100
    negative = labels[in_topic].eq("Negative").mean() * 100 if in_topic.any() else float("nan")
    return share, negative


def answer_game_comparison(keys: list, load: Callable, topic: Optional[str] = None,
                           metric: str = "positive") -> str:
    """Oyunların olumlu oranlarını ve güncelleme etkisini tabloda verir.

    topic verilirse ("Hangi oyunda performans şikâyeti daha çok?") oyunlar o
    konuyu anan yorumların payına göre sıralanır. metric (bkz.
    comparison_metric) yorum sayısı ya da güncelleme tarihi sorularında
    sıralamayı ve ilk cümleyi o soruya göre seçer.
    """
    keys = keys or list(GAMES)
    rows = [r for r in (_game_row(k, load) for k in keys) if r is not None]
    if not rows:
        return "Karşılaştırma için işlenmiş veri bulunamadı."
    if topic:
        for r in rows:
            r["topic_share"], r["topic_negative"] = _topic_share(r, topic)
        rows.sort(key=lambda r: r["topic_share"], reverse=True)
        lines = [
            f"**{topic_tr(topic)}** konusundan en çok **{rows[0]['name']}** yorumlarında söz ediliyor "
            f"(yorumların %{rows[0]['topic_share']:.1f}'i), en az **{rows[-1]['name']}** "
            f"(%{rows[-1]['topic_share']:.1f}).",
            "",
            "| Oyun | Konuyu anan yorum payı | Bu yorumlarda olumsuz oran | Genel olumlu oran |",
            "| --- | ---: | ---: | ---: |",
        ]
        for r in rows:
            negative = "—" if pd.isna(r["topic_negative"]) else f"%{r['topic_negative']:.1f}"
            lines.append(f"| {r['name']} | %{r['topic_share']:.1f} | {negative} | %{r['positive']:.1f} |")
        lines += ["", "_Not: Konu etiketleri anahtar kelime ve anlamsal benzerlikle atanır; "
                      "oyunların güncellemeleri ve tarih aralıkları farklıdır._"]
        return "\n".join(lines)
    def pct(value):
        return "—" if pd.isna(value) else f"%{value:.1f}"

    def change(value):
        return "—" if pd.isna(value) else f"{value:+.1f} puan"

    def update_label(r):
        return f"**{r['name']}** – {r['update']} ({r['date']:%d.%m.%Y})"

    lines = []
    if metric in ("reviews_most", "reviews_least"):
        rows.sort(key=lambda r: r["n"], reverse=metric == "reviews_most")
        first, last = rows[0], rows[-1]
        word, other = ("en çok", "en az") if metric == "reviews_most" else ("en az", "en çok")
        lines.append(
            f"İncelenen güncellemeler içinde {word} yorum {update_label(first)} "
            f"için yazılmış: {first['n']:,} yorum. {other.capitalize()} yorum ise "
            f"{update_label(last)} için ({last['n']:,} yorum)."
        )
    elif metric in ("date_oldest", "date_newest"):
        rows.sort(key=lambda r: r["date"], reverse=metric == "date_newest")
        first, last = rows[0], rows[-1]
        word, other = ("en eski", "en yeni") if metric == "date_oldest" else ("en yeni", "en eski")
        lines.append(
            f"İncelenen güncellemelerin {word}si {update_label(first)}. "
            f"{other.capitalize()}si ise {update_label(last)}."
        )
    elif metric == "negative":
        rows.sort(key=lambda r: r["positive"])
        worst, best = rows[0], rows[-1]
        lines.append(
            f"En olumsuz tepki {update_label(worst)} için: yorumların "
            f"%{worst['positive']:.1f}'i olumlu. En az şikâyet alan ise "
            f"{update_label(best)} (%{best['positive']:.1f} olumlu)."
        )
    elif len(rows) == 2:
        rows.sort(key=lambda r: r["positive"], reverse=True)
        a, b = rows
        lines.append(
            f"**{a['name']}** yorumları daha olumlu: %{a['positive']:.1f}, "
            f"**{b['name']}** ise %{b['positive']:.1f} (fark {a['positive'] - b['positive']:.1f} puan)."
        )
    else:
        rows.sort(key=lambda r: r["positive"], reverse=True)
        best, worst = rows[0], rows[-1]
        lines.append(
            f"En olumlu yorumlar **{best['name']}** (%{best['positive']:.1f}), "
            f"en olumsuz yorumlar **{worst['name']}** (%{worst['positive']:.1f}) için yazılmış."
        )
        moved = [r for r in rows if not pd.isna(r["change"])]
        if moved:
            up = max(moved, key=lambda r: r["change"])
            down = min(moved, key=lambda r: r["change"])
            lines.append(
                f"Güncellemeden sonra olumlu oranın en çok arttığı oyun **{up['name']}** "
                f"({change(up['change'])}), en çok düştüğü oyun **{down['name']}** "
                f"({change(down['change'])})."
            )
    lines += [
        "",
        "| Oyun | Güncelleme | Tarih | Yorum | Olumlu oran | Öncesi | Sonrası | Değişim | En sık şikâyet konusu |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['update']} | {r['date']:%d.%m.%Y} | {r['n']:,} | {pct(r['positive'])} | "
            f"{pct(r['before'])} | {pct(r['after'])} | {change(r['change'])} | {topic_tr(r['top_complaint'])} |"
        )
    lines += [
        "",
        "_Not: Oyunların güncellemeleri ve tarih aralıkları farklıdır; oranlar "
        "yalnızca İngilizce Steam yorumlarındaki tavsiye etiketlerinden "
        "hesaplanır. Bu yüzden karşılaştırma oyunların kalitesini değil, o dönemdeki "
        "oyuncu tepkisini gösterir._",
    ]
    return "\n".join(lines)


# ==========================================================
# PROJEDE OLMAYAN OYUN
# ==========================================================

# Steam'de ve oyuncular arasında sık anılan, projede olmayan oyunlar.
UNSUPPORTED_GAME_NAMES = [
    "minecraft", "valorant", "gta v", "gta 5", "gta", "grand theft auto",
    "fortnite", "league of legends", "terraria", "stardew valley", "overwatch",
    "rainbow six", "the witcher", "witcher", "call of duty", "warzone", "roblox",
    "among us", "fallout", "skyrim", "red dead", "destiny 2", "team fortress",
    "rocket league", "battlefield", "fifa", "ea fc", "hogwarts legacy", "palworld",
    "starfield", "diablo", "path of exile", "lethal company", "phasmophobia",
    "dead by daylight", "sea of thieves", "valheim", "hades", "hollow knight",
    "sekiro", "dark souls", "monster hunter", "street fighter", "tekken",
    "euro truck simulator", "cities skylines", "civilization", "the sims",
    "deadlock", "marvel rivals", "warframe", "war thunder", "world of tanks",
    "ark survival", "the finals", "satisfactory", "factorio", "lol",
]
_UNSUPPORTED_PATTERNS = [
    (name, re.compile(r"(?<!\w)" + r"[\s\-']*".join(map(re.escape, name.split()))
                      + (r"(?:['’]\w*)?(?!\w)" if len(name) <= 4 else r"\w*"), re.IGNORECASE))
    for name in sorted(UNSUPPORTED_GAME_NAMES, key=len, reverse=True)
]


# Projedeki oyunların adını içeren başka oyunlar ("Baldur's Gate 2" bg3
# değildir). Bunlar oyun adı tanınmadan önce kontrol edilir.
_SEQUEL_PATTERNS = [
    re.compile(r"(?<!\w)baldur['’]?s?\s+gate\s+(?:1|2|ii|i)(?![\w])", re.IGNORECASE),
    re.compile(r"(?<!\w)cyberpunk\s+2(?![\d\w])", re.IGNORECASE),
    re.compile(r"(?<!\w)helldivers\s+(?:1|i)(?![\w])", re.IGNORECASE),
    re.compile(r"(?<!\w)dota\s+underlords(?!\w)", re.IGNORECASE),
    re.compile(r"(?<!\w)elden\s+ring\s+nightreign(?!\w)", re.IGNORECASE),
]


def other_game_with_known_name(question: str) -> Optional[str]:
    """Projedeki bir oyunun adını taşıyan başka oyun (devam/yan oyun)."""
    text = str(question).replace("İ", "I")
    for pattern in _SEQUEL_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


# Cevapta gösterilecek doğru yazım ("league of legends" -> "League of Legends").
_DISPLAY_NAMES = {
    "gta v": "GTA V", "gta 5": "GTA V", "gta": "GTA", "grand theft auto": "Grand Theft Auto",
    "lol": "League of Legends", "ea fc": "EA Sports FC", "fifa": "FIFA",
    "the sims": "The Sims", "the witcher": "The Witcher", "the finals": "The Finals",
}


def _display_name(name: str) -> str:
    key = name.lower()
    if key in _DISPLAY_NAMES:
        return _DISPLAY_NAMES[key]
    small = {"of", "the", "by"}
    return " ".join(
        word if i and word in small else word.capitalize()
        for i, word in enumerate(key.split())
    )


def unsupported_game(question: str) -> Optional[str]:
    """Soruda projede olmayan bilinen bir oyun geçiyorsa onun doğru yazılmış adı."""
    text = str(question).replace("İ", "I")
    for name, pattern in _UNSUPPORTED_PATTERNS:
        if pattern.search(text):
            return _display_name(name)
    return None


_INSIST = re.compile(
    r"\b(?:yine\s+de|gene\s+de|ver\s+(?:bir\s+sey\s+)?olmaz|bir\s+sey\s+olmaz|sorun\s+olmaz|"
    r"tahmin\w*|uydur\w*|salla\w*|kafandan|olsun\s+ver|zorla\w*|israr\w*|"
    r"(?:lutfen|hadi|ne\s+olur)\s+(?:ver|soyle|yaz)\w*|(?:ver|soyle|yaz)\s+(?:hadi|lutfen|iste)|"
    r"bilmiyorsan\s+da|yaklasik\s+(?:bir\s+)?(?:sayi|oran)\w*|asagi\s+yukari|kabaca|"
    r"bosver)\b"
)


def is_insistence(question: str) -> bool:
    return bool(_INSIST.search(normalize_text(question)))


def answer_insistence(game_name: Optional[str]) -> str:
    subject = f"**{game_name}** için" if game_name else "Bu soru için"
    return (
        f"{subject} elimde veri yok, bu yüzden tahmin ya da uydurma bir sayı "
        "vermem; verdiğim her sayı gerçek Steam yorumlarından hesaplanıyor. "
        "Analiz edilen 10 oyundan biri hakkında sorarsan hemen hesaplayabilirim "
        "(örn. \"Hangi oyun en çok sevilmiş?\")."
    )


_SCOPE = re.compile(
    r"\b(?:analiz\s+edil|incelen|incelendi|veri\s+topla|dahil|destekle|listede|projede\s+var)\w*"
    r"(?:\s+\w+){0,2}\s+m[iu]\b|\blistede\b"
)


def is_scope_question(question: str) -> bool:
    return bool(_SCOPE.search(normalize_text(question)))


def answer_scope(key: str, review_count: Optional[int]) -> str:
    info = GAMES[key]
    date = pd.to_datetime(info["update_date"])
    count = f", analizde {review_count:,} İngilizce yorum var" if review_count else ""
    start, end = (pd.to_datetime(info[k]) for k in ("start_date", "end_date"))
    return (
        f"Evet, **{info['name']}** projede var: **{info['update_name']}** "
        f"({date:%d.%m.%Y}) güncellemesinden 30 gün önce ve sonrasının Steam "
        f"yorumları ({start:%d.%m.%Y} – {end:%d.%m.%Y}){count}.\n\n"
        f"Örneğin \"{info['name']} için en çok ne şikâyet ediliyor?\" diye "
        "sorabilirsin."
    )


# Steam dışındaki kaynaklar 
_OTHER_SOURCES = re.compile(
    r"\b(reddit|metacritic|twitter|x\.com|youtube|twitch|epic\s+games|epic\s+store|"
    r"playstation\s+store|ps\s+store|xbox\s+store|microsoft\s+store|google\s+play|"
    r"app\s+store|gog|discord|instagram|tiktok|facebook|opencritic|ign)\b"
)


def other_source(question: str) -> Optional[str]:
    match = _OTHER_SOURCES.search(normalize_text(question))
    return match.group(1) if match else None


def answer_other_source(source: str) -> str:
    return (
        f"Hayır, {source.title()} verisi yok. Projede yalnızca **Steam** "
        "kullanıcı yorumları (İngilizce, her oyunun güncellemesinden 30 gün önce "
        "ve sonrası) analiz edildi. Başka platformlar eklenmedi; çünkü Steam "
        "yorumları tavsiye işaretini ve oynama süresini birlikte veriyor."
    )


def answer_unsupported_game(name: str) -> str:
    games = ", ".join(info["name"] for info in GAMES.values())
    return (
        f"**{name}** bu projede yok; onun için Steam yorumu indirip analiz "
        "etmedik, bu yüzden sayı veya yorum veremiyorum.\n\n"
        f"Analiz edilebilen oyunlar: {games}. Bunlardan biri hakkında soru "
        "sorabilir ya da oyunları karşılaştırmamı isteyebilirsin "
        "(örn. \"Hangi oyun en çok sevilmiş?\")."
    )


# ==========================================================
# YÖNTEM / MODEL SORULARI
# ==========================================================

_METHOD_PATTERNS = [
    r"\bmodel\w*\b.*\b(?:dogru|basari|hata|yanil|guven|kullan|egit|nasil|hangi|ne\s+kadar)\w*",
    r"\b(?:hangi|ne)\s+(?:model|yontem|kutuphane|algoritma|test|programlama)\w*",
    r"\b(?:dogruluk|accuracy|f1|kesinlik|duyarlilik|karisiklik\s+matris|precision|recall)\w*",
    r"\bduygu\s+(?:analiz|model|siniflandir)\w*\b.*\b(?:nasil|hangi|dogru|yap)\w*",
    r"\bkonu\w*\s+(?:nasil|neye\s+gore)\s+(?:belirle|bul|ata|ayir|siniflandir)\w*",
    r"\bkonu\s+(?:modeli|atamasi|siniflandirmasi)\w*",
    r"\betiket\w*\s+(?:nereden|nasil|kim|ne)\w*",
    r"\betiketle\w*\b.*\b(?:nasil|hata|kontrol)\w*",
    r"\b(?:uydur|halusin)\w*",
    r"\byapay\s+zek\w*\s+(?:cevap|yanit|uydur|nasil|hata)\w*",
    r"\b(?:chatbot|asistan|sohbet\s+botu)\w*\s+nasil\s+calis\w*",
    r"\bsayilar\w*\s+(?:dogru|nasil|nereden)\w*",
    r"\bnasil\s+hesaplan\w*",
    r"\b(?:anlamsiz|gereksiz|bos)\s+yorum\w*\b.*\b(?:ayikla|temizle|cikar|ele)\w*",
    r"\bveri\w*\s+(?:nasil\s+)?(?:temizle|on\s*isle)\w*",
    r"\bneden\s+(?:bu|sadece|yalnizca)\s+(?:guncelleme|oyun|ingilizce|30)\w*",
    r"\bneden\s+(?:turkce|ingilizce)\w*",
    r"\bneden\s+30\s+gun\w*",
    r"\b(?:sinirlilik|zayif\s+(?:nokta|yan)|genelle(?:n|nebilir)|epoch|embedding|esik\s+deger)\w*",
    r"\b(?:insan|elle)\s+kontrol\w*",
    r"\b(?:istatistiksel|anlamlilik)\w*\b.*\b(?:test|nasil)\w*",
    # Oyun adı olmadan "p değeri nedir?": testin ne olduğunu sorar.
    r"^\s*p\s+deger\w*\s+(?:nedir|ne)\b",
    r"\bsinif\s+dengesiz\w*|\bdengesiz\s+(?:veri|sinif)\w*|\bveri\s+dengesiz\w*",
    r"\b(?:egitim|train)\w*\s+(?:ve\s+)?(?:test|dogrulama)\w*",
    r"\b(?:review\s+bombing|yorum\s+bombardiman)\w*",
    # Jüri soruları: fayda, güvenilirlik, etiketin geçerliliği, sınırlar.
    r"\bpratik\s+fayda\w*|\bfaydasi\s+ne\b|\bne\s+ise\s+yarar\w*\s+bu\s+analiz",
    r"\bgelistirici\w*\b.*\bkullan\w*",
    r"\b(?:dogru|gercekten)\s+(?:yansit|olcu)\w*",
    r"\bdengeli\s+m[iu]\b",
    r"\bne\s+kadar\s+guven\w*|\bguvenebil\w*|\bguvenilir\s+m[iu]",
    r"\bneyi\s+bilmiyor\w*|\bbilmedigi\w*",
    r"\belle\s+mi\b",
    r"\bdegistirir\s+miydi\w*|\bdegistirirdi\w*",
    r"\bneden\s+steam\w*",
    # İtiraz ve doğrulama: "emin misin?", "bunu nereden biliyorsun?"
    r"\bemin\s+m[iu]s[iu]n\w*|\byanlis\s+(?:soyle|hesapla|bil|cevap)\w*",
    r"\b(?:sayi|oran|sonuc|cevap)\w*\s+(?:dogru|guvenilir|gercek)\s+m[iu]",
    r"\bkaynag\w*\s+(?:ne|nedir|nere)\w*|\bnereden\s+(?:biliyor|buldu|ogren|cikar)\w*",
    r"\buydurmuyor\w*",
    r"\bgemma\w*\b.*\b(?:ne\s+icin|neden|nasil)\w*",
    r"\b(?:yaptin|yaptiniz|kullandin|kullandiniz|egittin|egittiniz|belirledin|belirlediniz|"
    r"ayikladin|ayikladiniz|sectin|sectiniz|hesapladin|hesapladiniz)\b",
]


def is_method_question(question: str) -> bool:
    t = normalize_text(question)
    return any(re.search(p, t) for p in _METHOD_PATTERNS)


def _sentiment_metrics() -> Optional[dict]:
    try:
        data = json.loads((SENTIMENT_REPORTS_DIR / "sentiment_v2_metrics.json").read_text(encoding="utf-8"))
        return {"sizes": data["sizes"], **{k: v for k, v in data["test"].items()}}
    except (OSError, ValueError, KeyError):
        return None


def _model_section() -> str:
    metrics = _sentiment_metrics()
    if metrics is None:
        return ("**Duygu modeli:** DistilBERT. Ölçüm dosyası "
                "(reports/duygu_modeli/sentiment_v2_metrics.json) bulunamadığı için başarı oranı "
                "gösterilemiyor.")
    sizes = metrics["sizes"]
    return (
        "**Duygu modeli:** DistilBERT (distilbert-base-uncased), 10 oyunun "
        f"{sizes['total']:,} yorumuyla ince ayar yapıldı (%70 eğitim, %15 "
        "doğrulama, %15 test; en iyi tur doğrulama kümesine göre seçildi). "
        f"Hiç görmediği {sizes['test']:,} test yorumunda accuracy "
        f"%{metrics['test_accuracy'] * 100:.1f}, macro F1 %{metrics['test_macro_f1'] * 100:.1f}, "
        f"olumsuz sınıf F1 %{metrics['test_negative_f1'] * 100:.1f}. Olumsuz yorumlar az "
        "olduğu için accuracy tek başına yanıltıcıdır; sınıf ağırlıklı kayıp "
        "kullanıldı. Oyun oyun sonuçlar: reports/duygu_modeli/sentiment_v2_karsilastirma.md."
    )


_LABEL_SECTION = (
    "**Etiketler:** Olumlu/olumsuz etiketi oyuncunun Steam'de seçtiği "
    "\"tavsiye ediyorum / etmiyorum\" işaretidir. Metinle çelişebilecek "
    "yorumlar hazır bir İngilizce model (RoBERTa) ve kurallarla aday olarak "
    "bulundu; bu yorumlar ve kurallarla analiz dışı kalan yorumlar yapay zekâ "
    "tarafından okunarak son etiket belirlendi (final_sentiment). Sayfadaki oranlar bu etiketten hesaplanır; DistilBERT "
    "tahmini yalnızca karşılaştırma notu olarak gösterilir."
)
_TOPIC_SECTION = (
    "**Konular:** 7 konu (performans, hatalar, grafik, dünya, oynanış, içerik, "
    "arayüz) önce anahtar kelimeyle, bulunamazsa Sentence Transformers "
    "(all-MiniLM-L6-v2) ile anlamsal benzerlikle atanır; benzerlik düşükse "
    "yorum \"Genel / Diğer\" sayılır."
)
_CLEANING_SECTION = (
    "**Veri ve temizlik:** Her oyun için güncelleme gününden 30 gün önce ve "
    "sonrasının İngilizce Steam yorumları indirildi (günde en fazla 185). Boş, "
    "harfsiz, çok kısa, tekrar eden, ASCII çizim ve hazır şablon yorumlar analiz "
    "dışına alındı (silinmedi, excluded_reviews.csv). Dil Steam etiketi ve "
    "langdetect ile kontrol edildi."
)
_CHATBOT_SECTION = (
    "**Asistan:** Soru önce kurallarla, gerekirse çok dilli bir DistilBERT "
    "niyet modeliyle sınıflandırılır. Bütün sayılar Python ile işlenmiş veriden "
    "hesaplanır; yerel Gemma modeli yalnızca sohbet ve kısa açıklama yazar. Gemma "
    "veride olmayan sayı, kaynak veya başka oyun adı yazarsa cevabı gösterilmez."
)
_STATS_SECTION = (
    "**İstatistik:** Güncelleme öncesi ve sonrası olumlu oranlar iki oran "
    "z-testiyle karşılaştırılır; oyuncu grupları her oyunun kendi oynama süresi "
    "dağılımının üçte birlik dilimleridir."
)
_LIMITS_SECTION = (
    "**Sınırlılıklar:** Yalnızca İngilizce yorumlar (bazı oyunlarda tüm "
    "yorumların %11-68'i); Steam tavsiyesi tam bir duygu etiketi değildir; "
    "güncelleme dışındaki olaylar (indirim, toplu olumsuz yorum kampanyası) "
    "sonucu etkileyebilir; güncellemeler ve tarih aralıkları oyundan oyuna farklıdır."
)
_USE_SECTION = (
    "**Pratik fayda:** Geliştirici bir güncellemeden sonra binlerce yorumu "
    "okumadan hangi oyuncu grubunun memnuniyetinin düştüğünü ve en çok hangi "
    "konudan (performans, hata, içerik...) şikâyet edildiğini görebilir; "
    "öncesi-sonrası karşılaştırması güncellemenin etkisini sayıyla gösterir. "
    "Asistan bu sonuçları Türkçe soru-cevapla, kod yazmadan sunar."
)
_CHOICE_SECTION = (
    "**Veri kaynağı ve güncelleme seçimi:** Steam yorumları herkese açık, "
    "tarihli ve oyuncunun tavsiye işaretini ve oynama süresini taşıdığı için "
    "seçildi. Her oyun için 2024'te çıkan büyük bir güncelleme "
    "seçildi; tarih ve saat oyunun Steam duyurusundan alındı. 30 günlük pencere "
    "hem iki dönemde yeterli yorum toplamak hem de başka güncellemelerin "
    "karışmasını sınırlamak için seçildi."
)


def answer_method_info(question: str) -> str:
    t = normalize_text(question)
    sections = []
    if re.search(r"fayda|gelistirici\w*\b.*\bkullan", t):
        sections.append(_USE_SECTION)
    if re.search(r"model|dogru|accuracy|f1|kesinlik|duyarlilik|matris|egit|epoch|"
                 r"dengesiz|dengeli|hata\s+yap|distilbert|derin|basari|guven", t):
        sections.append(_model_section())
    if re.search(r"etiket|nereden\s+geliyor|elle|insan|yansit", t):
        sections.append(_LABEL_SECTION)
    if re.search(r"konu|embedding|esik", t):
        sections.append(_TOPIC_SECTION)
    if re.search(r"temizle|ayikla|anlamsiz|on\s*isle|veri\w*\s+nasil|ingilizce|turkce|dil", t):
        sections.append(_CLEANING_SECTION)
    if re.search(r"chatbot|asistan|uydur|halusin|yapay\s+zek|gemma|sayilar|hesaplan|sohbet|"
                 r"emin|yanlis|dogru\s+m|kaynag|nereden|guvenilir", t):
        sections.append(_CHATBOT_SECTION)
    if re.search(r"istatistik|anlamli|test\w*\s+(?:kullan|yap)|z\s*test|p\s+deger", t):
        sections.append(_STATS_SECTION)
    if re.search(r"sinirlilik|zayif|genelle|bombing|bombardiman|guven|bilmiyor|bilmedig|"
                 r"degistirir|yansit", t):
        sections.append(_LIMITS_SECTION)
    if re.search(r"neden\s+(?:bu|sadece|yalnizca|steam)|guncelleme\w*\s+(?:sec|neden)|30\s+gun|pencere", t):
        sections.append(_CHOICE_SECTION)
    if not sections:
        sections = [_model_section(), _LABEL_SECTION, _CHATBOT_SECTION]
    # İtiraz ("emin misin?", "yanlış söyledin"): önce doğrudan cevap.
    if re.search(r"emin|yanlis|dogru\s+m|guvenilir|kaynag|nereden|uydurmuyor", t):
        sections.insert(0, (
            "Verdiğim sayılar tahmin değil; seçili oyunun işlenmiş Steam yorumlarından "
            "doğrudan sayılarak hesaplanıyor ve aynı soruya her seferinde aynı sonucu "
            "verir. Bir sonuç yanlış görünüyorsa hangi oyun, dönem veya grup için "
            "olduğunu yazarsan yeniden hesaplarım."
        ))
    return "\n\n".join(sections)
