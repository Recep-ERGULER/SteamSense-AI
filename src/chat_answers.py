# ==========================================================================
# chat_answers.py — Veriden cevap hesaplayan fonksiyonlar
# --------------------------------------------------------------------------
# Filtrelenmiş yorum tablosundan sayı, oran, z-testi, şikâyet ve konu dağılımı,
# örnek yorum ve karşılaştırma raporu metinlerini üretir. Model çağırmaz.
# ==========================================================================

import math
import re
from typing import Optional
import pandas as pd
from src.text_utils import normalize_text
from src.chat_common import GENERAL_TOPIC, NOTES_MARKER, SEGMENTS, TOPIC_NAMES, active_game, negative_rate, positive_rate, sent_col, topic_tr
from src.chat_parsing import MAX_SAMPLE_COUNT


# ==========================================================
# ORTAK FİLTRELEME
# ==========================================================

def filter_data(
    df: pd.DataFrame,
    segment: Optional[str] = None,
    period: Optional[str] = None,
    sentiment: Optional[str] = None,
    topic: Optional[str] = None,
) -> pd.DataFrame:
    result = df.copy()

    if segment is not None:
        result = result[result["player_segment"] == segment]

    if period is not None:
        result = result[result["period"] == period]

    if sentiment is not None:
        result = result[result[sent_col(result)] == sentiment]

    if topic is not None:
        result = result[result["topic"] == topic]

    return result


def sentiment_percentages(df: pd.DataFrame):
    return positive_rate(df), negative_rate(df)


def model_sentiment_note(filtered: pd.DataFrame) -> str:

    if "predicted_sentiment" not in filtered.columns or filtered.empty:
        return ""

    predicted = filtered["predicted_sentiment"].astype(str).str.strip().str.lower()
    actual = filtered[sent_col(filtered)].astype(str).str.strip().str.lower()
    valid = predicted.isin(["positive", "negative"])

    if not valid.any():
        return ""

    predicted = predicted[valid]
    model_positive = predicted.eq("positive").mean() * 100
    agreement = predicted.eq(actual[valid]).mean() * 100

    
    return (
        "\n\n_Duygu modeli (DistilBERT) aynı yorumların metninden "
        f"%{model_positive:.2f} olumlu tahmin ediyor; "
        f"duygu etiketiyle uyumu %{agreement:.2f} "
        "(modelin eğitimde gördüğü yorumlar da dahil)._"
    )


def _filter_description(
    segment=None,
    period=None,
    sentiment=None,
    topic=None,
):
    parts = []

    if segment:
        parts.append(segment)

    if period:
        parts.append(period)

    if sentiment == "Positive":
        parts.append("olumlu")

    elif sentiment == "Negative":
        parts.append("olumsuz")

    if topic:
        parts.append(topic)

    if not parts:
        return "Tüm veri setinde"

    return " • ".join(parts) + " filtresinde"


# CEVAP ÜRETİCİLER
def answer_review_count(
    df,
    segment=None,
    period=None,
    sentiment=None,
    topic=None,
):
    filtered = filter_data(
        df,
        segment=segment,
        period=period,
        sentiment=sentiment,
        topic=topic,
    )

    description = _filter_description(
        segment=segment,
        period=period,
        sentiment=sentiment,
        topic=topic,
    )

    count = len(filtered)

    # Kullanıcı filtre vermediyse sadece toplamı söyle.
    if not any([segment, period, sentiment, topic]):
        return (f"Analiz edilen veri setinde toplam {len(df):,} Steam yorumu bulunmaktadır.")

    # Filtrenin toplam veri içindeki payı.
    percentage = (count / len(df) * 100
        if len(df) > 0
        else 0.0
    )

    return (
        f"{description} {count:,} yorum bulunmaktadır. "
        f"Bu sayı tüm analiz verisinin %{percentage:.2f}'sine karşılık gelir."
    )


def answer_overall_sentiment(df, period=None):
    filtered = filter_data(df, period=period)

    if filtered.empty:
        return "Bu filtreye uygun yorum bulunamadı."

    # Oranları yalnızca geçerli duygu etiketlerinden hesapla.
    labels = filtered[sent_col(filtered)].astype(str).str.strip().str.lower()
    valid = labels.isin(["positive", "negative"])
    labels = labels[valid]

    if labels.empty:
        return "Bu filtrede geçerli duygu etiketi bulunamadı."

    positive = labels.eq("positive").mean() * 100
    negative = labels.eq("negative").mean() * 100

    scope = period if period else "Tüm dönemler"

    answer = (
        "**Steam yorumlarının genel değerlendirmesi**\n\n"
        f"{scope} kapsamında {len(filtered):,} yorum bulunuyor. "
        f"Geçerli duygu etiketi bulunan {len(labels):,} yorumun "
        f"%{positive:.2f}'si olumlu, %{negative:.2f}'si olumsuz.\n\n"
    )

    if positive > negative:
        answer += "Bu örneklemde olumlu etiketler daha fazla. "
    elif negative > positive:
        answer += "Bu örneklemde olumsuz etiketler daha fazla. "
    else:
        answer += "Bu örneklemde olumlu ve olumsuz etiketlerin oranı eşit. "

    notes = (
        "Bu etiketler oyuncuların oyunu tavsiye edip etmediğini gösterir; "
        "doğrudan güncellemeye verilmiş oylar değildir. "
        "Bu nedenle yalnızca bu oranlardan güncellemenin beğenildiği "
        "veya memnuniyeti artırdığı kesin olarak söylenemez."
    )

    return answer.rstrip() + model_sentiment_note(filtered) + NOTES_MARKER + notes


def two_proportion_p_value(before, after):
    
    def counts(frame):
        labels = frame[sent_col(frame)]
        valid = labels.isin(["Positive", "Negative"])
        return int(valid.sum()), int(labels[valid].eq("Positive").sum())

    n1, x1 = counts(before)
    n2, x2 = counts(after)

    if n1 == 0 or n2 == 0:
        return None
    pooled = (x1 + x2) / (n1 + n2)
    variance = pooled * (1 - pooled) * (1 / n1 + 1 / n2)

    if variance <= 0:
        return None
    z = (x2 / n2 - x1 / n1) / math.sqrt(variance)
    return math.erfc(abs(z) / math.sqrt(2))


def format_p_value(p_value):
    if p_value is None:
        return "hesaplanamaz"
    if p_value < 0.001:
        return "p < 0.001"
    return f"p = {p_value:.3f}"


def significance_text(p_value):
    if p_value is None:
        return "İstatistiksel test yapılamadı."
    verdict = (
        "istatistiksel olarak anlamlı"
        if p_value < 0.05
        else "istatistiksel olarak anlamlı değil"
    )
    return (
        f"İki oran z-testi: {format_p_value(p_value)}; "
        f"fark %5 düzeyinde {verdict}."
    )


def answer_before_after(df, segment=None):
    """Güncelleme öncesi/sonrası olumlu oranını, istenirse tek segmentte karşılaştırır."""
    before = filter_data(
        df,
        segment=segment,
        period="Güncelleme Öncesi",
    )
    after = filter_data(
        df,
        segment=segment,
        period="Güncelleme Sonrası",
    )

    if before.empty or after.empty:
        scope = f"{segment} grubunda" if segment else "Veride"
        return (
            f"{scope} iki dönemin birinde yorum bulunmadığı için "
            "karşılaştırma yapılamadı "
            f"(öncesi: {len(before):,}, sonrası: {len(after):,} yorum)."
        )

    before_positive, before_negative = sentiment_percentages(before)
    after_positive, after_negative = sentiment_percentages(after)
    difference = after_positive - before_positive

    if difference > 0:
        change_text = (f"olumlu yorum oranı {difference:.2f} yüzde puan artmıştır"
                       )
    elif difference < 0:
        change_text = (f"olumlu yorum oranı {abs(difference):.2f} yüzde puan azalmıştır")
    else:
        change_text = "olumlu yorum oranı değişmemiştir"

    heading = f"**{segment}** grubu için:\n\n" if segment else ""

    return (
        heading
        + f"Güncelleme öncesinde {len(before):,} yorum vardır: "
        f"%{before_positive:.2f} olumlu, "
        f"%{before_negative:.2f} olumsuz.\n\n"
        f"Güncelleme sonrasında {len(after):,} yorum vardır: "
        f"%{after_positive:.2f} olumlu, "
        f"%{after_negative:.2f} olumsuz.\n\n"
        f"Sonuç olarak {change_text}.\n\n"
        + significance_text(two_proportion_p_value(before, after))
    )


def answer_segment_sentiment(
    df,
    segment=None,
    period=None,
    requested_sentiment=None,
):
    if segment is None:
        return (
            "Hangi oyuncu grubunu incelemek istediğini belirtir misin? "
            "Düşük, Orta veya Yüksek Oynama Süresi grubunu sorabilirsin."
        )

    filtered = filter_data(
        df,
        segment=segment,
        period=period,
    )

    if len(filtered) == 0:
        return "Bu filtrelere uygun yorum bulunamadı."

    positive, negative = sentiment_percentages(
        filtered
    )

    period_text = (f", {period.lower()} dönemde" if period else "")

    if requested_sentiment == "Negative":
        return (
            f"{segment} grubunda{period_text} "
            f"{len(filtered):,} yorum bulunmaktadır. "
            f"Bu yorumların %{negative:.2f}'si olumsuzdur."
        ) + model_sentiment_note(filtered)

    if requested_sentiment == "Positive":
        return (
            f"{segment} grubunda{period_text} "
            f"{len(filtered):,} yorum bulunmaktadır. "
            f"Bu yorumların %{positive:.2f}'si olumludur."
        ) + model_sentiment_note(filtered)

    return (
        f"{segment} grubunda{period_text} "
        f"{len(filtered):,} yorum bulunmaktadır. "
        f"Olumlu yorum oranı %{positive:.2f}, "
        f"olumsuz yorum oranı %{negative:.2f}'dir."
    ) + model_sentiment_note(filtered)


def answer_segment_comparison(
    df,
    period=None,
):
    filtered = filter_data(df, period=period)

    results = []

    for segment in SEGMENTS.values():
        segment_df = filtered[filtered["player_segment"] == segment]

        if len(segment_df) == 0:
            continue

        positive, negative = sentiment_percentages(segment_df)

        results.append(
            {
                "segment": segment,
                "positive": positive,
                "negative": negative,
                "count": len(segment_df),
            }
        )

    if not results:
        return "Karşılaştırılabilecek segment verisi bulunamadı."

    results = sorted(results,key=lambda x: x["positive"],reverse=True)

    lines = []

    for item in results:
        lines.append(
            f"- {item['segment']}: "
            f"{item['count']:,} yorum, "
            f"%{item['positive']:.2f} olumlu, "
            f"%{item['negative']:.2f} olumsuz"
        )

    best = results[0]
    worst = results[-1]

    period_text = (f"{period} için " if period else "")

    return (
        period_text
        + ("o" if period_text else "O")
        + "yuncu gruplarının sonuçları:\n\n"
        + "\n".join(lines)
        + f"\n\nEn yüksek olumlu oran "
        + f"{best['segment']} grubundadır "
        + f"(%{best['positive']:.2f}). "
        + f"En düşük olumlu oran ise "
        + f"{worst['segment']} grubundadır "
        + f"(%{worst['positive']:.2f})."
    )


def answer_top_complaints(
    df,
    segment=None,
    period=None,
):
    filtered = filter_data(
        df,
        segment=segment,
        period=period,
        sentiment="Negative",
    )

    if len(filtered) == 0:
        return ("Bu filtrelere uygun olumsuz yorum bulunamadı.")

    classified = filtered[
        filtered["topic"] != GENERAL_TOPIC
    ]

    general_count = len(filtered) - len(classified)

    if len(classified) == 0:
        return (
            f"{_filter_description(segment, period)} "
            f"{len(filtered):,} olumsuz yorum bulunmaktadır ancak "
            f"bu yorumların hiçbirine güvenilir belirgin konu etiketi atanamamıştır."
        )

    counts = classified["topic"].value_counts()

    # BÜTÜN belirgin kategorileri gösteriyoruz.
    # Böylece sayıların toplamı classified sayısına eşit olur.
    lines = []

    for topic_name, count in counts.items():
        percentage = count / len(classified) * 100
        lines.append(
            f"- {topic_tr(topic_name)}: {count:,} yorum (%{percentage:.1f})"
        )

    top_count = int(counts.iloc[0])
    top_percentage = top_count / len(classified) * 100
    # Eşit sayıda yoruma sahip konuların hepsi birlikte yazılır;
    # aksi halde sıralamada önce gelen konu tek "en büyük" sanılır.
    top_topics = [topic_tr(name) for name, count in counts.items() if int(count) == top_count]

    if len(top_topics) == 1:
        top_sentence = (
            f"En fazla şikâyet edilen belirgin konu "
            f"{top_topics[0]} kategorisidir: "
            f"{top_count:,} yorum (%{top_percentage:.1f})."
        )
    else:
        top_sentence = (
            "En fazla şikâyet edilen belirgin konular eşit sayıdadır: "
            + ", ".join(top_topics)
            + f" (her biri {top_count:,} yorum, %{top_percentage:.1f})."
        )

    general_percentage = (general_count / len(filtered) * 100 if len(filtered) > 0 else 0.0)

    classified_percentage = (
        len(classified) / len(filtered) * 100
        if len(filtered) > 0
        else 0.0
    )

    return (
        f"{_filter_description(segment, period)} "
        f"{len(filtered):,} olumsuz yorum bulunmaktadır.\n\n"
        f"- Belirgin konu etiketi bulunan: "
        f"{len(classified):,} yorum (%{classified_percentage:.1f})\n"
        f"- {topic_tr(GENERAL_TOPIC)}: "
        f"{general_count:,} yorum (%{general_percentage:.1f})\n\n"
        f"Sınıflandırılabilen yorumlarda şikâyet dağılımı:\n\n"
        + "\n".join(lines)
        + "\n\n"
        + top_sentence
    )


def answer_topic_analysis(
    df,
    segment=None,
    period=None,
    sentiment=None,
    topic=None,
):
    filtered = filter_data(
        df,
        segment=segment,
        period=period,
        sentiment=sentiment,
    )

    if len(filtered) == 0:
        return ("Bu filtrelere uygun yorum bulunamadı.")

    if topic is not None:
        topic_count = int((filtered["topic"] == topic).sum())

        percentage = (
            topic_count / len(filtered) * 100
            if len(filtered) > 0
            else 0.0
        )

        return (
            f"{_filter_description(segment, period, sentiment)} "
            f"{len(filtered):,} yorum bulunmaktadır. "
            f"Bunların {topic_count:,} tanesi "
            f"{topic_tr(topic)} kategorisindedir "
            f"(%{percentage:.2f})."
        )

    counts = filtered["topic"].value_counts()

    lines = []

    for topic_name, count in counts.items():
        percentage = count / len(filtered) * 100
        lines.append(f"- {topic_tr(topic_name)}: " f"{count:,} yorum (%{percentage:.1f})")

    return (
        f"{_filter_description(segment, period, sentiment)} "
        f"toplam {len(filtered):,} yorum bulunmaktadır.\n\n"
        f"Konu dağılımı:\n\n"
        + "\n".join(lines)
    )


MIN_EXAMPLE_WORDS = 5

_SENTIMENT_TR = {"Positive": "Olumlu", "Negative": "Olumsuz"}


def _review_evaluation(row) -> str:
    """Bir yorumun veriden gelen değerlendirmesi: etiket, konu, oynama süresi.

    Değerlendirme dil modeline yazdırılmaz; hepsi işlenmiş CSV'deki
    sütunlardan okunur, böylece uydurma bilgi olmaz.
    """
    parts = []
    label = getattr(row, "final_sentiment", None)
    if label not in _SENTIMENT_TR:
        label = getattr(row, "steam_sentiment", None)
    if label in _SENTIMENT_TR:
        parts.append(f"Duygu: **{_SENTIMENT_TR[label]}**")
    topic = getattr(row, "topic", None)
    if isinstance(topic, str) and topic:
        parts.append(f"Konu: {topic_tr(topic)}")
    hours = pd.to_numeric(getattr(row, "playtime_hours", None), errors="coerce")
    if pd.notna(hours):
        segment = getattr(row, "player_segment", None)
        parts.append(f"{hours:,.1f} saat oynamış" + (f" ({segment})" if isinstance(segment, str) else ""))
    period = getattr(row, "period", None)
    if isinstance(period, str) and period:
        parts.append(period)
    return "📋 " + " · ".join(parts) if parts else "📋 Bu yorum için etiket bilgisi yok."


def _evaluation_summary(samples) -> str:
    column = sent_col(samples)
    labels = samples[column].astype(str) if column in samples.columns else pd.Series(dtype=str)
    positive = int(labels.eq("Positive").sum())
    negative = int(labels.eq("Negative").sum())
    text = f"**Değerlendirme:** Bu {len(samples)} yorumun {positive} tanesi olumlu, {negative} tanesi olumsuz."
    if "topic" in samples.columns:
        topics = samples["topic"].astype(str)
        topics = topics[topics.ne("General / Other") & topics.ne("nan")]
        if not topics.empty:
            top = topics.value_counts()
            text += f" En sık geçen konu: {topic_tr(top.index[0])} ({int(top.iloc[0])} yorum)."
    if "playtime_hours" in samples.columns:
        hours = pd.to_numeric(samples["playtime_hours"], errors="coerce").dropna()
        if not hours.empty:
            text += f" Yazanların oynama süresi {hours.min():,.1f}–{hours.max():,.1f} saat arasında."
    return text + (
        "\n\n_Duygu etiketi ve konu, işlenmiş veriden okundu; birkaç yorum bütün "
        "oyuncuların görüşünü temsil etmez._"
    )


def informative_example_mask(df) -> pd.Series:
    """Örnek olarak gösterilecek kadar dolu yorumlar (en az 5 kelime, bilgi içeren)."""
    words = df["review"].astype(str).str.split().str.len().fillna(0)
    mask = words >= MIN_EXAMPLE_WORDS
    if "is_informative" in df.columns:
        mask &= df["is_informative"].astype(str).str.strip().str.lower().ne("false")
    return mask


def answer_example_reviews(
    df,
    segment=None,
    period=None,
    sentiment=None,
    topic=None,
    count=3,
    translate=False,
    exclude_ids=None,
    popular=False,
    evaluate=False,
    only_ids=None,
):
    filtered = filter_data(
        df,
        segment=segment,
        period=period,
        sentiment=sentiment,
        topic=topic,
    )

    filter_total = len(filtered)

    if exclude_ids and "review_id" in filtered.columns:
        filtered = filtered[~filtered["review_id"].astype(str).isin(set(exclude_ids))]

    if only_ids and "review_id" in filtered.columns:
        order = {str(review_id): index for index, review_id in enumerate(only_ids)}
        chosen = filtered[filtered["review_id"].astype(str).isin(order)]
        if not chosen.empty:
            filtered = chosen.assign(
                shown_order=chosen["review_id"].astype(str).map(order)
            ).sort_values("shown_order")
            count = len(filtered)

    if len(filtered) == 0:
        return ("Bu filtrelere uygun örnek yorum bulunamadı.")

    requested = min(max(int(count), 1), MAX_SAMPLE_COUNT)
    # "it's cool", "GOAT" gibi içi boş yorumlar örnek olarak gösterilmez.
    # Yeterli sayıda dolu yorum yoksa tüm filtre kullanılır.
    pool = filtered[informative_example_mask(filtered)]
    if len(pool) < requested or only_ids:
        pool = filtered

    count = min(requested, len(pool))

    if popular and "votes_up" in pool.columns:
        votes = pd.to_numeric(pool["votes_up"], errors="coerce").fillna(0)
        samples = pool.assign(vote_rank=votes).sort_values("vote_rank", ascending=False, kind="stable").head(count)
    elif only_ids and "shown_order" in pool.columns:
        samples = pool.head(count)
    else:
        samples = pool.sample(
            n=count,
            random_state=42,
        )

    lines = []
    # Steam biçim etiketleri ([h1], [i], [hr] …) metinden temizlenir.
    reviews = [
        re.sub(r"\s+", " ", re.sub(r"\[/?[a-z0-9*]+(?:=[^\]]*)?\]", " ", str(row.review))).strip()
        for row in samples.itertuples()
    ]

    translations = [None] * len(reviews)
    # translate: False/None, True (= Türkçe) veya dil kodu ("en", "de" …)
    target = "tr" if translate is True else (translate or None)
    if target:
        # Çeviriler paralel yapılır ve önbelleğe yazılır; tekrar sorulunca anında gelir.
        from src.translator import translate_many, language_name, language_flag

        translations = translate_many(reviews, target)

    for index, (row, review, translated) in enumerate(
        zip(samples.itertuples(), reviews, translations),
        start=1,
    ):
        if len(review) > 700:
            review = review[:700] + "..."

        line = f"{index}. [review_id: {getattr(row, 'review_id', 'mevcut değil')}] {review}"
        if popular and hasattr(row, "vote_rank"):
            line += f" _(👍 {int(row.vote_rank)} faydalı oyu)_"
        if evaluate:
            line += "\n\n    " + _review_evaluation(row)

        if target:
            line += (
                f"\n\n    {language_flag(target)} **Çeviri ({language_name(target)}):** {translated}"
                if translated
                else "\n\n    _Çeviri yapılamadı (internet veya Ollama bağlantısını kontrol edin)._"
            )

        lines.append(line)

    description = _filter_description(
        segment,
        period,
        sentiment,
        topic,
    )
    total = f"{filter_total:,}".replace(",", ".")

    how = (
        "Steam'de en çok \"faydalı\" oyu alan"
        if popular and "votes_up" in samples.columns else "rastgele seçilen"
    )
    if description == "Tüm veri setinde":
        header = (f"Tüm veri setinden ({total} yorum) {how} " f"{count} gerçek Steam yorumu")
    else:
        header = (f"{description.removesuffix(' filtresinde')} filtresindeki {total} yorumdan "
            f"{how} {count} gerçek Steam yorumu")

    if target:
        header += f" ve {language_name(target)} çevirileri"

    if only_ids and "shown_order" in samples.columns:
        header = f"Önceki cevapta gösterilen {count} yorum"
    body = header + ":\n\n" + "\n\n".join(lines)
    if evaluate:
        body += "\n\n" + _evaluation_summary(samples)
    return body


def answer_comparison_report(df, question, segment=None):
    """Oranları Python hesaplar; modelin sayı üretmesine ihtiyaç yoktur."""
    periods = ["Güncelleme Öncesi", "Güncelleme Sonrası"]
    groups = [segment] if segment else list(SEGMENTS.values())
    notes = [
        "**Kaynak:** Aşağıdaki oranlar `final_sentiment` etiketinden hesaplandı: "
        "Steam'in tavsiye etiketi; metinle açıkça çelişen yorumlarda yapay zekânın "
        "metne göre verdiği etiket. Duygusu anlaşılamayan ve anlamsız yorumlar "
        "analiz dışıdır; DistilBERT tahminleri oranlarda kullanılmadı.",
        "Bunlar yorum oranlarıdır; bütün oyuncuların memnuniyet oranı değildir.",
    ]
    if "review_date" in df:
        dates = pd.to_datetime(df["review_date"], errors="coerce", utc=True).dropna()
        if not dates.empty:
            notes.append(f"Veride gözlenen yorum tarihleri: {dates.min():%Y-%m-%d} – {dates.max():%Y-%m-%d}. "
                         "Bu aralık yapılandırılmış indirme penceresini tek başına kanıtlamaz.")
    game = active_game()
    update_date = game.get("update_date")
    if update_date is not None:
        moment = game.get("update_time_utc")
        notes.append(
            f"Yapılandırılmış güncelleme tarihi: {update_date} "
            f"({game['name']}, {game['update_name']}"
            + (f"; dönem ayrımı {moment} UTC" if moment else "")
            + ")."
        )
    notes.append("Dönem ve oyuncu grupları işlenmiş CSV'deki etiketlerden alındı. "
                 "Kesin segmentasyon kuralı bu CSV'den doğrulanamaz; veri hazırlama koduna bakılmalıdır.")
    if "playtime_hours" in df:
        observed = []
        for group in groups:
            hours = pd.to_numeric(df.loc[df["player_segment"].eq(group), "playtime_hours"], errors="coerce").dropna()
            if not hours.empty:
                observed.append(f"{group}: {hours.min():.2f}–{hours.max():.2f} saat")
        if observed:
            notes.append("Gözlenen süre aralıkları (kesin eşik değerleri değildir): " + "; ".join(observed) + ".")

    def stats(frame):
        valid = frame[sent_col(frame)].isin(["Positive", "Negative"])
        n = int(valid.sum())
        positive = int(frame.loc[valid, sent_col(frame)].eq("Positive").sum())
        return n, positive / n * 100 if n else None

    def percent(value):
        return "Veri yok" if value is None else f"%{value:.2f}"

    lines = ["| Grup | Önce yorum | Önce olumlu | Sonra yorum | Sonra olumlu | Değişim (yüzde puan) | p-değeri | Anlamlı mı? |",
              "|---|---:|---:|---:|---:|---:|---:|:---:|"]
    changes = []
    cells = []
    for group in groups:
        frames = [filter_data(df, segment=group, period=period) for period in periods]
        (nb, pb), (na, pa) = [stats(frame) for frame in frames]
        delta = None if pb is None or pa is None else pa - pb
        delta_text = "Hesaplanamaz" if delta is None else f"{delta:+.2f}"
        p_value = two_proportion_p_value(frames[0], frames[1])
        significant = "—" if p_value is None else ("Evet" if p_value < 0.05 else "Hayır")
        lines.append(f"| {group} | {len(frames[0])} | {percent(pb)} | {len(frames[1])} | {percent(pa)} | {delta_text} "
                     f"| {format_p_value(p_value).removeprefix('p = ')} | {significant} |")
        if nb != len(frames[0]) or na != len(frames[1]):
            lines.append("")
            lines.append(f"{group}: Etiketi geçersiz/eksik yorumlar oran paydasından çıkarıldı "
                         f"(geçerli önce/sonra: {nb}/{na}).")
            lines.append("")
        if delta is not None:
            changes.append((group, delta))
        cells.append((group, frames))
    if changes:
        rising = [item for item in changes if item[1] > 0]
        falling = [item for item in changes if item[1] < 0]
        for candidates, label, empty in [
            (rising, "En fazla artış", "Karşılaştırılabilir gruplarda artış yok."),
            (falling, "En fazla azalış", "Karşılaştırılabilir gruplarda azalış yok."),
        ]:
            if candidates:
                extreme = max(abs(item[1]) for item in candidates)
                winners = [name for name, delta in candidates if abs(abs(delta) - extreme) < 1e-9]
                lines.append(f"\n{label}: {', '.join(winners)} ({extreme:.2f} yüzde puan).")
            else:
                lines.append("\n" + empty)
    else:
        lines.append("\nHer iki dönemde geçerli etiketi olan grup bulunamadığı için değişim hesaplanamadı.")

    subset = df[df["player_segment"].isin(groups)]
    notes.append("Anlamlılık: Her satırda güncelleme öncesi ve sonrası olumlu oranları iki oran "
                 "z-testiyle karşılaştırıldı; p < 0.05 ise fark %5 düzeyinde istatistiksel olarak anlamlı kabul edildi. "
                 "Güncelleme öncesi grupları küçük olduğu için küçük farklar anlamlı çıkmayabilir.")
    lines.append("\n**Seçilen grupların birleşik sonucu:**")
    for period in periods:
        frame = filter_data(subset, period=period)
        valid_count, ratio = stats(frame)
        lines.append(f"- {period}: {len(frame)} yorum; {valid_count} geçerli duygu etiketi; {percent(ratio)} olumlu.")
    lines.append("- " + significance_text(two_proportion_p_value(
        filter_data(subset, period=periods[0]), filter_data(subset, period=periods[1])
    )))

    t = normalize_text(question)
    include_examples = bool(re.search(r"ornek|gercek yorum|yorum kimlik", t))
    if re.search(r"konu|sikayet|begeni|neden", t):
        lines.append("\n**Gruplara ve dönemlere göre konu etiketleri:**")
        lines.append("Olumlu yorumdaki konu otomatik olarak beğeni nedeni, olumsuz yorumdaki konu da "
                     "kesin şikâyet nedeni sayılmaz. Aşağıda konu ile duygu etiketi birlikte özetlenir.")
        for group, frames in cells:
            for period, frame in zip(periods, frames):
                for label, tr_label in [("Positive", "Olumlu"), ("Negative", "Olumsuz")]:
                    part = frame[frame[sent_col(frame)].eq(label)]
                    topics = part["topic"].dropna()
                    known = topics[topics.isin(TOPIC_NAMES)]
                    counts = known.value_counts().head(3)
                    summary = "; ".join(f"{topic_tr(name)}: {count} ({count / len(part) * 100:.1f}%)" for name, count in counts.items())
                    lines.append(f"\n- {group} / {period} / {tr_label}: {len(part)} yorum. "
                                 + (summary or "Belirgin konu verisi yok.")
                                 + f" Belirgin konu dışı/eksik etiket: {len(part) - len(known)}. "
                                 "Konu yüzdelerinin paydası bu hücredeki tüm yorumlardır.")
                    if include_examples and not part.empty:
                        # En sık konuya ait kısa, deterministik bir örnek. Temsil iddiası yok.
                        candidates = part[part["topic"].eq(counts.index[0])] if len(counts) else part
                        row = candidates.iloc[0]
                        rid = row.get("review_id")
                        rid_text = "mevcut değil" if pd.isna(rid) else str(rid)
                        review = str(row["review"]).replace("\n", " ").strip()
                        excerpt = review[:400] + ("… [kısaltıldı]" if len(review) > 400 else "")
                        lines.append(f"  Örnek (review_id: {rid_text}; temsili örneklem değildir): {excerpt}")
    elif include_examples:
        lines.append("\n**Örnek yorumlar:**")
        for group, frames in cells:
            for period, frame in zip(periods, frames):
                lines.append(answer_example_reviews(df, segment=group, period=period, count=1))

    notes.append("\n**Yorumlama:** Genel olumlu oranın yükselmesi her grubun oranının yükseldiğini "
                 "göstermez. Grupların dönem içindeki ağırlıkları değiştiğinde birleşik oran da değişebilir. "
                 "Grupların ve dönemlerin büyüklükleri yukarıdaki tabloda görülür. "
                 "Önce/sonra gözlemsel karşılaştırması tek başına nedensellik kanıtlamaz; "
                 "oyuncu bileşimi, indirimler veya başka gelişmeler sonucu etkileyebilir. "
                 "Bu sonuçlar incelenen yorum örneklemiyle sınırlıdır. "
                 "Tavsiye etiketi oyunun tamamına yönelik olabilir; güncellemeye özel memnuniyet olarak sunulmamalıdır.")
    return "\n".join(lines) + NOTES_MARKER + "\n".join(notes)


# Bu modülün dışa açtığı adlar (chatbot.py hepsini yeniden dışa aktarır).
__all__ = [
    "filter_data",
    "informative_example_mask",
    "_review_evaluation",
    "_evaluation_summary",
    "MIN_EXAMPLE_WORDS",
    "sentiment_percentages",
    "model_sentiment_note",
    "_filter_description",
    "answer_review_count",
    "answer_overall_sentiment",
    "two_proportion_p_value",
    "format_p_value",
    "significance_text",
    "answer_before_after",
    "answer_segment_sentiment",
    "answer_segment_comparison",
    "answer_top_complaints",
    "answer_topic_analysis",
    "answer_example_reviews",
    "answer_comparison_report",
]

