# ==========================================================================
# app.py — Streamlit arayüzü (uygulamanın giriş noktası)
# --------------------------------------------------------------------------
# Dört sayfayı çizer: Genel Bakış, Oyuncu Segmentleri, Konu & Şikâyet ve
# Yorumlar. Kenar çubuğunda oyun seçilir; sağ üstteki 'Asistan'
# tuşu her sayfada açılan sohbet panelini getirir.
# Çalıştırma: streamlit run app.py
# ==========================================================================

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from config import GAMES, DEFAULT_GAME, SENTIMENT_COLUMN, get_game
from src.chatbot import ask_chatbot, load_data as load_reviews
from src.chat_common import negative_rate, positive_rate, positive_share, split_review_list, topic_tr
from src.conversation import ollama_status, warm_up_model
from src.chat_log import log_interaction
from src.stream_pacer import next_reveal, reconcile
from src.translator import (
    LANGUAGES,
    get_cached_translation,
    language_flag,
    language_name,
    translate,
    translate_many,
)
from src import ui_theme as ui
from src.ui_theme import esc, fmt_int, fmt_pct


# ==========================================================
# SAYFA AYARLARI
# ==========================================================

st.set_page_config(
    page_title="SteamSense AI",
    layout="wide",
    initial_sidebar_state="auto",
)

# Arayüz CSS'i Streamlit'in iç DOM yapısına bağlı (ör. stVerticalBlockBorderWrapper);
# başka sürümde asistan paneli sayfanın üstüne açılır ve sütunlar taşar. Bu yüzden
# requirements.txt ile aynı sürüm şart (genelde .venv yerine global Python ile
# çalıştırınca olur).
REQUIRED_STREAMLIT = "1.40.2"
if st.__version__ != REQUIRED_STREAMLIT:
    st.error(
        f"Bu uygulama Streamlit {REQUIRED_STREAMLIT} ile çalışır, ama şu an "
        f"{st.__version__} ile açıldı; arayüz bozuk görünür. Proje klasöründe "
        "sanal ortamla başlatın:\n\n"
        "`.venv\\Scripts\\python.exe -m streamlit run app.py`"
    )
    st.stop()

st.html(ui.CSS)

PERIOD_BEFORE = "Güncelleme Öncesi"
PERIOD_AFTER = "Güncelleme Sonrası"
GENERAL_TOPIC = "General / Other"
SEGMENT_ORDER = ["Düşük Oynama Süresi", "Orta Oynama Süresi", "Yüksek Oynama Süresi"]
PAGES = ["Genel Bakış", "Oyuncu Segmentleri", "Konu & Şikâyet", "Yorumlar",]


# CHATBOT ARKA PLAN İŞİ
@st.cache_resource
def get_chat_executor():
    return ThreadPoolExecutor(max_workers=1,thread_name_prefix="steamsense-chat")


@st.cache_resource
def start_model_warm_up():
    """Gemma'yı arka planda belleğe yükler; ilk soru model yüklenmesini beklemez.
    Ayrı bir iş parçacığı kullanılır; böylece sohbet kuyruğu meşgul edilmez.
    """
    return ThreadPoolExecutor(max_workers=1).submit(warm_up_model)


def ask_and_log(question, history, progress, game=None):
    """Chatbot'u çalıştırır ve soru/cevabı yerel sohbet kaydına yazar.

    progress: Arka plandaki cevabın o ana kadarki metni burada tutulur.
    Böylece Python'ın hesapladığı sonuç Gemma'yı beklemeden, sohbet
    yanıtları ise üretilirken ekranda görünür.
    """
    def on_chunk(text):
        progress["text"] = text

    started = time.perf_counter()
    result = ask_chatbot(
        question,
        history=history,
        on_chunk=on_chunk,
        game=game,
    )
    log_interaction(result, time.perf_counter() - started)
    return result


LOADING_HTML = """
<div class="ss-loading" role="status">
    <span class="ss-loading-dots" aria-hidden="true">
        <span></span><span></span><span></span>
    </span>
    <span>Yanıt hazırlanıyor…</span>
</div>
"""


def _finished_message(job):
    """Biten işin sonucunu sohbet mesajına çevirir."""
    try:
        result = job.result()
        answer = result.get("answer") or "Bir cevap üretilemedi."
        return {"role": "assistant", "content": answer, "metadata": result}
    except Exception as error:
        # Ayrıntı terminale yazılır; kullanıcıya iç hata metni gösterilmez.
        print(f"[SteamSense] Chatbot hatası: {error!r}", flush=True)
        return {
            "role": "assistant",
            "content": (
                "Soruyu işlerken bir hata oluştu. "
                "Ayrıntı uygulamanın çalıştığı terminalde yazıyor."
            ),
        }


# Parça saniyede ~16 kez çalışır; yalnızca bekleyen/yazılan bir cevap varken
# çizilir (render_messages_area). Metin stream_pacer ile sabit hızda açılır.
@st.fragment(run_every=0.06)
def watch_chat_job():
    
    job = st.session_state.get("chat_job")

    if job is None: return

    progress = st.session_state.get("chat_progress") or {}

    if job.done() and "final" not in progress:
        message = _finished_message(job)
        progress["final"] = message

    final = progress.get("final")
    target = final["content"] if final else (progress.get("text") or "")

    now = time.perf_counter()
    elapsed = now - progress.get("tick", now)
    progress["tick"] = now

    # Hedef metin değiştiyse (ör. Gemma cevabı filtrelendi) ortak kısımdan devam.
    shown = reconcile(progress.get("shown_text", ""), target)
    shown = next_reveal(shown, target, elapsed)
    progress["shown_text"] = target[:shown]

    if final and shown >= len(target):
        # Tamamen yazıldı: geçmişe ekle ve normal mesaj olarak çiz.
        st.session_state.messages.append(final)
        st.session_state.chat_job = None
        st.session_state.chat_progress = None
        st.rerun()

    with st.chat_message("assistant"):
        if shown:
            st.markdown(target[:shown] + " ▌")
        else:
            st.html(LOADING_HTML)


# ==========================================================
# VERİ
# ==========================================================

def file_signature(path):
    """(yol, değişim zamanı, boyut): dosya veya oyun değişince önbellek yenilenir."""
    stat = path.stat()
    return (str(path), stat.st_mtime_ns, stat.st_size)


@st.cache_data(show_spinner="Yorum verisi yükleniyor…")
def load_data(file_signature, game_key):
    # Okuma ve sütun kontrolü sohbetle ortak; file_signature yalnızca dosya
    # değişince Streamlit önbelleğini yenilemek için anahtardır.
    data = load_reviews(game_key)
    if "review_date" in data.columns:
        data["review_date"] = pd.to_datetime(data["review_date"], errors="coerce")
    return data


@st.cache_data(ttl=30, show_spinner=False)
def cached_ollama_status():
    """Ollama/Gemma durumu; 30 saniyede bir yenilenir."""
    return ollama_status(timeout=1.5)


@st.cache_data
def load_review_lookup(file_signature):
    """review_id -> yorum metni; sohbetteki örnek yorumları bulmak için."""
    data = pd.read_csv(file_signature[0], usecols=["review_id", "review"])
    return dict(zip(data["review_id"].astype(str), data["review"].astype(str)))



# TÜRKÇE ÇEVİRİ TUŞU
def _toggle_translation(state_key):
    st.session_state[state_key] = not st.session_state.get(state_key, False)


def current_language():
    """Seçilen çeviri dili (varsayılan Türkçe); bütün sayfalarda ortak."""
    return st.session_state.get("translate_lang", "tr")


def _sync_language(widget_key):
    st.session_state["translate_lang"] = st.session_state[widget_key]


def language_picker(where):
    
    codes = list(LANGUAGES)
    widget_key = f"lang_pick_{where}"
    current = current_language()
    st.session_state[widget_key] = current if current in codes else codes[0]
    st.selectbox(
        "Çeviri dili", 
        codes,
        format_func=lambda code: f"Çeviri: {language_name(code)}",
        key=widget_key,
        label_visibility="collapsed",
        on_change=_sync_language,
        args=(widget_key,),
        help="Yorumların yanındaki çeviri tuşları bu dile çevirir.",
    )


def translate_toggle(key, label=None, help_text=None, open_label="Çeviriyi gizle"):
    """Küçük çeviri tuşu. Açık/kapalı durumu döndürür."""
    lang = current_language()
    label = label or f"{language_name(lang)} diline çevir"
    help_text = help_text or f"Bu yorumu {language_name(lang)} diline çevir"
    state_key = f"tr_open_{key}"
    is_open = st.session_state.get(state_key, False)
    st.button(
        open_label if is_open else label,
        key=f"tr_btn_{key}",
        type="secondary",
        help=help_text,
        on_click=_toggle_translation,
        args=(state_key,),
    )
    return st.session_state.get(state_key, False)


def show_translation(text, title=None):
    """Çeviriyi gösterir; önbellekte yoksa çevirip önbelleğe yazar."""
    lang = current_language()
    translated = get_cached_translation(text, lang)
    if translated is None:
        with st.spinner(f"{language_name(lang)} diline çevriliyor…"):
            translated = translate(text, lang)

    if not translated:
        st.caption(
            "Çeviri yapılamadı. İnternet bağlantısını veya Ollama'nın "
            "açık olduğunu kontrol edin."
        )
        return

    heading = f"<b>{esc(title)}</b><br>" if title else ""
    st.html(
        '<div style="margin:2px 0 10px;padding:10px 12px;border-left:3px solid #2f6fed;'
        'background:rgba(47,111,237,.07);border-radius:6px;font-size:.92rem;line-height:1.5">'
        f'{heading}<span style="opacity:.65;font-size:.78rem">{language_flag(lang)} {esc(language_name(lang))} çeviri</span><br>'
        f'{esc(translated)}</div>'
    )


def prefetch_translations(texts):
    
    lang = current_language()
    missing = [t for t in dict.fromkeys(texts) if t and get_cached_translation(t, lang) is None]
    if len(missing) > 1:
        with st.spinner(f"{len(missing)} yorum {language_name(lang)} diline çevriliyor…"):
            translate_many(missing, lang)


def is_translation_open(key):
    return bool(st.session_state.get(f"tr_open_{key}", False))


def translatable_review(text, key, label=None, title=None):
    """Tuş + (açıksa) çeviri, alt alta."""
    if translate_toggle(key, label=label):
        show_translation(text, title=title)


# OYUN SEÇİMİ varsayılan No Man's Sky'dır.

AVAILABLE_GAMES = [key for key, info in GAMES.items()
    if key == DEFAULT_GAME or info["processed_path"].exists()
]

# Bağlantıyla açılış (ör. ?oyun=cs2&asistan=1): yalnızca oturumun ilk
# çalıştırmasında okunur; sonra seçimler kullanıcıdadır.
if "_query_applied" not in st.session_state:
    st.session_state["_query_applied"] = True
    _query_game = str(st.query_params.get("oyun", "")).strip().lower()
    if _query_game in AVAILABLE_GAMES:
        st.session_state["selected_game"] = _query_game
    if str(st.query_params.get("asistan", "")) == "1":
        st.session_state["assistant_open"] = True
    _query_page = str(st.query_params.get("sayfa", ""))
    if _query_page.isdigit() and 0 <= int(_query_page) < len(PAGES):
        st.session_state["main_page"] = PAGES[int(_query_page)]

if st.session_state.get("selected_game") not in AVAILABLE_GAMES:
    st.session_state["selected_game"] = DEFAULT_GAME

GAME = get_game(st.session_state["selected_game"])
GAME_NAME = GAME["name"]
UPDATE_NAME = GAME["update_name"]
UPDATE_DATE = GAME["update_date"]
PROCESSED_REVIEWS_PATH = GAME["processed_path"]

def stop_with_data_error(message):
    """Veri sorunu: anlaşılır Türkçe mesaj ve başka oyuna geçme imkânı."""
    st.error(message)
    others = [key for key in AVAILABLE_GAMES if key != GAME["key"]]
    if others:
        st.info("Başka bir oyunun verisine geçebilirsiniz: "+ ", ".join(GAMES[key]["name"] for key in others))
        st.selectbox(
            "Oyun",
            AVAILABLE_GAMES,
            format_func=lambda key: GAMES[key]["name"],
            key="selected_game",
        )
    st.stop()


if not PROCESSED_REVIEWS_PATH.exists():
    stop_with_data_error(
        f"{GAME_NAME} için işlenmiş yorum dosyası bulunamadı "
        f"({PROCESSED_REVIEWS_PATH}). Önce "
        f"`python scripts/veri/download_reviews.py --game {GAME['key']}` ve "
        f"`python scripts/veri/prepare_data.py --game {GAME['key']}` çalıştırın."
    )

start_model_warm_up()

try:
    _signature = file_signature(PROCESSED_REVIEWS_PATH)
    full_df = load_data(_signature, GAME["key"])
except (OSError, ValueError) as error:
    # Bozuk/yarım CSV, kodlama hatası (pandas ParserError da ValueError'dır).
    print(f"[SteamSense] Veri okunamadı: {error!r}", flush=True)
    stop_with_data_error(
        f"{GAME_NAME} verisi okunamadı; dosya bozuk veya yarım kalmış olabilir "
        f"({PROCESSED_REVIEWS_PATH.name}). `python scripts/veri/prepare_data.py "
        f"--game {GAME['key']}` ile yeniden oluşturabilir ya da "
        "`_yedekler` klasöründeki kopyayı geri koyabilirsiniz."
    )

# processed_reviews.csv yalnızca analiz kümesini içerir: düşük bilgili ve
# duygusu anlaşılamayan yorumlar prepare_data.py tarafından
# excluded_reviews.csv dosyasına ayrılır (silinmez).
df = full_df

# Analizlerde kullanılan duygu etiketi (config.SENTIMENT_COLUMN). Eski veri
# dosyasında bu sütun yoksa Steam etiketine dönülür.
SENT = SENTIMENT_COLUMN if SENTIMENT_COLUMN in df.columns else "steam_sentiment"


@st.cache_data(show_spinner=False)
def count_rows(file_signature):
    return int(len(pd.read_csv(file_signature[0], usecols=[0])))


_excluded_path = GAME.get("excluded_path")
try:
    excluded_count = (
        count_rows(file_signature(_excluded_path))
        if _excluded_path is not None and _excluded_path.exists() else 0
    )
except (OSError, ValueError):
    excluded_count = 0


def review_lookup_for(game_key=None):
    """Sohbetteki örnek yorumların metni; cevabın ait olduğu oyunun verisinden."""
    try:
        path = get_game(game_key or GAME["key"])["processed_path"]
        return load_review_lookup(file_signature(path))
    except (KeyError, OSError, ValueError):
        return {}

required_columns = {
    "review",
    "period",
    "player_segment",
    "steam_sentiment",
    "topic",
}
missing = required_columns - set(df.columns)

if missing:
    stop_with_data_error(
        f"{GAME_NAME} verisinde gerekli sütunlar eksik: "
        f"{', '.join(sorted(missing))}. `python scripts/veri/prepare_data.py "
        f"--game {GAME['key']}` ile veriyi yeniden oluşturun."
    )

if df.empty:
    stop_with_data_error(f"{GAME_NAME} için gösterilecek yorum kalmadı.")


before_df = df[df["period"] == PERIOD_BEFORE]
after_df = df[df["period"] == PERIOD_AFTER]

total_reviews = len(df)
positive_count = int(df[SENT].eq("Positive").sum())
negative_count = int(df[SENT].eq("Negative").sum())
overall_positive = positive_rate(df)
before_positive = positive_rate(before_df)
after_positive = positive_rate(after_df)
change = after_positive - before_positive

valid_dates = df["review_date"].dropna()
date_range_text = (
    f"{valid_dates.min():%d.%m.%Y} – {valid_dates.max():%d.%m.%Y}"
    if not valid_dates.empty
    else "Tarih yok"
)

update_dt = pd.to_datetime(UPDATE_DATE)


def segment_hours(segment):
    hours = pd.to_numeric(df.loc[df["player_segment"].eq(segment), "playtime_hours"],errors="coerce",
    ).dropna() if "playtime_hours" in df.columns else pd.Series(dtype=float)

    if hours.empty:
        return "Saat bilgisi yok"

    return f"{hours.min():.1f} – {hours.max():.1f} saat".replace(".", ",")


def html_card(content: str):
    with st.container(border=True):
        st.html('<span class="ss-card-marker"></span>' + content)


# OTURUM
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# KENAR ÇUBUĞU
with st.sidebar:
    st.html(
        """
        <div class="ss-brand">
            <div class="ss-brand-logo">S</div>
            <div>
                <div class="ss-brand-name">SteamSense AI</div>
            </div>
        </div>
        <div class="ss-side-label">Menü</div>
        """
    )

    if st.session_state.get("main_page") not in PAGES:
        st.session_state["main_page"] = PAGES[0]

    page = st.radio(
        "Menü",
        PAGES,
        label_visibility="collapsed",
        key="main_page",
    )

    st.html('<div class="ss-side-label">Oyun</div>')
    st.selectbox(
        "Oyun",
        AVAILABLE_GAMES,
        format_func=lambda key: f"{GAMES[key]['name']} — {GAMES[key]['update_name']}",
        key="selected_game",
        label_visibility="collapsed",
        help="Bütün sayfalar ve chatbot seçilen oyunun verisini kullanır.",
    )

    st.html(
        f"""
        <div class="ss-side-label">Veri seti</div>
        <div class="ss-side-info">
            <div class="ss-side-row"><span>Oyun</span><span>{esc(GAME_NAME)}</span></div>
            <div class="ss-side-row"><span>Güncelleme</span><span>{esc(UPDATE_NAME)}</span></div>
            <div class="ss-side-row"><span>Tarih</span><span>{esc(pd.to_datetime(UPDATE_DATE).strftime('%d.%m.%Y'))}</span></div>
            <div class="ss-side-row"><span>Yorum</span><span>{esc(fmt_int(total_reviews))}</span></div>
            <div class="ss-side-row"><span>Analiz dışı</span><span>{esc(fmt_int(excluded_count))}</span></div>
            <div class="ss-side-row"><span>Aralık</span><span>{esc(date_range_text)}</span></div>
        </div>
        <div class="ss-side-label">Pipeline</div>
        <div class="ss-note">
            Steam yorumları → Temizleme → Dil filtresi → Etiket kontrolü →
            Segmentasyon → Sentence Transformers →
            Intent motoru → Karar desteği
        </div>
        """
    )


# ==========================================================
# 1. GENEL BAKIŞ
# ==========================================================

def weekly_frame():
    """Güncelleme gününe göre haftalık olumlu oran ve yorum sayısı."""
    if "days_from_update" in df.columns:
        days = pd.to_numeric(df["days_from_update"], errors="coerce")
    else:
        days = (df["review_date"].dt.normalize() - update_dt.normalize()).dt.days

    work = df.assign(week=(days // 7)).dropna(subset=["week"])
    work["week"] = work["week"].astype(int)

    weekly = (
        work.groupby("week")
        .agg(
            reviews=(SENT, "size"),
            positive=(SENT, positive_share),
            start=("review_date", "min"),
            end=("review_date", "max"),
        )
        .reset_index()
        .sort_values("week")
    )

    def label(week):
        if week == 0:
            return "Güncelleme"
        return f"{week:+d}. hf"

    weekly["label"] = weekly["week"].map(label)
    return weekly


def render_overview():
    st.html(
        ui.page_header(
            "Genel Bakış",
            "Hoş geldin",
            f"{GAME_NAME} oyuncularının {UPDATE_NAME} güncellemesine verdiği tepki; "
            "duygu etiketleri, oynama süresi grupları ve yorum konularıyla.",
            chips=[(date_range_text, False),(UPDATE_NAME, True),],
        )
    )

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        html_card(ui.kpi_card(
            "", "Analiz edilen yorum", fmt_int(total_reviews),
            f'{ui.badge(fmt_int(len(before_df)) + " öncesi", "neutral")}'
            f'{ui.badge(fmt_int(len(after_df)) + " sonrası", "neutral")}',
        ))

    with k2:
        html_card(ui.kpi_card(
            "", "Genel olumlu oran", fmt_pct(overall_positive),
            f'{ui.badge(fmt_int(positive_count) + " olumlu", "up")} tüm dönem',
        ))

    with k3:
        html_card(ui.kpi_card(
            "", "Güncelleme sonrası olumlu", fmt_pct(after_positive),
            f"{ui.delta_badge(change)} öncesine göre",
        ))

    with k4:
        negative_share = negative_count / total_reviews * 100 if total_reviews else 0
        html_card(ui.kpi_card(
            "", "Olumsuz yorum", fmt_int(negative_count),
            f'{ui.badge(fmt_pct(negative_share), "down")} tüm yorumların',
        ))

    left, right = st.columns([2.05, 1])

    with left:
        with st.container(border=True):
            weekly = weekly_frame()
            st.html(ui.card_head(
                "", "Haftalık olumlu oran",
                "Güncelleme gününe göre haftalar; siyah sütun güncelleme haftası.",
                right_html=ui.delta_badge(change),
            ))

            colors = [
                ui.INK if week == 0 else (ui.GREEN_BAR if week > 0 else ui.GRAY_BAR)
                for week in weekly["week"]
            ]
            fig = go.Figure(
                go.Bar(
                    x=weekly["label"],
                    y=weekly["positive"],
                    marker=dict(color=colors, cornerradius=12),
                    text=[fmt_pct(v) for v in weekly["positive"]],
                    textposition="outside",
                    textfont=dict(size=11.5, color=ui.INK),
                    customdata=list(zip(
                        weekly["reviews"],
                        weekly["start"].dt.strftime("%d.%m"),
                        weekly["end"].dt.strftime("%d.%m"),
                    )),
                    hovertemplate=(
                        "<b>%{x}</b><br>%{customdata[1]} – %{customdata[2]}"
                        "<br>Olumlu oran: %{y:.1f}%<br>Yorum: %{customdata[0]}<extra></extra>"
                    ),
                )
            )
            low = max(0, float(weekly["positive"].min()) - 12) if len(weekly) else 0
            ui.style_figure(fig, height=330)
            fig.update_yaxes(range=[low, 102], ticksuffix="%")
            st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)

    with right:
        sign = "+" if change >= 0 else "−"
        change_text = sign + f"{abs(change):.2f}".replace(".", ",")

        with st.container(border=True):
            st.html(ui.card_head("", "Oyuncu memnuniyeti"))
            st.html(ui.gauge_svg(overall_positive, "Olumlu tavsiye"))
            st.html(
                f"""
                <div class="ss-mini-stats">
                    <div class="ss-mini">
                        <div class="ss-mini-label">Öncesi {ui.badge(fmt_int(len(before_df)), "neutral")}</div>
                        <div class="ss-mini-value">{esc(fmt_pct(before_positive))}</div>
                    </div>
                    <div class="ss-mini">
                        <div class="ss-mini-label">Sonrası {ui.delta_badge(change, "")}</div>
                        <div class="ss-mini-value">{esc(fmt_pct(after_positive))}</div>
                    </div>
                </div>
                <div class="ss-callout">Güncelleme sonrası olumlu oran
                    {esc(change_text)} puan
                </div>
                """
            )

    left, right = st.columns([2.05, 1])

    with left:
        with st.container(border=True):
            st.html('<span class="ss-card-marker"></span>')
            head_left, head_right = st.columns([3, 1.1], vertical_alignment="center")
            with head_left:
                st.html(ui.card_head(
                    "", "Son yorumlar",
                    "Veri setindeki en yeni 6 Steam yorumu.",
                    marker=False,
                ))
            with head_right:
                language_picker("overview")
            latest = df.sort_values("review_date", ascending=False).head(6)
            latest_texts = [str(r.review) for r in latest.itertuples()]
            latest_keys = [f"latest_{r.Index}" for r in latest.itertuples()]
            # Çevirisi açık yorumların metni tabloda çeviriyle yer değiştirir.
            prefetch_translations([
                text for text, key in zip(latest_texts, latest_keys) if is_translation_open(key)
            ])
            lang = current_language()
            for number, r in enumerate(latest.itertuples(), start=1):
                key = f"latest_{r.Index}"
                text = str(r.review)
                opened = is_translation_open(key)
                translated = (get_cached_translation(text, lang) or translate(text, lang)) if opened else None
                shown = translated or text
                with st.container(key=f"lrow_{number}"):
                    text_col, button_col = st.columns([6, 1.5], vertical_alignment="center")
                    with text_col:
                        st.html(ui.review_item(
                            number,
                            r.review_date.strftime("%d.%m.%Y") if pd.notna(r.review_date) else "",
                            str(r.player_segment).replace(" Oynama Süresi", ""),
                            topic_tr(r.topic),
                            getattr(r, SENT),
                            shown,
                            lang_note=(
                                f"{language_flag(lang)} {language_name(lang)} çeviri" if translated
                                else "Çeviri yapılamadı. İnternet bağlantısını kontrol edin." if opened
                                else None
                            ),
                        ))
                    with button_col:
                        translate_toggle(
                            key,
                            label=language_name(lang),
                            help_text=f"{number}. yorumu {language_name(lang)} diline çevir",
                            open_label="Orijinal",
                        )

    with right:
        with st.container(border=True):
            st.html(ui.card_head("", "Öne çıkan konular", "Belirgin konu etiketi taşıyan yorumlar."))
            classified = df[df["topic"] != GENERAL_TOPIC]
            counts = classified["topic"].value_counts().head(5)
            rows_html = []

            for topic_name, count in counts.items():
                part = classified[classified["topic"] == topic_name]
                share = count / len(classified) * 100 if len(classified) else 0
                neg = negative_rate(part)
                rows_html.append(ui.list_row(
                    topic_tr(topic_name),
                    f"{fmt_int(count)} yorum · olumsuz {fmt_pct(neg)}",
                    ui.badge(fmt_pct(share), "up"),
                ))

            st.html("".join(rows_html))




# 2. OYUNCU SEGMENTLERİ
def render_segments():
    st.html(
        ui.page_header(
            "Oyuncu Segmentleri",
            "Oynama süresine göre oyuncular",
            "Yorumlar oynama süresine göre yaklaşık eşit üç gruba ayrıldı. "
            "Gruplar göreli süreyi gösterir; beceri seviyesi değildir.",
        )
    )

    stats = []
    for segment in SEGMENT_ORDER:
        part = df[df["player_segment"] == segment]
        b = part[part["period"] == PERIOD_BEFORE]
        a = part[part["period"] == PERIOD_AFTER]
        stats.append({
            "segment": segment,
            "count": len(part),
            "positive": positive_rate(part),
            "before": positive_rate(b),
            "after": positive_rate(a),
            "n_before": len(b),
            "n_after": len(a),
            "hours": segment_hours(segment),
        })

    columns = st.columns(3)

    for column, item in zip(columns, stats):
        with column:
            color = ui.SEGMENT_COLORS.get(item["segment"], ui.GREEN)
            delta = item["after"] - item["before"]
            html_card(
                f"""
                <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:6px 10px;">
                    <div style="display:flex;align-items:center;gap:10px;min-width:0;">
                        <span class="ss-dot" style="background:{color}"></span>
                        <span class="ss-seg-name">{esc(item['segment'])}</span>
                    </div>
                    {ui.badge(fmt_int(item['count']) + " yorum", "neutral")}
                </div>
                <div class="ss-seg-range">{esc(item['hours'])}</div>
                <div class="ss-seg-big">{esc(fmt_pct(item['positive']))}</div>
                <div class="ss-card-note">olumlu tavsiye oranı</div>
                {ui.progress_bar(item['positive'], color)}
                <div class="ss-kpi-foot" style="margin-top:12px;">
                    {ui.delta_badge(delta)}
                    <span>{esc(fmt_pct(item['before']))} → {esc(fmt_pct(item['after']))}</span>
                </div>
                """
            )

    left, right = st.columns([2.05, 1])

    with left:
        with st.container(border=True):
            st.html(ui.card_head(
                "", "Güncelleme öncesi ve sonrası",
                "Her grupta olumlu tavsiye oranı.",
            ))
            labels = [s["segment"].replace(" Oynama Süresi", "") for s in stats]
            fig = go.Figure()
            fig.add_bar(
                name="Güncelleme öncesi", x=labels, y=[s["before"] for s in stats],
                marker=dict(color=ui.GRAY_BAR, cornerradius=10),
                text=[fmt_pct(s["before"]) for s in stats], textposition="outside",
                customdata=[s["n_before"] for s in stats],
                hovertemplate="<b>%{x}</b><br>Öncesi: %{y:.1f}%<br>Yorum: %{customdata}<extra></extra>",
            )
            fig.add_bar(
                name="Güncelleme sonrası", x=labels, y=[s["after"] for s in stats],
                marker=dict(color=ui.GREEN, cornerradius=10),
                text=[fmt_pct(s["after"]) for s in stats], textposition="outside",
                customdata=[s["n_after"] for s in stats],
                hovertemplate="<b>%{x}</b><br>Sonrası: %{y:.1f}%<br>Yorum: %{customdata}<extra></extra>",
            )
            ui.style_figure(fig, height=340, show_legend=True)
            low = min([s["before"] for s in stats] + [s["after"] for s in stats])
            fig.update_layout(barmode="group", bargroupgap=0.12)
            fig.update_yaxes(range=[max(0, low - 12), 102], ticksuffix="%")
            st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)

    with right:
        with st.container(border=True):
            ranked = sorted(stats, key=lambda s: s["after"], reverse=True)
            st.html(ui.card_head("", "Güncelleme sonrası sıralama"))
            st.html("".join(
                ui.list_row(
                    f"{index}. {item['segment']}",
                    f"{fmt_int(item['n_after'])} yorum",
                    ui.badge(fmt_pct(item["after"]), "up" if index == 1 else "neutral"),
                )
                for index, item in enumerate(ranked, start=1)
            ))
            best, worst = ranked[0], ranked[-1]
            gap_text = f"{best['after'] - worst['after']:.2f}".replace(".", ",")
            st.html(
                f'<div class="ss-callout">Fark: {esc(best["segment"].split()[0])} ile '
                f'{esc(worst["segment"].split()[0])} arasında {esc(gap_text)} puan</div>'
            )

    with st.container(border=True):
        st.html(ui.card_head("", "Grup ve dönem tablosu"))
        # Sütun başlıkları ve genişlikleri kısa: tablo 1366 px ekranda kartın
        # içine sığar (dar ekranda kendi içinde kayar).
        table = pd.DataFrame([
            {
                "Grup": s["segment"].replace(" Oynama Süresi", ""),
                "Süre aralığı": s["hours"],
                "Yorum": s["count"],
                "Öncesi": s["n_before"],
                "Öncesi olumlu": round(s["before"], 2),
                "Sonrası": s["n_after"],
                "Sonrası olumlu": round(s["after"], 2),
                "Değişim": round(s["after"] - s["before"], 2),
            }
            for s in stats
        ])
        small = {"width": "small"}
        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Grup": st.column_config.TextColumn(**small),
                "Süre aralığı": st.column_config.TextColumn(width="medium"),
                "Yorum": st.column_config.NumberColumn(**small),
                "Öncesi": st.column_config.NumberColumn(
                    help="Güncelleme öncesi yorum sayısı", **small),
                "Öncesi olumlu": st.column_config.ProgressColumn(
                    format="%.1f%%", min_value=0, max_value=100, **small),
                "Sonrası": st.column_config.NumberColumn(
                    help="Güncelleme sonrası yorum sayısı", **small),
                "Sonrası olumlu": st.column_config.ProgressColumn(
                    format="%.1f%%", min_value=0, max_value=100, **small),
                "Değişim": st.column_config.NumberColumn(
                    format="%+.2f", help="Olumlu oran değişimi (puan)", **small),
            },
        )


# 3. KONU & ŞİKÂYET
def render_topics():
    st.html(
        ui.page_header(
            "Konu & Şikâyet",
            "Oyuncular nelerden bahsediyor?",
            "Konular anahtar kelime ve anlamsal benzerlikle atandı. Güvenilir konu "
            "atanamayan yorumlar Genel / Diğer olarak ayrı tutulur.",
        )
    )

    classified = df[df["topic"] != GENERAL_TOPIC]
    general_count = int((df["topic"] == GENERAL_TOPIC).sum())
    classified_share = len(classified) / total_reviews * 100 if total_reviews else 0

    k1, k2, k3 = st.columns(3)
    with k1:
        html_card(ui.kpi_card(
            "", "Belirgin konuya atanan", fmt_int(len(classified)),
            f'{ui.badge(fmt_pct(classified_share), "up")} tüm yorumların',
        ))
    with k2:
        html_card(ui.kpi_card(
            "", "Genel / Diğer", fmt_int(general_count),
            f'{ui.badge(fmt_pct(100 - classified_share), "neutral")} güvenilir konu yok',
        ))
    with k3:
        html_card(ui.kpi_card(
            "", "Konu kategorisi", str(classified["topic"].nunique()),
            "anahtar kelime + anlamsal benzerlik",
        ))

    left, right = st.columns([1.35, 1])

    with left:
        with st.container(border=True):
            st.html(ui.card_head("", "Konu dağılımı", "Belirgin konu etiketi taşıyan yorumlar."))
            counts = classified["topic"].value_counts().sort_values()
            shares = counts / counts.sum() * 100 if counts.sum() else counts
            fig = go.Figure(go.Bar(
                x=counts.values, y=[topic_tr(t) for t in counts.index], orientation="h",
                marker=dict(color=ui.GREEN, cornerradius=8),
                text=[f"{fmt_int(c)} · {fmt_pct(s)}" for c, s in zip(counts.values, shares.values)],
                textposition="outside", cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>%{x} yorum<extra></extra>",
            ))
            ui.style_figure(fig, height=360)
            fig.update_xaxes(showticklabels=False, showgrid=False)
            fig.update_layout(margin=dict(l=6, r=90, t=10, b=6))
            st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)

    with right:
        with st.container(border=True):
            st.html(ui.card_head("", "Konulara göre olumsuz oran", "Her konudaki olumsuz yorum payı."))
            neg = (classified.groupby("topic")[SENT].apply(lambda s: s.eq("Negative").mean() * 100).sort_values())

            fig = go.Figure(go.Bar(
                x=neg.values, y=[topic_tr(t) for t in neg.index], orientation="h",
                marker=dict(color=ui.ORANGE, cornerradius=8),
                text=[fmt_pct(v) for v in neg.values],
                textposition="outside", cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Olumsuz: %{x:.1f}%<extra></extra>",
            ))
            ui.style_figure(fig, height=360)
            fig.update_xaxes(showticklabels=False, showgrid=False)
            fig.update_layout(margin=dict(l=6, r=60, t=10, b=6))
            st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)

    negative_after = df[(df["period"] == PERIOD_AFTER) & (df[SENT] == "Negative")]
    classified_negative = negative_after[negative_after["topic"] != GENERAL_TOPIC]
    complaints = classified_negative["topic"].value_counts()

    left, right = st.columns([1.35, 1])

    with left:
        with st.container(border=True):
            st.html(ui.card_head(
                "", "Güncelleme sonrası şikâyet konuları",
                "Güncelleme sonrası olumsuz ve belirgin konulu yorumlar.",
            ))
            if complaints.empty:
                st.html('<div class="ss-note">Bu filtrede belirgin konulu olumsuz yorum yok.</div>')
            else:
                c = complaints.sort_values()
                fig = go.Figure(go.Bar(
                    x=c.values, y=[topic_tr(t) for t in c.index], orientation="h",
                    marker=dict(color=ui.INK, cornerradius=8),
                    text=[fmt_int(v) for v in c.values], textposition="outside", cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>%{x} olumsuz yorum<extra></extra>",
                ))
                ui.style_figure(fig, height=320)
                fig.update_xaxes(showticklabels=False, showgrid=False)
                fig.update_layout(margin=dict(l=6, r=40, t=10, b=6))
                st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)

    with right:
        with st.container(border=True):
            st.html(ui.card_head("", "En büyük şikâyet"))
            if complaints.empty:
                st.html('<div class="ss-note">Hesaplanacak şikâyet yok.</div>')
            else:
                top = int(complaints.iloc[0])
                leaders = [topic_tr(name) for name, value in complaints.items() if int(value) == top]
                title = " ve ".join(leaders)
                tie_note = "Eşit sayıda yorum" if len(leaders) > 1 else "En çok olumsuz yorum alan konu"
                st.html(
                    f"""
                    <div class="ss-seg-big" style="font-size:24px;line-height:1.25">{esc(title)}</div>
                    <div class="ss-card-note">{esc(tie_note)}: {esc(fmt_int(top))} yorum</div>
                    <div class="ss-mini-stats" style="margin-top:14px;">
                        <div class="ss-mini">
                            <div class="ss-mini-label">Sonrası olumsuz</div>
                            <div class="ss-mini-value">{esc(fmt_int(len(negative_after)))}</div>
                        </div>
                        <div class="ss-mini">
                            <div class="ss-mini-label">Belirgin konulu</div>
                            <div class="ss-mini-value">{esc(fmt_int(len(classified_negative)))}</div>
                        </div>
                    </div>
                    <div class="ss-callout">Genel / Diğer:
                        {esc(fmt_int(len(negative_after) - len(classified_negative)))} olumsuz yorum
                    </div>
                    """
                )
            st.html(
                '<div class="ss-note" style="margin-top:10px">Konu etiketi yorumun hangi alanla ilgili '
                "olduğunu gösterir; şikâyetin kesin nedenini göstermez.</div>"
            )


# ==========================================================
# 4. GERÇEK YORUMLAR
# ==========================================================

def _reviews_step(delta, page_count):
    page = int(st.session_state.get("reviews_page", 1) or 1) + delta
    st.session_state["reviews_page"] = min(max(1, page), page_count)


def reviews_pager(page, page_count, total):
    """Tablonun altındaki sayfalama satırı: sayfa boyutu, önceki/sonraki, sayfa no."""
    st.html('<span class="ss-pager-marker"></span>')
    c_size, c_prev, c_num, c_next, c_info = st.columns(
        [1.35, 1, 0.8, 1, 2.1], vertical_alignment="center")
    with c_size:
        st.selectbox("Sayfa başına", [25, 50, 100], key="reviews_page_size",
                     index=1, label_visibility="collapsed",
                     format_func=lambda n: f"{n} / sayfa")
    with c_prev:
        st.button("‹ Önceki", key="reviews_prev", use_container_width=True,
                  disabled=page <= 1, on_click=_reviews_step, args=(-1, page_count))
    with c_num:
        st.number_input("Sayfa", min_value=1, max_value=page_count, step=1,
                        key="reviews_page", label_visibility="collapsed")
    with c_next:
        st.button("Sonraki ›", key="reviews_next", use_container_width=True,
                  disabled=page >= page_count, on_click=_reviews_step, args=(1, page_count))
    with c_info:
        st.html(f'<div class="ss-pager-info">Sayfa {fmt_int(page)} / {fmt_int(page_count)}'
                f' · {fmt_int(total)} yorum</div>')


def render_reviews():
    st.html(
        ui.page_header(
            "Yorumlar",
            "Verinin arkasındaki yorumlar",
            "Dönem, oyuncu grubu, duygu ve konuya göre filtreleyin; metin içinde arayın.",
        )
    )

    with st.container(border=True):
        st.html(ui.card_head("", "Filtreler"))
        f1, f2, f3, f4 = st.columns(4)

        with f1:
            period = st.selectbox("Dönem", ["Tümü", PERIOD_BEFORE, PERIOD_AFTER])
        with f2:
            segment = st.selectbox("Oyuncu grubu", ["Tümü"] + SEGMENT_ORDER)
        with f3:
            sentiment = st.selectbox(
                "Duygu",
                ["Tümü", "Positive", "Negative"],
                format_func=lambda v: {"Positive": "Olumlu", "Negative": "Olumsuz"}.get(v, v),
            )
        with f4:
            topic = st.selectbox(
                "Konu", ["Tümü"] + sorted(df["topic"].dropna().unique().tolist(), key=topic_tr),
                format_func=lambda v: v if v == "Tümü" else topic_tr(v),
            )

        search = st.text_input(
            "Yorumlarda ara",
            placeholder="Örn. crash, frame rate, planets…",
        )

    filtered = df
    if period != "Tümü":
        filtered = filtered[filtered["period"] == period]
    if segment != "Tümü":
        filtered = filtered[filtered["player_segment"] == segment]
    if sentiment != "Tümü":
        filtered = filtered[filtered[SENT] == sentiment]
    if topic != "Tümü":
        filtered = filtered[filtered["topic"] == topic]
    if search.strip():
        filtered = filtered[
            filtered["review"].astype(str).str.contains(search.strip(), case=False, regex=False, na=False)
        ]

    with st.container(border=True):
        st.html('<span class="ss-card-marker"></span>')
        head_left, head_lang, head_right = st.columns([3, 1.1, 1], vertical_alignment="center")
        with head_left:
            st.html(ui.card_head(
                "", "Sonuçlar",
                right_html=ui.badge(f"{fmt_int(len(filtered))} yorum", "dark"),
                marker=False,
            ))
        with head_lang:
            language_picker("reviews")
        with head_right:
            st.download_button(
                "CSV indir",
                filtered.to_csv(index=False).encode("utf-8-sig"),
                file_name="steamsense_yorumlar.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=filtered.empty,
            )

        # Tabloda yalnızca okunması gereken sütunlar; değerler kısa yazılır ki
        # tablo 1366 px ekranda kartın içine sığsın (dar ekranda kendi içinde
        # kayar). Steam etiketi, konu güveni vb. tüm sütunlar CSV'de var.
        columns = [
            c for c in [
                "review_date", "review", "period", "player_segment",
                SENT, "topic", "playtime_hours",
            ]
            if c in filtered.columns
        ]
        columns = list(dict.fromkeys(columns))
        # Sayfalama: filtrelenen yorumların tamamı (en yeniden eskiye) sayfa sayfa
        # gezilir. Filtre, arama, oyun veya sayfa boyutu değişince 1. sayfaya dönülür.
        page_size = int(st.session_state.get("reviews_page_size", 50))
        total = len(filtered)
        page_count = max(1, -(-total // page_size))
        signature = (st.session_state.get("selected_game"), period, segment, sentiment,
                     topic, search.strip().lower(), page_size)
        if st.session_state.get("_reviews_sig") != signature:
            st.session_state["_reviews_sig"] = signature
            st.session_state["reviews_page"] = 1
        page = min(max(1, int(st.session_state.get("reviews_page", 1) or 1)), page_count)
        st.session_state["reviews_page"] = page
        start = (page - 1) * page_size
        shown = filtered.sort_values("review_date", ascending=False).iloc[start:start + page_size]
        corrected = (
            shown["label_source"].eq("yz_duzeltme")
            if "label_source" in shown.columns
            else pd.Series(False, index=shown.index)
        )
        shown = shown[columns].copy()
        sentiment_tr = {"Positive": "Olumlu", "Negative": "Olumsuz", "Unclear": "Belirsiz"}
        shown[SENT] = shown[SENT].map(sentiment_tr).fillna(shown[SENT]).astype(str)
        # Steam etiketi düzeltilen yorumlar yıldızla işaretlenir.
        shown.loc[corrected, SENT] = shown.loc[corrected, SENT] + " *"
        if "topic" in shown.columns:
            shown["topic"] = shown["topic"].map(topic_tr)
        if "period" in shown.columns:
            shown["period"] = shown["period"].astype(str).str.replace("Güncelleme ", "", regex=False)
        if "player_segment" in shown.columns:
            shown["player_segment"] = shown["player_segment"].astype(str).str.replace(
                " Oynama Süresi", "", regex=False)

        event = st.dataframe(
            shown,
            hide_index=True,
            use_container_width=True,
            height=520,
            on_select="rerun",
            selection_mode="multi-row",
            # Seçim sayfaya özeldir: sayfa değişince eski seçim taşınmaz.
            key=f"reviews_table_{page}_{page_size}",
            column_config={
                "review_date": st.column_config.DatetimeColumn(
                    "Tarih", format="DD.MM.YYYY", width="small"),
                "review": st.column_config.TextColumn("Yorum", width="medium"),
                "period": st.column_config.TextColumn("Dönem", width="small"),
                "player_segment": st.column_config.TextColumn("Oynama", width="small",
                    help="Oynama süresi grubu: Düşük / Orta / Yüksek"),
                SENT: st.column_config.TextColumn("Duygu", width="small",
                    help="* : Steam etiketi düzeltilen yorum"),
                "topic": st.column_config.TextColumn("Konu", width="medium"),
                "playtime_hours": st.column_config.NumberColumn(
                    "Saat", format="%.1f", width="small"),
            },
        )
        reviews_pager(page, page_count, total)
        if corrected.any():
            st.caption("Duygu sütunundaki \\* : Steam etiketi düzeltilen yorum. Steam etiketi, etiket kaynağı ve "
                       "konu güveni sütunları CSV dosyasında.")

        selected_rows = list(getattr(getattr(event, "selection", None), "rows", []) or [])
        if not selected_rows:
            st.caption("Çeviri için tablonun solundaki kutudan bir veya birkaç yorum seçin.")
        selected_rows = [p for p in selected_rows[:10] if p < len(shown)]
        prefetch_translations([
            str(shown.iloc[p]["review"]) for p in selected_rows
            if is_translation_open(f"reviews_{shown.index[p]}")
        ])
        lang = current_language()
        for position in selected_rows:
            row_label = shown.index[position]
            text = str(shown.iloc[position]["review"])
            key = f"reviews_{row_label}"
            text_col, button_col = st.columns([6, 1.3], vertical_alignment="top")
            with button_col:
                opened = translate_toggle(
                    key,
                    label=language_name(lang),
                    help_text=f"Bu yorumu {language_name(lang)} diline çevir",
                    open_label="Orijinal",
                )
            with text_col:
                translated = (get_cached_translation(text, lang) or translate(text, lang)) if opened else None
                if opened and not translated:
                    st.caption("Çeviri yapılamadı. İnternet bağlantısını veya Ollama'nın açık olduğunu kontrol edin.")
                shown_text = translated or text
                st.html(
                    '<div style="margin-top:8px;font-size:.92rem;line-height:1.5;overflow-wrap:anywhere">'
                    f'{esc(shown_text[:1200] + ("…" if len(shown_text) > 1200 else ""))}</div>'
                )
                if translated:
                    st.caption(f"{language_flag(lang)} {language_name(lang)} çeviri")


# ==========================================================
# 5. ASİSTAN (her sayfada sağ üst köşeden açılan sohbet paneli)
# ==========================================================
# Ayrı chatbot sayfası yok: sağ üstteki "Asistan" tuşu sabit bir sohbet
# panelini açar/kapatır. Mesajlar st.session_state.messages içinde durur;
# sayfa değişince sohbet kaybolmaz. Sorular o an seçili oyunun verisiyle
# cevaplanır.

QUICK_QUESTIONS = [
    "Güncelleme genel olarak sevildi mi?",
    "Hangi oyuncu grubu daha olumlu?",
    "Güncellemeden önce ve sonra tepki nasıl değişti?",
    "Bana üç tane olumsuz yorum göster.",
]


def display_value(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _toggle_assistant():
    st.session_state.assistant_open = not st.session_state.get("assistant_open", False)


def _close_assistant():
    st.session_state.assistant_open = False


# Tam ekran tamamen tarayıcıda açılıp kapanır: tuş Streamlit'e gitmez, yeniden
# çalıştırma (rerun) olmaz. Panel kutusundaki data-ss-full="1" özniteliği CSS'i
# değiştirir; durum üst sayfada tutulur, sayfa değişince de korunur. Boyut değişimi
# bir kez yerleşim yapar; geçişi boş bir "hayalet" kutu transform/opacity ile
# oynar (FLIP), panelin kendisi ölçeklenmez (içerik genişlikleri doğru kalır).
FULLSCREEN_JS = r"""
(function () {
  if (window.__ssFullBound) return;
  window.__ssFullBound = true;
  var full = false;
  function panel() {
    var m = document.querySelector('.ss-assistant-marker');
    return m ? m.closest('[data-testid="stVerticalBlockBorderWrapper"]') : null;
  }
  function isOpen() { return !!document.querySelector('.ss-assistant-marker.ss-open'); }
  function isFull() { return full; }
  // Özniteliği panel kutusuna yazar (yalnızca değişmişse: gereksiz stil hesabı
  // olmasın). Streamlit paneli yeniden oluşturursa gözlemci tekrar yazar.
  function apply() {
    var el = panel();
    if (el && (el.getAttribute('data-ss-full') === '1') !== full) {
      if (full) el.setAttribute('data-ss-full', '1'); else el.removeAttribute('data-ss-full');
    }
    document.querySelectorAll('.ss-full-btn').forEach(function (b) {
      var v = full ? 'true' : 'false';
      if (b.getAttribute('aria-pressed') !== v) {
        b.setAttribute('aria-pressed', v);
        b.title = full ? 'Küçült (Esc)' : 'Tam ekran';
      }
    });
  }
  var queued = false;
  new MutationObserver(function () {
    if (queued) return;
    queued = true;
    requestAnimationFrame(function () { queued = false; apply(); });
  }).observe(document.body, { childList: true, subtree: true });
  // Geçiş: panel hiç saydamlaşmaz ve ölçeklenmez. Son düzen bir kez uygulanır,
  // ardından yalnızca clip-path: inset(... round) eski kutudan yeni kutuya
  // canlanır (içerik genişlikleri hep doğru kalır, Streamlit yeniden çalışmaz).
  // Küçültmede panel geçiş boyunca tam ekran kutuda kalır ama iç boşlukları
  // (padding) küçük panelin içerik alanına eşitlenir: içerik baştan son
  // yerinde durur, kırpma o alana daralır, bitince gerçek düzene geçilir.
  var EASE = 'cubic-bezier(0.2, 0, 0, 1)', DURATION = 280;
  var RADIUS = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--radius')) || 16;
  var cleanup = null;
  function inset(r, box) {
    return 'inset(' + (r.top - box.top) + 'px ' + (box.right - r.right) + 'px ' +
      (box.bottom - r.bottom) + 'px ' + (r.left - box.left) + 'px round ';
  }
  function backdrop(fromO, toO) {
    var d = document.createElement('div');
    d.className = 'ss-panel-backdrop';
    document.body.appendChild(d);
    var an = d.animate([{ opacity: fromO }, { opacity: toO }],
                       { duration: DURATION, easing: EASE, fill: 'forwards' });
    return { el: d, anim: an };
  }
  function setFull(on) {
    if (cleanup) cleanup();
    var el = panel();
    var animate = el && isOpen() &&
      !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    var first = animate ? el.getBoundingClientRect() : null;
    full = on;
    apply();
    if (!animate) return;
    var last = el.getBoundingClientRect();
    if (!last.width || !last.height || !first.width) return;
    var props = ['top', 'right', 'bottom', 'left', 'width', 'max-width', 'border',
                 'border-radius', 'padding', 'z-index'];
    var box = last, clipFrom, clipTo;
    if (!on) {
      // Küçültme: tam ekran kutu + küçük panelin içerik alanı kadar iç boşluk.
      var cs = getComputedStyle(el), vw = innerWidth, vh = innerHeight;
      var px = function (v) { return parseFloat(cs.getPropertyValue(v)) || 0; };
      var pad = [
        last.top + px('border-top-width') + px('padding-top'),
        (vw - last.right) + px('border-right-width') + px('padding-right'),
        (vh - last.bottom) + px('border-bottom-width') + px('padding-bottom'),
        last.left + px('border-left-width') + px('padding-left')
      ];
      var set = function (k, v) { el.style.setProperty(k, v, 'important'); };
      set('top', '0px'); set('right', '0px'); set('bottom', '0px'); set('left', 'auto');
      set('width', '100vw'); set('max-width', '100vw'); set('border', 'none');
      set('border-radius', '0px'); set('z-index', '1000003');
      set('padding', pad.map(function (v) { return v + 'px'; }).join(' '));
      box = { top: 0, left: 0, right: vw, bottom: vh };
      clipFrom = inset(first, box) + '0px)';
      clipTo = inset(last, box) + RADIUS + 'px)';
    } else {
      clipFrom = inset(first, box) + RADIUS + 'px)';
      clipTo = 'inset(0px 0px 0px 0px round 0px)';
    }
    var dim = backdrop(on ? 0 : 1, on ? 1 : 0);
    var clip = el.animate([{ clipPath: clipFrom }, { clipPath: clipTo }],
                          { duration: DURATION, easing: EASE });
    var done = false;
    cleanup = function () {
      if (done) return;
      done = true; cleanup = null;
      clip.cancel();
      dim.anim.cancel(); dim.el.remove();
      props.forEach(function (k) { el.style.removeProperty(k); });
    };
    clip.onfinish = cleanup;
  }
  document.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('.ss-full-btn');
    if (!b) return;
    e.preventDefault();
    setFull(!isFull());
  }, true);
  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Escape' || !isFull() || !isOpen()) return;
    e.preventDefault(); e.stopPropagation();
    setFull(false);
  }, true);
})();
"""

# st.html betik çalıştırmaz; gizli bir bileşen iframe'i yukarıdaki betiği üst
# sayfaya bir kez ekler (aynı köken). Farklı kökende tam ekran tuşu çalışmaz.
FULLSCREEN_LISTENER_HTML = """
<script>
(function () {
  try {
    var w = window.parent;
    if (!w || w.__ssFullBound) return;
    var s = w.document.createElement('script');
    s.textContent = %s;
    w.document.head.appendChild(s);
  } catch (err) { /* farklı köken */ }
})();
</script>
""" % json.dumps(FULLSCREEN_JS)

FULLSCREEN_BUTTON_HTML = """
<button type="button" class="ss-full-btn" title="Tam ekran" aria-label="Tam ekran / küçült"
        aria-pressed="false">
  <span class="ss-ms ss-ms-open">open_in_full</span>
  <span class="ss-ms ss-ms-close">close_fullscreen</span>
</button>
"""


def _new_chat():
    st.session_state.messages = []
    st.session_state.pending_question = None


def message_review_ids(message):
    return list(dict.fromkeys(
        re.findall(r"review_id:\s*(\d+)", str(message.get("content", "")))
    ))


def render_assistant_button():
    """Sağ üst köşedeki sabit tuş (CSS: .ss-fab-marker)."""
    is_open = st.session_state.get("assistant_open", False)
    with st.container():
        st.html('<span class="ss-fab-marker"></span>')
        st.button(
            "Asistanı kapat" if is_open else "Asistan",
            key="assistant_toggle",
            type="primary",
            on_click=_toggle_assistant,
            help="SteamSense asistanı: yorum sayıları, dönem karşılaştırmaları, "
            "oyuncu grupları ve örnek yorumlar.",
        )


def render_review_list(message_index, message, parts):
    """Örnek yorum listesi: her yorumun yanında tuş; basınca metin çeviriyle yer değiştirir."""
    header, items, footer = parts
    lookup = review_lookup_for((message.get("metadata") or {}).get("game"))
    keys = {rid: f"chat_{message_index}_{rid}" for _, rid, _ in items}
    prefetch_translations([
        lookup.get(rid) for rid in keys
        if is_translation_open(keys[rid]) and lookup.get(rid)
    ])

    if header:
        st.markdown(header)
    lang = current_language()
    for number, rid, body in items:
        text_col, button_col = st.columns([6, 1.3], vertical_alignment="top")
        original = lookup.get(rid)
        with button_col:
            opened = bool(original) and translate_toggle(
                keys[rid],
                label=f"{language_name(lang)}",
                help_text=f"{number}. yorumu {language_name(lang)} diline çevir",
                open_label="Orijinal",
            )
        with text_col:
            if opened:
                translated = get_cached_translation(original, lang) or translate(original, lang)
                if translated:
                    st.markdown(f"{number}. [review_id: {rid}] {translated}")
                    st.caption(f"{language_flag(lang)} {language_name(lang)} çeviri")
                    continue
                st.caption("Çeviri yapılamadı. İnternet bağlantısını veya Ollama'nın açık olduğunu kontrol edin.")
            st.markdown(f"{number}. [review_id: {rid}] {body}")
    if footer:
        st.markdown(footer)


def render_chat_messages():
    for message_index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            # Cevapta çeviri zaten varsa ayrıca tuş gösterme.
            content_text = str(message["content"])
            already_translated = "Türkçesi:**" in content_text or "**Çeviri (" in content_text
            parts = None
            if message["role"] == "assistant" and not already_translated:
                parts = split_review_list(content_text)
            if parts:
                render_review_list(message_index, message, parts)
            else:
                st.markdown(message["content"])

            if message["role"] == "assistant" and "metadata" in message:
                metadata = message["metadata"]

                with st.expander("Teknik detaylar"):
                    if metadata.get("notes"):
                        st.caption("HESAPLAMA NOTLARI")
                        st.markdown(metadata["notes"])

                    left, right = st.columns(2)

                    with left:
                        st.caption("SORU TÜRÜ (INTENT)")
                        st.write(display_value(metadata.get("intent")))
                        st.caption("OYUNCU SEGMENTİ")
                        st.write(display_value(metadata.get("segment")))
                        st.caption("DÖNEM")
                        st.write(display_value(metadata.get("period")))

                    with right:
                        st.caption("DUYGU")
                        st.write(display_value(metadata.get("sentiment")))
                        st.caption("KONU")
                        st.write(display_value(topic_tr(metadata["topic"]) if metadata.get("topic") else None))
                        st.caption("KAYNAK / MODEL GÜVENİ")
                        st.write(
                            f"{display_value(metadata.get('intent_source'))} / "
                            f"{display_value(metadata.get('model_confidence'))}"
                        )


def submit_question(question):
    history = deepcopy(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    progress = {"text": ""}
    st.session_state.chat_progress = progress
    st.session_state.chat_job = get_chat_executor().submit(
        ask_and_log,
        question,
        history,
        progress,
        GAME["key"],
    )


def render_assistant_panel():
    """Sağda sabit duran sohbet paneli (CSS: .ss-assistant-marker).

    Panel her zaman çizilir; kapalıyken "ss-closed" sınıfıyla sağa kayıp
    gizlenir. Böylece açılış/kapanış CSS geçişiyle yumuşak olur ve sayfa
    değişince panel yeniden oluşmaz. Panel kapalıyken biten cevap da
    geçmişe eklenir (bekleyen iş varken watch_chat_job her zaman çalışır).
    """
    busy = st.session_state.get("chat_job") is not None
    state = "ss-open" if st.session_state.get("assistant_open", False) else "ss-closed"

    with st.container(border=True):
        st.html(f'<span class="ss-assistant-marker {state}"></span>')

        head_left, head_right, head_full, head_close = st.columns(
            [3, 1.4, 0.45, 0.45], vertical_alignment="center", gap="small"
        )
        with head_left:
            st.html(
                f"""
                <div class="ss-assist-head">
                    <div class="ss-assist-title">SteamSense Asistan</div>
                    <div class="ss-assist-sub">{esc(GAME_NAME)} · {esc(UPDATE_NAME)}</div>
                </div>
                """
            )
        with head_right:
            st.button(
                "Yeni sohbet",
                key="new_chat",
                on_click=_new_chat,
                disabled=busy or not st.session_state.messages,
                use_container_width=True,
            )
        with head_full:
            st.html(FULLSCREEN_BUTTON_HTML)
        with head_close:
            st.button(
                "",
                key="assistant_close",
                icon=":material/close:",
                on_click=_close_assistant,
                help="Asistanı kapat",
                use_container_width=True,
            )

        status, status_text = cached_ollama_status()
        if status != "ready":
            st.caption(status_text)

        if any(
            m["role"] == "assistant" and message_review_ids(m)
            for m in st.session_state.messages
        ):
            language_picker("assistant")

        # Mesajlar kendi içinde kayan bir alanda; soru kutusu hep görünür.
        messages_area = st.container(height=420, border=False)
        with messages_area:
            st.html('<span class="ss-chat-scroll-marker"></span>')
            render_messages_area(busy)

        typed_question = st.chat_input(
            f"{GAME['short_name']} yorumları hakkında sorun…",
            key="main_chat_input",
            disabled=busy,
        )

        user_question = None
        if not busy:
            pending = st.session_state.get("pending_question")
            if pending:
                user_question = pending
                st.session_state.pending_question = None
            elif typed_question:
                user_question = typed_question

        if user_question:
            submit_question(user_question)
            st.rerun()


def render_messages_area(busy):
    """Kayan mesaj alanı: örnek sorular, sohbet geçmişi ve akan cevap."""
    if not st.session_state.messages:
        st.html(
            """
            <div class="ss-assist-empty">
                Sayılar doğrudan veriden hesaplanır; Gemma yalnızca kısa bir
                açıklama ekler. Örnek sorular:
            </div>
            """
        )
        for index, question in enumerate(QUICK_QUESTIONS):
            if st.button(
                question,
                use_container_width=True,
                key=f"quick_{index + 1}",
                disabled=busy,
            ):
                st.session_state.pending_question = question

    render_chat_messages()
    # Parça (fragment) her 0,06 sn yeniden çalışır; yalnızca bekleyen bir cevap
    # varken çizilir. Boşta çalışmaya devam etseydi saniyede 5 kez DOM'u
    # güncelleyip tüm sayfada stil hesabı yaptırırdı (kasmanın asıl nedeni).
    if st.session_state.get("chat_job") is not None:
        watch_chat_job()


# ==========================================================
# YÖNLENDİRME
# ==========================================================

render_assistant_button()
components.html(FULLSCREEN_LISTENER_HTML, height=0)
# Panel sayfa içeriğinden önce çizilir: her sayfada ağaçtaki yeri aynı kalır,
# sayfa değişince yeniden oluşmaz (titreme ve tekrar animasyon olmaz).
render_assistant_panel()

if page == PAGES[0]:
    render_overview()
elif page == PAGES[1]:
    render_segments()
elif page == PAGES[2]:
    render_topics()
else:
    render_reviews()


