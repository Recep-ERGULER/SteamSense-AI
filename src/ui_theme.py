# ui_theme.py — Arayüz teması
# Renkler, CSS, grafik (Plotly) düzeni ve kart/rozet gibi HTML parçaları.
# Kullanan: app.py

import base64
import html
import math


# RENKLER
INK = "#0F1115"
MUTED = "#6B7280"
FAINT = "#9CA3AF"
LINE = "#ECEDF1"
CARD = "#FFFFFF"
BG = "#F4F5F7"
GREEN = "#22C55E"
GREEN_DARK = "#15803D"
GREEN_SOFT = "#DCFCE7"
GREEN_BAR = "#BBF7D0"
ORANGE = "#F97316"
ORANGE_SOFT = "#FFEDD5"
RED = "#EF4444"
RED_SOFT = "#FEE2E2"
GRAY_BAR = "#E9EBEF"

POSITIVE_COLOR = GREEN
NEGATIVE_COLOR = ORANGE

SEGMENT_COLORS = {
    "Düşük Oynama Süresi": "#A7F3D0",
    "Orta Oynama Süresi": "#34D399",
    "Yüksek Oynama Süresi": "#047857",
}

FONT_FAMILY = "'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif"


# CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #0F1115;
    --muted: #6B7280;
    --faint: #9CA3AF;
    --line: #ECEDF1;
    --card: #FFFFFF;
    --bg: #F4F5F7;
    --green: #22C55E;
    --green-dark: #15803D;
    --green-soft: #DCFCE7;
    --orange: #F97316;
    --orange-soft: #FFEDD5;
    --radius: 22px;
    --shadow: 0 1px 2px rgba(16, 24, 40, 0.04), 0 10px 30px rgba(16, 24, 40, 0.05);
    --shadow-hover: 0 2px 4px rgba(16, 24, 40, 0.05), 0 18px 40px rgba(16, 24, 40, 0.09);
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

html { scroll-behavior: smooth; }

html, body, [class*="css"], .stApp, button, input, textarea, select {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}

/* Material ikon yazı tipini koru (Streamlit simgeleri) */
[data-testid="stIconMaterial"], .material-symbols-rounded,
[data-testid="stExpanderToggleIcon"] {
    font-family: 'Material Symbols Rounded' !important;
}

.stApp {
    background:
        radial-gradient(1100px 520px at 0% -10%, #FDEBDD 0%, rgba(253, 235, 221, 0) 60%),
        radial-gradient(900px 520px at 100% 0%, #DDF5E7 0%, rgba(221, 245, 231, 0) 55%),
        var(--bg);
    color: var(--ink);
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
[data-testid="stAppDeployButton"], .stDeployButton { display: none !important; }
#MainMenu, footer { visibility: hidden; }

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}
/* Orta genişlik (≈1024–1200 px): kenar çubuğu yer kapladığı için iç boşluk azalır. */
@media (max-width: 1200px) {
    .block-container { padding-left: 1.5rem; padding-right: 1.5rem; }
}

/* ---------- Kenar çubuğu ---------- */
[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.92);
    border-right: 1px solid var(--line);
    backdrop-filter: blur(12px);
}
[data-testid="stSidebar"] .block-container,
[data-testid="stSidebarContent"] { padding-top: 0.6rem; }

.ss-brand {
    display: flex; align-items: center; gap: 12px;
    padding: 6px 4px 14px 4px;
}
.ss-brand-logo {
    width: 42px; height: 42px; border-radius: 14px;
    background: var(--ink); color: #fff;
    display: grid; place-items: center;
    font-weight: 800; font-size: 18px;
    box-shadow: 0 8px 20px rgba(15, 17, 21, 0.22);
}
.ss-brand-name { font-weight: 800; font-size: 16px; color: var(--ink); line-height: 1.1; }
.ss-brand-sub { font-size: 12px; color: var(--muted); }
.ss-pro {
    margin-left: 4px; padding: 2px 8px; border-radius: 999px;
    background: var(--green-soft); color: var(--green-dark);
    font-size: 11px; font-weight: 700;
}
.ss-side-label {
    font-size: 11px; font-weight: 700; letter-spacing: 0.08em;
    color: var(--faint); text-transform: uppercase;
    margin: 18px 4px 8px 4px;
}

/* Menü: radyo düğmelerini hap biçimli bağlantılara çevir */
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    width: 100%;
    padding: 10px 14px;
    margin: 0;
    border-radius: 14px;
    cursor: pointer;
    transition: background 0.25s var(--ease), color 0.25s var(--ease), transform 0.25s var(--ease);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    font-size: 14px; font-weight: 600; color: #374151;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: #F3F4F6; transform: translateX(2px);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: var(--ink);
    box-shadow: 0 10px 24px rgba(15, 17, 21, 0.18);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { color: #fff; }

.ss-side-info {
    background: #F8F9FA; border: 1px solid var(--line);
    border-radius: 18px; padding: 14px 16px; margin-top: 6px;
}
.ss-side-row { display: flex; justify-content: space-between; gap: 8px; padding: 5px 0; font-size: 13px; }
.ss-side-row span:first-child { color: var(--muted); }
.ss-side-row span:last-child { color: var(--ink); font-weight: 600; text-align: right; }

/* ---------- Taşma önlemleri ----------
   Flex/grid çocukları varsayılan olarak içeriklerinden dar olamaz (min-width:
   auto); uzun bir kelime veya rozet sütunu kartın dışına iter. */
[data-testid="column"], [data-testid="stColumn"],
[data-testid="stVerticalBlock"], [data-testid="stElementContainer"],
[data-testid="stHtml"] { min-width: 0; max-width: 100%; }
[data-testid="stHtml"] { overflow-wrap: break-word; }
.ss-badge, .ss-chip-pill { white-space: nowrap; }

/* ---------- Kartlar (st.container(border=True) + .ss-card-marker) ---------- */
.ss-card-marker { display: none; }
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-card-marker) {
    background: var(--card);
    border: 1px solid var(--line) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow);
    transition: box-shadow 0.35s var(--ease);
    /* "backwards": animasyon bitince transform kalmaz. Kalıcı transform kartı
       ayrı bir GPU katmanına alır; içindeki st.dataframe tuvali (canvas)
       pencere boyutu/yakınlaştırma değişince siyah kalabiliyordu. */
    animation: ss-rise 0.55s var(--ease) backwards;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-card-marker):hover {
    box-shadow: var(--shadow-hover);
}

@keyframes ss-rise {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes ss-fade { from { opacity: 0; } to { opacity: 1; } }

[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stVerticalBlockBorderWrapper"] { animation-delay: 0.06s; }
[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stVerticalBlockBorderWrapper"] { animation-delay: 0.12s; }
[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stVerticalBlockBorderWrapper"] { animation-delay: 0.18s; }

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; scroll-behavior: auto !important; }
}

/* ---------- Sayfa başlığı ---------- */
.ss-crumb { font-size: 13px; color: var(--muted); margin-bottom: 6px; animation: ss-fade 0.5s ease both; }
.ss-crumb b { color: var(--ink); font-weight: 600; }
.ss-title {
    font-size: 30px; font-weight: 800; letter-spacing: -0.02em;
    color: var(--ink); line-height: 1.15; margin: 0;
    animation: ss-rise 0.55s var(--ease) both;
}
.ss-subtitle { color: var(--muted); font-size: 14.5px; margin-top: 6px; max-width: 720px; animation: ss-fade 0.7s ease both; }
.ss-head-chips { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 8px; margin-top: 8px; }
.ss-chip-pill {
    display: inline-flex; align-items: center; gap: 6px;
    background: #fff; border: 1px solid var(--line);
    padding: 8px 14px; border-radius: 999px;
    font-size: 13px; color: var(--ink); font-weight: 600;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
}
.ss-chip-pill.dark { background: var(--ink); color: #fff; border-color: var(--ink); }

/* ---------- Kart içerikleri ---------- */
.ss-card-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px 10px; margin-bottom: 4px; min-width: 0; }
.ss-card-head-main { min-width: 0; }
.ss-card-head-side { flex: 0 0 auto; }
.ss-card-title { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; color: var(--ink); }
.ss-icon {
    width: 32px; height: 32px; border-radius: 10px;
    background: #F3F4F6; display: grid; place-items: center; font-size: 15px;
}
.ss-card-note { font-size: 12.5px; color: var(--muted); }

.ss-kpi-label { display: flex; align-items: center; gap: 10px; min-width: 0; color: var(--muted); font-size: 13.5px; font-weight: 600; }
.ss-kpi-value { font-size: clamp(22px, 2.3vw, 30px); font-weight: 800; letter-spacing: -0.02em; color: var(--ink); margin: 10px 0 6px 0; }
.ss-kpi-foot { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; font-size: 12.5px; color: var(--muted); }

.ss-badge {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 3px 9px; border-radius: 999px;
    font-size: 12px; font-weight: 700; white-space: nowrap;
}
.ss-badge.up { background: var(--green-soft); color: var(--green-dark); }
.ss-badge.down { background: var(--orange-soft); color: #C2410C; }
.ss-badge.neutral { background: #F3F4F6; color: #374151; }
.ss-badge.dark { background: var(--ink); color: #fff; }

.ss-callout {
    display: flex; align-items: center; gap: 10px;
    background: var(--ink); color: #fff;
    border-radius: 16px; padding: 12px 14px;
    font-size: 13px; font-weight: 600; margin-top: 10px;
}
.ss-callout .ss-badge { background: rgba(255, 255, 255, 0.12); color: #fff; }

.ss-mini-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 10px; margin-top: 6px; }
.ss-mini { background: #F8F9FA; border: 1px solid var(--line); border-radius: 16px; padding: 12px 14px; min-width: 0; }
.ss-mini-label { font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 4px 6px; }
.ss-mini-value { font-size: 22px; font-weight: 800; color: var(--ink); margin-top: 6px; }

/* Liste (öne çıkan konular / gruplar) */
.ss-list-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px 10px;
    padding: 11px 12px; border-radius: 14px; border: 1px solid var(--line);
    margin-bottom: 8px; background: #fff;
    transition: transform 0.25s var(--ease), border-color 0.25s var(--ease);
}
.ss-list-row:hover { transform: translateX(3px); border-color: #D1D5DB; }
.ss-list-name { font-weight: 600; font-size: 13.5px; color: var(--ink); }
.ss-list-sub { font-size: 12px; color: var(--muted); }
.ss-list-right { display: flex; flex: 0 0 auto; align-items: center; gap: 8px; font-weight: 700; font-size: 13.5px; }

.ss-progress { height: 8px; background: #F1F2F4; border-radius: 999px; overflow: hidden; margin-top: 8px; }
.ss-progress > span { display: block; height: 100%; border-radius: 999px; background: var(--green); animation: ss-grow 0.9s var(--ease) both; transform-origin: left; }
@keyframes ss-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }

/* Tablo */
.ss-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 13px; }
.ss-table th {
    text-align: left; font-weight: 600; color: var(--muted); font-size: 12px;
    padding: 10px 8px; border-bottom: 1px solid var(--line); white-space: nowrap;
}
.ss-table td { padding: 12px 8px; border-bottom: 1px solid #F3F4F6; color: var(--ink); vertical-align: top; overflow-wrap: break-word; }
.ss-table tr { transition: background 0.2s ease; }
.ss-table tbody tr:hover { background: #FAFAFB; }
.ss-table .ss-review { color: #374151; min-width: 160px; max-width: 420px; line-height: 1.45; }
/* Dar kartta tablo harf harf kırılmaz; kendi kutusunda yatay kayar. */
.ss-table-wrap { max-width: 100%; overflow-x: auto; }
.ss-table-wrap .ss-table { min-width: 480px; }
.ss-table .ss-id { color: var(--muted); font-size: 12px; white-space: nowrap; }
.ss-table td:nth-child(3) { white-space: nowrap; }

/* Segment kartı */
.ss-seg-name { font-weight: 800; font-size: 16px; color: var(--ink); }
.ss-seg-range { font-size: 12.5px; color: var(--muted); margin-top: 2px; }
.ss-seg-big { font-size: clamp(24px, 2.6vw, 34px); font-weight: 800; letter-spacing: -0.02em; margin: 12px 0 2px 0; }
.ss-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

/* Uyarı / bilgi notu */
.ss-note {
    border: 1px dashed #D1D5DB; border-radius: 16px; padding: 12px 14px;
    color: var(--muted); font-size: 12.5px; background: rgba(255, 255, 255, 0.6);
}

/* ---------- Streamlit bileşenleri ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 999px !important;
    border: 1px solid var(--line) !important;
    background: #fff !important;
    color: var(--ink) !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.1rem !important;
    transition: transform 0.25s var(--ease), box-shadow 0.25s var(--ease), background 0.25s var(--ease) !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 22px rgba(16, 24, 40, 0.08);
    border-color: #D1D5DB !important;
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
    background: var(--ink) !important; color: #fff !important; border-color: var(--ink) !important;
}

/* Yorum çeviri tuşu: küçük, yazıya yakın hap */
[class*="st-key-tr_btn_"] button {
    padding: 0.2rem 0.75rem !important; min-height: 0 !important;
    font-size: 12.5px !important; white-space: nowrap;
    color: #2F6FED !important; border-color: #DCE6FB !important; background: #F5F8FF !important;
}
[class*="st-key-tr_btn_"] button:hover { background: #EAF1FF !important; border-color: #BFD2F8 !important; }
[class*="st-key-tr_btn_"] button p::before { content: "🌐 "; }

/* Son yorumlar: satır satır, tuş yorumun yanında */
.ss-rev-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
.ss-rev-meta .ss-rev-no { font-weight: 800; color: var(--ink); }
.ss-rev-text { font-size: 13.5px; line-height: 1.5; color: #374151; overflow-wrap: anywhere; }
.ss-rev-text.ss-translated { color: var(--ink); }
.ss-rev-lang { font-size: 11.5px; color: #2F6FED; font-weight: 600; margin-top: 3px; }
[class*="st-key-lrow_"] { padding: 10px 0; border-bottom: 1px solid #F3F4F6; }
[class*="st-key-lrow_"]:last-child { border-bottom: none; }

[data-baseweb="select"] > div, .stTextInput input {
    border-radius: 14px !important;
    border-color: var(--line) !important;
    background: #fff !important;
}

/* st.dataframe'e kırpma (overflow:hidden + border-radius) uygulanmaz: yuvarlak
   köşeli kırpma maskesi içindeki tuval, boyut değişiminden sonra GPU'da siyah
   çizilebiliyor. Tablonun kendi çerçevesi ve köşeleri yeterli. */
[data-testid="stExpander"] details { border-radius: 14px !important; border-color: var(--line) !important; background: #FAFAFB; }

/* ---------- Yorum tablosu sayfalama ---------- */
.ss-pager-marker { display: none; }
.ss-pager-info { color: var(--muted); font-size: 13px; text-align: right; overflow-wrap: anywhere; line-height: 1.3; }
[data-testid="stElementContainer"]:has(.ss-pager-marker) + [data-testid="stElementContainer"] [data-testid="stHorizontalBlock"],
[data-testid="stElementContainer"]:has(.ss-pager-marker) + [data-testid="stHorizontalBlock"] { gap: 0.5rem; }
[data-testid="stElementContainer"]:has(.ss-pager-marker) + * .stButton > button { padding: 0.45rem 0.6rem !important; white-space: nowrap; }

/* ---------- Sohbet ---------- */
.ss-chat-hero { text-align: center; padding: 26px 10px 8px 10px; animation: ss-rise 0.6s var(--ease) both; }
.ss-chat-hero-icon {
    width: 64px; height: 64px; border-radius: 22px; margin: 0 auto 14px auto;
    background: var(--ink); color: #fff; display: grid; place-items: center; font-size: 28px;
    box-shadow: 0 18px 40px rgba(15, 17, 21, 0.22);
}
.ss-chat-hero h2 { font-size: 26px; font-weight: 800; margin: 0; color: var(--ink); letter-spacing: -0.02em; }
.ss-chat-hero p { color: var(--muted); margin-top: 8px; font-size: 14.5px; }

[data-testid="stChatMessage"] {
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 14px 16px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--ink);
    border-color: var(--ink);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) li { color: #fff; }

/* Varsayılan sohbet avatarlarını gizle (emoji benzeri simgeler) */
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] { display: none !important; }

[data-testid="stChatInput"] {
    border-radius: 18px !important;
    border: 1px solid var(--line) !important;
    background: #fff !important;
    box-shadow: 0 10px 30px rgba(16, 24, 40, 0.08);
}
[data-testid="stBottom"] > div { background: transparent; }

.ss-loading { display: flex; align-items: center; gap: 12px; min-height: 30px; color: var(--muted); font-size: 14px; }
.ss-loading-dots span {
    display: inline-block; width: 7px; height: 7px; margin-right: 4px; border-radius: 50%;
    background: var(--ink); animation: ss-bounce 1.2s infinite ease-in-out both;
}
.ss-loading-dots span:nth-child(2) { animation-delay: 0.15s; }
.ss-loading-dots span:nth-child(3) { animation-delay: 0.3s; }
@keyframes ss-bounce { 0%, 80%, 100% { transform: scale(0.5); opacity: 0.4; } 40% { transform: scale(1); opacity: 1; } }

.ss-footer { text-align: center; color: var(--faint); font-size: 12.5px; padding: 26px 0 4px 0; }

/* ---------- Asistan: sağ üst tuş (.ss-fab-marker) ---------- */
.ss-fab-marker, .ss-assistant-marker { display: none; }
.st-key-assistant_toggle {
    position: fixed;
    top: 0.7rem;
    right: 4.4rem;
    left: auto !important;
    z-index: 1000002;
    width: max-content !important;
}
/* İçteki Streamlit kutuları sütun genişliğini (px) taşır; tuş kendi boyunda kalsın. */
.st-key-assistant_toggle > div,
.st-key-assistant_toggle [data-testid="stTooltipHoverTarget"] {
    width: auto !important;
}
.st-key-assistant_toggle button {
    background: var(--ink) !important;
    border: 1px solid var(--ink) !important;
    color: #fff !important;
    border-radius: 999px !important;
    padding: 0.42rem 1.15rem 0.42rem 0.95rem !important;
    min-height: 0 !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
    box-shadow: 0 10px 26px rgba(15, 17, 21, 0.22);
    transition: transform 0.2s var(--ease), box-shadow 0.2s var(--ease);
}
.st-key-assistant_toggle button p {
    color: #fff !important;
    font-size: 14px !important;
}
.st-key-assistant_toggle button::before {
    content: "";
    display: inline-block;
    width: 8px; height: 8px; margin-right: 8px; border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.25);
}
.st-key-assistant_toggle button:hover {
    transform: translateY(-1px);
    box-shadow: 0 14px 30px rgba(15, 17, 21, 0.28);
}

/* ---------- Asistan paneli (.ss-assistant-marker) ---------- */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker),
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] .st-key-new_chat) {
    position: fixed;
    top: 3.6rem;
    right: 1rem;
    bottom: 1rem;
    /* 1366 px ekranda ~615 px; geniş ekranda en çok 720 px; dar ekranda
       en az 420 px (ekrandan taşmaz, ≤760 px'te tam genişlik). */
    width: clamp(420px, 45vw, 720px);
    max-width: calc(100vw - 2rem);
    z-index: 1000001;
    overflow-y: auto;
    overscroll-behavior: contain;
    background: var(--card);
    border: 1px solid var(--line) !important;
    border-radius: var(--radius) !important;
    box-shadow: 0 24px 60px rgba(16, 24, 40, 0.18), 0 2px 6px rgba(16, 24, 40, 0.06);
    padding: 14px 16px 10px 16px !important;
    /* Açılış/kapanış: yalnızca transform + opacity geçişi (yeniden çalıştırmada
       tekrar oynamaz). Panel kapalıyken de DOM'da durur, sağa kayıp gizlenir. */
    transform: translateX(0);
    opacity: 1;
    visibility: visible;
    transition:
        transform 0.3s cubic-bezier(0.22, 1, 0.36, 1),
        opacity 0.22s ease,
        visibility 0s linear 0s;
    /* Konum/genişlik geçişi YOK: her karede yerleşim hesabı (kasma) yapar.
       Tam ekran geçişi app.py'deki FLIP betiğiyle transform ile oynar. */
    will-change: transform, opacity;
    contain: layout paint;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker.ss-closed) {
    transform: translateX(calc(100% + 2rem));
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
    transition:
        transform 0.26s cubic-bezier(0.4, 0, 1, 1),
        opacity 0.2s ease,
        visibility 0s linear 0.26s;
}
@media (prefers-reduced-motion: reduce) {
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker) {
        transition: none !important;
    }
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker) [data-testid="stChatMessage"],
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] .st-key-new_chat) [data-testid="stChatMessage"] {
    padding: 10px 12px;
    border-radius: 16px;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker) [data-testid="stChatMessage"] p,
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] .st-key-new_chat) [data-testid="stChatMessage"] p,
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker) [data-testid="stChatMessage"] li,
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] .st-key-new_chat) [data-testid="stChatMessage"] li {
    font-size: 14px;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker) [data-testid="stChatInput"],
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] .st-key-new_chat) [data-testid="stChatInput"] {
    position: sticky;
    bottom: 0;
    z-index: 2;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker) [data-testid="stBaseButton-secondary"] p,
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] .st-key-new_chat) [data-testid="stBaseButton-secondary"] p {
    font-size: 13px;
}
.ss-chat-scroll-marker { display: none; }
/* Panelde kayan mesaj alanı: ekran yüksekliğine göre; soru kutusu altta sabit. */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-chat-scroll-marker) {
    height: calc(100vh - 15.5rem) !important;
    min-height: 220px;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-chat-scroll-marker) [data-testid="stElementContainer"]:has(.ss-chat-scroll-marker) {
    display: none;
}
/* Panel içi dikey düzen: başlık ve uyarılar üstte, mesaj alanı kalan bütün
   yüksekliği alır, soru kutusu her zaman panelin en altında görünür.
   Sabit "100vh - x rem" yükseklikleri uyarı satırı veya dil seçici
   eklendiğinde soru kutusunu ekranın dışına itiyordu (özellikle tam ekranda). */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker) > div {
    height: 100%;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker) > div > [data-testid="stVerticalBlock"] {
    height: 100%;
    display: flex;
    flex-direction: column;
    flex-wrap: nowrap;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker) > div > [data-testid="stVerticalBlock"] > :not(#ss-none) {
    flex: 0 0 auto;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker) > div > [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"]:has(.ss-chat-scroll-marker):not(#ss-none) {
    flex: 1 1 0;
    height: auto !important;
    min-height: 140px;
}
.ss-assist-title { font-size: 17px; font-weight: 800; color: var(--ink); letter-spacing: -0.01em; }
.ss-assist-sub { font-size: 12.5px; color: var(--muted); margin-top: 2px; }
.ss-assist-empty { font-size: 13.5px; color: var(--muted); line-height: 1.5; margin: 2px 0 2px 0; }

@media (max-width: 760px) {
    .block-container { padding-top: 3.2rem; }
    .ss-title { font-size: 24px; }
    .ss-head-chips { justify-content: flex-start; }
    .ss-kpi-value { font-size: 26px; }
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-assistant-marker),
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] .st-key-new_chat) {
        top: 3.4rem; right: 0.5rem; left: 0.5rem; bottom: 0.5rem; width: auto;
    }
}

/* ---------- Asistan: tam ekran (panelde data-ss-full="1") ----------
   Öznitelik tarayıcıda (app.py FULLSCREEN_JS) doğrudan panel kutusuna konur;
   Streamlit yeniden çalışmaz. Seçici :has() kullanmaz ve yalnızca paneli
   etkiler (sayfanın tamamında stil hesabı yapılmaz); :not(#ss-none) yalnızca
   önceliği (specificity) yükseltir. Panel tüm ekranı kaplar; içerik en çok 860 px genişlikte ortalanır (okuma genişliği).
   Fixed panel sağ üst tuşun (z-index 1000002) üstünde kalır, tuşu örter. */
[data-testid="stVerticalBlockBorderWrapper"][data-ss-full="1"]:not(#ss-none) {
    top: 0;
    right: 0;
    bottom: 0;
    left: auto;
    width: 100vw;
    max-width: 100vw;
    z-index: 1000003;
    border: none !important;
    border-radius: 0 !important;
    padding: 14px max(24px, calc((100vw - 860px) / 2)) 14px max(24px, calc((100vw - 860px) / 2)) !important;
}
[data-ss-full="1"] [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stHtml"] .ss-chat-scroll-marker) {
    height: calc(100vh - 9.9rem) !important;
}
/* Tam ekran geçişinde panelin arkasındaki hafif karartma (yalnızca geçiş
   boyunca; panel kendisi saydamlaşmaz, clip-path ile büyür/küçülür). */
.ss-panel-backdrop {
    position: fixed; inset: 0; z-index: 1000000; pointer-events: none;
    background: rgba(16, 24, 40, 0.16); opacity: 0;
}
/* Tam ekran tuşu (düz HTML; tıklamayı FULLSCREEN_JS yakalar). */
.ss-full-btn {
    display: flex; align-items: center; justify-content: center;
    width: 100%; min-height: 2.35rem; padding: 0;
    background: var(--card); color: var(--ink);
    border: 1px solid rgba(49, 51, 63, 0.2); border-radius: 0.5rem;
    cursor: pointer; transition: border-color 0.15s ease, color 0.15s ease;
}
.ss-full-btn:hover { border-color: var(--ink); }
.ss-full-btn:focus-visible { outline: 2px solid var(--ink); outline-offset: 1px; }
.ss-ms {
    font-family: "Material Symbols Rounded"; font-size: 20px; line-height: 1;
    font-weight: normal; font-style: normal; letter-spacing: normal;
    text-transform: none; white-space: nowrap; direction: ltr;
    font-feature-settings: "liga"; -webkit-font-smoothing: antialiased;
}
.ss-ms-close { display: none; }
[data-ss-full="1"] .ss-ms-open { display: none; }
[data-ss-full="1"] .ss-ms-close { display: inline; }
/* Başlıktaki simge tuşları (tam ekran / kapat). */
.st-key-assistant_close button {
    padding: 0.25rem 0 !important;
    min-height: 2.35rem;
}
/* Tam ekran betiğinin gizli iframe'i yer kaplamasın. */
[data-testid="stElementContainer"]:has(> iframe[height="0"]),
[data-testid="element-container"]:has(> iframe[height="0"]) {
    display: none;
}
</style>
"""


# PLOTLY
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def style_figure(fig, height=320, show_legend=False):
    """Grafiklere ortak, sade ve açık tema düzeni uygular."""
    fig.update_layout(
        height=height,
        margin=dict(l=6, r=6, t=10, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, color=INK, size=12.5),
        showlegend=show_legend,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            title_text="", font=dict(size=12, color=MUTED),
        ),
        hoverlabel=dict(
            bgcolor=INK, bordercolor=INK,
            font=dict(family=FONT_FAMILY, color="#FFFFFF", size=12.5),
        ),
        bargap=0.38,
        transition=dict(duration=500, easing="cubic-in-out"),
    )
    fig.update_xaxes(
        showgrid=False, zeroline=False, showline=False,
        tickfont=dict(color=MUTED, size=12), title_text="", tickangle=0,
    )
    fig.update_yaxes(
        gridcolor="#F1F2F4", zeroline=False, showline=False,
        tickfont=dict(color=FAINT, size=11.5), title_text="",
    )
    return fig



# HTML BİLEŞENLERİ

def esc(value) -> str:
    return html.escape(str(value))


def fmt_int(value) -> str:
    return f"{int(value):,}".replace(",", ".")


def fmt_pct(value, digits=1) -> str:
    return f"%{value:.{digits}f}".replace(".", ",")


def delta_badge(delta_pp: float, suffix=" puan") -> str:
    if delta_pp > 0.005:
        cls, arrow = "up", "▲"
    elif delta_pp < -0.005:
        cls, arrow = "down", "▼"
    else:
        cls, arrow = "neutral", "■"
    text = f"{arrow} {abs(delta_pp):.2f}{suffix}".replace(".", ",")
    return f'<span class="ss-badge {cls}">{esc(text)}</span>'


def badge(text, kind="neutral") -> str:
    return f'<span class="ss-badge {esc(kind)}">{esc(text)}</span>'


def sentiment_badge(label) -> str:
    if label == "Positive":
        return badge("Olumlu", "up")
    if label == "Negative":
        return badge("Olumsuz", "down")
    return badge(label, "neutral")


def review_item(number, date, segment, topic, sentiment, text, lang_note=None) -> str:
    """Tek yorum satırı: üstte küçük bilgi çizgisi, altında yorum metni."""
    text = str(text).replace("\n", " ").strip()
    if len(text) > 240:
        text = text[:240].rstrip() + "…"
    note = f'<div class="ss-rev-lang">{esc(lang_note)}</div>' if lang_note else ""
    cls = "ss-rev-text ss-translated" if lang_note else "ss-rev-text"
    return (
        '<div class="ss-rev-meta">'
        f'<span class="ss-rev-no">{number}</span>'
        f'<span>{esc(date)}</span><span>{esc(segment)}</span><span>{esc(topic)}</span>'
        f'{sentiment_badge(sentiment)}</div>'
        f'<div class="{cls}">{esc(text)}</div>{note}'
    )


def page_header(crumb, title, subtitle="", chips=None) -> str:
    chips_html = "".join(
        f'<span class="ss-chip-pill{" dark" if dark else ""}">{esc(text)}</span>'
        for text, dark in (chips or [])
    )
    return f"""
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:16px;margin-bottom:18px;">
        <div>
            <div class="ss-crumb">SteamSense AI &nbsp;/&nbsp; <b>{esc(crumb)}</b></div>
            <h1 class="ss-title">{esc(title)}</h1>
            <div class="ss-subtitle">{esc(subtitle)}</div>
        </div>
        <div class="ss-head-chips">{chips_html}</div>
    </div>
    """


def icon_html(icon) -> str:
    """Simge verilmişse küçük kutu içinde gösterir; boşsa hiçbir şey eklemez."""
    return f'<span class="ss-icon">{esc(icon)}</span>' if icon else ""


def card_head(icon, title, note="", right_html="", marker=True) -> str:
    """Kart başlığı. marker=True kartı işaretler (kenarlık, gölge).

    Başlık kartın içindeki bir st.columns sütununa konuyorsa marker=False
    verilmeli; yoksa sütunun kendisi de kart gibi boyanır, dolgusu yüzünden
    kartın kenarından taşar. O durumda işaretçi kartın kendisine konur.
    """
    note_html = f'<div class="ss-card-note">{esc(note)}</div>' if note else ""
    marker_html = '<span class="ss-card-marker"></span>' if marker else ""
    return f"""
    {marker_html}
    <div class="ss-card-head">
        <div class="ss-card-head-main">
            <div class="ss-card-title">{icon_html(icon)}{esc(title)}</div>
        </div>
        <div class="ss-card-head-side">{right_html}</div>
    </div>
    {note_html}
    """


def kpi_card(icon, label, value, foot_html="") -> str:
    return f"""
    <span class="ss-card-marker"></span>
    <div class="ss-kpi-label">{icon_html(icon)}{esc(label)}</div>
    <div class="ss-kpi-value">{esc(value)}</div>
    <div class="ss-kpi-foot">{foot_html}</div>
    """


def gauge_svg(percent: float, label="Olumlu Oran", segments=13) -> str:
    """Dilimli yarım daire gösterge (0-100)."""
    percent = max(0.0, min(100.0, float(percent)))
    cx, cy, r_out, r_in = 150, 150, 132, 86
    gap_deg = 3.2
    span = 180.0 / segments
    filled = round(percent / 100 * segments)
    paths = []

    for i in range(segments):
        a0 = math.radians(180 - i * span - gap_deg / 2)
        a1 = math.radians(180 - (i + 1) * span + gap_deg / 2)
        p1 = (cx + r_out * math.cos(a0), cy - r_out * math.sin(a0))
        p2 = (cx + r_out * math.cos(a1), cy - r_out * math.sin(a1))
        p3 = (cx + r_in * math.cos(a1), cy - r_in * math.sin(a1))
        p4 = (cx + r_in * math.cos(a0), cy - r_in * math.sin(a0))
        color = GREEN if i < filled else GRAY_BAR
        paths.append(
            f'<path d="M{p1[0]:.1f},{p1[1]:.1f} A{r_out},{r_out} 0 0 1 {p2[0]:.1f},{p2[1]:.1f} '
            f'L{p3[0]:.1f},{p3[1]:.1f} A{r_in},{r_in} 0 0 0 {p4[0]:.1f},{p4[1]:.1f} Z" '
            f'fill="{color}"/>'
        )

    value_text = fmt_pct(percent, 1)
    font = "Segoe UI, system-ui, -apple-system, sans-serif"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 168">
{''.join(paths)}
<text x="150" y="138" text-anchor="middle" font-size="40" font-weight="800" fill="{INK}" font-family="{font}">{esc(value_text)}</text>
<text x="150" y="162" text-anchor="middle" font-size="13" fill="{MUTED}" font-family="{font}">{esc(label)}</text>
</svg>"""
    # st.html satır içi <svg> öğelerini temizlediği için gösterge
    # data-URI görsel olarak gömülür (yalnızca sayı ve sabit metin içerir).
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"""
    <div style="display:flex;justify-content:center;">
      <img src="data:image/svg+xml;base64,{encoded}" alt="{esc(label)} {esc(value_text)}"
           style="width:100%;max-width:320px;height:auto;" />
    </div>
    """


def progress_bar(percent: float, color=GREEN) -> str:
    width = max(0.0, min(100.0, float(percent)))
    return f'<div class="ss-progress"><span style="width:{width:.1f}%;background:{color}"></span></div>'


def list_row(name, sub, right_html) -> str:
    sub_html = f'<div class="ss-list-sub">{esc(sub)}</div>' if sub else ""
    return f"""
    <div class="ss-list-row">
        <div><div class="ss-list-name">{esc(name)}</div>{sub_html}</div>
        <div class="ss-list-right">{right_html}</div>
    </div>
    """


def review_table(rows) -> str:
    """rows: dict listesi (date, segment, topic, review, sentiment, review_id)."""
    body = []
    for row in rows:
        text = str(row.get("review", "")).replace("\n", " ").strip()
        if len(text) > 160:
            text = text[:160].rstrip() + "…"
        body.append(
            "<tr>"
            f'<td class="ss-id">{esc(row.get("date", ""))}</td>'
            f'<td class="ss-review">{esc(text)}</td>'
            f'<td>{esc(row.get("segment", ""))}</td>'
            f'<td>{esc(row.get("topic", ""))}</td>'
            f'<td>{sentiment_badge(row.get("sentiment"))}</td>'
            "</tr>"
        )
    return (
        '<div class="ss-table-wrap"><table class="ss-table"><thead><tr>'
        "<th>Tarih</th><th>Yorum</th><th>Oynama</th><th>Konu</th><th>Durum</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )
