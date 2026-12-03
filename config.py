# ==========================================================================
# config.py — Projenin bütün ayarları
# --------------------------------------------------------------------------
# Klasör yolları, 10 oyunun kaydı (Steam App ID, incelenen güncelleme, tarih
# aralığı, veri dosyaları), oyun tanıtımları, model klasörleri ve sabitler.
# Yeni oyun eklemek için yalnızca buradaki GAMES sözlüğü genişletilir.
# ==========================================================================

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
# Rapor alt klasörleri (reports/README.md).
SENTIMENT_REPORTS_DIR = REPORTS_DIR / "duygu_modeli"
INTENT_REPORTS_DIR = REPORTS_DIR / "intent_modeli"
DATA_REPORTS_DIR = REPORTS_DIR / "veri"
# Kullanılmayan ama saklanan modeller (eski sürümler, eğitim ara kayıtları).
ARCHIVE_MODELS_DIR = MODELS_DIR / "arsiv"

GAME_NAME = "No Man's Sky"
APP_ID = 275850

UPDATE_NAME = "Worlds Part I"
UPDATE_DATE = "2024-07-17"

# Veri penceresi: güncelleme gününden önce ve sonra kaç gün (her oyun için
# GAMES[...]["window_days"]). Mevcut NMS verisi 2024-06-17 .. 2024-08-15
# aralığındadır (gün farkı -30 .. +29).
WINDOW_DAYS = 30

DEFAULT_START_DATE = "2024-06-17"
DEFAULT_END_DATE = "2024-08-15"

# No Man's Sky verisi de diğer oyunlar gibi kendi klasöründe (02.12.2026).
NMS_DATA_DIR = DATA_DIR / "nms"
RAW_REVIEWS_PATH = NMS_DATA_DIR / "raw_reviews.csv"
PROCESSED_REVIEWS_PATH = NMS_DATA_DIR / "processed_reviews.csv"

# ==========================================================
# OYUN KAYITLARI (çoklu oyun desteği)
# ==========================================================
# Her oyun için Steam App ID, incelenen güncelleme ve veri yolları.
# Her oyunun verisi data/<oyun_anahtarı>/ altında tutulur (NMS: data/nms/).
# update_time_utc: güncellemenin Steam duyurusundaki saat (UTC). Verilirse
# dönem ayrımı bu ana göre yapılır; None ise güncelleme gününün başı (00:00).
GAMES = {
    "nms": {
        "key": "nms",
        "name": "No Man's Sky",
        "short_name": "NMS",
        "app_id": 275850,
        "update_name": "Worlds Part I",
        "update_date": "2024-07-17",
        "update_time_utc": None,
        "window_days": WINDOW_DAYS,
        # Mevcut ham verinin gerçek aralığı (yeniden indirilmedi).
        "start_date": "2024-06-17",
        "end_date": "2024-08-15",
        "data_dir": NMS_DATA_DIR,
        "raw_path": NMS_DATA_DIR / "raw_reviews.csv",
        "processed_path": NMS_DATA_DIR / "processed_reviews.csv",
        "excluded_path": NMS_DATA_DIR / "excluded_reviews.csv",
        "text_cache_path": NMS_DATA_DIR / "text_sentiment_cache.csv",
        "gemma_cache_path": NMS_DATA_DIR / "gemma_label_cache.csv",
        "manual_review_path": NMS_DATA_DIR / "manual_label_review.csv",
        "aliases": ["no man's sky", "no mans sky", "no man s sky", "nms"],
        "source_url": None,
    },
    "cs2": {
        "key": "cs2",
        "name": "Counter-Strike 2",
        "short_name": "CS2",
        "app_id": 730,
        # Steam duyurusu "The Armory", 2024-10-02 23:50 UTC.
        "update_name": "The Armory",
        "update_date": "2024-10-02",
        "update_time_utc": "2024-10-02 23:50:41",
        "window_days": WINDOW_DAYS,
        # 27.11.2026: ±30 gün (önceden ±21: 2024-09-11 .. 2024-10-23).
        "start_date": "2024-09-02",
        "end_date": "2024-11-01",
        "data_dir": DATA_DIR / "cs2",
        "raw_path": DATA_DIR / "cs2" / "raw_reviews.csv",
        "processed_path": DATA_DIR / "cs2" / "processed_reviews.csv",
        "excluded_path": DATA_DIR / "cs2" / "excluded_reviews.csv",
        "text_cache_path": DATA_DIR / "cs2" / "text_sentiment_cache.csv",
        "gemma_cache_path": DATA_DIR / "cs2" / "gemma_label_cache.csv",
        "manual_review_path": DATA_DIR / "cs2" / "manual_label_review.csv",
        "aliases": ["counter-strike 2", "counter strike 2", "counter strike",
                    "counter-strike", "cs2", "cs 2", "csgo", "cs go"],
        "source_url": (
            "https://store.steampowered.com/news/app/730/view/6350729003492170964"
        ),
    },
    "helldivers2": {
        "key": "helldivers2",
        "name": "Helldivers 2",
        "short_name": "Helldivers 2",
        "app_id": 553850,
        # Steam duyurusu "Patch 1.001.002 Escalation of Freedom", 2024-08-06 09:00 UTC.
        "update_name": "Escalation of Freedom",
        "update_date": "2024-08-06",
        "update_time_utc": "2024-08-06 09:00:25",
        "window_days": WINDOW_DAYS,
        # 27.11.2026: ±30 gün (önceden ±21: 2024-07-16 .. 2024-08-27).
        "start_date": "2024-07-07",
        "end_date": "2024-09-05",
        "data_dir": DATA_DIR / "helldivers2",
        "raw_path": DATA_DIR / "helldivers2" / "raw_reviews.csv",
        "processed_path": DATA_DIR / "helldivers2" / "processed_reviews.csv",
        "excluded_path": DATA_DIR / "helldivers2" / "excluded_reviews.csv",
        "text_cache_path": DATA_DIR / "helldivers2" / "text_sentiment_cache.csv",
        "gemma_cache_path": DATA_DIR / "helldivers2" / "gemma_label_cache.csv",
        "manual_review_path": DATA_DIR / "helldivers2" / "manual_label_review.csv",
        "aliases": ["helldivers 2", "helldivers2", "helldivers", "hd2", "hell divers"],
        "source_url": (
            "https://store.steampowered.com/news/app/553850/view/5963413728352726120"
        ),
    },
}


def _new_game(key, name, short_name, app_id, update_name, update_date,
              update_time_utc, news_gid, aliases):
    """02.12.2026'da eklenen oyunlar için kayıt.

    Hepsi CS2/HD2 ile aynı kurala uyar: güncelleme günü ±WINDOW_DAYS gün,
    veri data/<anahtar>/ altında. Güncelleme anı Steam duyurusunun saatidir.
    """
    import datetime as _dt
    folder = DATA_DIR / key
    day = _dt.date.fromisoformat(update_date)
    delta = _dt.timedelta(days=WINDOW_DAYS)
    return {
        "key": key,
        "name": name,
        "short_name": short_name,
        "app_id": app_id,
        "update_name": update_name,
        "update_date": update_date,
        "update_time_utc": update_time_utc,
        "window_days": WINDOW_DAYS,
        "start_date": (day - delta).isoformat(),
        "end_date": (day + delta).isoformat(),
        "data_dir": folder,
        "raw_path": folder / "raw_reviews.csv",
        "processed_path": folder / "processed_reviews.csv",
        "excluded_path": folder / "excluded_reviews.csv",
        "text_cache_path": folder / "text_sentiment_cache.csv",
        "gemma_cache_path": folder / "gemma_label_cache.csv",
        "manual_review_path": folder / "manual_label_review.csv",
        "aliases": aliases,
        "source_url": f"https://store.steampowered.com/news/app/{app_id}/view/{news_gid}",
    }


GAMES.update({
    "cyberpunk2077": _new_game(
        "cyberpunk2077", "Cyberpunk 2077", "Cyberpunk 2077", 1091500,
        "Update 2.2", "2024-12-10", "2024-12-10 17:01:18", "1785321795772422",
        ["cyberpunk 2077", "cyberpunk", "cp2077", "cp 2077"],
    ),
    "bg3": _new_game(
        "bg3", "Baldur's Gate 3", "BG3", 1086940,
        "Patch 7", "2024-09-05", "2024-09-05 13:38:37", "6242640076596793610",
        ["baldur's gate 3", "baldurs gate 3", "baldur's gate", "baldurs gate",
         "baldur", "bg3", "bg 3"],
    ),
    "eldenring": _new_game(
        # Shadow of the Erdtree 21.06.2024'te çıktı; Steam'deki "available now"
        # duyurusu çıkıştan saatler sonra yazıldığı için saat verilmedi
        # (dönem ayrımı gün başına göre).
        "eldenring", "Elden Ring", "Elden Ring", 1245620,
        "Shadow of the Erdtree", "2024-06-21", None, "5759622039979865178",
        ["elden ring", "eldenring", "elden", "erdtree", "shadow of the erdtree"],
    ),
    "dota2": _new_game(
        "dota2", "Dota 2", "Dota 2", 570,
        "7.36 ve Crownfall Act II", "2024-05-23", "2024-05-23 00:27:44",
        "5741605105605319496",
        ["dota 2", "dota2", "dota"],
    ),
    "rust": _new_game(
        "rust", "Rust", "Rust", 252490,
        "The World Update 2.0", "2024-10-03", "2024-10-03 17:48:38",
        "6350729003494900604",
        ["rust"],
    ),
    "apex": _new_game(
        "apex", "Apex Legends", "Apex", 1172470,
        "Season 22: Shockwave", "2024-08-06", "2024-08-06 17:11:05",
        "5963413728353968754",
        ["apex legends", "apex"],
    ),
    "pubg": _new_game(
        "pubg", "PUBG: Battlegrounds", "PUBG", 578080,
        "Update 32.1", "2024-10-09", "2024-10-09 06:00:51", "6360862737591045795",
        ["pubg", "battlegrounds", "playerunknown's battlegrounds",
         "playerunknowns battlegrounds"],
    ),
})

# Oyunların kısa tanıtımı (asistanın "X nasıl bir oyun?" cevabı ve sohbet
# modeline verilen bağlam). Yalnızca genel bilinen bilgiler; yorum verisinden
# çıkarım içermez.
GAME_DESCRIPTIONS = {
    "nms": "Hello Games'in 2016'da çıkardığı, yordamsal olarak üretilen bir evrende "
           "keşif, hayatta kalma, üs kurma ve ticaret üzerine kurulu bir uzay oyunu.",
    "cs2": "Valve'ın 2023'te CS:GO'nun yerine çıkardığı, ücretsiz oynanan, "
           "5'e 5 rekabetçi taktik birinci şahıs nişancı oyunu.",
    "helldivers2": "Arrowhead Game Studios'un geliştirdiği, Sony'nin 2024'te yayımladığı, "
                   "4 kişilik ortak oynanan üçüncü şahıs nişancı oyunu.",
    "cyberpunk2077": "CD Projekt Red'in 2020'de çıkardığı, Night City adlı şehirde geçen "
                     "açık dünya aksiyon rol yapma oyunu.",
    "bg3": "Larian Studios'un 2023'te çıkardığı, Dungeons & Dragons kurallarına dayanan "
           "sıra tabanlı rol yapma oyunu.",
    "eldenring": "FromSoftware'in 2022'de çıkardığı açık dünya aksiyon rol yapma oyunu; "
                 "Shadow of the Erdtree 2024'te çıkan büyük genişleme paketidir.",
    "dota2": "Valve'ın 2013'te çıkardığı, ücretsiz oynanan, 5'e 5 çok oyunculu "
             "çevrim içi savaş arenası (MOBA) oyunu.",
    "rust": "Facepunch Studios'un 2018'de tam sürümünü çıkardığı, çok oyunculu "
            "hayatta kalma, üs kurma ve oyuncular arası savaş oyunu.",
    "apex": "Respawn Entertainment'ın geliştirdiği, EA'nın 2019'da yayımladığı, "
            "ücretsiz oynanan, kahraman tabanlı battle royale nişancı oyunu.",
    "pubg": "Krafton'un (PUBG Studios) 2017'de çıkardığı, 2022'den beri ücretsiz "
            "oynanan battle royale nişancı oyunu.",
}
for _key, _text in GAME_DESCRIPTIONS.items():
    GAMES[_key]["description"] = _text

DEFAULT_GAME = "nms"

# İndirme betiğinin kullandığı günlük üst sınır (CS2 ve HD2 bununla indirildi).
PER_DAY_CAP = 185


def window_dates(game=None):
    """Güncelleme günü ± window_days aralığı (başlangıç, bitiş) metin olarak."""
    import datetime as _dt
    info = get_game(game)
    day = _dt.date.fromisoformat(info["update_date"])
    delta = _dt.timedelta(days=int(info.get("window_days", WINDOW_DAYS)))
    return (day - delta).isoformat(), (day + delta).isoformat()


def get_game(game=None):
    """Oyun anahtarından (veya None -> varsayılan) oyun kaydını döndürür."""
    key = DEFAULT_GAME if game is None else str(game).strip().lower()
    if key not in GAMES:
        raise KeyError(
            f"Bilinmeyen oyun: {game!r}. Seçenekler: {', '.join(GAMES)}"
        )
    return GAMES[key]


def update_timestamp(game=None):
    """Dönem ayrımında kullanılacak güncelleme anı (metin)."""
    info = get_game(game)
    return info["update_time_utc"] or info["update_date"]


# Analizlerde kullanılan duygu etiketi. "final_sentiment": Steam etiketi,
# metinle açıkça çelişen yorumlarda Gemma'nın metne göre düzelttiği etiket
# (bkz. src/label_correction.py). Orijinal etiket "steam_sentiment"
# sütununda değişmeden durur.
SENTIMENT_COLUMN = "final_sentiment"

# Gemma'nın önerdiği etiket değişiklikleri yalnızca elle onaylanınca uygulanır
# (data/<oyun>/manual_label_review.csv, scripts/veri/manual_review.py). Gemma 4B
# bu işte çok yanlış alarm verdi (önerilerin yalnızca ~%27'si doğruydu; ayrıntılı
# rapor yerel arşivde: _yedekler/2026-12-02_kullanilmayanlar/reports/veri/).
REQUIRE_MANUAL_CONFIRMATION = True

# 27.11.2026'dan itibaren düşük bilgili ve duygusu anlaşılamayan yorumlar
# işlenmiş veriden ayrılıp data/<oyun>/excluded_reviews.csv dosyasına
# yazılır (silinmez). processed_reviews.csv yalnızca analiz kümesini içerir;
# bu yüzden ayrıca hariç tutma seçeneğine gerek kalmadı. Eski kod yolları
# için False olarak tutulur.
EXCLUDE_NONINFORMATIVE = False

# 02.12.2026: 10 oyunla eğitilen model (scripts/model/train_sentiment_multigame.py).
# Test kümesinde macro F1 %88,2 (eski NMS modeli aynı kümede %78,2);
# ayrıntı: reports/duygu_modeli/sentiment_v2_karsilastirma.md. Eski model
# 02.12.2026'da silindi (yeniden üretmek için scripts/model/train_sentiment.py).
SENTIMENT_MODEL_DIR = MODELS_DIR / "sentiment_distilbert_v2"
# Hazır İngilizce duygu modeli (siebert/sentiment-roberta-large-english);
# etiket-metin çelişkilerini bulmak için kullanılır.
TEXT_SENTIMENT_MODEL_DIR = MODELS_DIR / "sentiment_roberta_siebert"
# Intent modeli. Denenen v2 (9 intent) daha yüksek macro-F1 verdi ama soru
# bankasında 363 yerine 361 doğru yaptı; bu yüzden bu model seçili. v2'nin
# modeli, verisi ve ölçümleri 02.12.2026'da kaldırıldı (ölçümler yerel arşivde:
# _yedekler/2026-12-02_kullanilmayanlar/reports/intent_modeli/).
INTENT_MODEL_DIR = MODELS_DIR / "intent_multilingual_bert"

# Kişisel kimlik metinleri (Git dışı, isteğe bağlı). Bkz. local_profile.example.json
LOCAL_PROFILE_PATH = PROJECT_ROOT / "local_profile.json"


TOPICS = {

    "Graphics & Visuals": (
        "The player is specifically discussing graphics, "
        "visual quality, lighting, water graphics, clouds, "
        "textures, visual effects, scenery, rendering, "
        "planet appearance or graphical improvements."
    ),

    "Performance": (
        "The player is specifically discussing technical performance "
        "such as FPS, frame rate, lag, stuttering, optimization, "
        "slow performance, loading times, freezes or hardware performance."
    ),

    "Bugs & Technical Issues": (
        "The player is reporting bugs, glitches, crashes, "
        "broken features, technical errors, save problems, "
        "missing objects or game-breaking technical problems."
    ),

    "World Generation": (
        "The player is discussing procedural world generation, "
        "planet generation, terrain generation, biome changes, "
        "flora, fauna, planetary terrain or changes to existing planets."
    ),

    "Gameplay": (
        "The player is specifically discussing gameplay mechanics, "
        "combat, exploration mechanics, building, crafting, controls, "
        "movement, missions or how the game plays."
    ),

    "Content & Update Features": (
        "The player is discussing new content introduced by the update, "
        "new features, expeditions, ships, creatures, items, rewards, "
        "new game modes or additions to the game."
    ),

    "UI & Quality of Life": (
        "The player is specifically discussing the user interface, "
        "menus, inventory management, controls, accessibility, "
        "navigation or quality-of-life improvements."
    ),
}
