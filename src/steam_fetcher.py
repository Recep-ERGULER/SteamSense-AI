# ==========================================================================
# steam_fetcher.py — Steam yorum indirici
# --------------------------------------------------------------------------
# Steam'in herkese açık yorum API'sinden belirli tarih aralığındaki yorumları
# sayfa sayfa çeker; geçici hatalarda bekleyip yeniden dener.
# ==========================================================================

import json
import time
from datetime import datetime, timezone
from typing import Iterable

import pandas as pd
import requests


STEAM_REVIEWS_URL = (
    "https://api.steampowered.com/"
    "IUserReviewsService/GetAppReviews/v1/"
)

# Geçici hatalarda (rate limit, sunucu hatası, bağlantı kopması)
# kaç kez yeniden deneneceği ve ilk bekleme süresi (saniye).
MAX_RETRIES = 4
RETRY_BASE_SECONDS = 5.0
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class PartialFetchError(RuntimeError):
    """İndirme yarıda kaldığında o ana kadar toplanan yorumları taşır."""

    def __init__(self, message: str, partial_df: pd.DataFrame):
        super().__init__(message)
        self.partial_df = partial_df


def _get_page(params: dict) -> dict:
    """Bir yorum sayfasını geçici hatalarda üstel bekleme ile yeniden dener."""
    last_error = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = requests.get(
                STEAM_REVIEWS_URL,
                params=params,
                timeout=30,
                headers={"User-Agent": "SteamSenseAI-UniversityProject/1.0"},
            )
        except (requests.ConnectionError, requests.Timeout) as error:
            last_error = error
        else:
            if response.status_code not in RETRYABLE_STATUS:
                response.raise_for_status()
                return response.json()

            last_error = RuntimeError(
                f"Steam HTTP {response.status_code} döndürdü"
                + (" (rate limit)" if response.status_code == 429 else "")
            )

        if attempt < MAX_RETRIES:
            wait = RETRY_BASE_SECONDS * (2 ** attempt)
            print(
                f"Geçici hata: {last_error}. {wait:.0f} sn sonra "
                f"yeniden denenecek ({attempt + 1}/{MAX_RETRIES})."
            )
            time.sleep(wait)

    raise RuntimeError(
        f"Steam isteği {MAX_RETRIES + 1} denemede başarısız oldu: {last_error}"
    )


def _to_frame(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)

    if not df.empty:
        df = (
            df.drop_duplicates(subset=["review_id"])
              .sort_values("review_date")
              .reset_index(drop=True)
        )

    return df


def _to_unix(date_string: str, end_of_day: bool = False) -> int:
    dt = datetime.strptime(date_string, "%Y-%m-%d")
    if end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59)
    dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _extract_response(data: dict) -> dict:
    # Steam Service API cevapları çoğunlukla {"response": {...}} biçimindedir.
    # Bu kontrol, düz gövde dönen olası cevaplarla da uyumludur.
    return data.get("response", data)


def _review_row(item: dict, review_id: str) -> dict:
    """Steam'in yorum kaydını projenin tablo satırına çevirir."""
    author = item.get("author") or {}
    # Yorum anındaki süre yoksa (eski yorumlar) toplam oynama süresi kullanılır.
    playtime_at_review = author.get("playtime_at_review")
    if playtime_at_review is None:
        playtime_at_review = author.get("playtime_forever", 0)
    created_ts = item.get("timestamp_created", 0)
    return {
        "review_id": review_id,
        "review": item.get("review", ""),
        "language": item.get("language", ""),
        "review_date": pd.to_datetime(created_ts, unit="s", utc=True).tz_convert(None),
        "recommended": bool(item.get("voted_up", False)),
        "playtime_at_review_minutes": playtime_at_review or 0,
        "playtime_hours": round((playtime_at_review or 0) / 60, 2),
        "votes_up": item.get("votes_up", 0),
        "votes_funny": item.get("votes_funny", 0),
        "comment_count": item.get("comment_count", 0),
        "steam_purchase": item.get("steam_purchase", False),
        "received_for_free": item.get("received_for_free", False),
        "written_during_early_access": item.get("written_during_early_access", False),
        "refunded": item.get("refunded", False),
    }


def fetch_reviews(
    app_id: int,
    start_date: str,
    end_date: str,
    max_reviews: int = 10000,
    languages: Iterable[str] = ("english",),
    pause_seconds: float = 1.0,
) -> pd.DataFrame:
    """
    Steam'in IUserReviewsService/GetAppReviews servisini kullanarak
    belirli tarih aralığındaki yorumları çeker.

    Not:
    - API anahtarı zorunlu değildir.
    - Anonim isteklerde rate limit daha düşüktür.
    - Steam oynama süresini dakika olarak döndürür.
    - Geçici hatalar yeniden denenir. Yine de başarısız olursa
      toplanan yorumlar PartialFetchError.partial_df içinde döner.
    """
    start_ts = _to_unix(start_date)
    end_ts = _to_unix(end_date, end_of_day=True)

    cursor = "*"
    rows = []
    seen_ids = set()

    # Steam yorumları sayfa sayfa verir; her cevaptaki "cursor" bir sonraki
    # sayfanın adresidir. Sayfa boş gelirse veya cursor değişmezse bitti.
    while len(rows) < max_reviews:
        payload = {
            "appid": int(app_id),
            "filter": 1,  # Recent
            "languages": list(languages),
            "cursor": cursor,
            "review_type": 0,      # All
            "purchase_type": 1,    # All
            "num_per_page": 100,
            "date_range_start": start_ts,
            "date_range_end": end_ts,
            "filter_offtopic_activity": False,
        }

        try:
            data = _get_page({"input_json": json.dumps(payload)})
        except (RuntimeError, requests.RequestException, ValueError) as error:
            raise PartialFetchError(
                f"Yorum indirme yarıda kaldı ({len(rows)} yorum toplandı): {error}",
                _to_frame(rows),
            ) from error

        body = _extract_response(data)

        reviews = body.get("reviews", [])
        if not reviews:
            break

        for item in reviews:
            review_id = str(item.get("recommendationid", ""))
            # Aynı yorum iki sayfada gelebilir; kimliğe göre bir kez alınır.
            if not review_id or review_id in seen_ids:
                continue
            seen_ids.add(review_id)
            rows.append(_review_row(item, review_id))
            if len(rows) >= max_reviews:
                break

        new_cursor = body.get("cursor")
        if not new_cursor or new_cursor == cursor:
            break

        cursor = new_cursor
        time.sleep(pause_seconds)

    return _to_frame(rows)
