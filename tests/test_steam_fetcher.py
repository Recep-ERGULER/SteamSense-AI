# ==========================================================================
# test_steam_fetcher.py — Test: Steam indiricinin yeniden deneme davranışı
# ==========================================================================

"""Steam indirme mantığı; ağa çıkmadan sahte yanıtlarla test edilir."""

import unittest
from unittest import mock

from src import steam_fetcher


class FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = body or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise steam_fetcher.requests.HTTPError(f"HTTP {self.status_code}")


def review(review_id):
    return {
        "recommendationid": str(review_id),
        "review": f"review {review_id}",
        "timestamp_created": 1721260800,
        "voted_up": True,
        "author": {"playtime_at_review": 120},
    }


class FetchReviewsTests(unittest.TestCase):
    def setUp(self):
        # Testlerde gerçek bekleme yapılmaz.
        patcher = mock.patch.object(steam_fetcher.time, "sleep")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_retries_after_rate_limit(self):
        responses = [
            FakeResponse(429),
            FakeResponse(200, {"response": {"reviews": [review(1)], "cursor": "c1"}}),
            FakeResponse(200, {"response": {"reviews": [], "cursor": "c1"}}),
        ]
        with mock.patch.object(steam_fetcher.requests, "get", side_effect=responses):
            df = steam_fetcher.fetch_reviews(275850, "2024-07-01", "2024-07-31")

        self.assertEqual(df["review_id"].tolist(), ["1"])
        self.assertEqual(df["playtime_hours"].tolist(), [2.0])

    def test_persistent_failure_keeps_collected_rows(self):
        responses = [
            FakeResponse(200, {"response": {"reviews": [review(1), review(2)], "cursor": "c1"}}),
        ] + [FakeResponse(503)] * (steam_fetcher.MAX_RETRIES + 1)

        with mock.patch.object(steam_fetcher.requests, "get", side_effect=responses):
            with self.assertRaises(steam_fetcher.PartialFetchError) as context:
                steam_fetcher.fetch_reviews(275850, "2024-07-01", "2024-07-31")

        self.assertEqual(len(context.exception.partial_df), 2)

    def test_client_error_is_not_retried(self):
        with mock.patch.object(
            steam_fetcher.requests, "get", return_value=FakeResponse(400)
        ) as get:
            with self.assertRaises(steam_fetcher.PartialFetchError):
                steam_fetcher.fetch_reviews(275850, "2024-07-01", "2024-07-31")

        self.assertEqual(get.call_count, 1)


if __name__ == "__main__":
    unittest.main()
