"""Tests for the bugs the original implementation shipped.

    pytest -q

No MongoDB or Chrome required: the repository is faked and the scraper is
exercised only through its pure URL functions.
"""

from __future__ import annotations

import pytest

import scraper
import sentiment
from app import create_app


# ------------------------------------------------------------------ bands
def test_negative_and_neutral_do_not_share_a_bucket():
    """The original chain put -0.9 and 0.0 both in 'worst'."""
    assert sentiment.classify(-0.9) == "worst"
    assert sentiment.classify(0.0) == "neutral"
    assert sentiment.classify(-0.3) == "bad"


def test_bands_are_monotonic():
    ordered = [sentiment.classify(s / 100) for s in range(-100, 101)]
    ranks = [sentiment.LABELS.index(label) for label in ordered]
    assert ranks == sorted(ranks, reverse=True)


def test_mildly_positive_is_not_labelled_neutral():
    """0.3 was labelled 'neutral' by the original thresholds."""
    assert sentiment.classify(0.30) == "good"


# ----------------------------------------------------------------- parsing
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("5", 5.0), (4, 4.0), ("3.0", 3.0), ("4 stars", 4.0),
        ("Rating not available", None), ("", None), (None, None), ("9", None),
    ],
)
def test_star_parsing_survives_real_scraped_values(raw, expected):
    """`int(review_rating)` and `$toInt` both crashed on these."""
    assert sentiment.parse_star(raw) == expected


# ------------------------------------------------------------------ scoring
def test_units_are_converted_before_blending():
    # Perfect sentiment maps to 5 stars, not to 1.0 added onto a star mean.
    assert sentiment.sentiment_as_stars(1.0) == pytest.approx(5.0)
    assert sentiment.sentiment_as_stars(0.0) == pytest.approx(3.0)
    assert sentiment.sentiment_as_stars(-1.0) == pytest.approx(1.0)


def test_low_rating_cannot_be_rescued_by_mild_sentiment():
    """The original used `or`, so this combination returned 'Recommended'."""
    score = sentiment.combined_score(star_avg=1.2, sentiment_avg=0.20)
    assert sentiment.recommendation_label(score, 0.20) == "Not recommended"


def test_strong_product_is_recommended():
    score = sentiment.combined_score(star_avg=4.7, sentiment_avg=0.75)
    assert sentiment.recommendation_label(score, 0.75) == "Highly recommended"


def test_missing_stars_fall_back_to_sentiment_alone():
    assert sentiment.combined_score(None, 0.5) == pytest.approx(
        sentiment.sentiment_as_stars(0.5)
    )


# ----------------------------------------------------------------- summary
def test_summary_tracks_both_axes_separately():
    reviews = [
        {"review_content": "Absolutely love it, fantastic quality!", "review_rating": "5"},
        {"review_content": "Terrible. Broke in two days, waste of money.", "review_rating": "1"},
        {"review_content": "It arrived today.", "review_rating": "Rating not available"},
    ]
    summary = sentiment.summarise(reviews)

    assert summary.review_count == 3
    assert summary.rated_count == 2
    assert summary.star_average == pytest.approx(3.0)
    assert summary.rating_coverage == pytest.approx(2 / 3)
    assert sum(summary.counts.values()) == 3
    assert reviews[0]["sentiment_label"] in {"best", "good"}
    assert reviews[1]["sentiment_label"] in {"bad", "worst"}


def test_empty_review_set_is_not_a_crash():
    summary = sentiment.summarise([])
    assert summary.review_count == 0 and summary.star_average is None


# --------------------------------------------------------------------- urls
@pytest.mark.parametrize(
    "url,valid",
    [
        ("https://www.flipkart.com/x/p/itm123", True),
        ("https://flipkart.com/x/p/itm123", True),
        ("https://flipkart.com.evil.test/p/itm123", False),
        ("https://amazon.in/dp/B01", False),
        ("not a url", False),
        (None, False),
    ],
)
def test_url_validation_checks_the_host_not_a_prefix(url, valid):
    assert scraper.is_valid_url(url) is valid


def test_pid_prefers_the_query_parameter():
    url = "https://www.flipkart.com/toy/p/itmabc?pid=TOYXYZ123&lid=x"
    assert scraper.extract_pid(url) == "TOYXYZ123"


def test_pid_is_none_rather_than_garbage_when_absent():
    """`url.find('/p/') + 3` returned index 2 and sliced nonsense instead."""
    assert scraper.extract_pid("https://www.flipkart.com/search?q=toys") is None


# ---------------------------------------------------------------------- app
class FakeRepo:
    """Stands in for ProductRepository so the app renders without MongoDB."""

    def __init__(self):
        self.saved: list[dict] = []

    def ping(self): return True
    def ensure_indexes(self): return None
    def stats(self): return {"products": 0, "categories": 0}
    def find_by_pid(self, pid): return None
    def is_fresh(self, doc, ttl_hours=None): return False
    def recommend(self, *a, **k): return []
    def save(self, doc): self.saved.append(doc); return doc


@pytest.fixture()
def client():
    app = create_app(repository=FakeRepo())
    app.config["TESTING"] = True
    return app.test_client()


def test_index_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Flipkart product link" in response.data


def test_health_reports_status(client):
    payload = client.get("/health").get_json()
    assert payload["status"] == "ok" and payload["database"] == "up"


def test_bad_url_is_rejected_before_a_browser_starts(client):
    response = client.get("/analyze", query_string={"url": "https://amazon.in/dp/B01"})
    assert response.status_code == 400
    assert b"not a flipkart.com URL" in response.data


def test_missing_url_explains_itself(client):
    assert client.get("/analyze").status_code == 400


def test_api_rejects_bad_url_as_json(client):
    response = client.get("/api/analyze", query_string={"url": "nope"})
    assert response.status_code == 400 and "error" in response.get_json()
