"""VADER sentiment scoring, review bucketing and recommendation labelling.

What changed from the original implementation
---------------------------------------------
1. The bucket thresholds were monotonically positive, so a review scoring
   -0.9 (furious) and one scoring 0.0 (neutral) both landed in "worst", while
   0.3 (mildly positive) was labelled "neutral". The bands here are symmetric
   around zero and follow VADER's own documented +/-0.05 cutoffs.
2. The declared thresholds were never referenced by the if/elif chain. There
   is now one source of truth: BANDS.
3. Star ratings (1-5) and sentiment compounds (-1..1) were summed into the
   same average. They are tracked separately and only combined through an
   explicit, weighted, unit-converting function.
4. The recommendation label used `or` between the rating and sentiment tests,
   so a 1.2-star product with mild sentiment came back "Recommended".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

# Ordered best -> worst. Each entry is (label, inclusive lower bound).
# VADER's convention: compound >= 0.05 is positive, <= -0.05 is negative.
BANDS: tuple[tuple[str, float], ...] = (
    ("best", 0.60),
    ("good", 0.05),
    ("neutral", -0.05),
    ("bad", -0.60),
    ("worst", -1.01),  # catch-all floor
)

LABELS: tuple[str, ...] = tuple(label for label, _ in BANDS)

# Displayed alongside the chart so a reader can check the numbers themselves.
BAND_DESCRIPTIONS = {
    "best": "compound ≥ 0.60",
    "good": "0.05 ≤ compound < 0.60",
    "neutral": "−0.05 < compound < 0.05",
    "bad": "−0.60 < compound ≤ −0.05",
    "worst": "compound ≤ −0.60",
}


def compound_score(text: str | None) -> float:
    """VADER compound polarity for one piece of text, in [-1, 1]."""
    if not text or not text.strip():
        return 0.0
    return float(_analyzer.polarity_scores(text)["compound"])


def classify(score: float) -> str:
    """Map a compound score onto one of the five bands."""
    for label, lower in BANDS:
        if score >= lower:
            return label
    return "worst"


def parse_star(raw) -> float | None:
    """Turn a scraped rating into a float, or None when it is unusable.

    Flipkart writes 'Rating not available' into this field often enough that
    the original `int(review_rating)` and the `$toInt` inside the MongoDB
    aggregation both crashed on real data.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        value = float(raw)
    else:
        text = str(raw).strip()
        if not text:
            return None
        head = text.split()[0].replace(",", "")
        try:
            value = float(head)
        except ValueError:
            return None
    return value if 1.0 <= value <= 5.0 else None


def sentiment_as_stars(compound: float) -> float:
    """Rescale [-1, 1] onto the 1-5 star axis so the two can be blended."""
    return (compound + 1.0) * 2.0 + 1.0


def combined_score(
    star_avg: float | None,
    sentiment_avg: float,
    weight: float = 0.35,
) -> float:
    """One 1-5 number for ranking, from stars and sentiment.

    When no usable star ratings exist the sentiment axis carries the whole
    score rather than silently contributing a zero to a five-point mean.
    """
    weight = min(max(weight, 0.0), 1.0)
    sentiment_stars = sentiment_as_stars(sentiment_avg)
    if star_avg is None:
        return round(sentiment_stars, 4)
    return round((1.0 - weight) * star_avg + weight * sentiment_stars, 4)


def recommendation_label(score: float, sentiment_avg: float) -> str:
    """Label a product. Both signals must agree; neither can carry it alone."""
    if score >= 4.5 and sentiment_avg >= 0.50:
        return "Highly recommended"
    if score >= 4.0 and sentiment_avg >= 0.05:
        return "Recommended"
    if score >= 3.0 and sentiment_avg > -0.05:
        return "Mixed"
    return "Not recommended"


@dataclass
class ReviewSummary:
    """Aggregate view of one product's review set."""

    review_count: int = 0
    rated_count: int = 0            # reviews carrying a usable star rating
    star_average: float | None = None
    sentiment_average: float = 0.0
    score: float = 0.0              # blended 1-5
    label: str = "Not recommended"
    counts: dict[str, int] = field(default_factory=dict)
    star_histogram: dict[str, int] = field(default_factory=dict)

    @property
    def rating_coverage(self) -> float:
        """Share of reviews that came with a star rating. Low = trust the text."""
        return self.rated_count / self.review_count if self.review_count else 0.0

    def as_dict(self) -> dict:
        data = {
            "review_count": self.review_count,
            "rated_count": self.rated_count,
            "star_average": self.star_average,
            "sentiment_average": self.sentiment_average,
            "score": self.score,
            "label": self.label,
            "counts": self.counts,
            "star_histogram": self.star_histogram,
            "rating_coverage": round(self.rating_coverage, 4),
        }
        return data


def summarise(reviews: list[dict], weight: float = 0.35) -> ReviewSummary:
    """Score every review, bucket it, and roll the set up into one summary.

    Mutates each review dict in place, adding `sentiment_score` and
    `sentiment_label`, so the per-review detail is stored alongside the
    aggregate instead of being recomputed on every page view.
    """
    summary = ReviewSummary(
        counts={label: 0 for label in LABELS},
        star_histogram={str(n): 0 for n in range(1, 6)},
    )
    if not reviews:
        return summary

    sentiment_total = 0.0
    star_total = 0.0

    for review in reviews:
        score = compound_score(review.get("review_content"))
        label = classify(score)
        review["sentiment_score"] = round(score, 6)
        review["sentiment_label"] = label

        sentiment_total += score
        summary.counts[label] += 1

        star = parse_star(review.get("review_rating"))
        if star is not None:
            star_total += star
            summary.rated_count += 1
            summary.star_histogram[str(int(round(star)))] += 1

    summary.review_count = len(reviews)
    summary.sentiment_average = round(sentiment_total / summary.review_count, 6)
    summary.star_average = (
        round(star_total / summary.rated_count, 4) if summary.rated_count else None
    )
    summary.score = combined_score(
        summary.star_average, summary.sentiment_average, weight
    )
    summary.label = recommendation_label(summary.score, summary.sentiment_average)
    return summary
