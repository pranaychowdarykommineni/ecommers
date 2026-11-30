"""Environment-driven configuration.

Every value that was hardcoded in the original implementation (Mongo URI,
chromedriver.exe path, page counts, sleep durations) is read from the
environment here, so the same code runs on a laptop, in CI and in a container
without edits. Copy .env.example to .env and adjust.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _flag(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


# ----------------------------------------------------------------- database
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB = os.getenv("MONGO_DB", "flipkart_analytics")
MONGO_TIMEOUT_MS = int(os.getenv("MONGO_TIMEOUT_MS", "5000"))

# One collection, indexed. The original used a collection per category, which
# forced a scan across every collection to answer "does this product exist?".
PRODUCTS_COLLECTION = "products"

# ------------------------------------------------------------------ scraper
HEADLESS = _flag("SCRAPER_HEADLESS", True)
PAGE_TIMEOUT = int(os.getenv("SCRAPER_TIMEOUT", "20"))
MAX_REVIEW_PAGES = int(os.getenv("MAX_REVIEW_PAGES", "5"))
MIN_PAGE_DELAY = float(os.getenv("MIN_PAGE_DELAY", "1.5"))
MAX_PAGE_DELAY = float(os.getenv("MAX_PAGE_DELAY", "3.5"))

# Optional escape hatch. Leave unset and webdriver-manager resolves a driver
# matching the installed Chrome automatically.
CHROMEDRIVER_PATH = os.getenv("CHROMEDRIVER_PATH") or None
CHROME_BINARY = os.getenv("CHROME_BINARY") or None

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:126.0) Gecko/20100101 Firefox/126.0",
]

# ---------------------------------------------------------------- analytics
# A cached product older than this is re-scraped. The original never expired
# anything, so a price scraped once was served forever.
CACHE_TTL_HOURS = int(os.getenv("CACHE_TTL_HOURS", "24"))

# How much the sentiment signal counts against the star signal when the two
# are blended into one ranking score. 0.0 = stars only, 1.0 = sentiment only.
SENTIMENT_WEIGHT = float(os.getenv("SENTIMENT_WEIGHT", "0.35"))

RECOMMENDATION_LIMIT = int(os.getenv("RECOMMENDATION_LIMIT", "6"))
MIN_RECOMMENDATION_SCORE = float(os.getenv("MIN_RECOMMENDATION_SCORE", "3.5"))

# -------------------------------------------------------------------- flask
SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "dev-only-change-me")
