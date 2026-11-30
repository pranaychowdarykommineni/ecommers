"""Flask front end.

    python app.py                                   # development
    gunicorn -w 2 -b 0.0.0.0:8000 "app:create_app()" # production

Routes
------
GET  /              URL entry form
GET  /analyze       ?url=...&refresh=1  -> analysis page
GET  /health        liveness plus MongoDB status (never 500s)
GET  /api/analyze   the same analysis as JSON
"""

from __future__ import annotations

import logging

from flask import Flask, jsonify, render_template, request

import config
import scraper
import sentiment
from database import DatabaseError, ProductRepository

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
)
LOGGER = logging.getLogger("app")


def analyse_product(url: str, repo: ProductRepository, refresh: bool = False) -> dict:
    """Return a scored product document, from cache when it is still fresh.

    Scoring happens once, on the way into the database, so the analysis page
    and the recommendation query read the same precomputed numbers.
    """
    if not scraper.is_valid_url(url):
        raise scraper.InvalidUrlError("that is not a flipkart.com URL")

    pid = scraper.extract_pid(url)
    if not pid:
        raise scraper.InvalidUrlError(
            "no product id in that URL. Copy the link from the product page itself."
        )

    if not refresh:
        cached = repo.find_by_pid(pid)
        if cached and repo.is_fresh(cached):
            LOGGER.info("cache hit for %s", pid)
            cached["from_cache"] = True
            return cached

    LOGGER.info("scraping %s", pid)
    with scraper.FlipkartScraper() as browser:
        document = browser.scrape(url)

    summary = sentiment.summarise(document["Reviews"], weight=config.SENTIMENT_WEIGHT)
    document.update(summary.as_dict())
    stored = repo.save(document)
    stored["from_cache"] = False
    return stored


def _chart_payload(document: dict) -> dict:
    """Everything the Chart.js blocks need, as one JSON-serialisable dict."""
    counts = document.get("counts") or {}
    histogram = document.get("star_histogram") or {}
    return {
        "sentimentLabels": [label.title() for label in sentiment.LABELS],
        "sentimentCounts": [counts.get(label, 0) for label in sentiment.LABELS],
        "starLabels": [f"{n}★" for n in range(1, 6)],
        "starCounts": [histogram.get(str(n), 0) for n in range(1, 6)],
    }


def create_app(repository: ProductRepository | None = None) -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["JSON_SORT_KEYS"] = False

    repo = repository or ProductRepository()
    try:
        repo.ensure_indexes()
    except DatabaseError as exc:
        # A dead database should not stop the process from booting; the health
        # endpoint reports it and the UI explains it.
        LOGGER.error("index setup failed: %s", exc)

    app.extensions["repo"] = repo

    # ------------------------------------------------------------ page routes
    @app.get("/")
    def index():
        try:
            stats = repo.stats()
        except DatabaseError:
            stats = None
        return render_template("index.html", stats=stats, db_ok=stats is not None)

    @app.get("/analyze")
    def analyze():
        url = (request.args.get("url") or "").strip()
        refresh = request.args.get("refresh") in {"1", "true", "yes"}
        if not url:
            return render_template(
                "error.html",
                heading="No URL provided",
                detail="Paste a Flipkart product link on the home page to start.",
            ), 400

        try:
            document = analyse_product(url, repo, refresh=refresh)
        except scraper.InvalidUrlError as exc:
            return render_template(
                "error.html", heading="That link will not work", detail=str(exc)
            ), 400
        except scraper.BlockedError as exc:
            return render_template(
                "error.html", heading="Flipkart blocked the request", detail=str(exc)
            ), 503
        except scraper.ScrapeError as exc:
            return render_template(
                "error.html", heading="Could not read that product", detail=str(exc)
            ), 502
        except DatabaseError as exc:
            return render_template(
                "error.html",
                heading="Database unavailable",
                detail=f"{exc} Start MongoDB and reload.",
            ), 503

        try:
            peers = repo.recommend(
                document.get("category", ""), exclude_pid=document["ProductId"]
            )
        except DatabaseError:
            peers = []

        return render_template(
            "product_info.html",
            product=document,
            peers=peers,
            charts=_chart_payload(document),
            bands=sentiment.BAND_DESCRIPTIONS,
        )

    # Kept so links written against the original app still resolve.
    @app.get("/get_product_info")
    def legacy_analyze():
        return analyze()

    # ------------------------------------------------------------- api routes
    @app.get("/api/analyze")
    def api_analyze():
        url = (request.args.get("url") or "").strip()
        try:
            document = analyse_product(
                url, repo, refresh=request.args.get("refresh") in {"1", "true", "yes"}
            )
        except scraper.InvalidUrlError as exc:
            return jsonify({"error": str(exc)}), 400
        except scraper.BlockedError as exc:
            return jsonify({"error": str(exc)}), 503
        except scraper.ScrapeError as exc:
            return jsonify({"error": str(exc)}), 502
        except DatabaseError as exc:
            return jsonify({"error": str(exc)}), 503
        return jsonify(document)

    @app.get("/health")
    def health():
        db_ok = repo.ping()
        return jsonify(
            {
                "status": "ok" if db_ok else "degraded",
                "database": "up" if db_ok else "down",
                "database_name": config.MONGO_DB,
                "cache_ttl_hours": config.CACHE_TTL_HOURS,
            }
        )

    # ---------------------------------------------------------- error handlers
    @app.errorhandler(404)
    def not_found(_):
        return render_template(
            "error.html",
            heading="Nothing here",
            detail="Check the address, or start again from the home page.",
        ), 404

    @app.errorhandler(500)
    def server_error(_):
        return render_template(
            "error.html",
            heading="Something broke on our side",
            detail="The details are in the server log.",
        ), 500

    return app


if __name__ == "__main__":
    import os

    create_app().run(
        host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False
    )
