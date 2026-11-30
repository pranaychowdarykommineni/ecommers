"""MongoDB access layer.

Design changes from the original
--------------------------------
* One `products` collection with a unique index on `ProductId`, instead of one
  collection per category. `is_product_exists` previously looped over every
  collection calling `count_documents` — an unindexed scan whose cost grew with
  the catalogue.
* Ranking fields (`score`, `sentiment_average`, `star_average`) are computed
  once at write time and stored on the document. The original recomputed them
  inside an aggregation with `{"$toInt": "$$review.review_rating"}`, which
  raises a conversion error the moment a review carries the literal string
  "Rating not available" — which the scraper writes routinely.
* Documents carry `scraped_at`, so stale entries can be refreshed.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import PyMongoError

import config

LOGGER = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    """Raised when MongoDB is unreachable or a write fails."""


class ProductRepository:
    """Everything the app needs to read and write product documents."""

    def __init__(self, uri: str | None = None, db_name: str | None = None):
        self._client = MongoClient(
            uri or config.MONGO_URI,
            serverSelectionTimeoutMS=config.MONGO_TIMEOUT_MS,
        )
        self._db = self._client[db_name or config.MONGO_DB]
        self.products = self._db[config.PRODUCTS_COLLECTION]

    # ------------------------------------------------------------- lifecycle
    def ping(self) -> bool:
        try:
            self._client.admin.command("ping")
            return True
        except PyMongoError as exc:
            LOGGER.warning("MongoDB unreachable: %s", exc)
            return False

    def ensure_indexes(self) -> None:
        """Idempotent. Safe to call on every boot."""
        try:
            self.products.create_index([("ProductId", ASCENDING)], unique=True)
            self.products.create_index([("category", ASCENDING), ("score", DESCENDING)])
            self.products.create_index([("scraped_at", DESCENDING)])
        except PyMongoError as exc:
            raise DatabaseError(f"could not create indexes: {exc}") from exc

    def close(self) -> None:
        self._client.close()

    # ----------------------------------------------------------------- reads
    def find_by_pid(self, pid: str) -> dict | None:
        try:
            return self.products.find_one({"ProductId": pid}, {"_id": 0})
        except PyMongoError as exc:
            raise DatabaseError(f"lookup failed for {pid}: {exc}") from exc

    @staticmethod
    def is_fresh(document: dict, ttl_hours: int | None = None) -> bool:
        """True when the cached copy is young enough to serve as-is."""
        ttl = config.CACHE_TTL_HOURS if ttl_hours is None else ttl_hours
        scraped_at = document.get("scraped_at")
        if not isinstance(scraped_at, datetime):
            return False
        if scraped_at.tzinfo is None:
            scraped_at = scraped_at.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) - scraped_at < timedelta(hours=ttl)

    def recommend(
        self,
        category: str,
        exclude_pid: str | None = None,
        min_score: float | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        """Peers in the same category, best blended score first.

        A plain indexed find/sort — no aggregation, because the ranking fields
        were already computed and validated when the document was written.
        """
        query: dict = {
            "category": category,
            "score": {"$gte": min_score if min_score is not None
                      else config.MIN_RECOMMENDATION_SCORE},
        }
        if exclude_pid:
            query["ProductId"] = {"$ne": exclude_pid}

        projection = {
            "_id": 0, "Title": 1, "ProductId": 1, "Price": 1, "Images": 1,
            "score": 1, "star_average": 1, "sentiment_average": 1,
            "label": 1, "review_count": 1, "url": 1,
        }
        try:
            cursor = (
                self.products.find(query, projection)
                .sort("score", DESCENDING)
                .limit(limit or config.RECOMMENDATION_LIMIT)
            )
            return list(cursor)
        except PyMongoError as exc:
            raise DatabaseError(f"recommendation query failed: {exc}") from exc

    def categories(self) -> list[str]:
        try:
            return sorted(c for c in self.products.distinct("category") if c)
        except PyMongoError as exc:
            raise DatabaseError(f"could not list categories: {exc}") from exc

    def stats(self) -> dict:
        try:
            return {
                "products": self.products.estimated_document_count(),
                "categories": len(self.categories()),
            }
        except PyMongoError as exc:
            raise DatabaseError(f"could not read stats: {exc}") from exc

    # ---------------------------------------------------------------- writes
    def save(self, document: dict) -> dict:
        """Upsert on ProductId. Re-scraping a product updates it in place."""
        pid = document.get("ProductId")
        if not pid:
            raise DatabaseError("refusing to store a document without a ProductId")

        payload = dict(document)
        payload["scraped_at"] = datetime.now(timezone.utc)
        payload.pop("_id", None)

        try:
            self.products.update_one(
                {"ProductId": pid},
                {"$set": payload, "$setOnInsert": {"first_seen": payload["scraped_at"]}},
                upsert=True,
            )
        except PyMongoError as exc:
            raise DatabaseError(f"could not store product {pid}: {exc}") from exc
        return payload
