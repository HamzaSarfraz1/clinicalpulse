"""
ClinicalPulse - MongoDB Storage Layer

Thin wrapper around PyMongo providing connection management, bulk upsert
helpers for persisting raw ClinicalTrials.gov study records, and read
helpers used by downstream processing (see processing/spark_pipeline.py).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from pymongo import MongoClient, UpdateOne
from pymongo.collection import Collection
from pymongo.errors import BulkWriteError, ConnectionFailure, PyMongoError

logger = logging.getLogger("clinicalpulse.ingestion.mongodb_store")


class MongoDBStore:
    """Manages a MongoDB connection and provides bulk upsert helpers."""

    def __init__(
        self,
        uri: str,
        db_name: str,
        collection_name: str,
        server_selection_timeout_ms: int = 5000,
    ) -> None:
        self.uri = uri
        self.db_name = db_name
        self.collection_name = collection_name

        try:
            self.client: MongoClient = MongoClient(
                uri, serverSelectionTimeoutMS=server_selection_timeout_ms
            )
            # Force a round-trip immediately so connection failures surface here
            # rather than on the first write, deep inside a collection run.
            self.client.admin.command("ping")
        except ConnectionFailure as exc:
            logger.error("Could not connect to MongoDB at %s: %s", uri, exc)
            raise

        self.collection: Collection = self.client[self.db_name][self.collection_name]
        logger.info(
            "Connected to MongoDB database='%s' collection='%s'",
            self.db_name,
            self.collection_name,
        )

    def ensure_index(self, field: str, unique: bool = True) -> None:
        """Ensures an index exists on the given field (idempotent)."""
        try:
            self.collection.create_index(field, unique=unique, name=f"idx_{field}_unique")
            logger.info("Ensured unique index on '%s' for collection '%s'", field, self.collection_name)
        except PyMongoError as exc:
            logger.warning("Could not create index on '%s': %s", field, exc)

    def upsert_many(
        self,
        documents: List[Dict[str, Any]],
        key_field: str,
        key_extractor: Callable[[Dict[str, Any]], Optional[str]],
    ) -> Dict[str, int]:
        """
        Upserts a batch of documents, matched on key_field using the value
        returned by key_extractor for each document.

        Documents whose key cannot be extracted are skipped rather than
        aborting the whole batch, so one malformed record doesn't block the
        rest of the page from being saved.
        """
        operations: List[UpdateOne] = []
        skipped = 0

        for doc in documents:
            key_value = key_extractor(doc)
            if not key_value:
                skipped += 1
                logger.warning("Skipping document with missing '%s': %s", key_field, doc)
                continue
            operations.append(
                UpdateOne(
                    {key_field: key_value},
                    {"$set": doc, "$currentDate": {"lastUpdated": True}},
                    upsert=True,
                )
            )

        if not operations:
            return {"upserted": 0, "modified": 0, "skipped": skipped}

        try:
            result = self.collection.bulk_write(operations, ordered=False)
            return {
                "upserted": len(result.upserted_ids or {}),
                "modified": result.modified_count,
                "skipped": skipped,
            }
        except BulkWriteError as exc:
            # ordered=False means valid operations in the batch still applied;
            # log the failures and report best-effort counts from the partial result.
            write_errors = exc.details.get("writeErrors", [])
            logger.error(
                "Bulk write completed with %d error(s): %s",
                len(write_errors),
                write_errors[:3],
            )
            details = exc.details
            return {
                "upserted": len(details.get("upserted", [])),
                "modified": details.get("nModified", 0),
                "skipped": skipped + len(write_errors),
            }

    def find_all(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Returns documents in the collection, optionally capped at `limit`."""
        cursor = self.collection.find({})
        if limit is not None:
            cursor = cursor.limit(limit)
        return list(cursor)

    def close(self) -> None:
        self.client.close()
        logger.info("MongoDB connection closed.")

    def __enter__(self) -> "MongoDBStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
