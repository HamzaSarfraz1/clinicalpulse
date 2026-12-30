"""
ClinicalPulse - ClinicalTrials.gov API Collector

Fetches clinical trial records from the ClinicalTrials.gov API v2 in
paginated batches and persists the raw study payloads to the MongoDB
"raw_trials" collection for downstream processing
(see processing/spark_pipeline.py).

Usage:
    python -m ingestion.api_collector
    python -m ingestion.api_collector --max-pages 5
    python -m ingestion.api_collector --dry-run
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Any, Dict, Iterator, List, Optional

import requests
from dotenv import load_dotenv
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ingestion.mongodb_store import MongoDBStore

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("clinicalpulse.ingestion.api_collector")

# --- Configuration (env-driven, sensible defaults for local dev) ---
API_BASE_URL = os.getenv("CLINICALTRIALS_API_BASE_URL", "https://clinicaltrials.gov/api/v2/studies")
PAGE_SIZE = int(os.getenv("API_PAGE_SIZE", "1000"))
REQUEST_TIMEOUT = int(os.getenv("API_REQUEST_TIMEOUT", "30"))
MAX_RETRIES = int(os.getenv("API_MAX_RETRIES", "5"))
REQUEST_DELAY_SECONDS = float(os.getenv("API_REQUEST_DELAY_SECONDS", "0.34"))

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "clinicalpulse")
MONGO_COLLECTION_RAW_TRIALS = os.getenv("MONGO_COLLECTION_RAW_TRIALS", "raw_trials")

# Fields requested from the API via the `fields` query parameter. This limits
# which modules of each study's `protocolSection` are included in the
# response, but the response keeps its normal nested module structure (it is
# NOT flattened into top-level keys) — e.g. a study's ID is still nested at
# protocolSection.identificationModule.nctId. These names select:
# identificationModule (nctId, briefTitle), statusModule (overallStatus,
# startDateStruct, completionDateStruct), sponsorCollaboratorsModule
# (leadSponsor), conditionsModule, designModule (studyType, phases,
# enrollmentInfo), armsInterventionsModule, and contactsLocationsModule.
REQUESTED_FIELDS = [
    "NCTId",
    "BriefTitle",
    "OverallStatus",
    "Phase",
    "Condition",
    "InterventionName",
    "EnrollmentCount",
    "StartDate",
    "CompletionDate",
    "LeadSponsorName",
    "LeadSponsorClass",
    "StudyType",
    "LocationFacility",
    "LocationCity",
    "LocationState",
    "LocationCountry",
]


class RateLimitError(Exception):
    """Raised when the API responds with HTTP 429, to trigger a tenacity retry."""


class ClinicalTrialsAPIError(Exception):
    """Raised for non-recoverable API errors (e.g. HTTP 4xx other than 429)."""


class ClinicalTrialsAPICollector:
    """Collects clinical trial records from the ClinicalTrials.gov API v2."""

    def __init__(
        self,
        base_url: str = API_BASE_URL,
        page_size: int = PAGE_SIZE,
        request_timeout: int = REQUEST_TIMEOUT,
        request_delay: float = REQUEST_DELAY_SECONDS,
    ) -> None:
        self.base_url = base_url
        self.page_size = page_size
        self.request_timeout = request_timeout
        self.request_delay = request_delay
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "ClinicalPulse/1.0 (research data collection)",
            }
        )

    @retry(
        retry=retry_if_exception_type((RateLimitError, requests.exceptions.RequestException)),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(MAX_RETRIES),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _fetch_page(self, page_token: Optional[str]) -> Dict[str, Any]:
        """Fetches a single page of studies. Retries on transient failures."""
        params: Dict[str, Any] = {
            "fields": ",".join(REQUESTED_FIELDS),
            "pageSize": self.page_size,
            "format": "json",
        }
        if page_token:
            params["pageToken"] = page_token

        try:
            response = self.session.get(self.base_url, params=params, timeout=self.request_timeout)
        except requests.exceptions.RequestException as exc:
            logger.warning("Network error calling ClinicalTrials.gov API: %s", exc)
            raise

        if response.status_code == 429:
            retry_after = int(response.headers.get("Retry-After", 5))
            logger.warning("Rate limited by ClinicalTrials.gov API. Honoring Retry-After=%ss", retry_after)
            time.sleep(retry_after)
            raise RateLimitError(f"Rate limited, Retry-After={retry_after}s")

        if response.status_code >= 500:
            logger.warning(
                "ClinicalTrials.gov API server error %s: %s", response.status_code, response.text[:500]
            )
            response.raise_for_status()

        if response.status_code >= 400:
            # Client errors (400, 404, etc.) will not succeed on retry.
            logger.error(
                "ClinicalTrials.gov API client error %s: %s", response.status_code, response.text[:500]
            )
            raise ClinicalTrialsAPIError(f"HTTP {response.status_code}: {response.text[:500]}")

        return response.json()

    def iter_batches(self, max_pages: Optional[int] = None) -> Iterator[List[Dict[str, Any]]]:
        """Yields successive batches (pages) of raw study dicts from the API."""
        page_token: Optional[str] = None
        page_number = 0
        total_fetched = 0

        while True:
            page_number += 1
            logger.info(
                "Fetching page %d (pageSize=%d, pageToken=%s)",
                page_number,
                self.page_size,
                page_token or "<start>",
            )

            try:
                payload = self._fetch_page(page_token)
            except ClinicalTrialsAPIError as exc:
                logger.error("Unrecoverable API error on page %d: %s. Stopping collection.", page_number, exc)
                break
            except Exception as exc:  # noqa: BLE001 - retries exhausted, log and stop
                logger.error(
                    "Exhausted retries fetching page %d: %s. Stopping collection.", page_number, exc
                )
                break

            studies = payload.get("studies", [])
            total_fetched += len(studies)
            logger.info(
                "Fetched %d studies on page %d (running total: %d)", len(studies), page_number, total_fetched
            )

            if studies:
                yield studies

            page_token = payload.get("nextPageToken")

            if not page_token:
                logger.info("No more pages. Collection complete. Total studies fetched: %d", total_fetched)
                break

            if max_pages is not None and page_number >= max_pages:
                logger.info("Reached max_pages=%d limit. Stopping collection.", max_pages)
                break

            # Be a good API citizen between requests.
            time.sleep(self.request_delay)

    def close(self) -> None:
        self.session.close()


def extract_nct_id(study: Dict[str, Any]) -> Optional[str]:
    """Extracts the NCT ID from a study record's nested protocolSection, used as the upsert key."""
    return study.get("protocolSection", {}).get("identificationModule", {}).get("nctId")


def run(max_pages: Optional[int] = None, dry_run: bool = False) -> None:
    """Runs the full collection process, saving each batch to MongoDB as it arrives."""
    collector = ClinicalTrialsAPICollector()
    store: Optional[MongoDBStore] = None

    if not dry_run:
        store = MongoDBStore(uri=MONGO_URI, db_name=MONGO_DB, collection_name=MONGO_COLLECTION_RAW_TRIALS)
        store.ensure_index("protocolSection.identificationModule.nctId")

    total_saved = 0
    total_failed_batches = 0

    try:
        for batch_number, studies in enumerate(collector.iter_batches(max_pages=max_pages), start=1):
            if dry_run:
                logger.info("[dry-run] Would save %d studies from batch %d", len(studies), batch_number)
                continue

            try:
                result = store.upsert_many(
                    studies,
                    key_field="protocolSection.identificationModule.nctId",
                    key_extractor=extract_nct_id,
                )
                total_saved += result["upserted"] + result["modified"]
                logger.info(
                    "Batch %d persisted to MongoDB: upserted=%d modified=%d skipped=%d",
                    batch_number,
                    result["upserted"],
                    result["modified"],
                    result["skipped"],
                )
            except Exception as exc:  # noqa: BLE001 - one bad batch shouldn't kill the run
                total_failed_batches += 1
                logger.error("Failed to persist batch %d to MongoDB: %s", batch_number, exc)
    finally:
        collector.close()
        if store:
            store.close()

    logger.info(
        "Collection finished. Total records saved/updated: %d. Failed batches: %d",
        total_saved,
        total_failed_batches,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect clinical trial data from ClinicalTrials.gov API v2.")
    parser.add_argument(
        "--max-pages", type=int, default=None, help="Maximum number of pages to fetch (default: no limit)."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Fetch data from the API without writing to MongoDB."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        run(max_pages=args.max_pages, dry_run=args.dry_run)
    except KeyboardInterrupt:
        logger.warning("Collection interrupted by user.")
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001 - top-level safety net
        logger.exception("Fatal error during collection: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
