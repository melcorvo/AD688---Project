"""Step 1 - pull Business Analysis postings in NAICS 5415 from the MET API.

Runs one paged search per phrase in config.API_QUERIES, restricted to the
country, industry and year window from config.py. Every record is saved to a
git-ignored JSONL file together with the query that found it; each request is
logged (without the key) to data/processed/pull_log.csv so the report can
explain exactly how the data were pulled.

Usage:
    python scripts/fetch_jobs.py            # full pull
    python scripts/fetch_jobs.py --pages 1  # quick smoke test: one page per query
"""

import argparse
import gzip
import json
import time
from datetime import datetime, timezone

import pandas as pd

import config as C
from met_api import MetApiError, MetClient


def pull(max_pages: int) -> None:
    client = MetClient()
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    log_rows = []
    n_written = 0
    with gzip.open(C.RAW_JOBS_FILE, "wt", encoding="utf-8") as out:
        for query in C.API_QUERIES:
            params = {
                "country": C.COUNTRY,
                "naics": C.NAICS_CODE,
                "q": query,
                "year_from": C.YEAR_FROM,
                "year_to": C.YEAR_TO,
                "include_metch": 1,
                "limit": C.PAGE_SIZE,
                "offset": 0,
            }
            for page in range(1, max_pages + 1):
                started = time.time()
                payload = client.get(C.API_ENDPOINT, params)
                results = payload.get("results", [])
                meta = payload.get("meta", {}) or {}
                for record in results:
                    record["_query"] = query
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_written += len(results)
                log_rows.append({
                    "pulled_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "endpoint": C.API_ENDPOINT,
                    "query": query,
                    "page": page,
                    "offset": params["offset"],
                    "limit": params["limit"],
                    "rows_returned": len(results),
                    "total_reported": meta.get("count", meta.get("total")),
                    "seconds": round(time.time() - started, 1),
                })
                print(f"[{query}] page {page}: {len(results)} rows")
                if not meta.get("next") or not results:
                    break
                params["offset"] += params["limit"]
                time.sleep(C.REQUEST_PAUSE_SECONDS)

    pd.DataFrame(log_rows).to_csv(C.PULL_LOG_FILE, index=False)
    print(f"\nSaved {n_written:,} raw records -> {C.RAW_JOBS_FILE.relative_to(C.ROOT)}")
    print(f"Request log -> {C.PULL_LOG_FILE.relative_to(C.ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", type=int, default=C.MAX_PAGES_PER_QUERY,
                        help="maximum pages per query (default: %(default)s)")
    args = parser.parse_args()
    try:
        pull(args.pages)
    except MetApiError as err:
        raise SystemExit(f"API error: {err}")
