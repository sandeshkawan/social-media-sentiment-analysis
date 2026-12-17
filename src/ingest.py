"""Data ingestion.

* `airline`   - downloads the public "Twitter US Airline Sentiment" CSV
                (CC BY-NC-SA 4.0) and immediately keeps only the columns the
                analysis needs. Personal fields (user name, coordinates, user
                location, user time zone) and the tweet id are dropped before
                anything is written to the minimal raw file.
* `synthetic` - generates a clearly labelled synthetic sample (see synthetic.py).

Usage:
    python -m src.ingest --dataset airline
    python -m src.ingest --dataset synthetic
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from src import config

# Columns kept from the airline file. Everything else is discarded.
AIRLINE_KEEP = [
    "airline_sentiment",             # human (crowd) label: positive / neutral / negative
    "airline_sentiment_confidence",
    "negativereason",                # crowd-labelled complaint category
    "airline",                       # topic
    "retweet_count",                 # engagement
    "text",
    "tweet_created",
]


def download_airline(force: bool = False) -> pd.DataFrame:
    import requests

    cfg = config.AIRLINE
    raw_path = cfg["raw_download"]
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    if force or not raw_path.exists():
        print(f"Downloading {cfg['url']} ...")
        try:
            resp = requests.get(cfg["url"], timeout=60)
            resp.raise_for_status()
        except Exception as exc:  # network errors, 404, etc.
            raise SystemExit(
                f"Could not download the airline dataset ({exc}).\n"
                "Either check your internet connection, place Tweets.csv manually at\n"
                f"  {raw_path}\n"
                "or run the synthetic sample instead:  python run_pipeline.py --dataset synthetic"
            )
        raw_path.write_bytes(resp.content)
        print(f"Saved {len(resp.content):,} bytes to {raw_path}")
    else:
        print(f"Using existing download {raw_path}")

    df = pd.read_csv(raw_path, encoding="utf-8")
    missing = [c for c in AIRLINE_KEEP if c not in df.columns]
    if missing:
        raise SystemExit(f"Downloaded file is missing expected columns: {missing}")

    minimal = df[AIRLINE_KEEP].copy()
    cfg["raw_minimal"].parent.mkdir(parents=True, exist_ok=True)
    minimal.to_csv(cfg["raw_minimal"], index=False, encoding="utf-8")
    print(f"Wrote minimal raw file ({len(minimal):,} rows, personal columns dropped) -> {cfg['raw_minimal']}")

    # The full original download contains user names and locations. We do not
    # need it after extracting the minimal file, so remove it.
    raw_path.unlink(missing_ok=True)
    print("Deleted the full original download (it contained user names/locations).")
    return minimal


def ingest(dataset: str, force: bool = False) -> pd.DataFrame:
    if dataset == "airline":
        if config.AIRLINE["raw_minimal"].exists() and not force:
            print(f"Using existing {config.AIRLINE['raw_minimal']}")
            return pd.read_csv(config.AIRLINE["raw_minimal"], encoding="utf-8")
        return download_airline(force=force)
    if dataset == "synthetic":
        from src.synthetic import generate

        df = generate()
        out = config.SYNTHETIC["raw_minimal"]
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, encoding="utf-8")
        print(f"Wrote SYNTHETIC sample ({len(df):,} rows) -> {out}")
        return df
    raise SystemExit(f"Unknown dataset '{dataset}'. Choose from {list(config.DATASETS)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=list(config.DATASETS), default="airline")
    p.add_argument("--force", action="store_true", help="re-download / regenerate")
    a = p.parse_args()
    ingest(a.dataset, a.force)
    sys.exit(0)
