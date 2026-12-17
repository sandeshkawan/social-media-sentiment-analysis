"""Cleaning: turn either raw dataset into one common schema.

Common schema (one row per post):
    post_id, created_at (UTC, ISO string), post_date, week_start, dataset, is_synthetic,
    platform, language, topic, category, hashtags (space-separated, lower-case),
    text_clean, likes, shares, replies, engagement, human_label

Privacy steps:
    * the original tweet ids are replaced with sequential ids
    * @mentions of private users are replaced with "@user" (airline brand
      handles are kept because they identify the topic)
    * URLs are replaced with "URL"
Missing data:
    * rows with empty text or an unparseable date are dropped (and counted)
    * missing engagement counts become 0, missing categories become "unknown"
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src import config

AIRLINE_HANDLES = {"united", "usairways", "americanair", "southwestair", "jetblue", "virginamerica",
                   "delta", "deltaassist"}
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@(\w+)")
HASHTAG_RE = re.compile(r"#(\w+)")
SPACE_RE = re.compile(r"\s+")


def _redact_mentions(text: str) -> str:
    return MENTION_RE.sub(lambda m: m.group(0) if m.group(1).lower() in AIRLINE_HANDLES else "@user", text)


def clean_text(text) -> str:
    if not isinstance(text, str):
        return ""
    t = URL_RE.sub("URL", text)
    t = _redact_mentions(t)
    t = t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return SPACE_RE.sub(" ", t).strip()


def extract_hashtags(text: str) -> str:
    return " ".join(sorted({h.lower() for h in HASHTAG_RE.findall(text or "")}))


def _finish(df: pd.DataFrame, report: dict) -> tuple[pd.DataFrame, dict]:
    before = len(df)
    df["text_clean"] = df["text_clean"].fillna("")
    df = df[df["text_clean"].str.len() > 0]
    report["dropped_empty_text"] = before - len(df)

    before = len(df)
    df = df[df["created_at_ts"].notna()]
    report["dropped_bad_date"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset=["text_clean", "created_at_ts"])
    report["dropped_duplicates"] = before - len(df)

    for c in ["likes", "shares", "replies"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["engagement"] = df["likes"] + df["shares"] + df["replies"]
    for c in ["platform", "language", "topic", "category"]:
        df[c] = df[c].fillna("unknown").replace("", "unknown").astype(str)

    df = df.sort_values("created_at_ts").reset_index(drop=True)
    df["post_id"] = np.arange(1, len(df) + 1)
    df["created_at"] = df["created_at_ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["post_date"] = df["created_at_ts"].dt.strftime("%Y-%m-%d")
    week = df["created_at_ts"].dt.tz_localize(None) if df["created_at_ts"].dt.tz is not None else df["created_at_ts"]
    df["week_start"] = (week - pd.to_timedelta(week.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    df["hashtags"] = df["text_clean"].map(extract_hashtags)

    cols = ["post_id", "created_at", "post_date", "week_start", "dataset", "is_synthetic", "platform", "language",
            "topic", "category", "hashtags", "text_clean", "likes", "shares", "replies", "engagement",
            "human_label"]
    report["rows_out"] = len(df)
    return df[cols], report


def clean_airline(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {"rows_in": len(raw)}
    df = pd.DataFrame()
    df["created_at_ts"] = pd.to_datetime(raw["tweet_created"], format="%Y-%m-%d %H:%M:%S %z",
                                         errors="coerce", utc=True)
    df["dataset"] = "airline"
    df["is_synthetic"] = False
    df["platform"] = "twitter"
    df["language"] = "en"  # the source file has no language field; the corpus is English
    df["topic"] = raw["airline"]
    df["category"] = raw["negativereason"].fillna("none (not negative)")
    df["text_clean"] = raw["text"].map(clean_text)
    # Only retweet counts are available in this dataset; likes/replies are not.
    df["likes"] = 0
    df["shares"] = raw["retweet_count"]
    df["replies"] = 0
    df["human_label"] = raw["airline_sentiment"]
    return _finish(df, report)


def clean_synthetic(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {"rows_in": len(raw)}
    df = pd.DataFrame()
    df["created_at_ts"] = pd.to_datetime(raw["created_at"], errors="coerce")
    df["dataset"] = "synthetic"
    df["is_synthetic"] = True
    df["platform"] = raw["platform"]
    df["language"] = raw["language"]
    df["topic"] = raw["topic"]
    df["category"] = raw["platform"]
    df["text_clean"] = raw["text"].map(clean_text)
    df["likes"] = raw["likes"]
    df["shares"] = raw["shares"]
    df["replies"] = raw["replies"]
    df["human_label"] = raw["generator_sentiment"]  # label used by the generator, not a human
    return _finish(df, report)


def clean(dataset: str, raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if dataset == "airline":
        return clean_airline(raw)
    if dataset == "synthetic":
        return clean_synthetic(raw)
    raise ValueError(dataset)
