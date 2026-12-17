"""PySpark + SQL analysis pipeline.

Loads the scored posts into Spark, registers `posts` and `post_hashtags` as SQL
views and runs every query in sql/analysis_queries.sql. Results are collected
to pandas and written as CSV under data/processed/<dataset>/sql_results/.

If Spark cannot start (most often because Java is missing or JAVA_HOME points
somewhere wrong), the same SQL is run on SQLite instead so the project still
works, and the engine used is recorded in data/processed/<dataset>/run_info.json.

Notes for Windows:
* Spark needs a Java runtime. PySpark 3.5 supports Java 8, 11 and 17.
* Writing files *with Spark* on Windows needs Hadoop's winutils.exe. To avoid
  that extra setup we collect query results to pandas and write them with
  pandas (results are small aggregates).
* No Python UDFs are used, so Spark never has to launch Python worker processes.
"""
from __future__ import annotations

import os
import re
import sqlite3
import sys
import time
from decimal import Decimal

import pandas as pd

from src import config

NAME_RE = re.compile(r"^--\s*name:\s*(\w+)\s*$", re.MULTILINE)


def load_queries(path=None) -> dict[str, str]:
    path = path or (config.SQL_DIR / "analysis_queries.sql")
    text = path.read_text(encoding="utf-8")
    parts = NAME_RE.split(text)
    queries = {}
    # parts = [preamble, name1, body1, name2, body2, ...]
    for name, body in zip(parts[1::2], parts[2::2]):
        lines = [ln for ln in body.splitlines() if not ln.strip().startswith("--")]
        sql = "\n".join(lines).strip().rstrip(";").strip()
        if sql:
            queries[name] = sql
    return queries


def explode_hashtags(posts: pd.DataFrame) -> pd.DataFrame:
    h = posts[["post_id", "hashtags"]].copy()
    h["hashtag"] = h["hashtags"].fillna("").str.split()
    h = h.explode("hashtag").dropna(subset=["hashtag"])
    h = h[h["hashtag"].str.len() > 0]
    return h[["post_id", "hashtag"]].reset_index(drop=True)


def _prepare(posts: pd.DataFrame) -> pd.DataFrame:
    p = posts.copy()
    p["hashtags"] = p["hashtags"].fillna("")
    p["human_label"] = p["human_label"].astype(object).where(p["human_label"].notna(), None)
    # pandas >= 3 uses a dedicated string dtype; convert to plain Python objects so
    # every Spark / pandas version infers the schema the same way.
    for c in p.columns:
        if not (pd.api.types.is_numeric_dtype(p[c]) or pd.api.types.is_bool_dtype(p[c])):
            p[c] = p[c].astype(object).where(p[c].notna(), None)
    p["is_synthetic"] = p["is_synthetic"].astype(bool)
    return p


def start_spark():
    # Make sure Spark uses the same Python as this process (the project .venv).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("social-media-sentiment")
        .master("local[*]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.fallback.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def run_with_spark(posts: pd.DataFrame, hashtags: pd.DataFrame, queries: dict) -> dict[str, pd.DataFrame]:
    spark = start_spark()
    try:
        sdf = spark.createDataFrame(posts)
        sdf.createOrReplaceTempView("posts")
        if len(hashtags):
            spark.createDataFrame(hashtags).createOrReplaceTempView("post_hashtags")
        else:
            spark.sql("SELECT CAST(NULL AS BIGINT) AS post_id, CAST(NULL AS STRING) AS hashtag WHERE 1=0") \
                .createOrReplaceTempView("post_hashtags")
        sdf.cache()
        print(f"[spark] {spark.version}: loaded {sdf.count():,} posts into Spark")
        results = {}
        for name, sql in queries.items():
            pdf = spark.sql(sql).toPandas()
            # Spark returns DECIMAL for expressions such as AVG(1.0 ...); make them floats.
            for c in pdf.columns:
                if pdf[c].dtype == object and pdf[c].map(lambda v: isinstance(v, Decimal)).any():
                    pdf[c] = pdf[c].astype(float)
            results[name] = pdf
        return results
    finally:
        spark.stop()


def run_with_sqlite(posts: pd.DataFrame, hashtags: pd.DataFrame, queries: dict) -> dict[str, pd.DataFrame]:
    con = sqlite3.connect(":memory:")
    p = posts.copy()
    p["is_synthetic"] = p["is_synthetic"].astype(int)
    p.to_sql("posts", con, index=False)
    hashtags.to_sql("post_hashtags", con, index=False)
    results = {name: pd.read_sql_query(sql, con) for name, sql in queries.items()}
    con.close()
    return results


def run(dataset: str, posts: pd.DataFrame, engine: str = "auto") -> tuple[dict[str, pd.DataFrame], str]:
    posts = _prepare(posts)
    hashtags = explode_hashtags(posts)
    queries = load_queries()
    out_dir = config.processed_dir(dataset) / "sql_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    used = None
    t0 = time.time()
    if engine in ("auto", "spark"):
        try:
            results = run_with_spark(posts, hashtags, queries)
            used = "spark"
        except Exception as exc:
            if engine == "spark":
                raise
            print("[spark] Could not run Spark, falling back to SQLite. Reason:")
            print("        " + str(exc).splitlines()[0][:300] if str(exc) else repr(exc))
            print("        Common causes: no Java 8/11/17 on PATH or JAVA_HOME, or missing packages from")
            print("        requirements.txt. See README > Troubleshooting. Results below are still valid,")
            print("        they were computed with the same SQL on SQLite.")
    if used is None:
        results = run_with_sqlite(posts, hashtags, queries)
        used = "sqlite"
    elapsed = time.time() - t0

    for name, df in results.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")
    hashtags.to_csv(config.processed_dir(dataset) / "post_hashtags.csv", index=False, encoding="utf-8")
    print(f"[{used}] ran {len(results)} SQL queries in {elapsed:.1f}s -> {out_dir}")
    return results, used
