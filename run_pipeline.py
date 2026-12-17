"""Run the whole pipeline: ingest -> clean -> score -> Spark SQL -> charts + findings.

Examples:
    python run_pipeline.py                         # real airline dataset (downloads ~3.4 MB once)
    python run_pipeline.py --dataset synthetic     # offline, clearly labelled synthetic sample
    python run_pipeline.py --dataset all           # both
    python run_pipeline.py --engine sqlite         # skip Spark (no Java needed)
"""
from __future__ import annotations

import argparse
import time

from src import config
from src.clean import clean
from src.ingest import ingest
from src.report import compute_stats, make_charts, write_findings
from src.sentiment import score
from src.spark_pipeline import run as run_sql


def run_one(dataset: str, engine: str, force: bool) -> None:
    t0 = time.time()
    print(f"\n=== {config.DATASETS[dataset]['label']} ===")
    raw = ingest(dataset, force=force)
    posts, rep = clean(dataset, raw)
    print(f"Cleaned: {rep}")
    posts = score(posts)
    out_dir = config.processed_dir(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    posts.to_csv(out_dir / "posts_scored.csv", index=False, encoding="utf-8")
    print(f"Scored {len(posts):,} posts -> {out_dir / 'posts_scored.csv'}")
    results, used = run_sql(dataset, posts, engine=engine)
    figures = make_charts(dataset, posts, results)
    stats = compute_stats(posts, results)
    path = write_findings(dataset, posts, results, stats, used, figures, rep)
    print(f"Charts: {figures}")
    print(f"Findings: {path}")
    print(f"Done in {time.time() - t0:.1f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["airline", "synthetic", "all"], default="airline")
    p.add_argument("--engine", choices=["auto", "spark", "sqlite"], default="auto",
                   help="auto = try Spark, fall back to SQLite if Spark/Java is unavailable")
    p.add_argument("--force", action="store_true", help="re-download / regenerate raw data")
    a = p.parse_args()
    for ds in (["airline", "synthetic"] if a.dataset == "all" else [a.dataset]):
        run_one(ds, a.engine, a.force)


if __name__ == "__main__":
    main()
