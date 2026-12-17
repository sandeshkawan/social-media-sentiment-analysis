"""Charts and a short findings report, built only from numbers the pipeline produced."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

# Palette: sentiment is a polarity, so a diverging blue <-> red with a gray midpoint.
COLORS = {"positive": "#2a78d6", "neutral": "#898781", "negative": "#e34948"}
SERIES = "#2a78d6"
INK, INK2, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_charts(dataset: str, posts: pd.DataFrame, res: dict[str, pd.DataFrame]) -> list[str]:
    fig_dir = config.FIGURES_DIR / dataset
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = " (SYNTHETIC data)" if dataset == "synthetic" else ""
    made = []

    # 1. Sentiment over time: daily average compound + 7-day rolling mean.
    d = res["daily_sentiment"].copy()
    d["post_date"] = pd.to_datetime(d["post_date"])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(d["post_date"], d["avg_compound"], color=SERIES, alpha=0.35, linewidth=1, label="daily mean")
    ax.plot(d["post_date"], d["avg_compound"].rolling(7, min_periods=1).mean(), color=SERIES, linewidth=2,
            label="7-day rolling mean")
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_title(f"Average sentiment (VADER compound) over time{tag}")
    ax.set_ylabel("mean compound score (-1 to 1)")
    ax.legend(frameon=False)
    p = fig_dir / "01_sentiment_over_time.png"
    _save(fig, p); made.append(p.name)

    # 2. Topic sentiment: share positive / neutral / negative, stacked horizontal bars.
    t = res["topic_sentiment"].copy().sort_values("share_negative")
    t["share_neutral"] = 1 - t["share_positive"] - t["share_negative"]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(t) + 1.5))
    left = pd.Series(0.0, index=t.index)
    for lab in ["positive", "neutral", "negative"]:
        ax.barh(t["topic"], t[f"share_{lab}"], left=left, color=COLORS[lab], label=lab,
                edgecolor=SURFACE, linewidth=1.5, height=0.6)
        left += t[f"share_{lab}"]
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of posts")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Sentiment mix by topic{tag}")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    p = fig_dir / "02_topic_sentiment_mix.png"
    _save(fig, p); made.append(p.name)

    # 3. Hashtags: average compound, top and bottom.
    h = res["hashtag_sentiment"]
    if len(h):
        h = h.sort_values("avg_compound")
        h = pd.concat([h.head(8), h.tail(8)]).drop_duplicates("hashtag")
        fig, ax = plt.subplots(figsize=(9, 0.35 * len(h) + 1.5))
        ax.barh("#" + h["hashtag"], h["avg_compound"],
                color=[COLORS["positive"] if v >= 0 else COLORS["negative"] for v in h["avg_compound"]],
                height=0.6)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("mean compound score")
        ax.set_title(f"Most negative and most positive hashtags (>= 10 posts){tag}")
        p = fig_dir / "03_hashtag_sentiment.png"
        _save(fig, p); made.append(p.name)

    # 4. Engagement by sentiment bucket.
    b = res["engagement_by_compound_bucket"]
    fig, ax = plt.subplots(figsize=(9, 4))
    bucket_colors = [COLORS["negative"], COLORS["negative"], COLORS["neutral"], COLORS["positive"], COLORS["positive"]]
    ax.bar(b["compound_bucket"].str.slice(3), b["avg_engagement"], color=bucket_colors[: len(b)], width=0.6)
    for i, (v, n) in enumerate(zip(b["avg_engagement"], b["posts"])):
        ax.text(i, v, f"{v:.2f}\n(n={n:,})", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.grid(axis="x", visible=False)
    eng_label = "mean retweets per post" if dataset == "airline" else "mean likes+shares+replies per post"
    ax.set_ylabel(eng_label)
    ax.set_title(f"Engagement by sentiment strength{tag}")
    ax.tick_params(axis="x", labelsize=8)
    p = fig_dir / "04_engagement_by_sentiment.png"
    _save(fig, p); made.append(p.name)

    # 5. VADER vs reference label agreement (confusion matrix).
    c = res["label_agreement"]
    if len(c):
        m = c.pivot(index="human_label", columns="sent_label", values="posts").fillna(0)
        order = [x for x in ["negative", "neutral", "positive"] if x in m.index]
        cols = [x for x in ["negative", "neutral", "positive"] if x in m.columns]
        m = m.loc[order, cols]
        frac = m.div(m.sum(axis=1), axis=0)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.imshow(frac.values, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(order)):
            for j in range(len(cols)):
                v = frac.values[i, j]
                ax.text(j, i, f"{v:.0%}\n{int(m.values[i, j]):,}", ha="center", va="center",
                        color="white" if v > 0.55 else INK, fontsize=9)
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(len(order)), order)
        ax.set_xlabel("VADER label")
        ref = "crowd (human) label" if dataset == "airline" else "generator label (synthetic)"
        ax.set_ylabel(ref)
        ax.grid(False)
        ax.set_title("VADER vs reference label (row %)")
        p = fig_dir / "05_label_agreement.png"
        _save(fig, p); made.append(p.name)

    # 6. Language / category breakdown.
    lang = res["language_sentiment"]
    key, title = ("language", "language") if lang["language"].nunique() > 1 else ("category", "category")
    tbl = lang if key == "language" else res["category_sentiment"].head(12)
    tbl = tbl.sort_values("avg_compound")
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(tbl) + 1.5))
    ax.barh(tbl[key], tbl["avg_compound"],
            color=[COLORS["positive"] if v >= 0 else COLORS["negative"] for v in tbl["avg_compound"]], height=0.6)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean compound score")
    ax.set_title(f"Average sentiment by {title}{tag}")
    p = fig_dir / f"06_sentiment_by_{title}.png"
    _save(fig, p); made.append(p.name)
    return made


def compute_stats(posts: pd.DataFrame, res: dict[str, pd.DataFrame]) -> dict:
    s = {}
    o = res["overall_summary"].iloc[0].to_dict()
    s["overall"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in o.items()}
    lab = posts.dropna(subset=["human_label"])
    s["agreement_overall"] = round(float((lab["human_label"] == lab["sent_label"]).mean()), 4) if len(lab) else None
    s["pearson_compound_engagement"] = round(float(posts["sent_compound"].corr(posts["engagement"])), 4)
    # Spearman = Pearson on ranks (avoids a scipy dependency).
    s["spearman_compound_engagement"] = round(
        float(posts["sent_compound"].rank().corr(posts["engagement"].rank())), 4)
    s["pearson_abs_compound_engagement"] = round(float(posts["sent_compound"].abs().corr(posts["engagement"])), 4)
    return s


def _md_table(df: pd.DataFrame, n: int | None = None) -> str:
    d = df if n is None else df.head(n)
    cols = list(d.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_findings(dataset: str, posts, res, stats, engine, figures, cleaning_report) -> str:
    cfg = config.DATASETS[dataset]
    out = config.REPORTS_DIR / f"findings_{dataset}.md"
    t = res["topic_sentiment"]
    h = res["hashtag_sentiment"]
    w = res["daily_sentiment"]
    lines = []
    if cfg["is_synthetic"]:
        lines += ["> **SYNTHETIC DATA.** Every post in this report was generated by `src/synthetic.py`.",
                  "> Patterns were deliberately built into the generator, so these results only show that the",
                  "> pipeline recovers them. They say nothing about real people, brands or events.", ""]
    lines += [f"# Findings: {cfg['label']}", "",
              f"*Generated automatically by `run_pipeline.py --dataset {dataset}`. SQL engine used: **{engine}**.*", "",
              "## Data", "",
              f"- Rows in: {cleaning_report['rows_in']:,}; rows after cleaning: {cleaning_report['rows_out']:,} "
              f"(dropped: {cleaning_report['dropped_empty_text']} empty text, {cleaning_report['dropped_bad_date']} "
              f"bad dates, {cleaning_report['dropped_duplicates']} duplicates).",
              f"- Date range: {stats['overall']['first_date']} to {stats['overall']['last_date']}.",
              f"- Licence: {cfg['license']}.", "",
              "## Overall sentiment (VADER)", "",
              f"- Mean compound score: **{stats['overall']['avg_compound']}**",
              f"- Share positive / neutral / negative: **{stats['overall']['share_positive']:.1%} / "
              f"{stats['overall']['share_neutral']:.1%} / {stats['overall']['share_negative']:.1%}**"]
    if stats["agreement_overall"] is not None:
        ref = "the crowd-sourced human labels" if dataset == "airline" else "the generator's labels"
        lines.append(f"- VADER's label matches {ref} for **{stats['agreement_overall']:.1%}** of posts "
                     "(see `05_label_agreement.png`).")
    lines += ["", "## 1. How does sentiment change over time?", "",
              f"Daily mean compound ranged from {w['avg_compound'].min()} to {w['avg_compound'].max()} "
              f"across {len(w)} days. Busiest day: {w.loc[w['posts'].idxmax(), 'post_date']} "
              f"({int(w['posts'].max()):,} posts, mean compound {w.loc[w['posts'].idxmax(), 'avg_compound']}).", "",
              "Topic-days with the highest share of negative posts (min 20 posts per topic-day):", "",
              _md_table(res["most_negative_topic_days"], 5) if len(res["most_negative_topic_days"])
              else "_No topic had 20 or more posts on a single day, so see the weekly view below._", "",
              "Topic-weeks with the highest share of negative posts (min 20 posts per topic-week):", "",
              _md_table(res["most_negative_topic_weeks"], 5), "",
              "![sentiment over time](figures/%s/01_sentiment_over_time.png)" % dataset, "",
              "## 2. Which topics / hashtags are most positive or negative?", "",
              _md_table(t), "",
              f"Most positive topic: **{t.iloc[0]['topic']}** (mean {t.iloc[0]['avg_compound']}); "
              f"most negative: **{t.iloc[-1]['topic']}** (mean {t.iloc[-1]['avg_compound']}).", ""]
    if len(h):
        hs = h.sort_values("avg_compound")
        lines += [f"Hashtags with >= 10 posts: {len(h)}. Most negative: "
                  + ", ".join(f"#{r.hashtag} ({r.avg_compound})" for r in hs.head(3).itertuples())
                  + ". Most positive: "
                  + ", ".join(f"#{r.hashtag} ({r.avg_compound})" for r in hs.tail(3).iloc[::-1].itertuples()) + ".", ""]
    lines += ["![topics](figures/%s/02_topic_sentiment_mix.png)" % dataset, ""]
    if "03_hashtag_sentiment.png" in figures:
        lines += ["![hashtags](figures/%s/03_hashtag_sentiment.png)" % dataset, ""]
    lines += ["## 3. How do sentiment and engagement relate?", "",
              _md_table(res["engagement_by_sentiment"]), "",
              f"- Pearson correlation, compound vs engagement: **{stats['pearson_compound_engagement']}**; "
              f"Spearman: **{stats['spearman_compound_engagement']}**.",
              f"- Pearson correlation, |compound| (strength of sentiment) vs engagement: "
              f"**{stats['pearson_abs_compound_engagement']}**."]
    if dataset == "airline":
        lines.append("- Caveat: this dataset only has retweet counts, and most tweets have 0 retweets, so "
                     "engagement is a weak signal here. Correlation is not causation.")
    lines += ["", "![engagement](figures/%s/04_engagement_by_sentiment.png)" % dataset, "",
              "## 4. Differences across languages or other categories", ""]
    if res["language_sentiment"]["language"].nunique() > 1:
        lines += [_md_table(res["language_sentiment"]), "", "VADER agreement with the reference label by language:",
                  "", _md_table(res["label_agreement_by_language"]), "",
                  "VADER is an English lexicon, so the lower agreement for non-English posts is a measurement "
                  "problem, not evidence that those language groups feel differently.", ""]
    else:
        lines += ["This dataset is English-only, so the breakdown below uses the other available category.", "",
                  _md_table(res["category_sentiment"]), ""]
    fig6 = [f for f in figures if f.startswith("06_")]
    if fig6:
        lines += [f"![category](figures/{dataset}/{fig6[0]})", ""]
    lines += ["## Limitations", "",
              "- VADER is a rule-based English lexicon: it misses sarcasm and context, and polite or factual "
              "complaints often score neutral.",
              "- @mentions and brand hashtags are removed before scoring, because VADER otherwise reads "
              "'@united' as the positive word 'united'.",
              "- Results describe this sample only, not the whole platform or population.",
              "- Engagement fields are limited (see above) and not adjusted for audience size.", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    (config.processed_dir(dataset) / "run_info.json").write_text(
        json.dumps({"dataset": dataset, "sql_engine": engine, "figures": figures, "stats": stats,
                    "cleaning": cleaning_report}, indent=2, default=str), encoding="utf-8")
    return str(out)
