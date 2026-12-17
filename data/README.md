# Data folder

| Folder | What is in it | Committed to git? |
|---|---|---|
| `raw/airline/` | `airline_tweets_minimal.csv`: the **real** public dataset, reduced to the columns the analysis needs | No (re-download with the pipeline) |
| `raw/synthetic/` | `synthetic_posts_SYNTHETIC.csv`: **SYNTHETIC** posts made by `src/synthetic.py` | No (regenerate with the pipeline) |
| `processed/<dataset>/` | `posts_scored.csv` (cleaned + VADER scores), `post_hashtags.csv`, `sql_results/*.csv`, `run_info.json` | No |

## Real dataset: Twitter US Airline Sentiment

- **What:** ~14.6k English tweets from February 2015 mentioning six US airlines, each labelled
  positive / neutral / negative by crowd workers, with a complaint reason for negative tweets.
- **Original publisher:** Figure Eight (formerly CrowdFlower), "Data for Everyone" library.
  Also distributed on Kaggle as "Twitter US Airline Sentiment".
- **Mirror used for download:** https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment (file `Tweets.csv`).
- **Licence:** Creative Commons **CC BY-NC-SA 4.0**. You may share and adapt it for **non-commercial** purposes,
  with **attribution**, and derivatives must use the **same licence**. That makes it fine for a personal portfolio
  or study project; do not use it in a commercial product.
- **Other limits:** the tweets were collected by the publisher, not by this project. Tweet text remains subject to
  the platform's terms, so this project does not redistribute the raw file (it is git-ignored) and does not try to
  look up or rehydrate tweets or users.
- **Privacy steps taken by `src/ingest.py` and `src/clean.py`:**
  - the full download is deleted right after the needed columns are extracted;
  - dropped columns: user `name`, `tweet_coord`, `tweet_location`, `user_timezone`, `tweet_id`, gold-label columns;
  - `@mentions` of anyone other than the airline brand accounts become `@user`, and links become `URL`.

## Synthetic dataset

Generated locally (seeded, reproducible). Brands such as "NovaPhone" and "CityCup" are invented. Patterns are
deliberately built in (for example, a customer-service dip in March and more shares on negative posts), so it is for
demonstrating the pipeline only. Every file, chart and dashboard view built from it is labelled **SYNTHETIC**.
