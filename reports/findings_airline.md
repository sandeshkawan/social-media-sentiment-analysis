# Findings: Twitter US Airline Sentiment (real, CC BY-NC-SA 4.0)

*Generated automatically by `run_pipeline.py --dataset airline`. SQL engine used: **spark**.*

## Data

- Rows in: 14,640; rows after cleaning: 14,480 (dropped: 0 empty text, 0 bad dates, 160 duplicates).
- Date range: 2015-02-17 to 2015-02-24.
- Licence: CC BY-NC-SA 4.0.

## Overall sentiment (VADER)

- Mean compound score: **0.052**
- Share positive / neutral / negative: **42.3% / 22.2% / 35.6%**
- VADER's label matches the crowd-sourced human labels for **55.0%** of posts (see `05_label_agreement.png`).

## 1. How does sentiment change over time?

Daily mean compound ranged from -0.0172 to 0.1335 across 8 days. Busiest day: 2015-02-23 (3,507 posts, mean compound 0.0284).

Topic-days with the highest share of negative posts (min 20 posts per topic-day):

| post_date | topic | posts | share_negative |
|---|---|---|---|
| 2015-02-22 | US Airways | 622 | 0.4968 |
| 2015-02-21 | US Airways | 281 | 0.4413 |
| 2015-02-23 | United | 677 | 0.4402 |
| 2015-02-18 | US Airways | 332 | 0.4307 |
| 2015-02-22 | United | 666 | 0.4264 |

Topic-weeks with the highest share of negative posts (min 20 posts per topic-week):

| week_start | topic | posts | avg_compound | share_negative |
|---|---|---|---|---|
| 2015-02-16 | US Airways | 2045 | -0.0411 | 0.4411 |
| 2015-02-23 | United | 1098 | 0.0015 | 0.4117 |
| 2015-02-23 | US Airways | 868 | -0.0125 | 0.4078 |
| 2015-02-16 | American | 404 | -0.0026 | 0.401 |
| 2015-02-23 | American | 2200 | 0.0166 | 0.3859 |

![sentiment over time](figures/airline/01_sentiment_over_time.png)

## 2. Which topics / hashtags are most positive or negative?

| topic | posts | avg_compound | share_positive | share_negative | avg_engagement |
|---|---|---|---|---|---|
| Virgin America | 502 | 0.1514 | 0.4821 | 0.2669 | 0.052 |
| Southwest | 2419 | 0.1369 | 0.4957 | 0.2836 | 0.06 |
| Delta | 2220 | 0.1361 | 0.4617 | 0.2743 | 0.114 |
| United | 3822 | 0.027 | 0.4103 | 0.3802 | 0.11 |
| American | 2604 | 0.0137 | 0.4005 | 0.3883 | 0.044 |
| US Airways | 2913 | -0.0326 | 0.3591 | 0.4312 | 0.085 |

Most positive topic: **Virgin America** (mean 0.1514); most negative: **US Airways** (mean -0.0326).

Hashtags with >= 10 posts: 29. Most negative: #frustrated (-0.5806), #fail (-0.5721), #disappointed (-0.5191). Most positive: #thankyou (0.4949), #flyfi (0.4179), #destinationdragons (0.4087).

![topics](figures/airline/02_topic_sentiment_mix.png)

![hashtags](figures/airline/03_hashtag_sentiment.png)

## 3. How do sentiment and engagement relate?

| sent_label | posts | avg_engagement | avg_likes | avg_shares | avg_replies | share_with_any_engagement |
|---|---|---|---|---|---|---|
| negative | 5149 | 0.101 | 0.0 | 0.101 | 0.0 | 0.0695 |
| neutral | 3208 | 0.078 | 0.0 | 0.078 | 0.0 | 0.044 |
| positive | 6123 | 0.071 | 0.0 | 0.071 | 0.0 | 0.0434 |

- Pearson correlation, compound vs engagement: **-0.0179**; Spearman: **-0.0536**.
- Pearson correlation, |compound| (strength of sentiment) vs engagement: **0.0172**.
- Caveat: this dataset only has retweet counts, and most tweets have 0 retweets, so engagement is a weak signal here. Correlation is not causation.

![engagement](figures/airline/04_engagement_by_sentiment.png)

## 4. Differences across languages or other categories

This dataset is English-only, so the breakdown below uses the other available category.

| category | posts | avg_compound | share_negative | avg_engagement |
|---|---|---|---|---|
| none (not negative) | 5398 | 0.3341 | 0.0956 | 0.065 |
| Customer Service Issue | 2885 | -0.0916 | 0.4759 | 0.076 |
| Late Flight | 1650 | -0.1588 | 0.5618 | 0.094 |
| Can't Tell | 1176 | -0.0691 | 0.4473 | 0.186 |
| Cancelled Flight | 829 | -0.2052 | 0.6743 | 0.076 |
| Lost Luggage | 719 | -0.0906 | 0.4631 | 0.074 |
| Bad Flight | 575 | -0.1419 | 0.5357 | 0.078 |
| Flight Booking Problems | 523 | -0.0251 | 0.3977 | 0.08 |
| Flight Attendant Complaints | 475 | -0.1649 | 0.5663 | 0.093 |
| longlines | 177 | -0.1255 | 0.4972 | 0.051 |
| Damaged Luggage | 73 | -0.1715 | 0.5753 | 0.068 |

![category](figures/airline/06_sentiment_by_category.png)

## Limitations

- VADER is a rule-based English lexicon: it misses sarcasm and context, and polite or factual complaints often score neutral.
- @mentions and brand hashtags are removed before scoring, because VADER otherwise reads '@united' as the positive word 'united'.
- Results describe this sample only, not the whole platform or population.
- Engagement fields are limited (see above) and not adjusted for audience size.
