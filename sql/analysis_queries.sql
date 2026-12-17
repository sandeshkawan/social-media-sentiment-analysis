-- Analysis queries for the sentiment pipeline.
--
-- Tables (registered by src/spark_pipeline.py):
--   posts          one row per post (see src/clean.py for the schema) plus
--                  sent_compound, sent_label from src/sentiment.py
--   post_hashtags  (post_id, hashtag) - one row per hashtag per post
--
-- The SQL is written to run unchanged on Spark SQL (primary engine) and on
-- SQLite (fallback when Java/Spark is unavailable). Each query starts with a
-- "-- name: <query_name>" line; results are saved as <query_name>.csv.

-- name: overall_summary
SELECT COUNT(*)                                                         AS posts,
       ROUND(AVG(sent_compound), 4)                                     AS avg_compound,
       ROUND(AVG(CASE WHEN sent_label = 'positive' THEN 1.0 ELSE 0.0 END), 4) AS share_positive,
       ROUND(AVG(CASE WHEN sent_label = 'neutral'  THEN 1.0 ELSE 0.0 END), 4) AS share_neutral,
       ROUND(AVG(CASE WHEN sent_label = 'negative' THEN 1.0 ELSE 0.0 END), 4) AS share_negative,
       MIN(post_date)                                                   AS first_date,
       MAX(post_date)                                                   AS last_date
FROM posts;

-- name: daily_sentiment
-- Q: How does sentiment change over time?
SELECT post_date,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(sent_compound), 4)                                     AS avg_compound,
       ROUND(AVG(CASE WHEN sent_label = 'positive' THEN 1.0 ELSE 0.0 END), 4) AS share_positive,
       ROUND(AVG(CASE WHEN sent_label = 'negative' THEN 1.0 ELSE 0.0 END), 4) AS share_negative
FROM posts
GROUP BY post_date
ORDER BY post_date;

-- name: weekly_sentiment_by_topic
SELECT week_start,
       topic,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(sent_compound), 4)                                     AS avg_compound,
       ROUND(AVG(CASE WHEN sent_label = 'negative' THEN 1.0 ELSE 0.0 END), 4) AS share_negative
FROM posts
GROUP BY week_start, topic
ORDER BY week_start, topic;

-- name: topic_sentiment
-- Q: Which topics have the most positive or negative sentiment?
SELECT topic,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(sent_compound), 4)                                     AS avg_compound,
       ROUND(AVG(CASE WHEN sent_label = 'positive' THEN 1.0 ELSE 0.0 END), 4) AS share_positive,
       ROUND(AVG(CASE WHEN sent_label = 'negative' THEN 1.0 ELSE 0.0 END), 4) AS share_negative,
       ROUND(AVG(engagement), 3)                                        AS avg_engagement
FROM posts
GROUP BY topic
ORDER BY avg_compound DESC;

-- name: hashtag_sentiment
-- Q: Which hashtags have the most positive or negative sentiment?
-- Hashtags used in fewer than 10 posts are excluded to avoid noisy averages.
SELECT h.hashtag,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(p.sent_compound), 4)                                   AS avg_compound,
       ROUND(AVG(CASE WHEN p.sent_label = 'negative' THEN 1.0 ELSE 0.0 END), 4) AS share_negative,
       ROUND(AVG(p.engagement), 3)                                      AS avg_engagement
FROM post_hashtags h
JOIN posts p ON p.post_id = h.post_id
GROUP BY h.hashtag
HAVING COUNT(*) >= 10
ORDER BY avg_compound DESC;

-- name: engagement_by_sentiment
-- Q: How do sentiment and engagement relate?
SELECT sent_label,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(engagement), 3)                                        AS avg_engagement,
       ROUND(AVG(likes), 3)                                             AS avg_likes,
       ROUND(AVG(shares), 3)                                            AS avg_shares,
       ROUND(AVG(replies), 3)                                           AS avg_replies,
       ROUND(AVG(CASE WHEN engagement > 0 THEN 1.0 ELSE 0.0 END), 4)    AS share_with_any_engagement
FROM posts
GROUP BY sent_label
ORDER BY sent_label;

-- name: engagement_by_compound_bucket
SELECT CASE
         WHEN sent_compound <= -0.6 THEN '1: strongly negative (<= -0.6)'
         WHEN sent_compound <= -0.05 THEN '2: negative (-0.6, -0.05]'
         WHEN sent_compound <   0.05 THEN '3: neutral (-0.05, 0.05)'
         WHEN sent_compound <   0.6 THEN '4: positive [0.05, 0.6)'
         ELSE                            '5: strongly positive (>= 0.6)'
       END                                                              AS compound_bucket,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(engagement), 3)                                        AS avg_engagement
FROM posts
GROUP BY 1
ORDER BY 1;

-- name: language_sentiment
-- Q: Are sentiment patterns different across languages?
SELECT language,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(sent_compound), 4)                                     AS avg_compound,
       ROUND(AVG(CASE WHEN sent_label = 'positive' THEN 1.0 ELSE 0.0 END), 4) AS share_positive,
       ROUND(AVG(CASE WHEN sent_label = 'neutral'  THEN 1.0 ELSE 0.0 END), 4) AS share_neutral,
       ROUND(AVG(CASE WHEN sent_label = 'negative' THEN 1.0 ELSE 0.0 END), 4) AS share_negative
FROM posts
GROUP BY language
ORDER BY posts DESC;

-- name: category_sentiment
-- Other available category: complaint reason (airline data) or platform (synthetic data).
SELECT category,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(sent_compound), 4)                                     AS avg_compound,
       ROUND(AVG(CASE WHEN sent_label = 'negative' THEN 1.0 ELSE 0.0 END), 4) AS share_negative,
       ROUND(AVG(engagement), 3)                                        AS avg_engagement
FROM posts
GROUP BY category
ORDER BY posts DESC;

-- name: label_agreement
-- How often does the VADER label agree with the reference label
-- (crowd label for airline data, generator label for synthetic data)?
SELECT human_label,
       sent_label,
       COUNT(*) AS posts
FROM posts
WHERE human_label IS NOT NULL
GROUP BY human_label, sent_label
ORDER BY human_label, sent_label;

-- name: label_agreement_by_language
SELECT language,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(CASE WHEN human_label = sent_label THEN 1.0 ELSE 0.0 END), 4) AS agreement
FROM posts
WHERE human_label IS NOT NULL
GROUP BY language
ORDER BY posts DESC;

-- name: most_negative_topic_days
-- Days where a topic had at least 20 posts, ranked by share of negative posts.
SELECT post_date,
       topic,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(CASE WHEN sent_label = 'negative' THEN 1.0 ELSE 0.0 END), 4) AS share_negative
FROM posts
GROUP BY post_date, topic
HAVING COUNT(*) >= 20
ORDER BY share_negative DESC, posts DESC
LIMIT 15;

-- name: most_negative_topic_weeks
-- Same idea per week (useful when daily volume per topic is small).
SELECT week_start,
       topic,
       COUNT(*)                                                         AS posts,
       ROUND(AVG(sent_compound), 4)                                     AS avg_compound,
       ROUND(AVG(CASE WHEN sent_label = 'negative' THEN 1.0 ELSE 0.0 END), 4) AS share_negative
FROM posts
GROUP BY week_start, topic
HAVING COUNT(*) >= 20
ORDER BY share_negative DESC, posts DESC
LIMIT 15;
