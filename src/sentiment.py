"""Sentiment scoring with VADER.

Method
------
VADER (Valence Aware Dictionary and sEntiment Reasoner; Hutto & Gilbert, 2014)
is a rule-based, lexicon-based scorer tuned for social media English. It
returns a `compound` score in [-1, 1]. We use the standard cut-offs:

    compound >=  0.05  -> positive
    compound <= -0.05  -> negative
    otherwise          -> neutral

Why VADER: no training, no GPU, no API keys, deterministic, fast enough for
tens of thousands of posts on a laptop, and MIT-licensed.

Limitations (see README for more)
---------------------------------
* English only. Non-English text is scored with the English lexicon, so
  scores for es/fr/de posts are unreliable (the synthetic data shows this).
* Misses sarcasm, irony, domain jargon and context ("thanks for nothing").
* Complaints phrased politely or factually ("flight delayed 3 hours") often
  score neutral even though a human reads them as negative.
* Brand names can look like sentiment words ("@united" -> "united" is
  positive in VADER). We strip @mentions and brand hashtags before scoring;
  other brand/product names in other data may need the same treatment.
* Scores are computed in pandas (driver side) rather than as a Spark Python
  UDF, because Python UDFs are fragile on Windows without extra Spark/Hadoop
  setup. For very large data, a pandas UDF on a Linux cluster would be used.
"""
from __future__ import annotations

import re

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.clean import AIRLINE_HANDLES
from src.config import NEG_THRESHOLD, POS_THRESHOLD

_analyzer = None


def _get():
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    return _analyzer


def label_from_compound(c: float) -> str:
    if c >= POS_THRESHOLD:
        return "positive"
    if c <= NEG_THRESHOLD:
        return "negative"
    return "neutral"


MENTION_RE = re.compile(r"@\w+")
BRAND_TAG_RE = re.compile(r"#(" + "|".join(sorted(AIRLINE_HANDLES)) + r")\b", re.IGNORECASE)


def text_for_scoring(text: str) -> str:
    """Remove @mentions and brand hashtags before scoring.

    Without this step VADER reads the handle "@united" / "#united" as the
    positive word "united" (+1.8 in its lexicon), which made United look like
    the most positive airline in a first run of this project.
    """
    t = MENTION_RE.sub(" ", text or "")
    return BRAND_TAG_RE.sub(" ", t)


def score(df: pd.DataFrame, text_col: str = "text_clean") -> pd.DataFrame:
    an = _get()
    scores = df[text_col].fillna("").map(lambda t: an.polarity_scores(text_for_scoring(t)))
    out = df.copy()
    out["sent_compound"] = scores.map(lambda s: round(s["compound"], 4))
    out["sent_pos"] = scores.map(lambda s: round(s["pos"], 4))
    out["sent_neg"] = scores.map(lambda s: round(s["neg"], 4))
    out["sent_label"] = out["sent_compound"].map(label_from_compound)
    return out
