"""Generate a clearly labelled SYNTHETIC social media sample.

Nothing here is a real post, real user or real brand. The sample exists so the
whole pipeline (including language and platform breakdowns that the real
airline dataset does not have) can run offline.

Important: patterns in this data are *built into the generator* (for example,
negative posts get somewhat more shares, and the "pricing" topic is skewed
negative). Any "finding" on synthetic data only shows that the pipeline
recovers what was put in; it says nothing about the real world.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
N_POSTS = 6000
START = pd.Timestamp("2026-01-01")
DAYS = 181  # Jan - Jun 2026

TOPICS = {
    # topic: (hashtags, probability of positive / neutral / negative)
    "product_launch": (["#NovaPhone", "#launchday", "#tech"], (0.50, 0.30, 0.20)),
    "customer_service": (["#customerservice", "#NovaCare", "#helpdesk"], (0.25, 0.25, 0.50)),
    "pricing": (["#prices", "#subscription", "#deal"], (0.20, 0.30, 0.50)),
    "sustainability": (["#green", "#recycling", "#climate"], (0.45, 0.40, 0.15)),
    "sports_event": (["#CityCup", "#finals", "#gameday"], (0.55, 0.25, 0.20)),
}

PLATFORMS = ["microblog", "forum", "video_comments"]
LANGS = {"en": 0.55, "es": 0.20, "fr": 0.15, "de": 0.10}

PHRASES = {
    "en": {
        "positive": ["Love the new {t}, really great experience!", "Amazing {t} today, so happy :)",
                     "Excellent work on {t}, thank you!", "Best {t} news this week, awesome."],
        "neutral": ["Reading about {t} this morning.", "Anyone know the schedule for {t}?",
                    "Here is an update on {t}.", "{t} details were posted today."],
        "negative": ["Terrible {t}, very disappointed.", "Worst {t} ever, I hate this.",
                     "Awful {t} again, so frustrating!", "{t} is a mess, really bad."],
    },
    "es": {
        "positive": ["Me encanta {t}, excelente experiencia!", "Genial {t} hoy, muy feliz",
                     "Gracias por {t}, increible."],
        "neutral": ["Leyendo sobre {t} esta manana.", "Alguien sabe el horario de {t}?",
                    "Actualizacion sobre {t}."],
        "negative": ["{t} terrible, muy decepcionado.", "Odio {t}, horrible.",
                     "Pesimo {t} otra vez, que frustracion."],
    },
    "fr": {
        "positive": ["J'adore {t}, excellente experience !", "Super {t} aujourd'hui, tres content",
                     "Merci pour {t}, genial."],
        "neutral": ["Je lis des infos sur {t}.", "Quelqu'un connait l'horaire de {t} ?",
                    "Mise a jour sur {t}."],
        "negative": ["{t} horrible, tres decu.", "Je deteste {t}, nul.",
                     "Encore un {t} affreux, quelle frustration."],
    },
    "de": {
        "positive": ["Ich liebe {t}, tolle Erfahrung!", "Super {t} heute, sehr gluecklich",
                     "Danke fuer {t}, wunderbar."],
        "neutral": ["Ich lese gerade ueber {t}.", "Weiss jemand den Zeitplan fuer {t}?",
                    "Neuigkeiten zu {t}."],
        "negative": ["{t} schrecklich, sehr enttaeuscht.", "Ich hasse {t}, furchtbar.",
                     "Schon wieder {t} katastrophal, so aergerlich."],
    },
}

TOPIC_WORD = {
    "product_launch": "NovaPhone launch",
    "customer_service": "NovaCare customer service",
    "pricing": "pricing",
    "sustainability": "recycling program",
    "sports_event": "CityCup final",
}


def generate(n: int = N_POSTS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    topics = list(TOPICS)
    rows = []
    for i in range(n):
        topic = topics[rng.integers(len(topics))]
        tags, probs = TOPICS[topic]
        day = int(rng.integers(DAYS))
        # Built-in trend: customer_service gets worse in March (a fake "outage").
        p = np.array(probs, dtype=float)
        if topic == "customer_service" and 59 <= day <= 89:
            p = np.array([0.10, 0.20, 0.70])
        p = p / p.sum()
        senti = rng.choice(["positive", "neutral", "negative"], p=p)
        lang = rng.choice(list(LANGS), p=list(LANGS.values()))
        template = rng.choice(PHRASES[lang][senti])
        text = template.format(t=TOPIC_WORD[topic])
        chosen = rng.choice(tags, size=int(rng.integers(1, 3)), replace=False)
        text = text + " " + " ".join(chosen)
        ts = START + pd.Timedelta(days=day, seconds=int(rng.integers(86400)))
        # Built-in engagement pattern: strong sentiment draws more engagement,
        # negative posts are shared more.
        base = {"positive": 12, "neutral": 5, "negative": 10}[senti]
        likes = int(rng.poisson(base))
        shares = int(rng.poisson({"positive": 2, "neutral": 1, "negative": 4}[senti]))
        replies = int(rng.poisson(2 if senti != "neutral" else 1))
        rows.append({
            "synthetic_id": f"SYN-{i:05d}",
            "created_at": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "platform": rng.choice(PLATFORMS),
            "language": lang,
            "topic": topic,
            "text": text,
            "likes": likes,
            "shares": shares,
            "replies": replies,
            "generator_sentiment": senti,
            "is_synthetic": True,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(generate().head())
