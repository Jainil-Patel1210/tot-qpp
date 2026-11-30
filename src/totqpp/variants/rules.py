"""Deterministic, label-free variants for long tip-of-the-tongue queries.

The rules use only query text, so train and dev receive exactly the same treatment.
Keep each variant type even when two rules happen to produce identical text; this
preserves a fixed candidate slate for later selection experiments.
"""

import re
from collections import Counter

TOKEN = re.compile(r"[\w]+(?:['’][\w]+)?", re.UNICODE)
SENTENCE = re.compile(r"(?<=[.!?])\s+")
SPACE = re.compile(r"\s+")

STOP = frozenset("""
a about above after again against all also am an and any are as at be because
been before being below between both but by can could did do does doing down
during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my myself
no nor of on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they
this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves
anyone somebody someone remember recall years ago details fuzzy something
""".split())

# Remove framing language, while retaining all factual clauses and explicit negation.
FILLER = re.compile(
    r"\b(?:i remember|i recall|i think|i believe|i guess|if i recall correctly|"
    r"maybe|perhaps|possibly|probably|something like|kind of|sort of|"
    r"for the life of me|does anyone else remember|does anyone remember|"
    r"it's been bugging me|it has been bugging me)\b",
    re.IGNORECASE,
)


def normalize(text):
    return SPACE.sub(" ", text).strip()


def clean(text):
    """Drop common hedges and conversational framing without removing 'not'."""
    out = FILLER.sub(" ", text)
    out = re.sub(r"\s+([,.!?;:])", r"\1", out)
    return normalize(out)


def keywords(text, limit=48):
    """Choose distinctive content words, then restore their query order."""
    words = TOKEN.findall(clean(text))
    candidates = [(i, word, word.casefold()) for i, word in enumerate(words)
                  if word.casefold() not in STOP and len(word) >= 3]
    frequency = Counter(key for _, _, key in candidates)
    first = {}
    for i, word, key in candidates:
        first.setdefault(key, (i, word))
    ranked = sorted(first, key=lambda key: (
        len(key) + 2 * min(frequency[key], 3) + 2 * any(c.isdigit() for c in key),
        -first[key][0],
    ), reverse=True)[:limit]
    selected = sorted((first[key] for key in ranked))
    return " ".join(word for _, word in selected) or normalize(text)


def salient_sentences(text, limit=3):
    """Choose clue-dense sentences, then restore their original order."""
    sentences = [normalize(s) for s in SENTENCE.split(clean(text)) if normalize(s)]
    if not sentences:
        return normalize(text)
    scored = []
    for i, sentence in enumerate(sentences):
        terms = [w.casefold() for w in TOKEN.findall(sentence)
                 if w.casefold() not in STOP and len(w) >= 3]
        # Distinct terms favor concrete clues; long-winded sentences are capped.
        score = len(set(terms)) / max(8, min(len(TOKEN.findall(sentence)), 40))
        scored.append((score, -i, i))
    chosen = sorted(i for _, _, i in sorted(scored, reverse=True)[:limit])
    return " ".join(sentences[i] for i in chosen)


def variants(query_id, text):
    """Return a fixed, ordered slate of four query variants."""
    original = normalize(text)
    if not original:
        raise ValueError(f"Empty query: {query_id}")
    return [
        {"qid": str(query_id), "variant": "original", "text": original},
        {"qid": str(query_id), "variant": "clean", "text": clean(original)},
        {"qid": str(query_id), "variant": "keywords", "text": keywords(original)},
        {"qid": str(query_id), "variant": "salient_sentences", "text": salient_sentences(original)},
    ]
