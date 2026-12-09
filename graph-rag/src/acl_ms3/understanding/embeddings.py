"""Embedding classifier: nearest intent by cosine similarity, with a minimum score and a margin.

An intent's score is its single closest example. out_of_scope is never accepted from
similarity: it needs an unsupported-topic cue or a message with no Formula 1 evidence.
"""
import json
import os

import numpy as np

from acl_ms3.config import DATA
from acl_ms3.understanding import rules
from acl_ms3.understanding.intents import (LABELS, OUT_OF_SCOPE_CUES, Decision, is_elliptical,
                                          metadata_request, outside_f1)

SETTINGS_PATH = DATA / "embedding_settings.json"
SETTINGS = json.loads(SETTINGS_PATH.read_text(encoding="utf-8")) if SETTINGS_PATH.exists() else {}
MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# A different model needs its own development calibration. Environment overrides win.
PROFILE = SETTINGS if SETTINGS.get("model") == MODEL else {}
MIN_SCORE = float(os.getenv("EMBEDDING_MIN_SCORE", PROFILE.get("minimum_score", 0.70)))
MIN_MARGIN = float(os.getenv("EMBEDDING_MIN_MARGIN", PROFILE.get("minimum_margin", 0.02)))

_WORDS = {"<driver>": "the driver", "<team>": "the team", "<circuit>": "the circuit",
          "<gp>": "Grand Prix", "<year>": "2000", "<range>": "between 2000 and 2005",
          "<nationality>": "British", "<country>": "Italy"}


def to_words(masked: str) -> str:
    """Names become generic words, so similarity reflects the question, not who it is about."""
    for placeholder, word in _WORDS.items():
        masked = masked.replace(placeholder, word)
    return " ".join(masked.casefold().replace("'s", "").replace("?", "").split())


class EmbeddingClassifier:
    def __init__(self, encode=None):
        """encode: function(list[str]) -> 2-D array. Defaults to a local fastembed model."""
        if encode is None:
            from fastembed import TextEmbedding

            model = TextEmbedding(MODEL, cache_dir=os.getenv(
                "FASTEMBED_CACHE_PATH", str(DATA.parent / ".cache" / "fastembed")))
            encode = lambda texts: np.array(list(model.embed(texts)))
        self._encode = encode
        examples = json.loads((DATA / "intent_examples.json").read_text(encoding="utf-8"))["examples"]
        if set(examples) != set(LABELS):
            raise ValueError("Embedding examples must use the current shared intent labels")
        self._labels = [label for label, texts in examples.items() for _ in texts]
        self._matrix = self._unit([to_words(t) for texts in examples.values() for t in texts])

    def _unit(self, texts):
        vectors = np.asarray(self._encode(texts), dtype=float)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def scores(self, masked: str) -> list[tuple[str, float]]:
        similarity = self._matrix @ self._unit([to_words(masked)])[0]
        best = {}
        for label, score in zip(self._labels, similarity):
            best[label] = max(best.get(label, -1.0), float(score))
        return sorted(best.items(), key=lambda item: -item[1])

    def classify(self, extraction, cached_intent: str | None = None) -> Decision:
        t = extraction.masked

        def decide(intent, status, reason, scores=()):
            return Decision(intent, status, "embedding", reason,
                            [{"intent": i, "score": round(s, 4)} for i, s in scores[:3]])

        if metadata_request(extraction):
            return decide("out_of_scope", "gate", "metadata browsing is not supported")
        if OUT_OF_SCOPE_CUES.search(t):
            return decide("out_of_scope", "gate", "unsupported-topic cue")
        # A follow-up that names no new intent keeps the cached one; similarity on
        # "and in 2020" would be noise. "Names an intent" is judged by the rules.
        if cached_intent in LABELS and is_elliptical(t) and not rules.match(t):
            return decide(cached_intent, "follow_up", "no new intent: keeping the cached one")
        if outside_f1(extraction) and not is_elliptical(t):
            return decide("out_of_scope", "gate", "no Formula 1 entity or wording")
        ranked = self.scores(t)
        (best, score), (_, second) = ranked[0], ranked[1]
        if score < MIN_SCORE:
            return decide(None, "unsure", f"best score {score:.3f} below minimum {MIN_SCORE}", ranked)
        if score - second < MIN_MARGIN:
            return decide(None, "unsure", f"margin {score - second:.3f} below {MIN_MARGIN}", ranked)
        if best == "out_of_scope":
            return decide(None, "unsure", "similarity alone cannot mark out of scope", ranked)
        return decide(best, "classified", "nearest example", ranked)
