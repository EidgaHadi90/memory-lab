"""L3, meaning as geometry: which index cards are 'near' a question?

Embed 8 facts and 1 question into vectors, then rank the facts by
cosine similarity to the question. No generation happens here at all;
this is pure geometry over meaning.
"""

import numpy as np
import ollama

# A model trained ONLY to embed (no chat): text in → one vector out.
EMBED_MODEL = "nomic-embed-text"

FACTS: list[str] = [
    "My cat is named Biscotto.",
    "My wedding anniversary is October 12.",
    "My neighbor's dog is named Fluffy.",       # a NAME, but the wrong animal/person
    "Cats usually sleep sixteen hours a day.",  # about CATS, but not mine, no name
    "Parmesan is a cheese that goes well with pasta.",
    "Python is a good first programming language.",
    "The capital of France is Paris.",
    "My favorite color is blue.",
]

QUESTION = "What is my cat's name?"


def embed(texts: list[str]) -> np.ndarray:
    """Each text becomes one row: a point in meaning-space (768 numbers)."""
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return np.array(response["embeddings"])


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle-based closeness: 1.0 = same direction (same meaning),
    0.0 = unrelated. Length of the texts doesn't matter, only direction."""
    a_normalized = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b_normalized = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return a_normalized @ b_normalized.T


fact_vectors = embed(FACTS)          # 8 points in meaning-space
question_vector = embed([QUESTION])  # 1 more point, same space

# One similarity score per fact: how near is each card to the question?
scores = cosine_similarity(fact_vectors, question_vector).ravel()

print(f"question: {QUESTION}\n")
for rank, i in enumerate(np.argsort(scores)[::-1], start=1):  # best first
    print(f"  {rank}. {scores[i]:.3f}  {FACTS[i]}")
