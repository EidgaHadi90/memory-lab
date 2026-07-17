"""L3, the full RAG loop: retrieve → augment → generate.

Three stitched functions: a box of embedded cards, a retriever that pulls
the k nearest to the question, and a generator that answers from ONLY
those cards. RAG is L0's lesson used deliberately: we write a tiny diary
right before handing it over.

Experiment (a): k=3, single-fact question  → should work, distractors ignored.
Experiment (b): k=1, TWO-fact question    → the box hands over one card;
                what does the model do about the missing half?
"""

import numpy as np
import ollama

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.1:8b"

FACTS: list[str] = [
    "My cat is named Biscotto.",
    "My wedding anniversary is October 12.",
    "My neighbor's dog is named Fluffy.",
    "Cats usually sleep sixteen hours a day.",
    "Parmesan is a cheese that goes well with pasta.",
    "Python is a good first programming language.",
    "The capital of France is Paris.",
    "My favorite color is blue.",
]


def embed(texts: list[str]) -> np.ndarray:
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return np.array(response["embeddings"])


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_normalized = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b_normalized = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return a_normalized @ b_normalized.T


# The box is built ONCE, facts are embedded at store time, never per query.
# (This is RAG's whole economy: cheap lookups against a one-time index.)
FACT_VECTORS = embed(FACTS)


def retrieve(question: str, k: int) -> list[str]:
    """Pull the k cards nearest to the question. Pure geometry, the
    retriever has no idea what the question MEANS, only where it SITS."""
    scores = cosine_similarity(FACT_VECTORS, embed([question])).ravel()
    top_k = np.argsort(scores)[::-1][:k]  # best k indices, best first
    return [FACTS[i] for i in top_k]


def answer(question: str, k: int) -> str:
    """The generate step: the model sees ONLY the retrieved cards, not the
    box, not the ranking, and crucially not what FAILED to be retrieved."""
    cards = retrieve(question, k)
    print(f"  cards on the desk (k={k}):")
    for card in cards:
        print(f"    - {card}")

    prompt = (
        "Known facts:\n"
        + "\n".join(f"- {card}" for card in cards)
        + f"\n\nQuestion: {question}\nAnswer briefly."
    )
    # Single user message: the retrieved cards ARE the entire diary now.
    return ollama.chat(
        model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}]
    )["message"]["content"]


# ── (a) single-fact question, k=3: right card + two distractors ──────
print("(a) k=3, 'What is my cat's name?'")
print("  model:", answer("What is my cat's name?", k=3), "\n")

# ── (b) TWO-fact question, k=1: one needed card can never arrive ─────
print("(b) k=1, 'What is my cat's name, and when is my anniversary?'")
print("  model:", answer("What is my cat's name, and when is my anniversary?", k=1))

print("(c) k=1, 'What is my dog's name?'")
print("  model:", answer("What is my dog's name?", k=1))
