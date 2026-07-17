"""L1, the growing diary: what does memory cost?

One conversation, 12 turns. Per L0, "memory" means re-sending the whole
transcript on every call. Ollama reports prompt_eval_count, how many
input tokens it actually processed. We record it each turn and watch
the bill grow.
"""

from itertools import accumulate

import matplotlib.pyplot as plt
import ollama

MODEL = "llama3.1:8b"

QUESTIONS: list[str] = [
    "Name one planet in the solar system.",
    "What is the capital of Italy?",
    "Name a famous Italian cheese.",
    "What color is the sky on a clear day?",
    "Name one programming language.",
    "What is 7 times 8?",
    "Name a river in Europe.",
    "What animal says 'meow'?",
    "Name one primary color.",
    "What is the opposite of 'hot'?",
    "Name a fruit that is yellow.",
    "What day comes after Monday?",
]


def chat_turn(messages: list[dict[str, str]]) -> tuple[str, int]:
    """Send the full transcript; return (reply text, prompt_eval_count)."""
    resp = ollama.chat(model=MODEL, messages=messages)
    return resp["message"]["content"], resp["prompt_eval_count"]


def run_diary(questions: list[str]) -> list[int]:
    """One growing conversation; returns the per-turn prompt token counts."""
    messages: list[dict[str, str]] = []
    counts: list[int] = []
    for i, q in enumerate(questions):
        messages.append({"role": "user",
                         "content": f"{q} Answer in one short sentence."})
        reply, count = chat_turn(messages)
        messages.append({"role": "assistant", "content": reply})  # diary grows
        counts.append(count)
        print(f"turn {i:2d}: prompt_eval_count={count:5d}  "
              f"diary={len(messages):2d} msgs  reply: {reply[:60]!r}")
    return counts



def plot_counts(counts: list[int]) -> None:
    """Two curves vs turn number: per-turn tokens and their running total."""
    turns = range(len(counts))
    total = list(accumulate(counts))  # numpy alternative: np.cumsum(counts)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(turns, counts, "o-", label="per-turn prompt_eval_count")
    ax.plot(turns, total, "s--", label="cumulative (total input tokens paid)")
    ax.set_xlabel("turn")
    ax.set_ylabel("tokens")
    ax.set_title("The growing diary: per-turn vs cumulative input tokens")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("l1_diary_cost.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    counts = run_diary(QUESTIONS)
    print("\nper-turn:  ", counts)
    print("cumulative:", list(accumulate(counts)))
    plot_counts(counts)