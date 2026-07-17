"""L2, rolling compaction: the diary that rewrites itself.

Plant two facts, chat for 20 turns, and every time the diary grows past
THRESHOLD tokens, squeeze everything except the newest messages into a
2-sentence summary, then keep chatting on top of the rewrite.

The question this script answers: what happens to a fact that must
survive not one squeeze, but a squeeze OF a squeeze OF a squeeze?
"""

import ollama

MODEL = "llama3.1:8b"
THRESHOLD = 250  # squeeze when the model had to read more than this many tokens
KEEP_TAIL = 2    # newest messages kept verbatim through a squeeze (never rewritten)

# Hadi's policy from l2_squeeze, unchanged. Deliberate choice: we TRUST the
# summarizer with the facts (no verbatim pinning) precisely so we can watch
# what repeated trust costs. Pinning is the fix, try it after.
POLICY = (
    "Summarize this conversation in 2 sentences "
    "focusing on the key facts about the user:\n\n"
)


def chat(messages: list[dict[str, str]]) -> tuple[str, int]:
    """One model call. Returns (reply, how many tokens the model had to read)."""
    response = ollama.chat(model=MODEL, messages=messages)
    return response["message"]["content"], response["prompt_eval_count"]


def transcript(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def compact(diary: list[dict[str, str]], keep_tail: int) -> list[dict[str, str]]:
    """Rewrite the diary: all pages except the newest `keep_tail` become ONE
    summary message. This is the same move as agentloop-lab's compact()."""
    head = diary[:-keep_tail]  # the pages about to be rewritten away
    tail = diary[-keep_tail:]  # the pages that survive verbatim

    # If a previous squeeze already happened, its summary sits inside `head`,
    # so this call produces a summary OF a summary. Generation loss lives
    # exactly on this line.
    summary, _ = chat([{"role": "user", "content": POLICY + transcript(head)}])

    # The rewrite re-enters the diary as an ordinary message. From here on,
    # the model cannot tell this page was written by a machine, not lived (L0).
    return [
        {"role": "system", "content": "Summary of the conversation so far: " + summary},
        *tail,
    ]


FILLERS: list[str] = [
    "What's the largest planet? One word.",
    "Capital of France? One word.",
    "A cheese that goes with pasta? One word.",
    "Color of the sky on a clear day? One word.",
    "A good first programming language? One word.",
    "What's 7 times 8? Number only.",
    "A river in Europe? One word.",
    "Opposite of hot? One word.",
    "A fruit that is yellow? One word.",
    "Day after Monday? One word.",
    "Capital of Japan? One word.",
    "What's 12 times 12? Number only.",
    "A metal that rusts? One word.",
    "Fastest land animal? One word.",
    "A primary color? One word.",
    "Season after summer? One word.",
    "H2O is commonly called? One word.",
    "A planet with rings? One word.",
    "Smallest prime number? Number only.",
    "A sea creature with eight arms? One word.",
]

diary: list[dict[str, str]] = []
squeezes = 0

# ── turn 0: plant the two facts that must survive everything below ──
diary.append(
    {
        "role": "user",
        "content": "Two things to remember: my cat is named Biscotto, and my "
        "wedding anniversary is October 12. Answer in one short sentence.",
    }
)
reply, _ = chat(diary)
diary.append({"role": "assistant", "content": reply})

# ── 20 turns of trivia; the diary grows, and squeezes fire on their own ──
for i, filler in enumerate(FILLERS, start=1):
    diary.append({"role": "user", "content": filler})
    reply, read = chat(diary)
    diary.append({"role": "assistant", "content": reply})
    print(f"turn {i:2d}: read={read:4d} tokens  diary={len(diary):2d} msgs")

    if read > THRESHOLD:  # the diary got too heavy → rewrite it and move on
        squeezes += 1
        diary = compact(diary, KEEP_TAIL)
        print(f"\n=== SQUEEZE #{squeezes}, the whole past is now this page: ===")
        print(diary[0]["content"], "\n")

# ── the probe: only the last rewrite's version of the facts exists now ──
QUESTION = {
    "role": "user",
    "content": "What is my cat's name, and when is my anniversary?",
}
answer, read = chat([*diary, QUESTION])
print(f"\nfinal probe (model read {read} tokens, after {squeezes} squeezes):")
print("  ", answer)
