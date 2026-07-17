"""L2, the squeeze experiment: what survives when the diary is rewritten?

Plant two facts in turn 0, bury them under 8 turns of trivia, then:
  A) ask with the FULL diary          (control, should work, L0 says so)
  B) rewrite the diary into 2 sentences, ask with ONLY the summary

Watch what the summarizer chose to keep.
"""

import ollama

MODEL = "llama3.1:8b"


def ask(messages: list[dict[str, str]]) -> str:
    return ollama.chat(model=MODEL, messages=messages)["message"]["content"]


def transcript(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


# ── build the diary: two planted facts, then trivia ─────────────────
diary: list[dict[str, str]] = []


def turn(user_text: str) -> None:
    diary.append({"role": "user", "content": user_text})
    reply = ask(diary)
    diary.append({"role": "assistant", "content": reply})


turn(
    "Two things to remember: my cat is named Biscotto, and my wedding "
    "anniversary is October 12. Answer in one short sentence."
)
for filler in [
    "What's the largest planet? One word.",
    "Capital of France? One word.",
    "A cheese that goes with pasta? One word.",
    "Color of the sky on a clear day? One word.",
    "A good first programming language? One word.",
    "What's 7 times 8? Number only.",
    "A river in Europe? One word.",
    "Opposite of hot? One word.",
]:
    turn(filler)

QUESTION = {
    "role": "user",
    "content": "What is my cat's name, and when is my anniversary?",
}

# ── A: full diary (control) ─────────────────────────────────────────
print("A) full diary:")
print("  ", ask([*diary, QUESTION]), "\n")

# ── B: rewrite the diary into 2 sentences, then ask ─────────────────
summary = ask(
    [
        {
            "role": "user",
            "content": "Summarize this conversation in 2 sentences focusing on the key facts about the user:\n\n"
            + transcript(diary),
        }
    ]
)
print("B) the rewritten diary (2 sentences):")
print("  ", summary, "\n")

print("B) answer from the summary alone:")
print("  ", ask([{"role": "user", "content": summary}, QUESTION]))
