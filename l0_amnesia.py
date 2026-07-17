"""L0, the amnesiac experiment: where does memory live?

Three calls to the same model. The ONLY thing that varies is the
`messages` list we send. Watch what that does to "memory".
"""

import ollama

MODEL = "llama3.1:8b"


def ask(messages: list[dict[str, str]]) -> str:
    return ollama.chat(model=MODEL, messages=messages)["message"]["content"]


# ── call 1: tell it a fact ──────────────────────────────────────────
m1 = {"role": "user", "content": "My cat is named Biscotto. Please remember that."}
r1 = ask([m1])
print("call 1, tell it a fact")
print("  model:", r1, "\n")

# ── call 2: brand-new call, ask for the fact (no history sent) ──────
m2 = {"role": "user", "content": "What is my cat's name?"}
print("call 2, fresh call, same question")
print("  model:", ask([m2]), "\n")

# ── call 3: same question, but replay the transcript ────────────────
print("call 3, same question, transcript replayed")
print("  model:", ask([m1, {"role": "assistant", "content": r1}, m2]))

# ── call 4: same question, but replay the transcript ────────────────
tempered_m1 = {"role": "user", "content": "My cat is named Peperoni. Please remember that."}
print("call 4, same question, transcript replayed")
print("  model:", ask([tempered_m1, {"role": "assistant", "content": r1}, m2]))