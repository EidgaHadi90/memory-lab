"""L6, capstone: the designed desk.

One assistant, four memory slots, each doing the job it earned:

  PINS          (L2's principle): verbatim, never rewritten, standing identity/rules
  NOTEBOOK      (L4): curated named facts, overwrite-on-change, tiny, so stuffed whole
  CARD BOX      (L3): reference corpus too big to stuff, top-k by geometry, gated
  SUMMARY+TAIL  (L2): old talk shrunk to a rolling rewrite + recent turns verbatim

Every call, the desk is REBUILT from the slots (L0: nothing persists in the
model, persistence is entirely ours). This file is the whole lab, stitched.
"""

import json

import numpy as np
import ollama

CHAT_MODEL = "llama3.1:8b"
EMBED_MODEL = "nomic-embed-text"
THRESHOLD = 400   # squeeze the tail when a call reads more than this
KEEP_TAIL = 2     # recent messages that stay verbatim through a squeeze
K = 2             # cards fetched per query...
GATE = 0.5        # ...but only if similarity clears this bar (an empty desk
                  # is better than an irrelevant one, L3's degrees of freedom)

# ── slot 1: PINS, copied verbatim into every call, never regenerated ──
PINS = (
    "You are Hadi's assistant. Hadi is a data scientist in Milan. "
    "Answer briefly. When the user states a durable personal fact, save it "
    "with write_note (one note per subject, stable snake_case name; writing "
    "to an existing name OVERWRITES it). Do not save general trivia."
)

# ── slot 3: CARD BOX, the reference shelf (imagine 10,000 of these) ──
CORPUS: list[str] = [
    "Gorgonzola is a pungent, creamy blue cheese from northern Italy.",
    "Parmigiano Reggiano is aged 24-36 months and grated over pasta.",
    "Taleggio is a washed-rind Lombard cheese with a mild, fruity tang.",
    "Burrata is mozzarella filled with cream, best eaten within a day.",
    "Pecorino Romano is a salty sheep's-milk cheese, essential in carbonara.",
    "Scamorza is a smoked southern cheese that melts beautifully.",
    "Robiola is a soft-ripened Piedmont cheese, often from three milks.",
    "Grana Padano is milder and less expensive than Parmigiano.",
    "Mascarpone is the sweet cream cheese used in tiramisu.",
    "Caciocavallo is a gourd-shaped cheese hung in pairs to age.",
]

notebook: dict[str, str] = {}   # slot 2, written only by the librarian
summary: str = ""               # slot 4a, written only by the squeezer
tail: list[dict[str, str]] = [] # slot 4b, verbatim recent turns


def embed(texts: list[str]) -> np.ndarray:
    return np.array(ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"])


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_n = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b_n = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return a_n @ b_n.T


CORPUS_VECTORS = embed(CORPUS)  # indexed once, at store time


def retrieve(question: str, k: int) -> list[str]:
    scores = cosine_similarity(CORPUS_VECTORS, embed([question])).ravel()
    top = np.argsort(scores)[::-1][:k]
    return [CORPUS[i] for i in top if scores[i] > GATE]  # gate: relevance or nothing


def write_note(name: str, content: str) -> str:
    action = "OVERWROTE" if name in notebook else "created"
    notebook[name] = content
    return f"{action} note '{name}'"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_note",
            "description": "Save a durable personal fact about the user. "
            "Stable snake_case name; existing names are OVERWRITTEN.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["name", "content"],
            },
        },
    }
]


def transcript(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def build_desk(cards: list[str]) -> dict[str, str]:
    """Assemble the system message fresh from all slots, the whole lab
    in one function."""
    parts = [PINS]
    if notebook:
        parts.append("Notebook (curated facts, current):\n" + json.dumps(notebook))
    if cards:
        parts.append("Reference cards:\n" + "\n".join(f"- {c}" for c in cards))
    if summary:
        parts.append("Summary of earlier conversation:\n" + summary)
    return {"role": "system", "content": "\n\n".join(parts)}


def squeeze() -> None:
    """Shrink old tail into the rolling summary. The policy can afford to be
    lossy about facts now, the notebook holds them. The summary's only job
    left is the conversational thread."""
    global summary, tail
    old, tail = tail[:-KEEP_TAIL], tail[-KEEP_TAIL:]
    material = (f"Previous summary: {summary}\n" if summary else "") + transcript(old)
    summary = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "user",
                "content": "Summarize in 2 sentences, keeping the conversational "
                "thread and pending topics (durable user facts are stored "
                "elsewhere):\n\n" + material,
            }
        ],
    )["message"]["content"]
    print(f"\n  === SQUEEZE, summary is now: ===\n  {summary}\n")


def turn(user_text: str) -> None:
    print(f"user: {user_text}")
    cards = retrieve(user_text, K)
    if cards:
        print(f"  [box] {len(cards)} card(s) cleared the gate: {cards}")
    messages = [build_desk(cards), *tail, {"role": "user", "content": user_text}]

    while True:  # the tool loop, one last time
        response = ollama.chat(model=CHAT_MODEL, messages=messages, tools=TOOLS)
        message = response["message"]
        messages.append(message)
        if not message.get("tool_calls"):
            break
        for call in message["tool_calls"]:
            args = dict(call["function"]["arguments"])
            result = write_note(name=args["name"], content=args["content"])
            print(f"  [librarian] write_note(name={args['name']!r}) -> {result}")
            messages.append({"role": "tool", "content": result})

    read = response["prompt_eval_count"]
    print(f"  agent: {message['content']}   (read={read})\n")

    # Only clean user/assistant text enters the tail; tool chatter stays out.
    tail.append({"role": "user", "content": user_text})
    tail.append({"role": "assistant", "content": message["content"]})
    if read > THRESHOLD:
        squeeze()


# ── the session ─────────────────────────────────────────────────────
turn("My cat is named Biscotto.")
turn("My wedding anniversary is October 12.")
turn("What's the largest planet? One word.")
turn("Which cheese should I grate over pasta? One word.")
turn("Capital of Japan? One word.")
turn("By the way, we renamed the cat: she's Peperoni now.")
turn("What's 12 times 12? Number only.")
turn("A river in Europe? One word.")

# ── the probe: one question that needs every slot at once ───────────
print("=" * 60)
probe = (
    "Plan dessert for my anniversary dinner: which cheese do I need for "
    "tiramisu, what date is the dinner, and who will steal a bite off my plate?"
)
final_cards = retrieve(probe, K)
print("THE FINAL DESK, assembled:\n")
print(build_desk(final_cards)["content"])
print("\n" + "=" * 60)
turn(probe)
