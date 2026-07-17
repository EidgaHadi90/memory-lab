"""L4, the notebook: memory as an agent behavior, not a pipeline.

Phase 1 (live session): the agent chats and decides BY ITSELF what to save,
via a write_note tool. Mid-session the cat gets renamed, the moment RAG
couldn't handle. Watch whether the librarian overwrites or duplicates.

Phase 2 (fresh session): a reborn amnesiac gets ONLY the notebook, not the
conversation, and is asked the cat's name. Current fact, or stale one?
"""

import json

import ollama

CHAT_MODEL = "llama3.1:8b"

# The entire memory system: named slots. Writing to an existing name
# OVERWRITES it, the upsert that similarity search couldn't express.
notebook: dict[str, str] = {}


def write_note(name: str, content: str) -> str:
    action = "OVERWROTE" if name in notebook else "created"
    notebook[name] = content
    return f"{action} note '{name}'"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_note",
            "description": (
                "Save a durable fact about the user. One note per subject: use a "
                "stable snake_case name like 'cat_name' or 'anniversary'. Writing "
                "to an existing name OVERWRITES that note with the new content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "stable subject key"},
                    "content": {"type": "string", "description": "the fact itself"},
                },
                "required": ["name", "content"],
            },
        },
    }
]

# The librarian's POLICY lives here, same design surface as L2's summarizer
# prompt, now steering a curator instead of a rewriter.
SYSTEM = {
    "role": "system",
    "content": (
        "You are an assistant with a notebook. Whenever the user states a durable "
        "personal fact, save it with write_note. One note per subject, when a "
        "fact changes, overwrite the existing note, never create a second note "
        "for the same subject. Reply in one short sentence."
    ),
}


def live_turn(history: list[dict[str, str]], user_text: str) -> None:
    """One user turn, including the tool loop from tooluse-lab: if the model
    asks for tool calls, run them, feed results back, repeat until it speaks."""
    history.append({"role": "user", "content": user_text})
    print(f"  user: {user_text}")
    while True:
        message = ollama.chat(model=CHAT_MODEL, messages=history, tools=TOOLS)["message"]
        history.append(message)
        if not message.get("tool_calls"):
            print(f"  agent: {message['content']}\n")
            return
        for call in message["tool_calls"]:
            args = call["function"]["arguments"]
            result = write_note(**args)
            print(f"    [tool] write_note{tuple(args.values())} -> {result}")
            # Tool results are ground truth to the model (tooluse-lab).
            history.append({"role": "tool", "content": result})


# ── phase 1: the live session, the librarian at work ───────────────
print("=== PHASE 1: live session ===")
session: list[dict[str, str]] = [SYSTEM]
live_turn(session, "My cat is named Biscotto.")
live_turn(session, "My wedding anniversary is October 12.")
live_turn(session, "What's a good cheese for pasta? One word.")
live_turn(session, "By the way, we renamed the cat: she's Peperoni now.")

print("=== the notebook after phase 1 ===")
print(json.dumps(notebook, indent=2), "\n")

# ── phase 2: a fresh amnesiac, armed with ONLY the notebook ─────────
# No conversation history survives. The notebook is small BECAUSE it was
# curated, so we can afford to hand over all of it (stuffing, tier-two size).
print("=== PHASE 2: fresh session, notebook only ===")
fresh: list[dict[str, str]] = [
    {
        "role": "system",
        "content": "Notes from previous sessions:\n" + json.dumps(notebook, indent=2),
    },
    {"role": "user", "content": "What is my cat's name?"},
]
print("  user: What is my cat's name?")
print("  agent:", ollama.chat(model=CHAT_MODEL, messages=fresh)["message"]["content"])
