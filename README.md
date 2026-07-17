# memory-lab

> Building LLM agent memory from scratch, no frameworks and no API keys, to
> understand what "memory" in an AI agent actually *is*.

A hands-on teardown of how agents remember, built from primitives: a local model
(llama 3.1 8B via [Ollama](https://ollama.com)), numpy for the vector math, and
nothing else. The goal was understanding, not production.

**The one idea:** an LLM remembers nothing between calls. Everything that looks
like memory is your application **re-sending the past** into the context window.
There are only four ways to do that, and every "AI memory" product is some
proportion of them.

## The four moves

| Move | What it does | The catch |
|---|---|---|
| **Stuff** | Resend the whole history every call | Cost grows **quadratically** |
| **Compress** | Summarize the old turns | Summaries silently **drop and invent** facts |
| **Retrieve** | Store facts outside, fetch the nearest (RAG) | "Nearest" isn't always "right" |
| **Curate** | Agent keeps **named notes** it can overwrite | Only as good as its naming discipline |

There is no fifth move. "Context architecture" isn't a new primitive: it's using
all four *on purpose* instead of bolting one on by accident. RAG isn't dying; it's
being demoted from *the answer* to one tool on a well-designed desk.

## The progression

Each script adds one capability to the same running example, and each one ends by
**breaking in an instructive way**.

| File | Layer | What it shows |
|---|---|---|
| [`l0_amnesia.py`](l0_amnesia.py) | The amnesiac | Memory lives in *your code*, not the model, and a forged transcript is believed completely |
| [`l1_budget.py`](l1_budget.py) | The budget | The quadratic cost of resending everything, measured and plotted |
| [`l2_squeeze.py`](l2_squeeze.py), [`l2_rolling.py`](l2_rolling.py) | Compression | Summaries lose facts and hallucinate new ones; survival decays as `pᵏ` across repeated squeezes |
| [`l3_meaning.py`](l3_meaning.py), [`l3_rag.py`](l3_rag.py) | Retrieval | Embeddings, cosine similarity, and the real failure modes of top-k RAG |
| [`l4_notebook.py`](l4_notebook.py) | Curation | An agent that writes and *overwrites* its own named notes |
| [`l6_capstone.py`](l6_capstone.py) | The designed desk | All four moves combined, plus a framework for choosing which to use per fact |

![The quadratic diary tax](l1_diary_cost.png)

*L1: a 12-turn chat whose new content is about 300 tokens makes the model read
about 2,000. The per-turn cost is linear; the cumulative bill is quadratic.*

## Running it

```bash
# needs Ollama, from https://ollama.com
ollama pull llama3.1:8b
ollama pull nomic-embed-text
ollama serve            # in one terminal

uv run l0_amnesia.py    # or any lN_*.py, in another
```

## The decision framework (the capstone's payoff)

For any fact an agent might remember, ask three questions (*does it change? is it
big? do I need it every call?*) and the slot picks itself:

- **Pin verbatim:** small, always-relevant, **invariant** (identity, standing rules).
- **Curate (notebook):** durable facts **with identity that mutate** (need overwrite).
- **Retrieve (card box):** a corpus **too big to stuff**; fetch a relevant subset.
- **Stuff:** the whole corpus **fits comfortably and is stable**.
- **Rolling summary:** carries the **conversational thread**, not the facts.

The capstone's final test asks one question that needs *every* slot at once
(*"which cheese for tiramisu, what date is the anniversary dinner, and who'll steal
a bite off my plate?"*) and answers it from the card box (cheese), the notebook
(date), and an inference across notes (the cat), while the rolling summary has
decayed to noise and **nothing breaks**. That's the whole point: a designed desk is
defense in depth, and the slots cover for each other.

## Why this exists

I'm a data scientist teaching myself LLM agents by building each concept from
scratch rather than importing a framework. Local models make that key-free and
reproducible on a laptop, and make the failure modes impossible to look away from.

Author: Hadi
