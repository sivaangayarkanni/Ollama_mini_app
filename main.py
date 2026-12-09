"""About-Me RAG chatbot.

A local Retrieval-Augmented Generation (RAG) chatbot that answers questions
about Sivaangayarkanni S using facts stored in about_me.txt. Everything runs
locally through Ollama.

Usage:
    python main.py                 # start chatting
    python main.py --show-context  # also print the retrieved facts each turn
    python main.py --top-k 6       # retrieve 6 facts instead of 4
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys

import ollama

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LANGUAGE_MODEL = "llama3.2:3b"  # if RAM is tight, use "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF" instead
EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_FILE = os.path.join(BASE_DIR, "about_me.txt")
CACHE_FILE = os.path.join(BASE_DIR, "embeddings.json")

TOP_K = 4
EXIT_WORDS = {"exit", "quit", "bye"}

SYSTEM_PROMPT = """You are a friendly assistant that answers questions about Sivaangayarkanni S.
Answer ONLY using the context facts below. Do not use outside knowledge and do not guess.
If the context does not contain the answer, say: "Sorry, I don't know that about Sivaangayarkanni S."
Keep answers short and clear, and refer to her as Sivaangayarkanni S.

Context:
{context}"""


# ---------------------------------------------------------------------------
# Knowledge base + embedding cache
# ---------------------------------------------------------------------------
SECTION_HEADER = re.compile(r"^#\s*=+\s*(.+?)\s*=+\s*$")


def load_entries(path=KNOWLEDGE_FILE):
    """Return [(section, fact), ...] from the knowledge file.

    Blank lines and # comments are skipped. A comment of the form
    "# ===== Section =====" sets the section for the facts that follow.
    """
    if not os.path.exists(path):
        sys.exit(f"Knowledge file not found: {path}\nCreate about_me.txt with one fact per line.")
    entries, section = [], ""
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            header = SECTION_HEADER.match(line)
            if header:
                section = header.group(1).strip()
            elif line and not line.startswith("#"):
                entries.append((section, line))
    return entries


def load_chunks(path=KNOWLEDGE_FILE):
    """Return just the fact lines from the knowledge file."""
    return [fact for _, fact in load_entries(path)]


def embedding_text(section, fact):
    """Text that gets embedded for a fact: prefixed with its section name.

    The section name (e.g. "Projects", "Personal") helps broad questions like
    "Tell me about her projects" retrieve the right facts. Only the plain fact
    is shown to the chat model.
    """
    return f"{section}: {fact}" if section else fact


def _hash_chunks(chunks):
    joined = "\n".join(chunks)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def embed_text(text):
    """Embed one piece of text with the embedding model."""
    response = ollama.embed(model=EMBEDDING_MODEL, input=text)
    return list(response["embeddings"][0])


def build_vector_db(entries, cache_file=CACHE_FILE):
    """Return [(fact, embedding), ...], using a local cache when nothing changed.

    `entries` is a list of (section, fact) pairs. Each fact is embedded together
    with its section name. The cache is rebuilt when about_me.txt changes
    (including section headings) or a different embedding model is configured.
    """
    entries = [("", e) if isinstance(e, str) else tuple(e) for e in entries]
    facts = [fact for _, fact in entries]
    embed_inputs = [embedding_text(section, fact) for section, fact in entries]
    content_hash = _hash_chunks(embed_inputs)

    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cache = json.load(f)
            if (
                cache.get("hash") == content_hash
                and cache.get("embedding_model") == EMBEDDING_MODEL
                and len(cache.get("chunks", [])) == len(facts)
            ):
                print(f"Loaded {len(facts)} facts from cache ({os.path.basename(cache_file)}).")
                return list(zip(cache["chunks"], cache["embeddings"]))
        except (json.JSONDecodeError, KeyError, OSError):
            pass  # corrupt cache -> rebuild

    print(f"Embedding {len(facts)} facts from {os.path.basename(KNOWLEDGE_FILE)} (first run or file changed)...")
    embeddings = []
    for i, text in enumerate(embed_inputs, start=1):
        embeddings.append(embed_text(text))
        print(f"  Embedded {i}/{len(facts)}", end="\r", flush=True)
    print()

    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "embedding_model": EMBEDDING_MODEL,
                    "hash": content_hash,
                    "chunks": facts,
                    "embeddings": embeddings,
                },
                f,
            )
    except OSError as exc:
        print(f"(Could not write cache file: {exc})")

    return list(zip(facts, embeddings))


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
def cosine_similarity(vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


def retrieve(query, vector_db, top_k=TOP_K):
    """Return the top_k (chunk, similarity) pairs most similar to the query."""
    query_embedding = embed_text(query)
    scored = [(chunk, cosine_similarity(query_embedding, emb)) for chunk, emb in vector_db]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------------------
# Prompt building + generation
# ---------------------------------------------------------------------------
def build_messages(query, retrieved):
    """Build the chat messages, injecting retrieved facts into the system prompt."""
    context = "\n".join(f"- {chunk}" for chunk, _ in retrieved) or "- (no facts found)"
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
    messages.append({"role": "user", "content": query})
    return messages


def stream_answer(messages):
    """Stream the model's answer to stdout and return the full text."""
    stream = ollama.chat(model=LANGUAGE_MODEL, messages=messages, stream=True)
    answer = []
    for part in stream:
        text = part["message"]["content"]
        print(text, end="", flush=True)
        answer.append(text)
    print()
    return "".join(answer)


# ---------------------------------------------------------------------------
# Ollama health checks
# ---------------------------------------------------------------------------
def check_ollama_ready():
    """Make sure Ollama is running and both models are pulled."""
    try:
        listed = ollama.list()
    except Exception as exc:  # connection refused etc.
        sys.exit(
            "Could not connect to Ollama.\n"
            "  1. Install Ollama from https://ollama.com/download\n"
            "  2. Start it (open the Ollama app, or run: ollama serve)\n"
            "  3. Run this program again.\n"
            f"(details: {exc})"
        )

    models = listed.get("models", []) if isinstance(listed, dict) else getattr(listed, "models", [])
    names = set()
    for m in models:
        name = m.get("model") or m.get("name") if isinstance(m, dict) else (getattr(m, "model", None) or getattr(m, "name", None))
        if name:
            names.add(name)

    def is_available(model):
        return any(n == model or n == f"{model}:latest" for n in names)

    missing = [m for m in (EMBEDDING_MODEL, LANGUAGE_MODEL) if not is_available(m)]
    if missing:
        cmds = "\n".join(f"  ollama pull {m}" for m in missing)
        sys.exit(f"These Ollama models are not downloaded yet:\n{cmds}\nPull them and run this program again.")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="RAG chatbot that answers questions about Sivaangayarkanni S.")
    parser.add_argument("--show-context", action="store_true",
                        help="print the retrieved facts for each question (or set SHOW_CONTEXT=1)")
    parser.add_argument("--top-k", type=int, default=TOP_K,
                        help=f"number of facts to retrieve per question (default {TOP_K})")
    return parser.parse_args()


def main():
    args = parse_args()
    show_context = args.show_context or os.environ.get("SHOW_CONTEXT", "").strip().lower() in {"1", "true", "yes"}
    top_k = max(1, args.top_k)

    check_ollama_ready()

    entries = load_entries()
    if not entries:
        sys.exit("about_me.txt has no facts. Add one fact per line and try again.")
    vector_db = build_vector_db(entries)

    print("\nHi! Ask me anything about Sivaangayarkanni S. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in EXIT_WORDS:
            break

        try:
            retrieved = retrieve(query, vector_db, top_k=top_k)
            if show_context:
                print("\n[Retrieved facts]")
                for i, (chunk, score) in enumerate(retrieved, start=1):
                    print(f"  {i}. ({score:.3f}) {chunk}")
            messages = build_messages(query, retrieved)
            print("\nBot: ", end="", flush=True)
            stream_answer(messages)
            print()
        except Exception as exc:
            print(f"\nSomething went wrong while answering: {exc}\nIs Ollama still running?\n")

    print("Goodbye!")


if __name__ == "__main__":
    main()
