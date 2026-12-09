# About-Me RAG Chatbot (Ollama)

A local **RAG (Retrieval-Augmented Generation)** chatbot that answers questions about **Sivaangayarkanni S**.
All the facts live in [`about_me.txt`](about_me.txt), and both AI models run locally through [Ollama](https://ollama.com), so no API key or internet connection is needed after setup.

## How RAG works here

1. **Load**: `main.py` reads `about_me.txt`. Each non-empty line that doesn't start with `#` is one fact ("chunk").
2. **Embed**: each fact is turned into an embedding (a list of numbers that represents its meaning) by the embedding model `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf`. The embeddings are saved to `embeddings.json`, so later runs start instantly. The cache is rebuilt automatically whenever `about_me.txt` changes.
3. **Retrieve**: your question is embedded the same way, and the **top 4** facts with the highest cosine similarity are picked.
4. **Generate**: those facts are put into the system prompt as **context**, with the instruction to answer only from the context and to say it doesn't know otherwise. The language model `llama3.2:3b` then streams the answer.
5. **Repeat**: the chatbot keeps asking for questions until you type `exit` or `quit`.

## Setup on Windows

1. **Install Ollama** from <https://ollama.com/download/windows> and open it (it runs in the system tray).
2. **Pull the two models** (in PowerShell or Command Prompt):
   ```powershell
   ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
   ollama pull llama3.2:3b
   ```
   `llama3.2:3b` is the default chat model. If your RAM is tight, the smaller 1B model also works: run `ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF` and set `LANGUAGE_MODEL` to it at the top of `main.py`.
3. **Get the project and install Python dependencies** (needs Python 3.9+):
   ```powershell
   git clone https://github.com/sivaangayarkanni/Ollama_mini_app.git
   cd Ollama_mini_app
   pip install -r requirements.txt
   ```
4. **Run the chatbot**:
   ```powershell
   python main.py
   ```

### Options

| Option | What it does |
|---|---|
| `python main.py --show-context` | Prints the retrieved facts (with similarity scores) before each answer. Handy for checking what the bot found. |
| `set SHOW_CONTEXT=1` (then `python main.py`) | Same as above, using an environment variable. |
| `python main.py --top-k 6` | Retrieves 6 facts per question instead of the default 4. |

To change the models, edit `LANGUAGE_MODEL` and `EMBEDDING_MODEL` at the top of `main.py`.

## Example questions

```text
You: Who is Sivaangayarkanni S?
You: Where does she study and what is her CGPA?
You: What internships has she done?
You: What is Sentinel-AP?
You: Tell me about Athlete Lens.
You: What are her skills in DevOps and cloud?
You: Which certifications does she have?
You: What hackathons has she won or been a finalist in?
```

## Editing `about_me.txt`

- Write **one self-contained fact per line**, in the **third person**, and include her name, e.g.
  `Sivaangayarkanni S is a B.Tech AI & Data Science student at Sri Eshwar College of Engineering, Coimbatore.`
- For broad questions like "What are her projects?" or "What internships has she done?", a **summary line** that lists everything in that section works best, because the small chat model answers best when one retrieved fact already contains the full list. The file already has summary lines such as `Sivaangayarkanni S's internships: ...`.
- Lines starting with `#` are comments and blank lines are ignored. A comment like `# ===== Projects =====` starts a section: the section name is added in front of each fact when it is embedded (not in the answer), which helps broad questions such as "Tell me about her projects" find the right facts.
- Save the file and run `python main.py` again. The embeddings cache is rebuilt automatically.
- Don't add private details such as phone numbers, emails, addresses or roll numbers, because this repository is public.

### Personal

The `# ===== Personal =====` heading at the bottom of `about_me.txt` holds everyday personal facts. It currently contains:

```text
# ===== Personal =====
# Add more everyday personal facts below, one per line.
Personal: Sivaangayarkanni S is from Madurai, Tamil Nadu, enjoys dance, and her favourite food is pesarattu.
Sivaangayarkanni S's hometown is Madurai, Tamil Nadu.
Sivaangayarkanni S's hobby is dance.
Sivaangayarkanni S's favourite food is pesarattu, the Andhra green moong dal dosa.
```

To add more, write one fact per line under that heading, in the third person and naming her, for example `Sivaangayarkanni S can speak <language>.`

Only add facts that are true. The chatbot answers only from this file.

## Troubleshooting

- **"Could not connect to Ollama"**: start the Ollama app (or run `ollama serve`) and try again.
- **"These Ollama models are not downloaded yet"**: run the `ollama pull` commands it prints.
- **Stale answers after editing facts**: delete `embeddings.json` and run again to force a rebuild.

## Files

| File | Purpose |
|---|---|
| `main.py` | The RAG chatbot |
| `about_me.txt` | Knowledge base: one fact about Sivaangayarkanni S per line |
| `embeddings.json` | Cached embeddings (created on first run, ignored by git) |
| `exp.ipynb` | Notebook version of the same RAG flow, for experimenting |
| `requirements.txt` | Python dependencies |
