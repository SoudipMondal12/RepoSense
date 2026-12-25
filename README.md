# RepoSense

Paste a public GitHub link to get an overview, file and code dependency graphs, and a chat
that answers questions about the code.

## Run locally

    pip install -r requirements.txt
    # put your keys in .secrets (see .secrets.example)
    streamlit run app.py

## Deploy on Streamlit Community Cloud

1. Push this folder to GitHub. `.secrets` is in `.gitignore`; check it was not uploaded.
2. At https://share.streamlit.io create an app with main file `app.py`.
3. In Advanced settings choose Python 3.12 and paste your keys into Secrets,
   one per line, like `GEMINI_API_KEY="..."`.

## Embeddings

With `HF_TOKEN`, the app tries `Qwen/Qwen3-Embedding-8B`, then `BAAI/bge-m3`, through the
Hugging Face API. These need Hugging Face credits (free accounts get none). If they fail,
it uses `BAAI/bge-small-en-v1.5` on the server. The page shows which one was used.
The token needs the "Inference Providers" permission.

## How it works

1. The repository is downloaded as one zip (`repo.py`).
2. Python is parsed with `ast`; other languages with patterns. This gives file imports,
   calls, inheritance and code chunks.
3. Chunks are embedded and stored in ChromaDB. BM25 runs beside it and the two rankings
   are merged (`rag.py`).
4. LangGraph runs both workflows (`workflow.py`). Chat is `route -> retrieve -> expand ->
   answer`; search questions skip `expand`, debug questions also pull in calling files.
5. Three models write the overview in parallel. Chat uses the model you pick and falls back
   to another one if it fails (`workflow.py`). The page in
   `static/` runs inside Streamlit and talks to it as a custom component.

## Limits

- Up to 500 files, 200 KB per file, 60 MB zipped. Public repositories only.
- Call graphs for languages other than Python are approximate. Go, Rust, C#, PHP and Ruby
  imports are not drawn as file links.
- Free model limits change often. Model names are in `MODELS` in `rag.py`.
- Everyone who uses your site spends your free quota. Add a login or rate limit before
  sharing it widely.
- Answers appear all at once, not word by word.
