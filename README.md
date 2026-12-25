# RepoSense

**Understand any public GitHub repository in minutes.** Paste a link to get an overview,
interactive dependency graphs and a chat that answers questions with file and line references.

Built with LangGraph, ChromaDB, hybrid search and free-tier LLMs. Runs on Streamlit with a
custom HTML/CSS interface.

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [API keys](#api-keys)
- [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
- [Usage](#usage)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Security and privacy](#security-and-privacy)

## Features

| Feature | What you get |
|---|---|
| Repository overview | Stars, forks, languages, most imported files, and AI notes on purpose, architecture and setup |
| File dependency graph | Which files import which |
| Code graph | Functions, classes and methods, with calls, inheritance and containment |
| Code chat | Search, explain and debug questions, answered with source links |
| Model choice | Gemini and Groq models, with automatic fallback when one fails |
| No keys for visitors | The app owner's keys stay on the server |

## How it works

### Indexing

```mermaid
flowchart LR
    A[GitHub link] --> B[Download zip]
    B --> C[Parse code]
    C --> D[File and code graphs]
    C --> E[Code chunks]
    E --> F[(ChromaDB)]
    E --> G[BM25 index]
```

### Overview graph (LangGraph)

Three models write in parallel.

```mermaid
flowchart LR
    S((start)) --> A[summary] --> E((end))
    S --> B[architecture] --> E
    S --> C[how to run] --> E
```

### Chat graph (LangGraph)

```mermaid
flowchart LR
    S((start)) --> R[route] --> T[retrieve]
    T -->|search| N[answer]
    T -->|explain or debug| X[expand] --> N
    N --> E((end))
```

1. **route** labels the question as search, explain or debug, using keywords.
2. **retrieve** runs semantic search and BM25, then merges them with Reciprocal Rank Fusion.
   Tests and docs rank lower unless the question asks for them.
3. **expand** adds code from connected files. Debug questions also include calling files.
4. **answer** fits the code to the model's size limit and calls the model.

## Tech stack

| Layer | Technology |
|---|---|
| Hosting and server | Streamlit |
| Interface | HTML, CSS, JavaScript, vis-network |
| Orchestration | LangGraph |
| Vector store | ChromaDB |
| Keyword search | BM25 (`rank-bm25`) |
| Embeddings | `Qwen/Qwen3-Embedding-8B`, `BAAI/bge-m3` (Hugging Face API), `BAAI/bge-small-en-v1.5` (local) |
| LLMs | Gemini 3.8 Flash, Gemini 3.5 Flash-Lite, GPT-OSS 120B and 20B, Qwen 3.8 27B |
| Code parsing | Python `ast`, pattern matching for other languages |

### Project structure

```
.
├── app.py              # Streamlit entry point
├── workflow.py         # LangGraph overview and chat graphs
├── rag.py              # Embeddings, hybrid search, LLM calls
├── repo.py             # Download, parsing, dependency graphs
├── static/
│   ├── index.html      # Interface
│   └── style.css
├── requirements.txt
└── .secrets.example    # Template for API keys
```

## Getting started

**Requirements:** Python 3.12 (recommended), Git and an internet connection.

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .secrets.example .secrets       # Windows: copy .secrets.example .secrets
# add your keys to .secrets

streamlit run app.py
```

The app opens at `http://localhost:8501`. If it uses the local embedding model, the first run
downloads it.

## API keys

| Key | Purpose | Required | Where to get it |
|---|---|---|---|
| `GEMINI_API_KEY` | Gemini models | At least one of these two | [Google AI Studio](https://aistudio.google.com) |
| `GROQ_API_KEY` | GPT-OSS and Qwen models | At least one of these two | [Groq Console](https://console.groq.com) |
| `HF_TOKEN` | API embedding models | No | Hugging Face, Settings, Access Tokens |
| `GITHUB_TOKEN` | Higher GitHub request limit | No | GitHub, Settings, Developer settings |

```toml
GEMINI_API_KEY="your-key"
GROQ_API_KEY="your-key"
HF_TOKEN="your-token"
```

The API embedding models need a Hugging Face token with the *Inference Providers* permission
and available credits. Without them the app uses the local model.

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub. Confirm that `.secrets` is not included.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select your repository and branch, and set the main file to `app.py`.
4. Open **Advanced settings**, choose **Python 3.12** and paste your keys into **Secrets**.
5. Click **Deploy**.

To change keys later, open the app's menu, then **Settings**, then **Secrets**.

## Usage

1. Paste a link such as `https://github.com/owner/repository` and click **Analyze**.
2. Read the **Overview**, then explore **File graph** and **Code graph**. Select a node for details.
3. Wait for **Chat is ready**, choose a model and ask a question.

Example questions:

- Where is authentication implemented?
- Explain the main flow.
- Find likely bugs in the data loading code.

## Configuration

| Setting | Location | Default |
|---|---|---|
| Embedding model | `EMBED_MODEL` in secrets | Qwen3 8B, then bge-m3, then bge-small |
| Chat models | `MODELS` in `rag.py` | Five models |
| File limits | `MAX_ZIP`, `MAX_FILE`, `MAX_FILES` in `repo.py` | 60 MB, 200 KB, 500 files |
| Chunk size | `CHUNK` in `repo.py` | 1400 characters |

Set `EMBED_MODEL="BAAI/bge-small-en-v1.5"` to use only the free local model.

## Troubleshooting

| Problem | Solution |
|---|---|
| `No model key is set` | Add a Gemini or Groq key, then restart the app |
| GitHub `401` | The GitHub token is invalid. Replace it or remove it |
| GitHub rate limit reached | Add a valid `GITHUB_TOKEN` or try later |
| Error containing `429` | A free model limit is used up. Wait or choose another model |
| Search model shows `bge-small` | Check the Hugging Face token, permission and credits |
| **Ask** is disabled | Indexing is still running |

## Limitations

- Public repositories only.
- Call graphs for languages other than Python are approximate.
- Go, Rust, C#, PHP and Ruby imports are not shown as file links.
- Question routing uses keywords, so unusual wording can be mislabelled.
- Answers appear all at once rather than word by word.
- Up to five analyzed repositories are kept in memory.

## Security and privacy

- Never commit `.secrets`. It is listed in `.gitignore`.
- Selected code excerpts are sent to the chosen LLM provider, and to Hugging Face when API
  embeddings are used.
- All visitors share the owner's API quota. Add access control before sharing the app widely.
- AI answers can be wrong. Check the linked source lines.

## Author

**Soudip** ([SoudipMondal12](https://github.com/SoudipMondal12))

