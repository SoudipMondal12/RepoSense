"""Embeddings (Hugging Face API, local fallback), ChromaDB, hybrid search and free LLMs."""
import hashlib
import os
import re
import threading
from pathlib import Path

import chromadb
from chromadb.config import Settings
from huggingface_hub import InferenceClient
from openai import OpenAI
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).parent


def load_secrets():
    """KEY=value lines from .secrets; real environment variables win (for hosting)."""
    values = {}
    path = ROOT / ".secrets"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
    for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "GITHUB_TOKEN", "HF_TOKEN", "EMBED_MODEL"):
        if os.environ.get(key):
            values[key] = os.environ[key]
    if values.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = values["HF_TOKEN"]
    return values


SECRETS = load_secrets()

PROVIDERS = {
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1"),
}
# id: (label, provider, max context characters, extra request options)
# Groq's free plan allows few tokens per minute, so its context is kept small.
MODELS = {
    "gemini-3.8-flash": ("Gemini 3.8 Flash: most capable", "gemini", 40000,
                         {"reasoning_effort": "low"}),
    "openai/gpt-oss-120b": ("GPT-OSS 120B: strong reasoning", "groq", 11000,
                            {"reasoning_effort": "low"}),
    "gemini-3.5-flash-lite": ("Gemini 3.5 Flash-Lite: quick", "gemini", 28000, {}),
    "openai/gpt-oss-20b": ("GPT-OSS 20B: fastest", "groq", 11000,
                           {"reasoning_effort": "low"}),
    "qwen/qwen3.8-27b": ("Qwen 3.8 27B: preview", "groq", 11000, {}),
}


def available_models():
    return [m for m, spec in MODELS.items() if SECRETS.get(PROVIDERS[spec[1]][0])]


def stream_llm(preferred, build_messages, max_tokens=2500):
    """Yield (model, text). If a model fails before answering, try the next one."""
    ready = available_models()
    if not ready:
        raise RuntimeError("No model key is set. Add GEMINI_API_KEY or GROQ_API_KEY to .secrets.")
    order = [m for m in preferred if m in ready]
    order += [m for m in ready if m not in order]
    errors = []
    for model in order:
        _, provider, budget, options = MODELS[model]
        key, base = PROVIDERS[provider]
        sent = False
        try:
            client = OpenAI(api_key=SECRETS[key], base_url=base, timeout=60, max_retries=0)
            stream = client.chat.completions.create(
                model=model, messages=build_messages(budget), stream=True,
                max_tokens=max_tokens, **options)
            for part in stream:
                text = part.choices[0].delta.content if part.choices else None
                if text:
                    sent = True
                    yield model, text
            if sent:
                return
            errors.append(f"{model}: empty reply")
        except Exception as exc:
            print(f"[llm] {model} failed: {exc}")
            if sent:
                raise RuntimeError("The answer was cut off. Please ask again.")
            errors.append(f"{model}: {getattr(exc, 'status_code', type(exc).__name__)}")
    raise RuntimeError("Every model failed (" + "; ".join(errors) + "). "
                       "429 means a free limit is used up, so wait a minute.")


# Tried in this order. The API models need HF_TOKEN and Hugging Face credits.
API_MODELS = ["Qwen/Qwen3-Embedding-8B", "BAAI/bge-m3"]
LOCAL_MODEL = "BAAI/bge-small-en-v1.5"  # free, runs on the server's CPU
QUERY_TASK = "Instruct: Given a question about a code repository, find the relevant code\nQuery: "

_embedder, _embed_lock = None, threading.Lock()


def local_embedder():
    global _embedder
    with _embed_lock:
        if _embedder is None:
            from fastembed import TextEmbedding
            _embedder = TextEmbedding(LOCAL_MODEL, cache_dir=str(ROOT / "data" / "models"))
    return _embedder


def api_embed(model, texts):
    provider = "hf-inference" if model.startswith("BAAI/") else "auto"
    client = InferenceClient(provider=provider, api_key=SECRETS["HF_TOKEN"], timeout=90)
    return client.feature_extraction(texts, model=model).tolist()


def embed(model, texts, query=False):
    if model == LOCAL_MODEL:
        e = local_embedder()
        return [v.tolist() for v in (e.query_embed(texts) if query else e.embed(texts))]
    if query and model.startswith("Qwen/"):
        texts = [QUERY_TASK + t for t in texts]
    out = []
    for i in range(0, len(texts), 32):
        out += api_embed(model, texts[i:i + 32])
    return out


def embed_choices():
    wanted = SECRETS.get("EMBED_MODEL")
    if wanted == LOCAL_MODEL or not SECRETS.get("HF_TOKEN"):
        return [LOCAL_MODEL]
    return list(dict.fromkeys(([wanted] if wanted else []) + API_MODELS + [LOCAL_MODEL]))


chroma = chromadb.PersistentClient(str(ROOT / "data" / "chroma"),
                                   settings=Settings(anonymized_telemetry=False))


def tokens(text):
    """Code-aware: getUserName and get_user_name both match 'user'."""
    out = []
    for word in re.findall(r"[A-Za-z_]\w*|\d+", text):
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", word)
        out.append(word.lower())
        if len(parts) > 1:
            out += [p.lower() for p in parts]
    return out


class Index:
    def __init__(self, key, chunks):
        self.chunks = chunks
        self.name = "repo_" + hashlib.sha1(key.encode()).hexdigest()[:24]
        self.docs = [f"{c['file']} {c['symbols']}\n{c['text']}" for c in chunks]
        self.collection = self.model = None

    def build(self):
        words = [tokens(d) for d in self.docs]
        self.words = [set(w) for w in words]
        self.bm25 = BM25Okapi(words)
        for model in embed_choices():
            sign = hashlib.sha1((model + "\0".join(self.docs)).encode()).hexdigest()
            col = chroma.get_or_create_collection(self.name, metadata={"sign": sign},
                                                  embedding_function=None)
            if col.metadata.get("sign") != sign or col.count() != len(self.docs):
                try:
                    vectors = embed(model, self.docs)
                except Exception as exc:
                    print(f"[embed] {model} failed: {exc}")
                    continue
                chroma.delete_collection(self.name)
                col = chroma.create_collection(self.name, embedding_function=None,
                                               metadata={"sign": sign},
                                               configuration={"hnsw": {"space": "cosine"}})
                for i in range(0, len(self.docs), 500):
                    part = vectors[i:i + 500]
                    col.add(ids=[str(n) for n in range(i, i + len(part))], embeddings=part)
            self.model, self.collection = model, col
            return
        raise RuntimeError("No embedding model worked. Check the app logs.")

    def search(self, query, k=12):
        """Hybrid search: merge semantic and BM25 rankings with reciprocal rank fusion."""
        vector = embed(self.model, [query], query=True)[0]
        found = self.collection.query(query_embeddings=[vector],
                                      n_results=min(30, len(self.docs)))
        semantic = [int(i) for i in found["ids"][0]]
        q = set(tokens(query))
        scores = self.bm25.get_scores(list(q))
        keyword = sorted((i for i in range(len(self.docs)) if q & self.words[i]),
                         key=lambda i: -scores[i])[:30]
        fused = {}
        for ranking in (semantic, keyword):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        # Tests and docs repeat the words of the code, so rank them lower unless asked for.
        if not q & {"test", "tests", "readme", "docs", "documentation"}:
            for i in fused:
                path = self.chunks[i]["file"].lower()
                if "test" in path or path.endswith((".md", ".txt", ".rst")):
                    fused[i] *= 0.6
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [self.chunks[i] for i in top]

    def from_files(self, query, files, skip=()):
        """Chunks from the given files that match the query's words, best first."""
        q = set(tokens(query))
        scores = self.bm25.get_scores(list(q))
        found = sorted((i for i, c in enumerate(self.chunks)
                        if c["file"] in files and q & self.words[i] and c not in skip),
                       key=lambda i: -scores[i])
        return [self.chunks[i] for i in found]


def pack(chunks, budget):
    """Fit as many chunks as the chosen model can take."""
    text, used = [], []
    size = 0
    for c in chunks:
        block = f"### {c['file']} (lines {c['start']}-{c['end']})\n{c['text']}\n"
        if size + len(block) > budget:
            continue
        size += len(block)
        text.append(block)
        used.append(c)
    return "\n".join(text), used
