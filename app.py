"""RepoSense on Streamlit.  Run:  streamlit run app.py"""
import os
import sys

# Streamlit Cloud's system SQLite can be too old for ChromaDB.
if sys.platform == "linux":
    try:
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except ImportError:
        pass

import hashlib
import threading

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="RepoSense", layout="wide")

# Keys come from the Streamlit Cloud "Secrets" box, or from the local .secrets file.
try:
    os.environ.update({k: v for k, v in st.secrets.items() if isinstance(v, str) and v})
except FileNotFoundError:
    pass

import rag
import repo as repository
from workflow import chat_graph, overview_graph

@st.cache_resource
def store():
    """Analysed repositories, shared by all visitors, plus a lock for indexing."""
    return {}, threading.Lock()


REPOS, BUILD_LOCK = store()


def get_repo(repo_id):
    if repo_id not in REPOS:
        raise ValueError("This repository is no longer loaded. Analyze it again.")
    return REPOS[repo_id]


def analyze(request):
    meta, files = repository.download(request["url"][:300],
                                      rag.SECRETS.get("GITHUB_TOKEN", ""))
    data = repository.analyze(files)
    key = f"{meta['name']}@{meta['branch']}".lower()
    repo_id = hashlib.sha1(key.encode()).hexdigest()[:12]
    old = REPOS.pop(repo_id, None)
    if not old or old["files"] != files:  # new or changed since last time
        old = {"meta": meta, "files": files, "links": data["links"], "stats": data["stats"],
               "index": rag.Index(key, data["chunks"]), "overview": {}}
    REPOS[repo_id] = old
    while len(REPOS) > 5:
        REPOS.pop(next(iter(REPOS)))
    return {"id": repo_id, "meta": meta, "stats": data["stats"], "graph": data["graph"]}


def overview(request):
    return overview_graph.invoke({"repo": get_repo(request["repo"]), "notes": {}})["notes"]


def index(request):
    r = get_repo(request["repo"])
    with BUILD_LOCK:
        if not r["index"].collection:
            r["index"].build()
    return {"model": r["index"].model}


def chat(request):
    history = [{"role": m["role"], "content": m["content"][:900]}
               for m in request["history"][-4:] if m["role"] in ("user", "assistant")]
    result = chat_graph.invoke({
        "repo": get_repo(request["repo"]), "question": request["question"][:2000],
        "history": history, "model": request["model"]})
    return {"model": result["used_model"], "answer": result["answer"],
            "intent": result["intent"], "sources": result["sources"]}


ACTIONS = {
    "models": lambda _: [{"id": m, "label": rag.MODELS[m][0]} for m in rag.available_models()],
    "analyze": analyze, "overview": overview, "index": index, "chat": chat,
}


def handle(request):
    try:
        return {"id": request["id"], "data": ACTIONS[request["action"]](request)}
    except (repository.RepoError, RuntimeError, ValueError) as exc:
        return {"id": request["id"], "error": str(exc)}
    except Exception as exc:
        print(f"[app] {exc!r}")
        return {"id": request["id"], "error": "Something went wrong. Check the app logs."}


# Hide Streamlit's own chrome so the HTML page fills the window.
st.markdown("""<style>
header, footer {display: none !important}
[data-testid="stVerticalBlock"] {gap: 0 !important}
.block-container {padding: 0 !important; max-width: 100% !important}
[data-stale="true"] {opacity: 1 !important}
</style>""", unsafe_allow_html=True)

page = components.declare_component("reposense", path=str(rag.ROOT / "static"))
request = st.session_state.get("ui")  # what the page asked for
if request and st.session_state.get("reply", {}).get("id") != request["id"]:
    st.session_state.reply = handle(request)
page(reply=st.session_state.get("reply"), key="ui", default=None)
