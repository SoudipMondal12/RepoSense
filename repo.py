"""Download a GitHub repository and turn it into files, chunks and dependency graphs."""
import ast
import io
import posixpath
import re
import zipfile
from collections import Counter

import requests

LANGUAGES = {
    "py": "Python", "js": "JavaScript", "jsx": "JavaScript", "mjs": "JavaScript",
    "ts": "TypeScript", "tsx": "TypeScript", "java": "Java", "c": "C", "h": "C",
    "cpp": "C++", "hpp": "C++", "cs": "C#", "go": "Go", "rs": "Rust", "php": "PHP",
    "rb": "Ruby", "swift": "Swift", "kt": "Kotlin", "scala": "Scala", "sql": "SQL",
    "sh": "Shell", "r": "R", "dart": "Dart", "html": "HTML", "css": "CSS", "scss": "CSS",
    "vue": "Vue", "ipynb": "Notebook", "md": "Docs", "txt": "Docs", "rst": "Docs",
    "json": "Config", "yaml": "Config", "yml": "Config", "toml": "Config",
}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "env", "dist",
             "build", "target", "vendor", "coverage", ".idea", ".vscode"}
SKIP_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock"}
MAX_ZIP, MAX_FILE, MAX_FILES, CHUNK = 60_000_000, 200_000, 500, 1400


class RepoError(Exception):
    pass


def parse_url(url):
    m = re.match(r"^(?:https?://)?(?:www\.)?github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?"
                 r"(?:/tree/([^/?#]+)[^?#]*?)?/?(?:[?#].*)?$", url.strip())
    if not m:
        raise RepoError("Paste a link like https://github.com/owner/repository")
    return m.groups()  # owner, name, branch or None


def _get(url, token, **kw):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "RepoSense"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        r = requests.get(url, headers=headers, timeout=60, **kw)
        if r.status_code == 401 and token:  # bad token: public repos work without one
            print("[github] GITHUB_TOKEN was rejected (401); continuing without it.")
            del headers["Authorization"]
            r = requests.get(url, headers=headers, timeout=60, **kw)
    except requests.RequestException:
        raise RepoError("Could not reach GitHub. Check the server's connection.")
    if r.status_code == 404:
        raise RepoError("Repository or branch not found. Only public repositories work.")
    if r.status_code in (403, 429):
        raise RepoError("GitHub rate limit reached. Try later, or add GITHUB_TOKEN to .secrets.")
    if not r.ok:
        raise RepoError(f"GitHub returned HTTP {r.status_code}.")
    return r


def download(url, token=""):
    """Metadata plus every text file, using one zip download instead of one call per file."""
    owner, name, branch = parse_url(url)
    api = f"https://api.github.com/repos/{owner}/{name}"
    info = _get(api, token).json()
    if info.get("private"):
        raise RepoError("This repository is private. Only public repositories are analyzed.")
    branch = branch or info["default_branch"]
    buf = io.BytesIO()
    with _get(f"{api}/zipball/{branch}", token, stream=True) as r:
        for part in r.iter_content(1 << 16):
            buf.write(part)
            if buf.tell() > MAX_ZIP:
                raise RepoError("Repository is too large (over 60 MB zipped).")
    files, total = read_zip(buf)
    meta = {
        "name": info["full_name"], "url": info["html_url"], "branch": branch,
        "description": info.get("description") or "", "stars": info["stargazers_count"],
        "forks": info["forks_count"], "issues": info["open_issues_count"],
        "license": (info.get("license") or {}).get("spdx_id") or "None",
        "updated": (info.get("pushed_at") or "")[:10], "skipped": total - len(files),
    }
    return meta, files


def read_zip(buf):
    """Read text files from a zip in memory (nothing is extracted to disk)."""
    files, total = {}, 0
    with zipfile.ZipFile(buf) as z:
        entries = [i for i in z.infolist() if not i.is_dir()]
        # Code first, so docs and config are what get dropped when a repo is huge.
        entries.sort(key=lambda i: (ext(i.filename) in ("md", "txt", "json", "yaml", "yml"),
                                    i.filename.count("/"), i.filename))
        for i in entries:
            total += 1
            path = i.filename.split("/", 1)[-1]  # drop GitHub's "owner-repo-sha/" folder
            parts = path.split("/")
            if (len(files) >= MAX_FILES or i.file_size > MAX_FILE or parts[-1] in SKIP_FILES
                    or SKIP_DIRS & set(parts[:-1]) or ext(path) not in LANGUAGES):
                continue
            data = z.read(i)
            if b"\0" not in data:
                files[path] = data.decode("utf-8", "replace")
    if not files:
        raise RepoError("No readable source files found in this repository.")
    return files, total


def ext(path):
    return path.rsplit(".", 1)[-1].lower() if "." in path else ""


# ---------- symbols ----------

DECL = re.compile(
    r"^[ \t]*(?:export\s+)?(?:default\s+)?(?:public\s+|private\s+|protected\s+|static\s+|"
    r"abstract\s+|final\s+|async\s+|pub\s+)*"
    r"(?:(class|interface|struct|enum|trait)\s+(\w+)"
    r"|(?:function\*?|func|fn|def|fun)\s+(?:\([^)]*\)\s*)?(\w+)"
    r"|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>)", re.M)


def _python(path, text):
    tree = ast.parse(text)
    symbols, imports = [], []

    def calls(node):
        out = set()
        for c in ast.walk(node):
            if isinstance(c, ast.Call):
                f = c.func
                if isinstance(f, ast.Name):
                    out.add(f.id)
                elif isinstance(f, ast.Attribute):
                    own = isinstance(f.value, ast.Name) and f.value.id in ("self", "cls")
                    out.add(("self." if own else "") + f.attr)
        return out

    def visit(node, parent=None, in_class=False):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                is_class = isinstance(child, ast.ClassDef)
                full = f"{parent}.{child.name}" if parent else child.name
                symbols.append({
                    "name": full, "file": path, "parent": parent,
                    "kind": "class" if is_class else "method" if in_class else "function",
                    "start": min([child.lineno] + [d.lineno for d in child.decorator_list]),
                    "end": child.end_lineno,
                    "calls": set() if is_class else calls(child),
                    "bases": [b.id if isinstance(b, ast.Name) else getattr(b, "attr", "")
                              for b in getattr(child, "bases", [])],
                })
                visit(child, full, is_class)
            else:
                visit(child, parent, in_class)

    visit(tree)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imports += [(0, a.name, "") for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            imports += [(n.level, n.module or "", a.name) for a in n.names]
    return symbols, imports


def _generic(path, text):
    """Regex symbols for non-Python code. Approximate by design."""
    symbols = []
    found = list(DECL.finditer(text))
    for i, m in enumerate(found):
        stop = found[i + 1].start() if i + 1 < len(found) else len(text)
        name = m.group(2) or m.group(3) or m.group(4)
        symbols.append({
            "name": name, "file": path, "parent": None,
            "kind": "class" if m.group(1) else "function",
            "start": text.count("\n", 0, m.start()) + 1,
            "end": text.count("\n", 0, stop) + 1,
            "calls": set(re.findall(r"\b(\w+)\s*\(", text[m.end():stop])) - {name},
            "bases": re.findall(r"^[^\n{]*?\bextends\s+(\w+)", text[m.end():stop]),
        })
    return symbols


# ---------- file dependencies ----------

def _python_targets(path, imports, files):
    here = posixpath.dirname(path).split("/") if "/" in path else []
    ancestors = ["/".join(here[:i]) for i in range(len(here), -1, -1)] + ["src", "lib"]

    def find(bases, dotted):
        for base in bases:
            stem = posixpath.join(base, *dotted.split(".")) if dotted else base
            for c in (stem + ".py", posixpath.join(stem, "__init__.py")):
                if c in files:
                    return c

    for level, module, name in imports:
        if level:
            bases = ["/".join(here[:max(len(here) - level + 1, 0)])]
        else:
            bases = ancestors
        full = ".".join(x for x in (module, name) if x and x != "*")
        hit = find(bases, full) or (name and find(bases, module))
        if hit:
            yield hit


def _other_targets(path, text, files):
    kind, here = ext(path), posixpath.dirname(path)
    if kind in ("js", "jsx", "ts", "tsx", "mjs", "vue"):
        specs = re.findall(r"""(?:from\s+|require\(\s*|import\(\s*|^\s*import\s+)['"]([^'"]+)['"]""",
                           text, re.M)
        specs = [s for s in specs if s.startswith((".", "@/"))]
    elif kind in ("c", "h", "cpp", "hpp"):
        specs = re.findall(r'^\s*#include\s+"([^"]+)"', text, re.M)
    elif kind == "html":
        specs = re.findall(r"""<(?:script|link)\b[^>]*?(?:src|href)=['"]([^'"?#]+)""", text)
    elif kind in ("css", "scss"):
        specs = re.findall(r"""@import\s+(?:url\()?['"]([^'"]+)""", text)
    elif kind in ("java", "kt", "scala"):
        specs = [s.replace(".", "/") + "." + kind
                 for s in re.findall(r"^\s*import\s+(?:static\s+)?([\w.]+)", text, re.M)]
    else:
        return
    for s in specs:
        if s.startswith("@/"):
            s, base = s[2:], "src"
        else:
            base = here
        stem = posixpath.normpath(posixpath.join(base, s.lstrip("/")))
        tries = [stem] + [stem + e for e in (".js", ".jsx", ".ts", ".tsx", ".vue", ".scss")]
        tries += [stem + "/index" + e for e in (".js", ".jsx", ".ts", ".tsx")]
        hit = next((t for t in tries if t in files), None)
        if not hit and kind in ("java", "kt", "scala", "c", "h", "cpp", "hpp"):
            same = [f for f in files if f == s or f.endswith("/" + s)]
            hit = same[0] if len(same) == 1 else None
        if hit:
            yield hit


# ---------- analysis ----------

def chunk_file(path, text, symbols):
    """Cover every line once, preferring to cut where a function or class starts."""
    lines = text.splitlines(keepends=True)
    cuts = sorted({1, len(lines) + 1} | {s["start"] for s in symbols if s["start"] <= len(lines)})
    spans, start, size = [], 1, 0
    for a, b in zip(cuts, cuts[1:]):
        length = sum(map(len, lines[a - 1:b - 1]))
        if size and size + length > CHUNK:
            spans.append((start, a - 1))
            start, size = a, 0
        if length <= CHUNK:
            size += length
            continue
        for n in range(a, b):  # one long block: split it by lines
            if size and size + len(lines[n - 1]) > CHUNK:
                spans.append((start, n - 1))
                start, size = n, 0
            size += len(lines[n - 1])
    if size:
        spans.append((start, len(lines)))
    for a, b in spans:
        body = "".join(lines[a - 1:b])[:CHUNK * 2]
        if body.strip():
            names = [s["name"] for s in symbols if s["start"] <= b and s["end"] >= a]
            yield {"file": path, "start": a, "end": b, "text": body,
                   "symbols": ", ".join(names[:8])}


def analyze(files):
    symbols, chunks, links = [], [], {}
    for path, text in files.items():
        found, imports = [], None
        if ext(path) == "py":
            try:
                found, imports = _python(path, text)
            except (SyntaxError, ValueError, RecursionError):
                found = _generic(path, text)
        elif LANGUAGES[ext(path)] not in ("Docs", "Config", "CSS", "HTML", "Notebook", "SQL"):
            found = _generic(path, text)
        targets = (_python_targets(path, imports, files) if imports is not None
                   else _other_targets(path, text, files))
        links[path] = sorted(set(targets) - {path})
        symbols += found
        chunks += chunk_file(path, text, found)

    # A call links only to a symbol in the same file or in an imported file.
    by_file, ids = {}, {}
    for i, s in enumerate(symbols):
        s["id"] = i
        by_file.setdefault(s["file"], {}).setdefault(s["name"].split(".")[-1], []).append(s)
        ids[(s["file"], s["name"])] = i
    edges = set()
    for s in symbols:
        if s["parent"]:
            edges.add((ids[(s["file"], s["parent"])], s["id"], "contains"))
        for kind, names in (("calls", s["calls"]), ("inherits", s["bases"])):
            for name in names:
                own = name.startswith("self.")
                name = name.removeprefix("self.")
                if own:
                    owner = f"{s['parent']}.{name}"
                    found = [ids[(s["file"], owner)]] if (s["file"], owner) in ids else []
                else:
                    pool = by_file.get(s["file"], {}).get(name) or [
                        t for f in links[s["file"]] for t in by_file.get(f, {}).get(name, [])]
                    found = [t["id"] for t in pool if t["kind"] != "method"]
                edges |= {(s["id"], t, kind) for t in found if t != s["id"]}

    languages = Counter()
    for path, text in files.items():
        languages[LANGUAGES[ext(path)]] += text.count("\n") + 1
    used = Counter(t for targets in links.values() for t in targets)
    return {
        "chunks": chunks,
        "links": links,
        "stats": {
            "files": len(files), "lines": sum(languages.values()), "symbols": len(symbols),
            "links": sum(map(len, links.values())), "languages": languages.most_common(8),
            "central": used.most_common(6),
        },
        "graph": {
            "files": [{"id": p, "language": LANGUAGES[ext(p)], "lines": t.count("\n") + 1}
                      for p, t in files.items()],
            "file_edges": [[a, b] for a, targets in links.items() for b in targets],
            "symbols": [{k: s[k] for k in ("id", "name", "file", "kind", "start", "end")}
                        for s in symbols],
            "symbol_edges": sorted(edges),
        },
    }
