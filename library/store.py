"""SQLite stores metadata and contiguous float32 vectors; no server required."""
import re
import sqlite3
from pathlib import Path

import numpy as np

# Bump the affected version after changing models or preprocessing.
VERSIONS = {"paper": "e5-small-614241f-window320-v1", "image": "siglip2-75de2d5-224-v1"}


def citation_heavy(text):
    # Long reference lists often contain a query verbatim but say nothing about it.
    years = re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", text)
    initials = re.findall(r"\b[A-Z]\. [A-Z][a-z]+", text)
    return (len(years) >= 4 or len(initials) >= 5 or text.lower().count("arxiv:") >= 2
            or ("arxiv preprint" in text.lower() and text.count(",") >= 5))


def query_terms(query):
    # Keep technical names in mixed-language questions, not English stop words.
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9-]{1,}", query)
    stop = {"what", "where", "which", "about", "with", "using", "does", "from", "that", "this"}
    return {t.lower() for t in tokens if (len(t) >= 4 or t.isupper()) and t.lower() not in stop}


def excerpt(text, query, length=360):
    terms = query_terms(query)
    abstract = re.search(r"\babstract\b\s*[:.—-]?", text, re.I)
    if abstract and len(text) - abstract.end() >= 120:
        text = text[abstract.end():].strip()
    matches = [text.lower().find(t) for t in terms if t in text.lower()]
    if matches:
        start = max(0, min(matches) - 120)
        boundary = text.rfind(". ", start, min(matches))
        if boundary >= 0:
            start = boundary + 2
    else:
        start = 0
    return text[start:start + length].strip()


def fingerprint(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


class Index:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=20)
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS files(
                path TEXT PRIMARY KEY, version TEXT NOT NULL, size INTEGER, modified INTEGER);
            CREATE TABLE IF NOT EXISTS chunks(
                path TEXT REFERENCES files(path) ON DELETE CASCADE ON UPDATE CASCADE,
                page INTEGER, body TEXT, vector BLOB NOT NULL);
            CREATE INDEX IF NOT EXISTS by_path ON chunks(path);
        """)

    def current(self, path, kind):
        row = self.db.execute("SELECT size, modified FROM files WHERE path=? AND version=?",
                              (str(path), VERSIONS[kind])).fetchone()
        return row == fingerprint(path)

    def save(self, path, kind, stamp, chunks, vectors):
        if fingerprint(path) != stamp:
            raise OSError(f"文件在处理期间发生变化: {path}")
        with self.db:
            self.db.execute("DELETE FROM files WHERE path=?", (str(path),))
            self.db.execute("INSERT INTO files VALUES(?,?,?,?)", (str(path), VERSIONS[kind], *stamp))
            self.db.executemany("INSERT INTO chunks VALUES(?,?,?,?)", (
                (str(path), page, body, np.asarray(vec, dtype="<f4").tobytes())
                for (page, body), vec in zip(chunks, vectors, strict=True)))

    def relocate(self, src, dst):
        with self.db:
            self.db.execute("DELETE FROM files WHERE path=?", (str(dst),))
            self.db.execute("UPDATE files SET path=? WHERE path=?", (str(dst), str(src)))

    def valid_paths(self, kind):
        rows = self.db.execute("SELECT path,size,modified FROM files WHERE version=?", (VERSIONS[kind],))
        for name, size, modified in rows:
            try:
                if fingerprint(Path(name)) == (size, modified):
                    yield name
            except OSError:
                continue

    def ranked(self, kind, query, limit, text=""):
        hits = []
        terms = query_terms(text)
        for path in self.valid_paths(kind):
            rows = self.db.execute("SELECT page,body,vector FROM chunks WHERE path=? ORDER BY rowid",
                                   (path,)).fetchall()
            matrix = np.frombuffer(b"".join(r[2] for r in rows), dtype="<f4").reshape(len(rows), -1)
            scores = matrix @ query
            if kind == "paper":
                # The opening chunk usually contains the title and abstract.
                for j, (page, body, _) in enumerate(rows):
                    if page > 1 and citation_heavy(body):
                        scores[j] -= 0.06
                    if terms:
                        normalized = body.lower()
                        scores[j] += 0.015 * sum(t in normalized for t in terms) / len(terms)
                scores = 0.45 * scores + 0.55 * scores[0]
            i = int(scores.argmax())
            page, snippet, _ = rows[i]
            # If this page's abstract contains the term, show that context instead
            # of a continuation window that can start in a footnote or author list.
            if kind == "paper" and page == 1 and terms:
                for number, body, _ in rows:
                    if number != 1:
                        break
                    abstract = re.search(r"\babstract\b", body, re.I)
                    if abstract and any(t in body[abstract.end():].lower() for t in terms):
                        snippet = body
                        break
            hits.append(dict(path=path, score=float(scores[i]), page=page, snippet=snippet))
        return sorted(hits, key=lambda hit: (-hit["score"], hit["path"]))[:limit]
