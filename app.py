"""ZhiTu desktop launcher. Serves only the local browser; no cloud services."""
import argparse
import hashlib
import io
import json
import secrets
import shutil
import subprocess
import sys
import threading
import webbrowser
from contextlib import closing
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pymupdf

from library.actions import index_images, process, search
from library.encoders import Encoder, read_image
from library.store import Index, excerpt, fingerprint
from main import DEFAULT_DB

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "ui"
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/style.css": ("style.css", "text/css"), "/ui.js": ("ui.js", "text/javascript"),
          "/landscape.svg": ("landscape.svg", "image/svg+xml")}


def file_id(name):
    return hashlib.sha256(str(name).encode()).hexdigest()[:32]


@lru_cache(maxsize=96)
def thumbnail(path, kind, page, stamp):
    if kind == "paper":
        with pymupdf.open(path) as doc:
            pg = doc[page - 1]
            return pg.get_pixmap(matrix=pymupdf.Matrix(0.52, 0.52)).tobytes("png")
    im = read_image(path)
    im.thumbnail((640, 520))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=87)
    return buf.getvalue()


def select_path(mode):
    # A separate main thread for Tk keeps native dialogs independent of HTTP workers.
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if mode == "file":
            return filedialog.askopenfilename(parent=root, filetypes=[("PDF", "*.pdf")])
        return filedialog.askdirectory(parent=root, mustexist=True)
    finally:
        root.destroy()


class Workspace:
    def __init__(self, db, device):
        self.db = db
        self.device = device
        self.load = lru_cache(maxsize=2)(Encoder)
        self.lock = threading.Lock()
        self.progress = {}
        self.files = {}
        self.plan = None

    def catalog(self, index):
        files, items = {}, []
        for kind in ("image", "paper"):
            for path in index.valid_paths(kind):
                p = Path(path)
                try:
                    size, modified = fingerprint(p)
                except OSError:
                    continue
                key = file_id(p)
                files[key] = (p, kind, (size, modified))
                item = dict(id=key, kind=kind, name=p.name, path=path,
                            size=size, modified=modified // 1_000_000)
                if kind == "paper":
                    first = index.db.execute(
                        "SELECT body FROM chunks WHERE path=? ORDER BY rowid LIMIT 1", (path,)
                    ).fetchone()
                    if first:
                        item["snippet"] = excerpt(first[0], "", 340)
                items.append(item)
        self.files = files
        return {"items": items, "device": self.device,
                "defaults": {"paper": str(ROOT / "data/papers"),
                             "image": str(ROOT / "data/coco128/images/train2017")}}

    def update(self, done, total, name):
        self.progress = dict(done=done, total=total, name=name)

    def run(self, action, data):
        if action == "progress":
            return self.progress
        if action == "pick":
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--pick",
                                     "file" if data.get("file") else "folder"],
                                    capture_output=True, timeout=300)
            if result.returncode:
                raise ValueError("系统选择器不可用，请直接粘贴路径")
            return {"path": json.loads(result.stdout)}
        if not self.lock.acquire(timeout=1):
            raise ValueError("资料库正在处理另一项任务，请稍后重试")
        try:
            self.progress = {}
            index = Index(self.db)
            with closing(index.db):
                return self.dispatch(index, action, data)
        finally:
            self.progress = {}
            self.lock.release()

    def dispatch(self, index, action, data):
        if action == "catalog":
            return self.catalog(index)
        kind = data.get("kind")
        if action == "search" and kind in ("image", "paper"):
            query = data["query"].strip()
            args = SimpleNamespace(command="search_" + kind, device=self.device,
                                   top_k=min(100, int(data.get("limit", 12))), query=query)
            rows = search(index, args, load=self.load)
            for row in rows:
                row.update(id=file_id(row["path"]), name=Path(row["path"]).name, kind=kind,
                           snippet=excerpt(row["snippet"], query, 700))
            return {"items": rows}

        if action == "confirm":
            if not self.plan or self.plan[0] != data.get("token"):
                raise ValueError("归档预览已过期，请重新预览")
            _, args, approved = self.plan
            self.plan = None
            args.dry_run = False
            rows = process(index, args, load=self.load, approved=approved, progress=self.update)
        elif action in ("preview", "index"):
            path = data["path"].strip()
            if not path:
                raise ValueError("请选择文件或目录")
            src = Path(path).expanduser().resolve()
            args = SimpleNamespace(path=str(src), device=self.device)
            if action == "preview":
                self.plan = None
                args.command = "add_paper" if data.get("single") else "organize_papers"
                args.output = data.get("output", "").strip() or None
                args.topics = data["topics"]
                args.dry_run = True
                approved = {}
                rows = process(index, args, load=self.load, progress=self.update, preview=approved)
                token = None
                if rows and len(approved) == len(rows):
                    token = secrets.token_urlsafe(24)
                    self.plan = token, args, approved
                return {"rows": rows, "token": token}
            if kind not in ("image", "paper"):
                raise ValueError("请选择资料类型")
            args.command = "index_" + kind + "s"
            fn = index_images if kind == "image" else process
            rows = fn(index, args, load=self.load, progress=self.update)
        else:
            raise ValueError("未知操作")
        for row in rows:
            if row.get("status") == "moved":
                row.update(old_id=file_id(row["path"]), new_id=file_id(row["destination"]))
        return {**self.catalog(index), "rows": rows}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def allowed(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if (host not in {f"127.0.0.1:{port}", f"localhost:{port}"}
                or (origin and origin != "http://" + host)
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            self.send_error(403)
            return False
        return True

    def headers_for(self, mime, size, status=200, cache=False):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "private, max-age=600" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        if mime.startswith("text/html"):
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; "
                             "base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.headers_for("application/json; charset=utf-8", len(body), status)
        self.wfile.write(body)

    def do_POST(self):
        if not self.allowed():
            return
        if self.headers.get("X-Zhitu") != "local" or not self.path.startswith("/api/"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", -1))
            if not 0 <= size <= 65536:
                raise ValueError("请求长度无效")
            data = json.loads(self.rfile.read(size))
            result = self.server.workspace.run(self.path[5:], data)
        except Exception as exc:
            return self.send_json({"error": str(exc)}, 400)
        self.send_json(result)

    def do_GET(self):
        if not self.allowed():
            return
        url = urlsplit(self.path)
        if url.path in ASSETS:
            name, mime = ASSETS[url.path]
            body = (STATIC / name).read_bytes()
            self.headers_for(mime, len(body))
            return self.wfile.write(body)
        try:
            route, key = url.path.strip("/").split("/")
            path, kind, stamp = self.server.workspace.files[key]
            if not path.is_file() or fingerprint(path) != stamp:
                raise ValueError()
            if route == "thumb":
                page = max(1, int(parse_qs(url.query).get("p", ["1"])[0]))
                # PyMuPDF must not render one page concurrently with another
                # render or PDF extraction on the indexing worker.
                if kind == "paper":
                    with self.server.workspace.lock:
                        body = thumbnail(path, kind, page, stamp)
                else:
                    body = thumbnail(path, kind, page, stamp)
                self.headers_for("image/png" if kind == "paper" else "image/jpeg",
                                 len(body), cache=True)
                return self.wfile.write(body)
            if route == "file":
                import mimetypes
                mime = "application/pdf" if kind == "paper" else mimetypes.guess_type(path.name)[0]
                with path.open("rb") as src:
                    self.headers_for(mime or "application/octet-stream", stamp[0])
                    shutil.copyfileobj(src, self.wfile)
                return
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except (KeyError, ValueError, IndexError, OSError, pymupdf.FileDataError):
            pass
        self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description="知图 · 本地应用")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--pick", choices=("file", "folder"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pick:
        print(json.dumps(select_path(args.pick)))
        return
    try:
        local_server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        parser.error(f"无法监听端口 {args.port}，请检查应用是否已启动，或使用 --port 8766：{exc}")
    with local_server as server:
        server.workspace = Workspace(args.db.expanduser().resolve(), args.device)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"知图已启动：{url}  |  Ctrl+C 退出", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
