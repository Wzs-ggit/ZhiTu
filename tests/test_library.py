"""Offline command integration tests. Model weights are not required."""
import io
import json
import tempfile
import unittest
from contextlib import closing, redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from PIL import Image

from library.papers import parse_topics
from library.store import Index, fingerprint
from main import main


class FakeEncoder:
    def __init__(self, *args):
        pass

    def chunks(self, pages):
        return pages

    def text(self, texts, prefix="query"):
        return np.array([[1, 0] if "image" in s else [0, 1] for s in texts], dtype=np.float32)

    def images(self, images):
        return np.array([[im.getpixel((0, 0))[0] / 255, 0] for im in images], dtype=np.float32)

    def description(self, query):
        return np.array([1, 0], dtype=np.float32)


class Commands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.db = self.root / "test.sqlite"
        mock = patch("library.actions.Encoder", FakeEncoder)
        mock.start()
        self.addCleanup(mock.stop)

    def command(self, *args, code=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            result = main([*map(str, args), "--db", str(self.db), "--json"])
        self.assertEqual(result, code, err.getvalue())
        return json.loads(out.getvalue()) if out.getvalue() else None

    def pdf(self, name, *pages):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with pymupdf.open() as doc:
            for text in pages:
                doc.new_page().insert_text((50, 100), text)
            doc.save(path)
        return path

    def test_incremental_and_stale(self):
        path = self.pdf("sub/测试.PDF", "hello", "image search", "image search")
        self.command("index_papers", self.root)
        self.assertEqual(self.command("index_papers", self.root)[0]["status"], "cached")
        hits = self.command("search_paper", "image")
        self.assertEqual([(r["path"], r["page"]) for r in hits], [(str(path), 2)])
        path.write_bytes(b"changed")
        self.command("search_paper", "image", code=2)
        self.command("index_papers", self.root, code=1)

    def test_add_collision_and_relocation(self):
        path = self.pdf("a.pdf", "image")
        existing = self.pdf("CV/a.pdf", "other")
        original = existing.read_bytes()
        self.command("index_papers", self.root)
        self.command("add_paper", path, "--topics", "CV,NLP")
        self.assertFalse(path.exists())
        self.assertEqual(existing.read_bytes(), original)
        new = self.root / "CV/a (1).pdf"
        self.assertTrue(new.exists())
        self.assertEqual(self.command("search_paper", "image", "--files-only", "-k", 1), [str(new)])

    def test_batch_preview_and_idempotence(self):
        a = self.pdf("one/a.pdf", "image")
        b = self.pdf("two/a.pdf", "image")
        args = ["organize_papers", self.root, "--topics", "CV，NLP"]
        preview = self.command(*args, "--dry-run")
        self.assertTrue(a.exists() and b.exists())
        self.assertEqual(len({r["destination"] for r in preview}), 2)
        self.command("search_paper", "image", code=2)
        self.assertEqual([r["status"] for r in self.command(*args)], ["moved"] * 2)
        self.assertEqual([r["status"] for r in self.command(*args)], ["unchanged"] * 2)

    def test_bad_file_does_not_cancel_batch(self):
        self.pdf("a.pdf", "")
        self.pdf("b.pdf", "language")
        results = self.command("index_papers", self.root, code=1)
        self.assertIn("error", results[0])
        self.assertEqual(results[1]["status"], "indexed")

    def test_images_and_escaped_report(self):
        (self.root / "bad.jpg").write_bytes(b"broken")
        Image.new("RGB", (16, 16), "black").save(self.root / "a.png")
        Image.new("RGB", (16, 16), "red").save(self.root / "b.png")
        self.command("index_images", self.root, code=1)
        page = self.root / "view.html"
        hits = self.command("search_image", "<script>", "--html", page)
        self.assertEqual(Path(hits[0]["path"]).name, "b.png")
        self.assertNotIn("<script>", page.read_text(encoding="utf-8"))
        self.assertIn("data:image/jpeg;base64,", page.read_text(encoding="utf-8"))

    def test_unsafe_topics(self):
        for names in ["CV,../x", "CV,.", "CV,NUL", "CV,cv", "x,,z", "a:b", "a\\b", "a."]:
            with self.assertRaises(ValueError):
                parse_topics(names)

    def test_citation_penalty_and_atomic_reindex(self):
        path = self.pdf("paper.pdf", "abstract", "references")
        index = Index(self.db)
        chunks = [(1, "abstract"), (2, "Smith 2018, Sun 2019, Rao 2020, He 2021")]
        vectors = [[0.98, 0.199], [1.0, 0.0]]
        with closing(index.db):
            index.save(path, "paper", fingerprint(path), chunks, vectors)
            with self.assertRaises(ValueError):
                index.save(path, "paper", fingerprint(path), chunks, vectors[:1])
            hit = index.ranked("paper", np.array([1.0, 0.0]), 1)[0]
            self.assertEqual(hit["page"], 1)
            self.assertEqual(index.db.execute("SELECT count(*) FROM chunks").fetchone()[0], 2)

    def test_explicit_output_and_empty_library(self):
        self.command("search_image", "cat", code=2)
        src = self.pdf("inbox/test.pdf", "language")
        self.command("add_paper", src, "--output", self.root / "out", "--topics", "NLP,CV")
        self.assertTrue((self.root / "out/NLP/test.pdf").is_file())
        self.assertFalse(src.exists())


if __name__ == "__main__":
    unittest.main()
