"""Exercise the app against disposable files; do not touch the real collection."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pymupdf

from app import Workspace, thumbnail
from library.store import fingerprint


class LocalAppTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.app = Workspace(self.root / "db.sqlite", "cpu")
        model = Mock()
        model.chunks.side_effect = lambda pages: iter(pages)
        model.text.side_effect = lambda texts, *args: np.ones((len(texts), 2), dtype=np.float32)
        self.app.load = lambda name, device: model
        self.src = self.root / "test.pdf"
        with pymupdf.open() as doc:
            doc.new_page().insert_text((20, 30), "Learning visual features")
            doc.save(self.src)
        self.options = dict(path=str(self.src), single=True, topics="CV")

    def test_confirm_only_once_and_update_catalog(self):
        plan = self.app.run("preview", self.options)
        dest = Path(plan["rows"][0]["destination"])
        self.assertTrue(self.src.exists())
        self.assertFalse(dest.exists())
        self.assertEqual(self.app.run("catalog", {})["items"], [])
        token = {"token": plan["token"]}
        result = self.app.run("confirm", token)
        self.assertFalse(self.src.exists())
        self.assertEqual(result["items"][0]["path"], str(dest))
        self.assertIn("visual", result["items"][0]["snippet"])
        self.assertTrue(thumbnail(dest, "paper", 1, fingerprint(dest)).startswith(b"\x89PNG"))
        with self.assertRaises(ValueError):
            self.app.run("confirm", token)

    def test_changed_source_is_not_moved(self):
        plan = self.app.run("preview", self.options)
        with self.src.open("ab") as output:
            output.write(b"\n")
        with redirect_stderr(io.StringIO()):
            result = self.app.run("confirm", {"token": plan["token"]})
        self.assertIn("error", result["rows"][0])
        self.assertTrue(self.src.exists())

    def test_new_target_collision_invalidates_preview(self):
        plan = self.app.run("preview", self.options)
        dest = Path(plan["rows"][0]["destination"])
        dest.parent.mkdir()
        dest.write_bytes(b"keep")
        with redirect_stderr(io.StringIO()):
            result = self.app.run("confirm", {"token": plan["token"]})
        self.assertIn("error", result["rows"][0])
        self.assertEqual(dest.read_bytes(), b"keep")
        self.assertTrue(self.src.exists())

    def test_new_file_cannot_join_approved_batch(self):
        plan = self.app.run("preview", dict(path=str(self.root), topics="CV"))
        (self.root / "new.pdf").write_bytes(self.src.read_bytes())
        with self.assertRaises(ValueError):
            self.app.run("confirm", {"token": plan["token"]})
        self.assertTrue(self.src.exists())
