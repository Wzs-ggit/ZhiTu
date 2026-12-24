"""Check local reference files and their corresponding persisted vectors."""
import re
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import pymupdf
from PIL import Image

from main import DEFAULT_DB, Index

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def verify():
    links = re.findall(r"\[PDF\]\((https://arxiv.org/pdf/[\d.]+)\)",
                       (ROOT / "Experiment2.md").read_text(encoding="utf-8"))
    expected = {url.rsplit("/", 1)[-1] for url in links}
    if len(expected) != 50:
        raise ValueError("实验说明中应有 50 个不同的 arXiv 编号")
    papers = {}
    for path in (DATA / "papers").glob("*.pdf"):
        ids = set(re.findall(r"(?<!\d)\d{4}\.\d{4,5}(?!\d)", path.stem)) & expected
        if not ids:
            continue
        if len(ids) != 1 or not ids.isdisjoint(papers):
            raise ValueError(f"文件名中的论文编号重复或不唯一: {path.name}")
        papers[ids.pop()] = path
    missing = expected - papers.keys()
    if missing:
        raise ValueError("缺少参考论文，请检查文件名中的 arXiv 编号: " + ", ".join(sorted(missing)))
    if not DEFAULT_DB.is_file():
        raise FileNotFoundError("请先建立默认索引")
    index = Index(DEFAULT_DB)
    with closing(index.db):
        if index.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite 完整性检查失败")
        page_count = total = 0
        for path in papers.values():
            with pymupdf.open(path) as doc:
                if not doc.is_pdf or not doc[0].get_text().strip():
                    raise ValueError(path)
                page_count += len(doc)
                total += check_vectors(index, path, "paper", 384, len(doc))
        print(f"PDF: {len(papers)} | pages: {page_count} | vectors: {total}")
        with ZipFile(DATA / "coco128.zip") as archive:
            images = {n for n in archive.namelist() if re.fullmatch(r"coco128/images/train2017/\d+\.jpg", n)}
            if len(images) != 128:
                raise ValueError("COCO128 数量错误")
            for name in images:
                path = DATA / name
                if path.read_bytes() != archive.read(name):
                    raise ValueError(path)
                with Image.open(path) as image:
                    image.load()
                if check_vectors(index, path, "image", 768, None) != 1:
                    raise ValueError(path)
            print(f"COCO128: {len(images)} | vectors: {len(images)}")


def check_vectors(index, path: Path, kind, dim, pages):
    if not index.current(path, kind):
        raise ValueError(f"未索引或文件已变化: {path}")
    records = index.db.execute("SELECT page,length(vector) FROM chunks WHERE path=?", (str(path),)).fetchall()
    if not records or any(size != 4 * dim or (pages and not 1 <= page <= pages)
                          for page, size in records):
        raise ValueError(f"向量或页码异常: {path}")
    return len(records)


if __name__ == "__main__":
    verify()
