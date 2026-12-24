import sys
from pathlib import Path

import pymupdf
from PIL.Image import DecompressionBombError as ImageError

from .encoders import Encoder, read_image
from .papers import TOPICS, classify, destination, move, pages, parse_topics
from .store import fingerprint

IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def scan(root, extensions):
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in extensions
                  and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root))


def failure(path, exc):
    print(f"跳过 {path}: {exc}", file=sys.stderr)
    return {"path": str(path), "error": str(exc)}


def process(index, args, *, load=None, approved=None, progress=None, preview=None):
    load = load or Encoder
    root = Path(args.path).expanduser().resolve()
    single = args.command == "add_paper"
    filing = args.command in ("add_paper", "organize_papers")
    if single:
        if not root.is_file() or root.suffix.lower() != ".pdf":
            raise ValueError("请提供一个 PDF 文件")
        paths, root = [root], root.parent
    else:
        paths = scan(root, {".pdf"})
    if filing:
        topics = parse_topics(args.topics)
        target = Path(args.output).expanduser().resolve() if args.output else root
        if single and not args.output and root.name in topics:
            target = root.parent
        reserved = set()
    rows = []
    encoder = None
    if filing and paths:
        encoder = load("e5", args.device)
        labels = [TOPICS.get(t.upper(), t) for t in topics]
        topic_vectors = encoder.text(labels)
    if approved is not None and set(paths) != set(approved):
        raise ValueError("目录内容已变化，请重新预览")
    for n, path in enumerate(paths):
        if progress:
            progress(n, len(paths), path.name)
        try:
            cached = index.current(path, "paper")
            if cached and not filing:
                rows.append(dict(path=str(path), status="cached"))
                continue
            if encoder is None:
                encoder = load("e5", args.device)
            stamp = fingerprint(path)
            extracted = list(pages(path))
            chunks = list(encoder.chunks(extracted))
            if not chunks:
                raise ValueError("没有可提取文本，请先 OCR")
            row = dict(path=str(path), chunks=len(chunks), status="indexed")
            if filing:
                topic, score = classify(encoder, topics, topic_vectors, extracted)
                dest = destination(target, topic, path, reserved)
                if approved is not None and approved[path] != (stamp, dest):
                    raise ValueError("文件或目标已变化，已跳过，请重新预览")
                row.update(topic=topic, score=score, destination=str(dest),
                           status="preview" if args.dry_run else "unchanged" if dest == path else "moved")
                if preview is not None:
                    preview[path] = (stamp, dest)
            if not (filing and args.dry_run):
                if not cached:
                    vectors = encoder.text([s for _, s in chunks], "passage")
                    index.save(path, "paper", stamp, chunks, vectors)
                if filing and path != dest:
                    if fingerprint(path) != stamp:
                        raise OSError("文件已变化，取消归档")
                    move(path, dest)
                    index.relocate(path, dest)
            rows.append(row)
        except (OSError, ValueError, pymupdf.FileDataError) as exc:
            if encoder is None:
                raise
            rows.append(failure(path, exc))
    return rows


def index_images(index, args, *, load=None, progress=None):
    load = load or Encoder
    paths = scan(Path(args.path).expanduser().resolve(), IMAGES)
    encoder = None
    rows = []
    for start in range(0, len(paths), 16):
        if progress:
            progress(start, len(paths), paths[start].name)
        batch = []
        for path in paths[start:start + 16]:
            try:
                if index.current(path, "image"):
                    rows.append(dict(path=str(path), status="cached"))
                else:
                    batch.append((path, fingerprint(path), read_image(path)))
            except (OSError, ValueError, ImageError) as exc:
                rows.append(failure(path, exc))
        if batch:
            encoder = encoder or load("siglip2", args.device)
            vectors = encoder.images([item[2] for item in batch])
            for (path, stamp, _), vector in zip(batch, vectors, strict=True):
                try:
                    index.save(path, "image", stamp, [(None, "")], [vector])
                    rows.append(dict(path=str(path), status="indexed"))
                except OSError as exc:
                    rows.append(failure(path, exc))
    return rows


def search(index, args, *, load=None):
    load = load or Encoder
    kind = args.command.removeprefix("search_")
    if not args.query.strip() or args.top_k < 1:
        raise ValueError("请输入非空查询，且 top-k 应大于 0")
    if not next(index.valid_paths(kind), None):
        raise ValueError(f"没有有效索引，请先运行 index_{kind}s")
    if kind == "paper":
        query = load("e5", args.device).text([args.query])[0]
    else:
        query = load("siglip2", args.device).description(args.query)
    return index.ranked(kind, query, args.top_k, args.query)
