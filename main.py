"""Command line interface for the local collection."""
import argparse
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

from library.actions import index_images, process, search
from library.store import Index, excerpt

DEFAULT_DB = Path(__file__).resolve().parent / ".local" / "library.sqlite"


def parser():
    cli = argparse.ArgumentParser(description="知图 · 本地文献与图片检索")
    sub = cli.add_subparsers(dest="command", required=True)
    for name, desc in [
        ("index_papers", "递归索引 PDF"), ("index_images", "递归索引图片"),
        ("add_paper", "分类、移动并索引一篇论文"), ("organize_papers", "批量归档 PDF"),
        ("search_paper", "跨语言检索论文"), ("search_image", "以文搜图"),
    ]:
        cmd = sub.add_parser(name, help=desc, description=desc)
        cmd.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite 索引路径")
        cmd.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        cmd.add_argument("--json", action="store_true", help="输出 JSON")
        cmd.add_argument("--html", type=Path, help="生成本地可视化结果页")
        if name.startswith("search"):
            cmd.add_argument("query")
            cmd.add_argument("-k", "--top-k", type=int, default=5)
            cmd.add_argument("--files-only", action="store_true", help="只输出文件路径")
            cmd.set_defaults(run=search)
        else:
            cmd.add_argument("path")
            cmd.set_defaults(run=index_images if name == "index_images" else process)
            if name in {"organize_papers", "add_paper"}:
                cmd.add_argument("--topics", required=True, help="逗号分隔的主题目录名")
                cmd.add_argument("--output", help="指定归档根目录，默认在原目录下整理")
                cmd.add_argument("--dry-run", action="store_true", help="仅预览，不移动或写入索引记录")
    return cli


def display(args, rows):
    only = getattr(args, "files_only", False)
    if args.json:
        print(json.dumps([r["path"] for r in rows] if only else rows, ensure_ascii=False, indent=2))
    elif only:
        for row in rows:
            print(row["path"])
    elif args.command.startswith("search"):
        for n, r in enumerate(rows, 1):
            print(f"{n}. [{r['score']:.4f}] {r['path']}")
            if r["page"]:
                print(f"   第 {r['page']} 页 | {excerpt(r['snippet'], args.query)}")
    else:
        for r in rows:
            if "topic" in r:
                print(f"{r['status']} [{r['score']:.4f}] {r['path']} -> {r['destination']}")
        counts = Counter(r.get("status", "failed") for r in rows)
        print(f"共 {len(rows)} 个文件 | " + " | ".join(f"{k}: {v}" for k, v in counts.items()))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.html and args.html.suffix.lower() != ".html":
            raise ValueError("--html 需要 .html 后缀")
        index = Index(args.db.expanduser().resolve())
        with closing(index.db):
            rows = args.run(index, args)
        display(args, rows)
        if args.html:
            from library.report import render
            render(args, rows)
        return int(any("error" in r for r in rows))
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
