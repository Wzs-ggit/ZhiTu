"""Standalone, local-only view of CLI results; no remote scripts or fonts."""
from base64 import b64encode
from collections import Counter
from html import escape
from io import BytesIO
from pathlib import Path

from .encoders import read_image
from .store import excerpt

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f5f4;color:#16302e;
font:16px/1.55 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1152px;margin:auto;padding:34px 44px 42px}
header,section,footer{display:flex;align-items:center;justify-content:space-between;gap:16px}
header{padding-bottom:18px;border-bottom:1px solid #c6d5cf;font-weight:600}
mark{display:inline-block;background:#0a6557;color:white;border-radius:9px;padding:5px 10px;margin-right:10px}
small,footer,code{font:14px/1.6 Consolas,monospace;color:#55726d}
h1{font-size:30px;font-weight:650;letter-spacing:.3px;margin:23px 0 5px}
p{margin:0;color:#536660}section{margin:20px 0 12px}
article{background:white;border:1px solid #dbe3df;border-radius:13px;padding:17px 21px;margin:10px 0;overflow:hidden}
a{color:inherit;text-decoration:none;overflow-wrap:anywhere}a:hover{text-decoration:underline}
b{color:#007362}strong{font-size:18px}article p{margin-top:7px;font:16px/1.5 "Segoe UI","Microsoft YaHei",sans-serif;
display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:18px}
.grid article{padding:0;margin:0}.grid img{width:100%;height:224px;display:block;object-fit:contain;background:#e0e7e4}
footer{padding:13px 15px}.tag{font-size:14px;background:#dcece6;padding:4px 10px;border-radius:6px;white-space:nowrap}
.item{display:flex;gap:17px;align-items:baseline}.item a{flex:1}.muted{color:#687b75;font-size:14px}
"""


def thumbnail(path):
    image = read_image(path)
    image.thumbnail((620, 460))
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=89)
    return "data:image/jpeg;base64," + b64encode(buf.getvalue()).decode()


def render(args, rows):
    photos = args.command == "search_image"
    searching = args.command.startswith("search")
    filing = args.command in ("organize_papers", "add_paper")
    model = "SigLIP 2 · Base / 224" if photos or args.command == "index_images" else "Multilingual E5 · Small"
    title = args.query if searching else ("论文归档预览" if getattr(args, "dry_run", False)
                                        else "论文归档" if filing else "索引结果")
    label = "以文搜图" if photos else "论文检索" if searching else args.command
    summary = " · ".join(f"{escape(k)} {v}" for k, v in Counter(
        r.get("topic", r.get("status", "failed")) for r in rows).items())
    ranking = "余弦相似度" if photos else "综合相关度"
    note = f"{ranking}排序 · 点击打开原文件" if searching else summary
    items = []
    for i, row in enumerate(rows, 1):
        path = Path(row["destination"] if row.get("status") == "moved" else row["path"])
        href, name = escape(path.as_uri()), escape(path.name)
        score = f"{row['score']:.4f}" if "score" in row else ""
        if photos:
            body = f"""<a href="{href}"><img src="{thumbnail(path)}" alt="{name}"></a>
            <footer><b>#{i:02}</b><a href="{href}">{name}</a>{score}</footer>"""
        else:
            tag = row.get("topic") or (f"第 {row['page']} 页" if row.get("page") else row.get("status", "failed"))
            snippet = row.get("snippet", row.get("error", ""))
            if searching:
                snippet = excerpt(snippet, args.query)
            if filing and "destination" in row:
                snippet = f"{row['status']} → {row['topic']}/{Path(row['destination']).name}"
            body = f"""<div class="item"><b>#{i:02}</b><a href="{href}"><strong>{name}</strong></a>
            <b class="tag">{escape(tag)}</b><code>{score}</code></div>"""
            if snippet:
                body += f"<p>{escape(snippet)}</p>"
        items.append(f"<article>{body}</article>")
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>知图 · {escape(title)}</title><style>{STYLE}</style><main>
    <header><div><mark>知图</mark>本地多模态资料库</div><small>{model}</small></header>
    <h1>{escape(title)}</h1><p>{note}</p>
    <section><b>{label}</b><small>{len(rows)} RESULTS</small></section>
    <div class="{'grid' if photos else 'list'}">{''.join(items)}</div></main></html>"""
    args.html.parent.mkdir(exist_ok=True, parents=True)
    args.html.write_text(html, encoding="utf-8")
