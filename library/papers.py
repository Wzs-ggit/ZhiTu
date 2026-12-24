"""Page extraction, zero-shot topic matching and collision-safe filing."""
import os
import re
import shutil
from pathlib import Path

import pymupdf

# Expand common abbreviations, never use the filename or dataset order as a label.
TOPICS = {
    "CV": "computer vision, visual features, image recognition, object detection, segmentation, vision transformer, visual representation",
    "NLP": "natural language processing, language model, language understanding, machine translation, passage retrieval, question answering, sentence embedding",
    "RL": "reinforcement learning, policy optimization, policy gradient, reward, actor-critic, control policy",
    "MULTIMODAL": "multimodal learning, vision-language, image-text, language-image, visual question answering, visual instruction, multimodal model, image caption, natural language supervision",
    "GENAI": "generative model, image generation, generative adversarial, diffusion model, flow matching, image synthesis, variational inference, rectified flow",
    "ROBOTICS": "embodied intelligence, robot learning, robot control, vision-language-action, robotic manipulation, robotic control",
}


def pages(path):
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("加密 PDF 需要先解锁")
        for i, page in enumerate(doc, 1):
            raw = re.sub(r"(?<=[a-z])-\s*\n(?=[a-z])", "", page.get_text())
            text = " ".join(raw.split())
            if text:
                yield i, text


def parse_topics(value):
    topics = [t.strip() for t in re.split("[,，]", value)]
    for t in topics:
        if (not t or t.endswith(".") or re.search(r'[<>:"/\\|?*\x00-\x1f]', t)
                or re.fullmatch(r"(?i)(?:con|prn|aux|nul|com\d|lpt\d)(?:\..*)?", t)):
            raise ValueError(f"无效的主题目录名: {t!r}")
    if len({t.casefold() for t in topics}) != len(topics):
        raise ValueError("主题名重复")
    return topics


def classify(encoder, topics, topic_vectors, extracted):
    opening = " ".join(body for _, body in extracted[:2])[:8000]
    match = re.search(r"\babstract\b\s*[:.—-]?", opening, flags=re.I)
    summary = opening[:min(230, match.start())] + " " + opening[match.end():] if match else opening
    vector = encoder.text([summary], "passage")[0]
    scores = topic_vectors @ vector
    # A small lexical bonus disambiguates domain terms in closely related fields.
    opening = re.sub(r"(?<=image), (?=text)|(?<=vision) (?=language)", "-", summary[:2000].casefold())
    for i, topic in enumerate(topics):
        terms = TOPICS.get(topic.upper(), topic).casefold().split(", ")
        count = sum(term in opening for term in terms)
        scores[i] += min(0.04, 0.012 * count)
    best = int(scores.argmax())
    return topics[best], float(scores[best])


def destination(root, topic, src, reserved):
    folder = root / topic
    if folder.is_symlink() or folder.resolve().parent != root:
        raise ValueError(f"归档目录不在目标根目录中: {folder}")
    dest = folder / src.name
    counter = 1
    while dest != src and (dest.exists() or dest.is_symlink() or dest in reserved):
        dest = folder / f"{src.stem} ({counter}){src.suffix}"
        counter += 1
    reserved.add(dest)
    return dest


def move(src: Path, dest: Path):
    if src == dest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids overwriting even if another process won the name.
    with src.open("rb") as source, dest.open("xb") as target:
        try:
            shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        except BaseException:
            target.close()
            dest.unlink()
            raise
    shutil.copystat(src, dest)
    src.unlink()
