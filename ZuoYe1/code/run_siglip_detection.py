"""Noisy-label detection & correction on Experiment1 with SigLIP (zero-shot + prompt ensemble + prototype refinement).

Usage:
    python run_siglip_detection.py
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import SiglipModel, SiglipProcessor

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "siglip-so400m-patch14-384"
DEFAULT_IMAGES = ROOT / "Experiment1_Image" / "Experiment1_Image"
DEFAULT_INFOS = ROOT / "experiment_1_infos.json"
DEFAULT_OUT = ROOT / "outputs"

TEMPLATES = [
    "a photo of a {}.",
    "a photo of the {}.",
    "a blurry photo of a {}.",
    "a close-up photo of a {}.",
    "a photo of a {} in the wild.",
    "a cropped photo of a {}.",
    "a good photo of a {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
    "a photo of a {} on a white background.",
]


def resolve_ascii_model_dir(model_dir: Path) -> Path:
    """SentencePiece fails on Windows when the model path contains non-ASCII chars -> use an ASCII junction."""
    model_dir = Path(model_dir).resolve()
    if str(model_dir).isascii():
        return model_dir
    cache_root = Path.home() / ".cache" / "mm_models"
    cache_root.mkdir(parents=True, exist_ok=True)
    link = cache_root / model_dir.name
    if not link.exists():
        try:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(model_dir)],
                check=True,
                capture_output=True,
            )
        except Exception:
            shutil.copytree(model_dir, link)
    return link


def load_infos(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rows = []
    for r in raw:
        fn = r.get("filename") or r.get("image_name")
        cls = r.get("annotation_cls") or r.get("label")
        rows.append({"filename": fn, "annotated_label": cls})
    return rows


def pseudo_ground_truth(rows):
    """Filename prefix is the ImageNet synset id; majority annotation per prefix is the original class."""
    by_prefix = defaultdict(list)
    for r in rows:
        prefix = r["filename"].split("_")[0]
        by_prefix[prefix].append(r["annotated_label"])
    prefix_to_cls = {p: Counter(cs).most_common(1)[0][0] for p, cs in by_prefix.items()}
    for r in rows:
        prefix = r["filename"].split("_")[0]
        r["pseudo_true_label"] = prefix_to_cls[prefix]
    noisy = {r["filename"] for r in rows if r["annotated_label"] != r["pseudo_true_label"]}
    return noisy


def class_variants(label: str):
    parts = [p.strip().lower() for p in label.split(",") if p.strip()]
    return parts[0], parts


def _to_feature(out):
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


class SiglipExtractor:
    def __init__(self, model_dir: Path, device: str = "cuda", dtype=torch.float16):
        self.device = device
        self.dtype = dtype
        self.model = (
            SiglipModel.from_pretrained(str(model_dir), torch_dtype=dtype, low_cpu_mem_usage=True)
            .eval()
            .to(device)
        )
        self.processor = SiglipProcessor.from_pretrained(str(model_dir))
        self.logit_scale = float(self.model.logit_scale.exp().item()) if hasattr(self.model, "logit_scale") else 100.0
        self.logit_bias = float(self.model.logit_bias.item()) if hasattr(self.model, "logit_bias") else 0.0

    def encode_images(self, paths, batch_size=16):
        feats = []
        for i in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + batch_size]]
            batch = self.processor.image_processor(images=imgs, return_tensors="pt")
            pixel_values = batch["pixel_values"].to(self.device, dtype=self.dtype)
            with torch.inference_mode():
                out = self.model.get_image_features(pixel_values=pixel_values)
                emb = _to_feature(out).float()
            feats.append(emb.cpu().numpy())
        x = np.concatenate(feats, axis=0)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def encode_texts(self, texts, batch_size=64):
        tok = self.processor.tokenizer
        feats = []
        for i in range(0, len(texts), batch_size):
            batch = tok(
                texts[i : i + batch_size],
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )
            input_ids = batch["input_ids"].to(self.device)
            with torch.inference_mode():
                out = self.model.get_text_features(input_ids=input_ids)
                emb = _to_feature(out).float()
            feats.append(emb.cpu().numpy())
        x = np.concatenate(feats, axis=0)
        return x / np.linalg.norm(x, axis=1, keepdims=True)


def build_text_embeddings(extractor, classes, mode):
    """mode: single | template_primary | template_all_synonyms"""
    prompts = []
    class_prompt_idx = []
    for c in classes:
        primary, variants = class_variants(c)
        names = variants if mode == "template_all_synonyms" else [primary]
        tmpls = [TEMPLATES[0]] if mode == "single" else TEMPLATES
        idx = []
        for name in names:
            for t in tmpls:
                idx.append(len(prompts))
                prompts.append(t.format(name))
        class_prompt_idx.append(idx)
    uniq = sorted(set(prompts))
    pos = {p: i for i, p in enumerate(uniq)}
    emb = extractor.encode_texts(uniq)
    class_emb = np.zeros((len(classes), emb.shape[1]), dtype=np.float32)
    for ci, idx in enumerate(class_prompt_idx):
        e = emb[[pos[prompts[i]] for i in idx]].mean(axis=0)
        class_emb[ci] = e / np.linalg.norm(e)
    return class_emb


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def compute_scores(sim, y_idx, scale):
    logits = scale * sim
    probs = softmax(logits, axis=1)
    top1 = sim.argmax(axis=1)
    top2 = np.argsort(sim, axis=1)[:, -2]
    rows = np.arange(len(sim))
    p_annot = probs[rows, y_idx]
    p_top1 = probs[rows, top1]
    margin_cos = sim[rows, top1] - sim[rows, y_idx]
    margin_prob = p_top1 - p_annot
    return {
        "probs": probs,
        "top1": top1,
        "p_annot": p_annot,
        "p_top1": p_top1,
        "margin_cos": margin_cos,
        "margin_prob": margin_prob,
    }


def evaluate(score, top1_all, top1_excl, noisy_set, rows, classes, k=50):
    filenames = [r["filename"] for r in rows]
    truth = [r["pseudo_true_label"] for r in rows]
    pred_all = [classes[int(j)] for j in top1_all]
    pred_corr = [classes[int(j)] for j in top1_excl]
    order = np.argsort(-score)
    topk = order[:k]
    detected = {filenames[i] for i in topk}
    recall = len(detected & noisy_set) / max(len(noisy_set), 1)
    noisy_idx = [i for i, fn in enumerate(filenames) if fn in noisy_set]
    corr_true = np.mean([pred_corr[i] == truth[i] for i in noisy_idx]) if noisy_idx else 0.0
    corr_det = np.mean([pred_corr[i] == truth[i] for i in topk]) if len(topk) else 0.0
    overall = np.mean([pred_all[i] == truth[i] for i in range(len(filenames))])
    return {
        "recall@k": float(recall),
        "precision@k": float(len(detected & noisy_set) / k),
        "correction_acc_noisy": float(corr_true),
        "correction_acc_topk": float(corr_det),
        "overall_acc": float(overall),
    }


def build_prototypes(img_emb, y_idx, margin, conf_frac=0.8):
    n = len(img_emb)
    cut = np.quantile(margin, 1 - conf_frac)
    conf = margin >= cut
    protos = []
    valid = []
    for c in range(int(y_idx.max()) + 1):
        sel = conf & (y_idx == c)
        if sel.sum() == 0:
            protos.append(None)
            valid.append(False)
        else:
            p = img_emb[sel].mean(axis=0)
            p = p / (np.linalg.norm(p) + 1e-12)
            protos.append(p)
            valid.append(True)
    return protos, valid, conf


def apply_prototypes(img_emb, protos, valid):
    dim = img_emb.shape[1]
    P = np.stack([p if p is not None else np.zeros(dim, dtype=np.float32) for p in protos])
    proto_sim = img_emb @ P.T
    if not all(valid):
        proto_sim[:, [i for i, v in enumerate(valid) if not v]] = -1.0
    return proto_sim


def make_contact_sheet(rows, topk, out_path, thumb=160, cols=10):
    n = len(topk)
    rws = (n + cols - 1) // cols
    cell_w, cell_h = thumb + 8, thumb + 34
    canvas = Image.new("RGB", (cols * cell_w, rws * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for j, i in enumerate(topk):
        r = rows[i]
        img = Image.open(r["image_path"]).convert("RGB")
        img.thumbnail((thumb, thumb))
        x = (j % cols) * cell_w + 4
        y = (j // cols) * cell_h + 2
        canvas.paste(img, (x, y))
        label = f"{r['filename']}\n{r['predicted_label'][:22]}"
        draw.text((x, y + thumb + 2), label, fill=(0, 0, 0))
    canvas.save(out_path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--images-dir", default=str(DEFAULT_IMAGES))
    ap.add_argument("--infos", default=str(DEFAULT_INFOS))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_infos(Path(args.infos))
    noisy_set = pseudo_ground_truth(rows)
    for r in rows:
        r["image_path"] = str(Path(args.images_dir) / r["filename"])
    classes = sorted({r["annotated_label"] for r in rows})
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[r["annotated_label"]] for r in rows])

    model_dir = resolve_ascii_model_dir(Path(args.model_dir))
    print(f"Loading SigLIP from {model_dir} ...", flush=True)
    t0 = time.time()
    extractor = SiglipExtractor(model_dir)
    print(f"Loaded in {time.time() - t0:.1f}s | logit_scale={extractor.logit_scale:.2f} logit_bias={extractor.logit_bias:.2f}", flush=True)

    t0 = time.time()
    img_emb = extractor.encode_images([r["image_path"] for r in rows], batch_size=args.batch_size)
    print(f"Image embeddings: {img_emb.shape} in {time.time() - t0:.1f}s", flush=True)

    metrics_all = {}
    text_modes = ["single", "template_primary", "template_all_synonyms"]
    text_embs = {}
    for mode in text_modes:
        t0 = time.time()
        te = build_text_embeddings(extractor, classes, mode)
        text_embs[mode] = te
        sim = img_emb @ te.T
        scores = compute_scores(sim, y_idx, extractor.logit_scale)
        top1_excl = np.array(
            [np.argmax(np.where(np.arange(len(classes)) == y_idx[i], -1e9, sim[i])) for i in range(len(rows))]
        )
        for score_name in ["margin_cos", "margin_prob"]:
            sc = scores["margin_cos"] if score_name == "margin_cos" else scores["margin_prob"]
            m = evaluate(sc, scores["top1"], top1_excl, noisy_set, rows, classes, args.topk)
            m["top1_acc_all"] = float(np.mean(scores["top1"] == np.array([cls_to_idx[r["pseudo_true_label"]] for r in rows])))
            metrics_all[f"{mode}__{score_name}"] = m
            print(
                f"[text={mode:22s} score={score_name:11s}] recall@{args.topk}={m['recall@k']:.3f} "
                f"corr_noisy={m['correction_acc_noisy']:.3f} corr_topk={m['correction_acc_topk']:.3f} "
                f"top1_all={m['top1_acc_all']:.3f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    # choose best text mode by zero-shot top-1 accuracy on all images
    best_text_mode = max(
        text_modes,
        key=lambda mo: (
            metrics_all[f"{mo}__margin_cos"]["top1_acc_all"],
            metrics_all[f"{mo}__margin_cos"]["recall@k"],
            metrics_all[f"{mo}__margin_cos"]["correction_acc_noisy"],
        ),
    )
    print(f"Best text config: {best_text_mode}", flush=True)

    # prototype refinement grid on best text config
    sim0 = img_emb @ text_embs[best_text_mode].T
    scores0 = compute_scores(sim0, y_idx, extractor.logit_scale)
    best_cfg = None
    best_key = None
    proto_results = []
    for conf_frac in [0.7, 0.8, 0.9]:
        protos, valid, conf = build_prototypes(img_emb, y_idx, scores0["margin_cos"], conf_frac=conf_frac)
        proto_sim = apply_prototypes(img_emb, protos, valid)
        for alpha in [0.0, 0.2, 0.3, 0.4, 0.5]:
            sim = (1 - alpha) * sim0 + alpha * proto_sim
            sc = compute_scores(sim, y_idx, extractor.logit_scale)
            top1_excl = np.array(
                [np.argmax(np.where(np.arange(len(classes)) == y_idx[i], -1e9, sim[i])) for i in range(len(rows))]
            )
            m = evaluate(sc["margin_cos"], sc["top1"], top1_excl, noisy_set, rows, classes, args.topk)
            m["top1_acc_all"] = float(np.mean(sc["top1"] == np.array([cls_to_idx[r["pseudo_true_label"]] for r in rows])))
            key = (m["overall_acc"], m["recall@k"], m["correction_acc_noisy"])
            proto_results.append({"conf_frac": conf_frac, "alpha": alpha, **m})
            print(
                f"[proto conf={conf_frac} alpha={alpha}] recall@{args.topk}={m['recall@k']:.3f} "
                f"corr_noisy={m['correction_acc_noisy']:.3f} corr_topk={m['correction_acc_topk']:.3f} "
                f"top1_all={m['top1_acc_all']:.3f}",
                flush=True,
            )
            if best_key is None or key > best_key:
                best_key = key
                best_cfg = (conf_frac, alpha, sim)
    conf_frac, alpha, sim_final = best_cfg
    print(f"Selected prototype config: conf_frac={conf_frac}, alpha={alpha}", flush=True)

    scores = compute_scores(sim_final, y_idx, extractor.logit_scale)
    top1_excl = np.array(
        [np.argmax(np.where(np.arange(len(classes)) == y_idx[i], -1e9, sim_final[i])) for i in range(len(rows))]
    )
    final_metrics = evaluate(scores["margin_cos"], scores["top1"], top1_excl, noisy_set, rows, classes, args.topk)
    final_metrics["top1_acc_all"] = float(
        np.mean(scores["top1"] == np.array([cls_to_idx[r["pseudo_true_label"]] for r in rows]))
    )
    final_metrics["top5_acc_all"] = float(
        np.mean(
            [
                cls_to_idx[r["pseudo_true_label"]] in np.argsort(-sim_final[i])[:5]
                for i, r in enumerate(rows)
            ]
        )
    )
    final_metrics["config"] = {
        "text_mode": best_text_mode,
        "conf_frac": conf_frac,
        "alpha": alpha,
        "score": "margin_cos",
        "topk": args.topk,
    }

    order = np.argsort(-scores["margin_cos"])
    topk = order[: args.topk]
    for rank, i in enumerate(order, start=1):
        r = rows[i]
        r["noise_rank"] = int(rank)
        r["margin_cos"] = float(scores["margin_cos"][i])
        r["annotated_prob"] = float(scores["p_annot"][i])
        r["top1_prob"] = float(scores["p_top1"][i])
        r["predicted_label"] = classes[int(top1_excl[i])]
        r["predicted_label_all"] = classes[int(scores["top1"][i])]
        r["is_pseudo_noisy"] = r["filename"] in noisy_set

    # save results
    result50 = []
    for i in topk:
        r = rows[i]
        result50.append(
            {
                "filename": r["filename"],
                "annotated_label": r["annotated_label"],
                "predicted_label": r["predicted_label"],
                "true_label": r["predicted_label"],
                "noise_score": r["margin_cos"],
                "annotated_prob": r["annotated_prob"],
                "top1_prob": r["top1_prob"],
                "pseudo_true_label": r["pseudo_true_label"],
                "pseudo_match": r["predicted_label"] == r["pseudo_true_label"],
            }
        )
    with open(out_dir / "noisy_labels_result.json", "w", encoding="utf-8") as f:
        json.dump(result50, f, ensure_ascii=False, indent=2)
    with open(out_dir / "noisy_labels_result.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "annotated_label", "predicted_label", "noise_score", "annotated_prob", "top1_prob"])
        for x in result50:
            w.writerow(
                [
                    x["filename"],
                    x["annotated_label"],
                    x["predicted_label"],
                    f"{x['noise_score']:.4f}",
                    f"{x['annotated_prob']:.4f}",
                    f"{x['top1_prob']:.4f}",
                ]
            )
    with open(out_dir / "all_predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "filename",
                "annotated_label",
                "predicted_label",
                "predicted_label_all",
                "pseudo_true_label",
                "is_pseudo_noisy",
                "noise_rank",
                "noise_score",
                "annotated_prob",
                "top1_prob",
            ]
        )
        for r in sorted(rows, key=lambda x: x["noise_rank"]):
            w.writerow(
                [
                    r["filename"],
                    r["annotated_label"],
                    r["predicted_label"],
                    r["predicted_label_all"],
                    r["pseudo_true_label"],
                    r["is_pseudo_noisy"],
                    r["noise_rank"],
                    f"{r['margin_cos']:.4f}",
                    f"{r['annotated_prob']:.4f}",
                    f"{r['top1_prob']:.4f}",
                ]
            )
    metrics_out = {"final": final_metrics, "text_configs": metrics_all, "prototype_grid": proto_results}
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, ensure_ascii=False, indent=2)
    make_contact_sheet(rows, topk, out_dir / "contact_sheet_top50.jpg")
    np.savez(
        out_dir / "siglip_features.npz",
        image_emb=img_emb,
        text_emb=text_embs[best_text_mode],
        classes=np.array(classes),
        y_idx=y_idx,
        filenames=np.array([r["filename"] for r in rows]),
        pseudo_true=np.array([r["pseudo_true_label"] for r in rows]),
        sim_final=sim_final,
    )

    print("\n===== FINAL METRICS =====")
    print(json.dumps(final_metrics, ensure_ascii=False, indent=2))
    print(f"\nOutputs saved to: {out_dir}")
    print("Files: noisy_labels_result.json, noisy_labels_result.csv, all_predictions.csv, metrics.json, contact_sheet_top50.jpg")


if __name__ == "__main__":
    main()
