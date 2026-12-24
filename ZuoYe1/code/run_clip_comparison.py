"""Compare SigLIP with OpenAI CLIP ViT-L/14-336 and SigLIP+CLIP ensemble on Experiment1."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from run_siglip_detection import (
    DEFAULT_IMAGES,
    DEFAULT_INFOS,
    DEFAULT_OUT,
    ROOT,
    _to_feature,
    apply_prototypes,
    build_prototypes,
    build_text_embeddings,
    compute_scores,
    evaluate,
    load_infos,
    pseudo_ground_truth,
    resolve_ascii_model_dir,
)

CLIP_MODEL = ROOT / "models" / "clip-vit-large-patch14-336"


class ClipExtractor:
    def __init__(self, model_dir: Path, device: str = "cuda", dtype=torch.float16):
        self.device = device
        self.dtype = dtype
        self.model = (
            CLIPModel.from_pretrained(str(model_dir), torch_dtype=dtype, low_cpu_mem_usage=True)
            .eval()
            .to(device)
        )
        self.processor = CLIPProcessor.from_pretrained(str(model_dir))
        self.logit_scale = float(self.model.logit_scale.exp().item())

    def encode_images(self, paths, batch_size=8):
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
                max_length=77,
                return_tensors="pt",
            )
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            with torch.inference_mode():
                out = self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
                emb = _to_feature(out).float()
            feats.append(emb.cpu().numpy())
        x = np.concatenate(feats, axis=0)
        return x / np.linalg.norm(x, axis=1, keepdims=True)


def top1_excluding(sim, y_idx):
    n_classes = sim.shape[1]
    return np.array(
        [np.argmax(np.where(np.arange(n_classes) == y_idx[i], -1e9, sim[i])) for i in range(len(sim))]
    )


def eval_sim(sim, scale, y_idx, noisy_set, rows, classes, k=50, score="margin_cos"):
    scores = compute_scores(sim, y_idx, scale)
    sc = scores["margin_cos"] if score == "margin_cos" else scores["margin_prob"]
    top1_excl = top1_excluding(sim, y_idx)
    m = evaluate(sc, scores["top1"], top1_excl, noisy_set, rows, classes, k)
    truth_idx = np.array([classes.index(r["pseudo_true_label"]) for r in rows])
    m["top1_acc_all"] = float(np.mean(scores["top1"] == truth_idx))
    m["top5_acc_all"] = float(np.mean([truth_idx[i] in np.argsort(-sim[i])[:5] for i in range(len(rows))]))
    return m, scores, top1_excl, sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default=str(DEFAULT_IMAGES))
    ap.add_argument("--infos", default=str(DEFAULT_INFOS))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    rows = load_infos(Path(args.infos))
    noisy_set = pseudo_ground_truth(rows)
    for r in rows:
        r["image_path"] = str(Path(args.images_dir) / r["filename"])
    classes = sorted({r["annotated_label"] for r in rows})
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[r["annotated_label"]] for r in rows])
    filenames = np.array([r["filename"] for r in rows])
    truth_idx = np.array([cls_to_idx[r["pseudo_true_label"]] for r in rows])

    # ---------- CLIP ----------
    model_dir = resolve_ascii_model_dir(CLIP_MODEL)
    print(f"Loading CLIP from {model_dir} ...", flush=True)
    t0 = time.time()
    clip = ClipExtractor(model_dir)
    print(f"Loaded in {time.time() - t0:.1f}s | logit_scale={clip.logit_scale:.2f}", flush=True)
    t0 = time.time()
    clip_ie = clip.encode_images([r["image_path"] for r in rows], batch_size=args.batch_size)
    print(f"CLIP image embeddings: {clip_ie.shape} in {time.time() - t0:.1f}s", flush=True)

    clip_text_modes = {}
    clip_text_metrics = {}
    for mode in ["single", "template_primary", "template_all_synonyms"]:
        t0 = time.time()
        te = build_text_embeddings(clip, classes, mode)
        clip_text_modes[mode] = te
        sim = clip_ie @ te.T
        for score_name in ["margin_cos", "margin_prob"]:
            m, _, _, _ = eval_sim(sim, clip.logit_scale, y_idx, noisy_set, rows, classes, args.topk, score_name)
            clip_text_metrics[f"{mode}__{score_name}"] = m
            print(
                f"[CLIP text={mode:22s} score={score_name:11s}] recall@50={m['recall@k']:.3f} "
                f"corr_noisy={m['correction_acc_noisy']:.3f} corr_topk={m['correction_acc_topk']:.3f} "
                f"top1_all={m['top1_acc_all']:.3f} ({time.time() - t0:.1f}s)",
                flush=True,
            )
    clip_best_mode = max(
        clip_text_modes,
        key=lambda mo: (
            clip_text_metrics[f"{mo}__margin_cos"]["top1_acc_all"],
            clip_text_metrics[f"{mo}__margin_cos"]["recall@k"],
        ),
    )
    print(f"CLIP best text config: {clip_best_mode}", flush=True)
    clip_te = clip_text_modes[clip_best_mode]
    sim_c0 = clip_ie @ clip_te.T

    # CLIP prototype refinement grid
    clip_scores0 = compute_scores(sim_c0, y_idx, clip.logit_scale)
    clip_best = None
    clip_best_key = None
    clip_proto_grid = []
    for conf_frac in [0.7, 0.8, 0.9]:
        protos, valid, _ = build_prototypes(clip_ie, y_idx, clip_scores0["margin_cos"], conf_frac=conf_frac)
        proto_sim = apply_prototypes(clip_ie, protos, valid)
        for alpha in [0.0, 0.2, 0.3, 0.4, 0.5]:
            sim = (1 - alpha) * sim_c0 + alpha * proto_sim
            m, _, _, _ = eval_sim(sim, clip.logit_scale, y_idx, noisy_set, rows, classes, args.topk)
            key = (m["overall_acc"], m["recall@k"], m["correction_acc_noisy"])
            clip_proto_grid.append({"conf_frac": conf_frac, "alpha": alpha, **m})
            print(
                f"[CLIP proto conf={conf_frac} alpha={alpha}] recall@50={m['recall@k']:.3f} "
                f"corr_noisy={m['correction_acc_noisy']:.3f} corr_topk={m['correction_acc_topk']:.3f} "
                f"top1_all={m['top1_acc_all']:.3f}",
                flush=True,
            )
            if clip_best_key is None or key > clip_best_key:
                clip_best_key = key
                clip_best = (conf_frac, alpha, sim)
    clip_conf, clip_alpha, sim_c_final = clip_best
    print(f"CLIP selected prototype config: conf_frac={clip_conf}, alpha={clip_alpha}", flush=True)
    clip_final_metrics, clip_scores, _, _ = eval_sim(
        sim_c_final, clip.logit_scale, y_idx, noisy_set, rows, classes, args.topk
    )
    clip_final_metrics["config"] = {"text_mode": clip_best_mode, "conf_frac": clip_conf, "alpha": clip_alpha}

    np.savez(
        out_dir / "clip_features.npz",
        image_emb=clip_ie,
        text_emb=clip_te,
        classes=np.array(classes),
        y_idx=y_idx,
        filenames=filenames,
        pseudo_true=np.array([r["pseudo_true_label"] for r in rows]),
        sim_final=sim_c_final,
        sim_zero=sim_c0,
    )

    # ---------- SigLIP (load cached features) ----------
    s = np.load(out_dir / "siglip_features.npz", allow_pickle=True)
    assert list(s["classes"]) == classes and list(s["filenames"]) == list(filenames)
    s_ie, s_te, s_sim_final = s["image_emb"], s["text_emb"], s["sim_final"]
    sim_s0 = s_ie @ s_te.T
    siglip_scale = 112.4375
    siglip_zs_metrics, _, _, _ = eval_sim(sim_s0, siglip_scale, y_idx, noisy_set, rows, classes, args.topk)
    siglip_final_metrics, _, _, _ = eval_sim(s_sim_final, siglip_scale, y_idx, noisy_set, rows, classes, args.topk)
    # reproduce saved final metrics config
    siglip_final_metrics["config"] = {"text_mode": "template_all_synonyms", "conf_frac": 0.7, "alpha": 0.3}
    siglip_zs_metrics["config"] = {"text_mode": "template_all_synonyms", "score": "margin_cos"}

    # ---------- Ensemble (SigLIP + CLIP) ----------
    ens_grid = []
    best_ens_w = 0.5
    best_ens_key = None
    for w in [0.3, 0.4, 0.5, 0.6, 0.7]:
        sim = w * sim_s0 + (1 - w) * sim_c0
        m, _, _, _ = eval_sim(sim, 100.0, y_idx, noisy_set, rows, classes, args.topk)
        ens_grid.append({"stage": "zero_shot", "w_siglip": w, **m})
        key = (m["recall@k"], m["correction_acc_noisy"], m["top1_acc_all"])
        print(
            f"[ENS zero-shot w_siglip={w}] recall@50={m['recall@k']:.3f} "
            f"corr_noisy={m['correction_acc_noisy']:.3f} corr_topk={m['correction_acc_topk']:.3f} "
            f"top1_all={m['top1_acc_all']:.3f}",
            flush=True,
        )
        if best_ens_key is None or key > best_ens_key:
            best_ens_key = key
            best_ens_w = w

    sim_e0 = best_ens_w * sim_s0 + (1 - best_ens_w) * sim_c0
    ens_zs_metrics, ens_scores0, _, _ = eval_sim(sim_e0, 100.0, y_idx, noisy_set, rows, classes, args.topk)
    ens_zs_metrics["config"] = {"w_siglip": best_ens_w, "stage": "zero_shot"}

    ens_best = None
    ens_best_key = None
    for conf_frac in [0.7, 0.8, 0.9]:
        protos, valid, _ = build_prototypes(s_ie, y_idx, compute_scores(sim_s0, y_idx, siglip_scale)["margin_cos"], conf_frac=conf_frac)
        proto_sim_s = apply_prototypes(s_ie, protos, valid)
        protos_c, valid_c, _ = build_prototypes(clip_ie, y_idx, clip_scores0["margin_cos"], conf_frac=conf_frac)
        proto_sim_c = apply_prototypes(clip_ie, protos_c, valid_c)
        for alpha in [0.2, 0.3, 0.4, 0.5]:
            sim_s = (1 - alpha) * sim_s0 + alpha * proto_sim_s
            sim_c = (1 - alpha) * sim_c0 + alpha * proto_sim_c
            sim = best_ens_w * sim_s + (1 - best_ens_w) * sim_c
            m, _, _, _ = eval_sim(sim, 100.0, y_idx, noisy_set, rows, classes, args.topk)
            ens_grid.append({"stage": "refined", "w_siglip": best_ens_w, "conf_frac": conf_frac, "alpha": alpha, **m})
            key = (m["overall_acc"], m["recall@k"], m["correction_acc_noisy"])
            print(
                f"[ENS proto conf={conf_frac} alpha={alpha}] recall@50={m['recall@k']:.3f} "
                f"corr_noisy={m['correction_acc_noisy']:.3f} corr_topk={m['correction_acc_topk']:.3f} "
                f"top1_all={m['top1_acc_all']:.3f}",
                flush=True,
            )
            if ens_best_key is None or key > ens_best_key:
                ens_best_key = key
                ens_best = (conf_frac, alpha, sim)
    ens_conf, ens_alpha, sim_e_final = ens_best
    ens_final_metrics, ens_scores, _, _ = eval_sim(
        sim_e_final, 100.0, y_idx, noisy_set, rows, classes, args.topk
    )
    ens_final_metrics["config"] = {
        "w_siglip": best_ens_w,
        "conf_frac": ens_conf,
        "alpha": ens_alpha,
        "stage": "refined",
    }

    # ---------- Cross-model agreement ----------
    def topk_set(score):
        order = np.argsort(-score)
        return set(filenames[order[: args.topk]].tolist()), order

    sig_zs_set, _ = topk_set(compute_scores(sim_s0, y_idx, siglip_scale)["margin_cos"])
    sig_fin_set, _ = topk_set(compute_scores(s_sim_final, y_idx, siglip_scale)["margin_cos"])
    clip_zs_set, _ = topk_set(compute_scores(sim_c0, y_idx, clip.logit_scale)["margin_cos"])
    clip_fin_set, _ = topk_set(clip_scores["margin_cos"])
    ens_fin_set, _ = topk_set(ens_scores["margin_cos"])
    agreement = {
        "siglip_zs_vs_clip_zs_detected_overlap": len(sig_zs_set & clip_zs_set),
        "siglip_final_vs_clip_final_detected_overlap": len(sig_fin_set & clip_fin_set),
        "siglip_final_vs_ensemble_final_detected_overlap": len(sig_fin_set & ens_fin_set),
        "clip_final_vs_ensemble_final_detected_overlap": len(clip_fin_set & ens_fin_set),
        "siglip_final_vs_clip_final_label_agreement_on_noisy": None,
    }
    noisy_idx = [i for i, fn in enumerate(filenames) if fn in noisy_set]
    sig_pred = [classes[int(np.argmax(np.where(np.arange(len(classes)) == y_idx[i], -1e9, s_sim_final[i])))] for i in noisy_idx]
    clip_pred = [classes[int(np.argmax(np.where(np.arange(len(classes)) == y_idx[i], -1e9, sim_c_final[i])))] for i in noisy_idx]
    ens_pred = [classes[int(np.argmax(np.where(np.arange(len(classes)) == y_idx[i], -1e9, sim_e_final[i])))] for i in noisy_idx]
    agreement["siglip_final_vs_clip_final_label_agreement_on_noisy"] = int(sum(a == b for a, b in zip(sig_pred, clip_pred)))
    agreement["siglip_final_vs_ensemble_label_agreement_on_noisy"] = int(sum(a == b for a, b in zip(sig_pred, ens_pred)))

    result = {
        "siglip_zero_shot": siglip_zs_metrics,
        "siglip_final": siglip_final_metrics,
        "clip_zero_shot": clip_text_metrics[f"{clip_best_mode}__margin_cos"],
        "clip_final": clip_final_metrics,
        "ensemble_zero_shot": ens_zs_metrics,
        "ensemble_final": ens_final_metrics,
        "clip_text_configs": clip_text_metrics,
        "clip_prototype_grid": clip_proto_grid,
        "ensemble_grid": ens_grid,
        "agreement": agreement,
    }
    with open(out_dir / "comparison_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n===== COMPARISON SUMMARY =====")
    for name in ["siglip_zero_shot", "siglip_final", "clip_zero_shot", "clip_final", "ensemble_zero_shot", "ensemble_final"]:
        m = result[name]
        print(
            f"{name:20s} | recall@50={m['recall@k']:.3f} precision@50={m['precision@k']:.3f} "
            f"corr_noisy={m['correction_acc_noisy']:.3f} top1_all={m['top1_acc_all']:.3f}"
        )
    print("agreement:", json.dumps(agreement, ensure_ascii=False, indent=2))
    print("saved:", out_dir / "comparison_metrics.json")


if __name__ == "__main__":
    main()
