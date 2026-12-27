"""Select the most diverse N images from embedded candidates (farthest-point).

Combined diversity vector = L2-normalized centre_crop + square_padded_crop
embeddings from every model in embeddings/index.json, concatenated with
equal weight per model/crop. Greedy max-min sampling: start at the medoid
(closest to the pool mean), then repeatedly take the candidate whose
minimum cosine similarity to the already-selected set is smallest. This
spreads picks across subjects, poses, settings and styles and naturally
suppresses near-duplicates.

Materializes the picks into a flat, _3_label_images/_4_train_model-ready
folder: seed/<uuid>.jpg + seed/<uuid>.pt (repo feature-dict format) plus
<out_dir>/seed.csv, selection.csv and seed/prompts.jsonl. Selection order
is preserved (most diverse first).

Optionally computes a zero-shot zs_score score (ViT-L-14-336 text prompts)
for audit; --zs_min filters the pool before selection.

Usage:
  python scripts/select_diverse.py --manifest .../manifest.jsonl \
      --embeddings_dir .../regressor/embeddings --out_dir .../regressor \
      --n_select 400 --seed_dir .../regressor/seed
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DIVERSITY_CROPS = ["centre_crop", "square_padded_crop"]


def load_embeddings(embeddings_dir, model_names):
    """Return {model_name: (embeddings, crop_names, img_stats, stat_names)}."""
    index = json.load(open(os.path.join(embeddings_dir, "index.json")))
    data = {}
    for name in model_names:
        z = np.load(os.path.join(embeddings_dir, index[name]), allow_pickle=True)
        data[name] = (z["embeddings"], [str(c) for c in z["crop_names"]],
                      z["img_stats"], [str(s) for s in z["stat_names"]])
    return data


def combined_vector(data, pool_idx):
    """Equal-weight concat of normalized diversity crops across models.

    pool_idx holds rows into the embedding arrays (manifest order)."""
    parts = []
    for _name, (emb, crops, _stats, _names) in data.items():
        for crop in DIVERSITY_CROPS:
            v = emb[np.ix_(list(pool_idx), [crops.index(crop)])][:, 0, :]
            parts.append(v / np.linalg.norm(v, axis=1, keepdims=True))
    x = np.concatenate(parts, axis=1).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def farthest_point_sample(x, k, rng):
    """Greedy max-min selection; returns indices in pick order.

    Track each candidate's similarity to its NEAREST already-selected
    neighbor (max similarity); always pick the candidate whose nearest
    selected neighbor is least similar."""
    start = int(np.argmax(x @ x.mean(axis=0)))
    selected, max_sim = [start], None
    for _ in range(k - 1):
        sims = x @ x[selected[-1]]
        max_sim = sims if max_sim is None else np.maximum(max_sim, sims)
        max_sim[selected] = 2.0  # never re-pick
        selected.append(int(np.argmin(max_sim)))
    return selected


def zs_scores(data, model_name="ViT-L-14-336/openai"):
    """Zero-shot scored vs plain score from text prompts (audit only)."""
    import open_clip
    from utils.embedder import CLIP_Model

    emb, crops, _stats, _names = data[model_name]
    img = emb[:, crops.index("square_padded_crop"), :].astype(np.float32)
    img /= np.linalg.norm(img, axis=1, keepdims=True)
    encoder = CLIP_Model(model_name)
    tokenizer = open_clip.get_tokenizer(encoder.clip_model_architecture)
    scored = ["a close-up photo of a person",
              "a first-person photo of hands, close to camera",
              "a posed photo, face close to camera"]
    plain = ["a fully clothed person in normal clothes",
             "an illustration of houses, streets and people",
             "a landscape photo with no people"]
    with torch.no_grad():
        tp = encoder.clip_model.encode_text(
            tokenizer(scored).to(encoder.device)).float().cpu().numpy()
        tc = encoder.clip_model.encode_text(
            tokenizer(plain).to(encoder.device)).float().cpu().numpy()
    tp /= np.linalg.norm(tp, axis=1, keepdims=True)
    tc /= np.linalg.norm(tc, axis=1, keepdims=True)
    return (img @ tp.mean(0) / np.linalg.norm(tp.mean(0))
            - img @ tc.mean(0) / np.linalg.norm(tc.mean(0)))


def copy_as_jpg(src, dst, max_n_pixels=2048 * 2048):
    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.width * im.height > max_n_pixels:
            scale = (max_n_pixels / (im.width * im.height)) ** 0.5
            im = im.resize((round(im.width * scale), round(im.height * scale)),
                           Image.LANCZOS)
        im.save(dst, quality=95)


def make_contact_sheets(seed_dir, uuids, out_dir, per_sheet=100):
    for start in range(0, len(uuids), per_sheet):
        batch = uuids[start:start + per_sheet]
        cols, tw, th = 10, 256, 160
        rows = (len(batch) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tw, rows * (th + 18)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, uuid in enumerate(batch):
            try:
                im = Image.open(os.path.join(seed_dir, uuid + ".jpg")).convert("RGB")
                im.thumbnail((tw, th))
            except Exception:
                im = Image.new("RGB", (tw, th), "gray")
            x, y = (i % cols) * tw, (i // cols) * (th + 18)
            sheet.paste(im, (x, y))
            draw.text((x + 4, y + th + 2), f"{start + i + 1} {uuid}", fill="red")
        path = os.path.join(out_dir, f"seed_sheet_{start // per_sheet + 1}.jpg")
        sheet.save(path, quality=88)
        print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--embeddings_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed_dir", required=True)
    ap.add_argument("--n_select", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--zs_min", type=float, default=None,
                    help="Drop candidates below this zs_score before selection")
    ap.add_argument("--exclude_substr", nargs="*", default=["/analysis/"],
                    help="Substrings marking non-scored files (e.g. chart PNGs) to drop")
    args = ap.parse_args()

    full_records = [json.loads(line) for line in open(args.manifest)]
    # Embeddings are aligned to the full manifest; keep an embedding-row
    # index per filtered record so selection uses the right vectors.
    row_of = {r["source_rel"]: i for i, r in enumerate(full_records)}
    records = [r for r in full_records
               if not any(s in r["source_rel"] for s in args.exclude_substr)]
    emb_row = [row_of[r["source_rel"]] for r in records]
    print(f"excluded {len(full_records) - len(records)} non-scored files matching {args.exclude_substr}")
    model_names = list(json.load(open(os.path.join(args.embeddings_dir, "index.json"))))
    data = load_embeddings(args.embeddings_dir, model_names)
    for name, (emb, _c, _s, _n) in data.items():
        assert len(emb) == len(full_records), f"{name}: {len(emb)} rows != {len(full_records)} manifest"

    pool = list(range(len(records)))  # positions into filtered records
    zs_score = None  # aligned to full manifest rows
    if "ViT-L-14-336/openai" in data:
        zs_score = zs_scores(data)
        print(f"zs_score: min {zs_score.min():.3f} p10 {np.percentile(zs_score, 10):.3f} "
              f"median {np.median(zs_score):.3f} p90 {np.percentile(zs_score, 90):.3f}")
        if args.zs_min is not None:
            pool = [i for i in pool if zs_score[emb_row[i]] >= args.zs_min]
            print(f"zs_min={args.zs_min}: pool {len(records)} -> {len(pool)}")

    x = combined_vector(data, [emb_row[i] for i in pool])
    picks = farthest_point_sample(x, args.n_select, np.random.default_rng(args.seed))
    selected = [pool[i] for i in picks]  # positions into filtered records

    os.makedirs(args.seed_dir, exist_ok=True)
    rows, prompts = [], []
    for rank, idx in enumerate(selected, start=1):
        uuid, rec, row = f"seed_{rank:04d}", records[idx], emb_row[idx]
        copy_as_jpg(rec["source_abs"], os.path.join(args.seed_dir, uuid + ".jpg"))
        feature_dict = {}
        for name, (emb, crops, stats, stat_names) in data.items():
            entry = {c: torch.tensor(emb[row, crops.index(c)], dtype=torch.float32).unsqueeze(0)
                     for c in crops}
            for j, sname in enumerate(stat_names):
                entry[sname] = torch.tensor(float(stats[row, j]), dtype=torch.float32)
            feature_dict[name] = entry
        torch.save(feature_dict, os.path.join(args.seed_dir, uuid + ".pt"))
        rows.append({"rank": rank, "uuid": uuid, "source_rel": rec["source_rel"],
                     "top_dir": rec["top_dir"], "md5": rec["md5"],
                     "zs_score": f"{zs_score[row]:.4f}" if zs_score is not None else "",
                     "width": rec["width"], "height": rec["height"],
                     "prompt": rec["prompt"][:500]})
        prompts.append({"uuid": uuid, "source_rel": rec["source_rel"],
                        "prompt": rec["prompt"], "loras": rec["loras"]})

    with open(os.path.join(args.out_dir, "selection.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(args.seed_dir, "prompts.jsonl"), "w") as f:
        for p in prompts:
            f.write(json.dumps(p) + "\n")
    # label file expected by _3_label_images.py: <parent of seed_dir>/seed.csv
    with open(os.path.join(args.out_dir, "seed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uuid", "label", "timestamp", "predicted_label"])
        w.writeheader()
        for r in rows:
            w.writerow({"uuid": r["uuid"], "label": "", "timestamp": "", "predicted_label": ""})
    make_contact_sheets(args.seed_dir, [r["uuid"] for r in rows], args.out_dir)
    from collections import Counter
    print(f"selected {len(rows)} -> {args.seed_dir}")
    print("by top_dir:", Counter(r["top_dir"] for r in rows).most_common())


if __name__ == "__main__":
    main()
