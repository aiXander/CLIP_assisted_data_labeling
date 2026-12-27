"""Score every embedded image with a trained regressor.

Reads the .npz files written by embed_images.py and the .json sidecar of a
model saved by train_regressor.py --mode final, and writes scores.csv
(highest first) with the hand label next to the score where one exists.

Usage:
  python scripts/score_images.py --model_json results/seed_model/<model>.json \
      --manifest .../regressor/scoring/manifest.jsonl \
      --embeddings .../regressor/scoring/embeddings --out .../regressor/scoring/scores.csv \
      --labels .../regressor/seed.csv .../regressor/selection.csv
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils.nn_model  # noqa: E402,F401  (needed to unpickle the model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_json", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", nargs=2, metavar=("SEED_CSV", "SELECTION_CSV"))
    ap.add_argument("--combined_labels", default=None,
                    help="combined_labels.csv (id -> manual label); takes precedence over --labels")
    ap.add_argument("--browser_labels_out", default=None,
                    help="If set (with --combined_labels), rewrite the browser labels.csv "
                         "from combined labels + new predictions")
    args = ap.parse_args()

    info = json.load(open(args.model_json))
    cfg = info["config"]
    assert not cfg["use_img_stats"] and not cfg["standardize"], "not supported by this scorer"
    records = [json.loads(line) for line in open(args.manifest)]
    index = json.load(open(os.path.join(args.embeddings, "index.json")))

    # Same layout as training: per model (in training order), the chosen crops flattened.
    parts = []
    for name in info["clip_models"]:
        with np.load(os.path.join(args.embeddings, index[name])) as z:
            crops = [list(z["crop_names"]).index(c) for c in cfg["crops"]]
            emb = z["embeddings"]
            assert len(emb) == len(records), f"{name}: embeddings do not match the manifest"
            parts.append(emb[:, crops].reshape(len(records), -1))
    x = torch.from_numpy(np.concatenate(parts, axis=1)).float()

    model_path = os.path.join(os.path.dirname(args.model_json), info["model_file"])
    model = torch.load(model_path, map_location="cpu").eval()
    with torch.no_grad():
        out = model(x).squeeze(1).numpy()
    scores = out * (info["label_max"] - info["label_min"]) + info["label_min"]

    labels, combined_rows = {}, None
    if args.combined_labels:
        combined_rows = list(csv.DictReader(open(args.combined_labels)))
        labels = {r["md5"]: float(r["label"]) for r in combined_rows if r["id"]}
    elif args.labels:
        seed_csv, selection_csv = args.labels
        by_uuid = {r["uuid"]: r["label"] for r in csv.DictReader(open(seed_csv)) if r["label"]}
        labels = {r["md5"]: float(by_uuid[r["uuid"]])
                  for r in csv.DictReader(open(selection_csv)) if r["uuid"] in by_uuid}

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["score", "label", "id", "source_rel", "md5"])
        for i in np.argsort(-scores):
            r = records[i]
            score = "" if np.isnan(scores[i]) else f"{scores[i]:.4f}"
            w.writerow([score, labels.get(r["md5"], ""), r["id"], r["source_rel"], r["md5"]])

    if args.browser_labels_out and combined_rows:
        # Browser-schema copy of the manual labels, now with new predicted_label.
        score_by_id = {str(records[i]["id"]): ("" if np.isnan(scores[i]) else f"{scores[i]:.4f}")
                       for i in range(len(records))}
        with open(args.browser_labels_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["uuid", "label", "timestamp", "predicted_label"])
            w.writeheader()
            for r in combined_rows:
                if r["id"]:
                    w.writerow({"uuid": r["id"], "label": r["label"],
                                "timestamp": r["timestamp"],
                                "predicted_label": score_by_id.get(r["id"], "")})
        print(f"browser labels rewritten: {len([r for r in combined_rows if r['id']])} -> {args.browser_labels_out}")
    print(f"{len(records)} images scored -> {args.out} ({int(np.isnan(scores).sum())} without score)")
    print("quantiles 0/10/25/50/75/90/100:",
          np.round(np.nanquantile(scores, [0, .1, .25, .5, .75, .9, 1]), 3).tolist())
    print("histogram (0.0-0.8 in 8 bins):", np.histogram(scores, bins=8, range=(0, 0.8))[0].tolist())
    seen = [i for i, r in enumerate(records) if r["md5"] in labels]
    if seen:
        true = np.array([labels[records[i]["md5"]] for i in seen])
        pred = scores[seen]
        print(f"hand-labelled images found: {len(seen)}; MSE {np.mean((pred - true) ** 2):.4f}, "
              f"Pearson {np.corrcoef(pred, true)[0, 1]:.3f} (training images, so optimistic)")


if __name__ == "__main__":
    main()
