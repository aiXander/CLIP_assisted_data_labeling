"""Re-fit the regressor on ALL manual labels (combined_labels.csv).

Features come from scoring/embeddings (manifest order), except pt-only
rows (seed_0289), whose .pt feature dicts use the identical layout.
Winning config from the seed-only sweep/stage-2: crops
centre_crop+square_padded_crop, hidden [264,128,64], dropout 0.5,
wd 0.0006, lr 0.001, batch 16, restart 10.

1) Stratified 20% holdout (seed 42) to confirm the config on the larger
   data and pick the epoch count.
2) Final fit on all combined labels for that many epochs; saves
   .pth + .json manifest (same format score_images.py consumes).
"""
import argparse, csv, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_regressor import ALL_MODELS, build_features, stratified_split, train_one  # noqa: E402
from utils.nn_model import device  # noqa: E402

CFG = dict(crops=["centre_crop", "square_padded_crop"], hidden_sizes=[264, 128, 64],
           dropout_prob=0.5, weight_decay=0.0006, lr=0.001, batch_size=16,
           restart_epochs=10, use_img_stats=False, standardize=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regressor_dir", default="/home/rednax/12TBHDD/Datasets/set_01/regressor")
    ap.add_argument("--out_dir", default="/home/rednax/SSD2TB/Xander_Tools/CLIP_assisted_data_labeling/results/seed_model")
    ap.add_argument("--model_name", default="seed_model_combined")
    args = ap.parse_args()
    d = args.regressor_dir
    rows = list(csv.DictReader(open(os.path.join(d, "scoring", "combined_labels.csv"))))
    print(f"{len(rows)} combined manual labels")
    y = np.array([float(r["label"]) for r in rows], dtype=np.float32)

    # Build X in combined_rows order.
    emb_rows = [i for i, r in enumerate(rows) if r["id"]]
    pt_rows = [i for i, r in enumerate(rows) if not r["id"]]
    X = torch.zeros((len(rows), 5120), dtype=torch.float32)
    index = json.load(open(os.path.join(d, "scoring", "embeddings", "index.json")))
    manifest_idx = [int(rows[i]["id"]) for i in emb_rows]  # embeddings are in manifest order
    parts = []
    for name in ALL_MODELS:
        with np.load(os.path.join(d, "scoring", "embeddings", index[name])) as z:
            crops = [list(z["crop_names"]).index(c) for c in CFG["crops"]]
            parts.append(z["embeddings"][manifest_idx, :, :][:, crops, :].reshape(len(emb_rows), -1))
    X[emb_rows] = torch.from_numpy(np.concatenate(parts, axis=1).astype(np.float32))
    if pt_rows:
        pt_uuids = [rows[i]["key"] for i in pt_rows]
        X[pt_rows] = build_features(os.path.join(d, "seed"), pt_uuids, CFG["crops"], False)
    print(f"feature matrix: {tuple(X.shape)} ({len(emb_rows)} from embeddings, {len(pt_rows)} from .pt)")

    # 1) Holdout check on the combined data.
    keys = [r["key"] for r in rows]
    labels_by_key = {r["key"]: float(r["label"]) for r in rows}
    tr_keys, te_keys = stratified_split(keys, labels_by_key, 0.2, seed=42)
    ti = [keys.index(k) for k in tr_keys]; tei = [keys.index(k) for k in te_keys]
    _, hold = train_one({**CFG, "n_epochs": 60}, X, y, ti, tei, seed=42)
    print(f"holdout ({len(ti)} train / {len(tei)} test): best_epoch={hold['epoch']} "
          f"MSE={hold['metrics']['mse']:.5f} MAE={hold['metrics']['mae']:.4f} "
          f"R2={hold['metrics']['r2']:.3f} r={hold['metrics']['pearson']:.3f}")

    # 2) Final fit on all labels.
    final_epochs = max(10, min(60, hold["epoch"]))
    model, info = train_one({**CFG, "n_epochs": final_epochs}, X, y, list(range(len(rows))), [], seed=42)
    os.makedirs(args.out_dir, exist_ok=True)
    ts = time.strftime("%Y-%m-%d_%H:%M:%S")
    name = f"{args.model_name}_{ts}_{len(rows)}_imgs_{final_epochs}_epochs"
    torch.save(model, os.path.join(args.out_dir, name + ".pth"))
    manifest = {"model_file": name + ".pth", "config": {**CFG, "n_epochs": final_epochs},
                "clip_models": ALL_MODELS, "trained_on": "combined manual labels",
                "n_train": len(rows), "label_min": info["label_min"], "label_max": info["label_max"],
                "feature_mean": None, "feature_std": None,
                "holdout": {"n_test": len(tei), "best_epoch": hold["epoch"],
                            "metrics": hold["metrics"]},
                "train_metrics": info["metrics"]}
    with open(os.path.join(args.out_dir, name + ".json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"saved {name}.pth (+ .json); final train metrics: {info['metrics']}")


if __name__ == "__main__":
    main()
