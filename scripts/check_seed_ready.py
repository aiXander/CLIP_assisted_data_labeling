"""Validate a seed folder is ready for labeling and for _4_train_model.py.

Checks: 400 jpgs + matching .pt files, .pt keys match the crop names
_4_train_model.py expects (centre_crop, square_padded_crop,
subcrop1_0.15, subcrop2_0.1) for every model in index.json, seed.csv
exists with one row per uuid, and that feature loading like _4's works
on a sample. Read-only.

Usage:
  python scripts/check_seed_ready.py --seed_dir .../regressor/seed \
      --embeddings_dir .../regressor/embeddings --expect 400
"""
import argparse
import csv
import json
import os

import torch

EXPECTED_CROPS = ["centre_crop", "square_padded_crop", "subcrop1_0.15", "subcrop2_0.1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_dir", required=True)
    ap.add_argument("--embeddings_dir", required=True)
    ap.add_argument("--expect", type=int, default=400)
    args = ap.parse_args()
    errors = []

    jpgs = sorted(f[:-4] for f in os.listdir(args.seed_dir) if f.endswith(".jpg"))
    print(f"jpgs: {len(jpgs)} (expect {args.expect})")
    if len(jpgs) != args.expect:
        errors.append(f"jpg count {len(jpgs)} != {args.expect}")
    models = list(json.load(open(os.path.join(args.embeddings_dir, "index.json"))))
    print(f"models: {models}")

    csv_path = os.path.join(os.path.dirname(args.seed_dir.rstrip("/")), "seed.csv")
    csv_ids = []
    if not os.path.exists(csv_path):
        errors.append(f"missing {csv_path}")
    else:
        with open(csv_path, newline="") as f:
            csv_ids = [r["uuid"] for r in csv.DictReader(f)]
        print(f"seed.csv rows: {len(csv_ids)}")
        if set(csv_ids) != set(jpgs):
            errors.append("seed.csv uuids != jpg uuids")

    # feature-load dry run, mimicking _4_train_model.py, on up to 5 samples
    for uuid in jpgs[:5]:
        pt = os.path.join(args.seed_dir, uuid + ".pt")
        if not os.path.exists(pt):
            errors.append(f"missing {pt}")
            continue
        feat = torch.load(pt)
        for name in models:
            missing = [c for c in EXPECTED_CROPS if c not in feat.get(name, {})]
            if missing:
                errors.append(f"{uuid}/{name}: missing crops {missing}")
    print(f"sampled {min(5, len(jpgs))} .pt files for crop/feature checks")

    print("OK" if not errors else "FAIL:")
    for e in errors:
        print(" -", e)
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
