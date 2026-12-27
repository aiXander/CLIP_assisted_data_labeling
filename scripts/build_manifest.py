"""Scan ComfyUI output for scored images and write a deduped manifest.

Walks ROOT_DIR, keeps .jpg/.jpeg/.png files, drops exact md5 duplicates
(keeping the first path in sorted order) and any --exclude_dir top-level
folders (default: h3_lab, which is non-scored illustrations), and records
dimensions, md5 and any prompt/loras from a sidecar .json.

Outputs:
  <out>/manifest.jsonl  one record per unique image, sorted by path
  <out>/inventory.csv   same data, flat (prompt truncated)

Usage:
  python scripts/build_manifest.py \
      --root_dir /home/rednax/SSD2TB/Github_repos/ComfyUI/output \
      --out_dir /home/rednax/12TBHDD/Datasets/set_01/regressor \
      --exclude_dir h3_lab
"""
import argparse
import csv
import hashlib
import json
import os
from PIL import Image

EXTS = (".jpg", ".jpeg", ".png")


def load_prompt(json_path):
    """Return (prompt, loras) from a sidecar json, or ('', {}) if unusable."""
    if not json_path or not os.path.exists(json_path):
        return "", {}
    try:
        with open(json_path) as f:
            data = json.load(f)
    except Exception:
        return "", {}
    if not isinstance(data, dict):
        return "", {}
    return data.get("prompt") or data.get("text_input") or "", data.get("loras") or {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--exclude_dir", nargs="*", default=["h3_lab"],
                    help="Top-level folders to exclude (non-scored)")
    args = ap.parse_args()

    paths = []
    for root, _dirs, files in os.walk(args.root_dir):
        for name in files:
            if name.lower().endswith(EXTS):
                paths.append(os.path.join(root, name))
    paths.sort()

    seen = set()
    records, n_dup = [], 0
    for path in paths:
        rel = os.path.relpath(path, args.root_dir)
        if rel.split(os.sep)[0] in args.exclude_dir:
            continue
        with open(path, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        if md5 in seen:
            n_dup += 1
            continue
        seen.add(md5)
        try:
            with Image.open(path) as im:
                width, height = im.size
        except Exception as e:
            print(f"skip unreadable {path}: {e}")
            continue
        prompt, loras = load_prompt(os.path.splitext(path)[0] + ".json")
        records.append({
            "id": len(records),
            "source_rel": rel,
            "source_abs": path,
            "md5": md5,
            "top_dir": rel.split(os.sep)[0],
            "width": width, "height": height,
            "aspect_ratio": round(width / height, 4),
            "prompt": prompt,
            "loras": loras,
            "has_json": bool(prompt or loras),
        })

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "manifest.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out_dir, "inventory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "source_rel", "md5", "top_dir",
                                          "width", "height", "aspect_ratio",
                                          "has_json", "prompt"])
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in w.fieldnames})
    print(f"scanned {len(paths)} images -> {len(records)} unique "
          f"({n_dup} exact duplicates dropped, excluded: {args.exclude_dir})")
    print(f"wrote manifest.jsonl + inventory.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
