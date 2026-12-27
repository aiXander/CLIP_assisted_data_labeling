"""Label seed images with OpenCV only (no tkinter sorting window).

Same label file as _3_label_images.py (<parent of seed_dir>/seed.csv) and
same scale: keys 0-9 -> 0.0..0.9 (plus '.' -> 1.0). Shows the source
prompt from seed/prompts.jsonl. Skips already-labeled images, autosaves
every 5 labels and on exit. Arrow keys navigate, q/Esc quits.

Usage:
  python scripts/label_seed.py \
      --seed_dir /home/rednax/12TBHDD/Datasets/set_01/regressor/seed
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from PIL import Image


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_dir", required=True)
    ap.add_argument("--skip_labeled", action="store_true", default=True)
    args = ap.parse_args()

    csv_path = os.path.join(os.path.dirname(args.seed_dir.rstrip("/")), "seed.csv")
    rows = load_csv(csv_path)
    labels = {r["uuid"]: r for r in rows}
    prompts = {}
    ppath = os.path.join(args.seed_dir, "prompts.jsonl")
    if os.path.exists(ppath):
        for line in open(ppath):
            rec = json.loads(line)
            prompts[rec["uuid"]] = rec.get("prompt", "")

    uuids = sorted(f[:-4] for f in os.listdir(args.seed_dir) if f.endswith(".jpg"))
    print(f"{len(uuids)} images, label file: {csv_path} "
          f"({'skip labeled' if args.skip_labeled else 'relabel all'})")

    def save():
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["uuid", "label", "timestamp", "predicted_label"])
            w.writeheader()
            for u in uuids:
                r = labels.get(u, {"uuid": u, "label": "", "timestamp": "", "predicted_label": ""})
                w.writerow({**r, "uuid": u})

    idx, pending = 0, 0
    while idx < len(uuids):
        uuid = uuids[idx]
        prev = labels.get(uuid, {}).get("label", "")
        if args.skip_labeled and prev not in ("", None):
            idx += 1
            continue
        try:
            img = cv2.imread(os.path.join(args.seed_dir, uuid + ".jpg"))
            if img is None:
                raise ValueError("unreadable")
            canvas = Image.new("RGB", (1706, 960), (0, 0, 0))
            h, w = img.shape[:2]
            scale = min(1706 / w, 960 / h)
            resized = cv2.resize(img, (round(w * scale), round(h * scale)))
            canvas.paste(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)),
                         ((1706 - resized.shape[1]) // 2, (960 - resized.shape[0]) // 2))
            view = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
            header = f"{idx + 1}/{len(uuids)} {uuid}" + (f"  prev={prev}" if prev not in ("", None) else "")
            cv2.putText(view, header, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(view, prompts.get(uuid, "")[:180], (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            cv2.putText(view, "0-9: score 0.0-0.9   .: 1.0   arrows: move   q: quit",
                        (10, 930), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        except Exception as e:
            print(f"skip {uuid}: {e}")
            idx += 1
            continue
        cv2.imshow("label_seed", view)
        key = cv2.waitKey(0)
        if key in (ord("q"), 27):
            break
        if 48 <= key <= 57 or key == ord("."):
            labels[uuid] = {"uuid": uuid, "label": 1.0 if key == ord(".") else (key - 48) / 10.0,
                            "timestamp": int(__import__("time").time()), "predicted_label": ""}
            pending += 1
            idx += 1
            if pending % 5 == 0:
                save(); pending = 0
        elif key == 81:  # left
            idx = max(0, idx - 1)
        elif key == 83:  # right
            idx += 1
    cv2.destroyAllWindows()
    save()
    done = sum(1 for u in uuids if labels.get(u, {}).get("label") not in ("", None))
    print(f"saved {csv_path}: {done}/{len(uuids)} labeled")


if __name__ == "__main__":
    main()
