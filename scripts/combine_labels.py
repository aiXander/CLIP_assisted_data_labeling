"""Combine manual labels into one dataset keyed by scoring-manifest id.

Sources:
  * regressor/seed.csv (seed_XXXX -> label), mapped to manifest ids via
    selection.csv md5. One seed (seed_0289) has no manifest entry (source
    PNG deleted from ComfyUI/output); it is kept with id='' and origin
    'seed_pt_only' so training can still use its seed/*.pt features.
  * regressor/scoring/labels.csv (manifest id -> label), entered in the
    scored browser. Later timestamp wins on any overlap (none expected).

Output: scoring/combined_labels.csv
  key,id,source_rel,md5,label,timestamp,origin
"""
import argparse, csv, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regressor_dir", default="/home/rednax/12TBHDD/Datasets/set_01/regressor")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = args.regressor_dir
    out = args.out or os.path.join(d, "scoring", "combined_labels.csv")

    man = {r["id"]: r for r in map(json.loads, open(os.path.join(d, "scoring", "manifest.jsonl")))}
    by_md5 = {r["md5"]: r["id"] for r in man.values()}
    sel = {r["uuid"]: r for r in csv.DictReader(open(os.path.join(d, "selection.csv")))}
    rows, conflicts = [], []
    seen = {}  # manifest id -> row index

    for r in csv.DictReader(open(os.path.join(d, "seed.csv"))):
        if not r.get("label"):
            continue
        md5 = sel[r["uuid"]]["md5"]
        mid = by_md5.get(md5)
        rows.append({"key": r["uuid"], "id": "" if mid is None else mid,
                     "source_rel": sel[r["uuid"]]["source_rel"], "md5": md5,
                     "label": r["label"], "timestamp": r["timestamp"], "origin": "seed"})
        if mid is not None:
            seen[mid] = len(rows) - 1
    n_seed = len(rows)

    for r in csv.DictReader(open(os.path.join(d, "scoring", "labels.csv"))):
        mid = int(r["uuid"])
        rec = man[mid]
        if mid in seen:
            prev = rows[seen[mid]]
            if prev["label"] != r["label"]:
                conflicts.append((mid, prev["label"], r["label"]))
            if int(r["timestamp"] or 0) >= int(prev["timestamp"] or 0):
                prev.update({"label": r["label"], "timestamp": r["timestamp"],
                             "origin": prev["origin"] + "+scored_browser"})
            continue
        rows.append({"key": r["uuid"], "id": mid, "source_rel": rec["source_rel"],
                     "md5": rec["md5"], "label": r["label"],
                     "timestamp": r["timestamp"], "origin": "scored_browser"})
        seen[mid] = len(rows) - 1

    rows.sort(key=lambda r: (r["id"] == "", int(r["id"] or 0)))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "id", "source_rel", "md5", "label", "timestamp", "origin"])
        w.writeheader(); w.writerows(rows)
    print(f"seed labels: {n_seed} ({sum(1 for r in rows if r['origin'] == 'seed' and not r['id'])} pt-only)")
    print(f"combined: {len(rows)} rows -> {out}")
    print(f"conflicts resolved by later timestamp: {len(conflicts)} {conflicts[:5]}")


if __name__ == "__main__":
    main()
