"""Train the seed regressor (SimpleFC on CLIP embeddings) with a fixed
stratified 20% holdout for config comparison, then optionally a final
all-data fit with the winning config.

Feature construction matches _4_train_model.py exactly (same .pt files,
same crop order, same img_stat handling), except:
  * split is fixed/stratified (seed 42) and saved to split.json, so every
    config is judged on the identical 80 held-out images;
  * label normalisation uses the TRAIN split's min/max only;
  * optional feature standardisation (mean/std from train split only);
  * best-epoch checkpoint by held-out MSE (final mode: last epoch);
  * held-out metrics in original label scale (MSE/MAE/R2/Pearson).

Usage (sweep):
  python scripts/train_regressor.py --mode sweep
Usage (final, all labels):
  python scripts/train_regressor.py --mode final --epochs 40 \
      --hidden_sizes 264 128 64 --dropout_prob 0.3 --weight_decay 0.0006 \
      --lr 0.0002 --batch_size 16 --crops centre_crop subcrop2_0.1 \
      --model_name seed_model_final --out_dir <results_dir>
"""
import argparse, copy, csv, json, os, sys, time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.nn_model import SimpleFC, device  # noqa: E402

ALL_MODELS = ["ViT-L-14-336/openai", "ViT-H-14/laion2b_s32b_b79k",
              "ViT-L-14/laion2b_s32b_b82k"]
# Stage-1 sweep: baseline first, then one-factor-at-a-time + a couple of combos.
BASE = dict(crops=["centre_crop", "subcrop2_0.1"], hidden_sizes=[264, 128, 64],
            dropout_prob=0.5, weight_decay=0.0006, lr=0.0002, batch_size=16,
            n_epochs=60, restart_epochs=10, use_img_stats=False, standardize=False)
def _cfg(name, **kw):
    c = dict(BASE); c.update(kw); return {"name": name, **c}
SWEEP = [
    _cfg("baseline_centre_subcrop2"),
    _cfg("all4_crops", crops=["centre_crop", "square_padded_crop", "subcrop1_0.15", "subcrop2_0.1"]),
    _cfg("centre_only", crops=["centre_crop"]),
    _cfg("centre_square", crops=["centre_crop", "square_padded_crop"]),
    _cfg("subcrop2_only", crops=["subcrop2_0.1"]),
    _cfg("centre_subcrop2_imgstats", use_img_stats=True),
    _cfg("centre_subcrop2_standardize", standardize=True),
    _cfg("all4_standardize", crops=["centre_crop", "square_padded_crop", "subcrop1_0.15", "subcrop2_0.1"], standardize=True),
    _cfg("hidden_512_256_128", hidden_sizes=[512, 256, 128]),
    _cfg("hidden_128_64", hidden_sizes=[128, 64]),
    _cfg("hidden_64", hidden_sizes=[64]),
    _cfg("dropout_0.3", dropout_prob=0.3),
    _cfg("dropout_0.7", dropout_prob=0.7),
    _cfg("dropout_0.2", dropout_prob=0.2),
    _cfg("wd_0", weight_decay=0.0),
    _cfg("wd_0.005", weight_decay=0.005),
    _cfg("lr_0.001", lr=0.001),
    _cfg("lr_0.00005", lr=5e-5),
    _cfg("batch_32", batch_size=32),
    _cfg("batch_8", batch_size=8),
    _cfg("epochs_120", n_epochs=120),
    _cfg("epochs_30", n_epochs=30),
    _cfg("all4_dropout0.3_std", crops=["centre_crop", "square_padded_crop", "subcrop1_0.15", "subcrop2_0.1"], dropout_prob=0.3, standardize=True),
    _cfg("centre_subcrop2_dropout0.3_std", dropout_prob=0.3, standardize=True),
    _cfg("centre_subcrop2_dropout0.3", dropout_prob=0.3),
    _cfg("all4_dropout0.3", crops=["centre_crop", "square_padded_crop", "subcrop1_0.15", "subcrop2_0.1"], dropout_prob=0.3),
]

def load_seed(seed_dir, csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    labels, uuids = {}, []
    for r in rows:
        if r.get("label") not in ("", None):
            labels[r["uuid"]] = float(r["label"]); uuids.append(r["uuid"])
    uuids.sort()
    return uuids, labels

def build_features(seed_dir, uuids, crops, use_img_stats):
    """Return (N, D) float32 tensor, built exactly like _4_train_model."""
    feats = []
    for u in uuids:
        fd = torch.load(os.path.join(seed_dir, u + ".pt"), map_location="cpu")
        parts = []
        for m in ALL_MODELS:
            fdict = fd[m]
            clip = torch.cat([fdict[c] for c in crops], dim=0).flatten()
            if use_img_stats:
                names = sorted(k for k in fdict if k.startswith("img_stat_"))
                clip = torch.cat([clip, torch.stack([fdict[k] for k in names])], dim=0)
            parts.append(clip)
        feats.append(torch.cat(parts, dim=0))
    return torch.stack(feats, dim=0).float()

def stratified_split(uuids, labels, test_fraction=0.2, seed=42):
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    tr, te = next(sss.split(np.zeros(len(uuids)), [labels[u] for u in uuids]))
    return [uuids[i] for i in tr], [uuids[i] for i in te]

class DS(Dataset):
    def __init__(self, x, y): self.x, self.y = x, y
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y[i]

def metrics(pred, true):
    from sklearn.metrics import r2_score
    pred, true = np.asarray(pred), np.asarray(true)
    return {"mse": float(np.mean((pred - true) ** 2)),
            "mae": float(np.mean(np.abs(pred - true))),
            "r2": float(r2_score(true, pred)),
            "pearson": float(np.corrcoef(pred, true)[0, 1]) if len(set(true)) > 1 else 0.0}

def train_one(cfg, X, y, train_idx, test_idx, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    y = torch.tensor(y, dtype=torch.float32)
    lmin, lmax = float(y[train_idx].min()), float(y[train_idx].max())
    yn = (y - lmin) / (lmax - lmin)
    mean = std = None
    Xtr, Xte = X[train_idx], X[test_idx]
    if cfg["standardize"]:
        mean, std = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)
        X = (X - mean) / std
        Xtr, Xte = X[train_idx], X[test_idx]
    g = torch.Generator().manual_seed(seed)
    trl = DataLoader(DS(Xtr.to(device), yn[train_idx].to(device)), batch_size=cfg["batch_size"], shuffle=True, generator=g)
    tel = DataLoader(DS(Xte.to(device), yn[test_idx].to(device)), batch_size=256, shuffle=False)
    model = SimpleFC(X.shape[1], cfg["hidden_sizes"], 1, ALL_MODELS, crop_names=cfg["crops"],
                     use_img_stat_features=cfg["use_img_stats"], dropout_prob=cfg["dropout_prob"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=cfg["restart_epochs"], T_mult=1, eta_min=1e-6)
    crit = nn.MSELoss()
    best = {"mse": float("inf"), "epoch": -1, "state": None}
    hist = []
    for epoch in range(cfg["n_epochs"]):
        model.train()
        for xb, yb in trl:
            opt.zero_grad(); crit(model(xb).squeeze(), yb).backward(); opt.step()
        sched.step()
        if not test_idx:
            hist.append(None); continue
        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(xb).squeeze() for xb, _ in tel]).cpu().numpy()
        mse = float(np.mean((preds - yn[test_idx].numpy()) ** 2))
        hist.append(mse)
        if mse < best["mse"]:
            best = {"mse": mse, "epoch": epoch + 1, "state": copy.deepcopy(model.state_dict())}
    if test_idx:  # holdout mode: restore best epoch, evaluate in original scale
        model.load_state_dict(best["state"]); model.eval()
        with torch.no_grad():
            preds = torch.cat([model(xb).squeeze() for xb, _ in tel]).cpu().numpy()
        pred_orig = preds * (lmax - lmin) + lmin
        return model, {**best, "metrics": metrics(pred_orig, y[test_idx].numpy()),
                       "label_min": lmin, "label_max": lmax,
                       "feature_mean": mean.cpu().numpy().tolist() if mean is not None else None,
                       "feature_std": std.cpu().numpy().tolist() if std is not None else None,
                       "history": hist}
    # final mode: no holdout, keep last-epoch weights, report train metrics
    model.eval()
    with torch.no_grad():
        preds = torch.cat([model(xb).squeeze() for xb, yb in DataLoader(DS(Xtr.to(device), yn[train_idx].to(device)), batch_size=256)]).cpu().numpy()
    return model, {"mse": None, "epoch": cfg["n_epochs"], "state": None,
                   "metrics": metrics(preds * (lmax - lmin) + lmin, y[train_idx].numpy()),
                   "label_min": lmin, "label_max": lmax,
                   "feature_mean": mean.cpu().numpy().tolist() if mean is not None else None,
                   "feature_std": std.cpu().numpy().tolist() if std is not None else None,
                   "history": []}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sweep", "final"], default="sweep")
    ap.add_argument("--seed_dir", default="/home/rednax/12TBHDD/Datasets/set_01/regressor/seed")
    ap.add_argument("--csv", default="/home/rednax/12TBHDD/Datasets/set_01/regressor/seed.csv")
    ap.add_argument("--out_dir", default="/home/rednax/SSD2TB/Xander_Tools/CLIP_assisted_data_labeling/results/seed_model")
    ap.add_argument("--test_fraction", type=float, default=0.2)
    # final-mode config (ignored in sweep)
    ap.add_argument("--model_name", default="seed_model_final")
    ap.add_argument("--crops", nargs="+", default=["centre_crop", "subcrop2_0.1"])
    ap.add_argument("--hidden_sizes", nargs="+", type=int, default=[264, 128, 64])
    ap.add_argument("--dropout_prob", type=float, default=0.5)
    ap.add_argument("--weight_decay", type=float, default=0.0006)
    ap.add_argument("--lr", type=float, default=0.0002)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--n_epochs", type=int, default=60)
    ap.add_argument("--restart_epochs", type=int, default=10)
    ap.add_argument("--use_img_stats", action="store_true")
    ap.add_argument("--standardize", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    uuids, labels = load_seed(args.seed_dir, args.csv)
    y = np.array([labels[u] for u in uuids], dtype=np.float32)
    print(f"{len(uuids)} labeled seeds; label range {y.min()}..{y.max()}")
    cache = {}
    def get_X(crops, img_stats):
        key = (tuple(crops), img_stats)
        if key not in cache:
            cache[key] = build_features(args.seed_dir, uuids, list(crops), img_stats)
            print(f"  features {key}: {tuple(cache[key].shape)}")
        return cache[key]

    if args.mode == "sweep":
        train_uuids, test_uuids = stratified_split(uuids, labels, args.test_fraction)
        ti = [uuids.index(u) for u in train_uuids]; tei = [uuids.index(u) for u in test_uuids]
        with open(os.path.join(args.out_dir, "split.json"), "w") as f:
            json.dump({"seed": 42, "test_fraction": args.test_fraction,
                       "train_uuids": train_uuids, "test_uuids": test_uuids}, f, indent=2)
        print(f"split: {len(ti)} train / {len(tei)} test (fixed, stratified)")
        results = []
        for cfg in SWEEP:
            t0 = time.time()
            X = get_X(cfg["crops"], cfg["use_img_stats"])
            _, info = train_one(cfg, X, y, ti, tei)
            m = info["metrics"]
            print(f"{cfg['name']:38s} best_ep={info['epoch']:3d} test MSE={m['mse']:.5f} MAE={m['mae']:.4f} "
                  f"R2={m['r2']:.3f} r={m['pearson']:.3f}  ({time.time()-t0:.0f}s)")
            results.append({"name": cfg["name"], **cfg, "best_epoch": info["epoch"], **m})
        results.sort(key=lambda r: r["mse"])
        with open(os.path.join(args.out_dir, "sweep_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(args.out_dir, "sweep_results.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
        print("\nTOP 5 by test MSE:")
        for r in results[:5]:
            print(f"  {r['name']:38s} MSE={r['mse']:.5f} MAE={r['mae']:.4f} R2={r['r2']:.3f} r={r['pearson']:.3f} best_ep={r['best_epoch']}")
    else:
        cfg = dict(crops=args.crops, hidden_sizes=args.hidden_sizes, dropout_prob=args.dropout_prob,
                   weight_decay=args.weight_decay, lr=args.lr, batch_size=args.batch_size,
                   n_epochs=args.n_epochs, restart_epochs=args.restart_epochs,
                   use_img_stats=args.use_img_stats, standardize=args.standardize)
        X = get_X(cfg["crops"], cfg["use_img_stats"])
        all_idx = list(range(len(uuids)))
        model, info = train_one(cfg, X, y, all_idx, [])
        ts = time.strftime("%Y-%m-%d_%H:%M:%S")
        name = f"{args.model_name}_{ts}_{len(uuids)}_imgs_{args.n_epochs}_epochs"
        torch.save(model, os.path.join(args.out_dir, name + ".pth"))
        manifest = {"model_file": name + ".pth", "config": cfg, "clip_models": ALL_MODELS,
                    "trained_on": "all 400 seed labels", "n_train": len(uuids),
                    "label_min": info["label_min"], "label_max": info["label_max"],
                    "feature_mean": info["feature_mean"], "feature_std": info["feature_std"],
                    "train_metrics": info["metrics"]}
        with open(os.path.join(args.out_dir, name + ".json"), "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"saved {name}.pth (+ .json manifest); train metrics: {info['metrics']}")

if __name__ == "__main__":
    main()
