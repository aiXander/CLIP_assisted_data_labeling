"""Embed images with open_clip models via utils.embedder (repo's CLIP_Model).

Reads manifest.jsonl (see build_manifest.py) and, per model, saves one
.npz in --out_dir: embeddings (N, n_crops, dim), crop_names, and the
img_stat features (N, n_stats) from utils.image_features. Rows follow the
manifest; an image that fails to load gets NaN rows and is listed at the end.
A model with an existing .npz is skipped unless --force.

Speed: --reuse copies rows from an earlier run for files with the same md5.
The rest are decoded once in worker processes and pushed through all models
(image towers only, fp16): in one pass if 5 GB VRAM is free, else one model per pass.

Crop order matches _1_embed_with_CLIP.py / _4_train_model.py:
centre_crop, square_padded_crop, subcrop1_0.15, subcrop2_0.1.

Usage:
  python scripts/embed_images.py \\
      --manifest .../regressor/scoring/manifest.jsonl \\
      --out_dir .../regressor/scoring/embeddings \\
      --reuse .../regressor/manifest.jsonl .../regressor/embeddings \\
      --clip_models_to_use ViT-L-14-336/openai ViT-H-14/laion2b_s32b_b79k \\
          ViT-L-14/laion2b_s32b_b82k
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.embedder import CLIP_Model, CustomImageDataset  # noqa: E402
from utils.image_features import ImageFeaturizer  # noqa: E402

CROP_NAMES = ["centre_crop", "square_padded_crop", "subcrop1_0.15", "subcrop2_0.1"]


class DecodedImages(Dataset):
    """CPU-only work per image: decode to uint8 and compute the img_stat features."""

    def __init__(self, records, rows):
        self.records, self.rows = records, rows
        self.featurizer = ImageFeaturizer()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        path = self.records[row]["source_abs"]
        try:
            rgb = np.array(Image.open(path).convert("RGB"))
            return row, torch.from_numpy(rgb), self.featurizer.process(rgb)
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            return row, None, None


def load_image_tower(model_name, device):
    # Load on CPU, keep only the image tower, halve, then move: the full fp32
    # model on the GPU OOMs for ViT-H alongside other GPU tenants.
    encoder = CLIP_Model(model_name, device="cpu")
    tower = encoder.clip_model.visual.eval()
    encoder.clip_model = None
    if device.type == "cuda":
        tower = tower.half().to(device)
    return tower, encoder.clip_tensor_preprocess, encoder.img_resolution


@torch.no_grad()
def embed(records, rows, model_names, batch_size, workers):
    """Return {model: (len(records), n_crops, dim)}, img_stats, stat_names; filled at `rows`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    towers = {m: load_image_tower(m, device) for m in model_names}
    croppers = {res: CustomImageDataset([], res, CROP_NAMES, device) for _, _, res in towers.values()}
    embeddings = {m: None for m in model_names}
    stats, stat_names = None, None
    loader = DataLoader(DecodedImages(records, rows), batch_size=None, num_workers=workers,
                        prefetch_factor=4 if workers else None, pin_memory=device.type == "cuda",
                        worker_init_fn=lambda _: cv2.setNumThreads(1))
    pending_rows, pending_crops = [], {res: [] for res in croppers}

    def flush():
        for m, (tower, preprocess, res) in towers.items():
            x = preprocess(torch.cat(pending_crops[res]))
            if device.type == "cuda":
                x = x.half()
            f = tower(x)
            f = f / f.norm(dim=-1, keepdim=True)
            f = f.view(len(pending_rows), len(CROP_NAMES), -1).float().cpu().numpy()
            if embeddings[m] is None:
                embeddings[m] = np.full((len(records), *f.shape[1:]), np.nan, np.float32)
            embeddings[m][pending_rows] = f
        pending_rows.clear()
        for crops in pending_crops.values():
            crops.clear()

    for row, rgb, features in tqdm(loader, total=len(rows), mininterval=2):
        if rgb is None:
            continue
        if stats is None:
            stat_names = sorted(features)
            stats = np.full((len(records), len(stat_names)), np.nan)
        stats[row] = [features[k] for k in stat_names]
        img = rgb.to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255
        for res, cropper in croppers.items():
            pending_crops[res].append(cropper.crops_from_tensor(img)[0])
        pending_rows.append(row)
        if len(pending_rows) == batch_size:
            flush()
    if pending_rows:
        flush()
    return embeddings, stats, stat_names


def npz_name(model_name):
    return model_name.replace("/", "__").replace("-", "_") + ".npz"


def load_reusable(records, reuse, model_names):
    """Rows of `records` already embedded (same md5) by an earlier run that has every model."""
    if not reuse:
        return [], [], {}
    old_manifest, old_dir = reuse
    paths = {m: os.path.join(old_dir, npz_name(m)) for m in model_names}
    if not all(os.path.exists(p) for p in paths.values()):
        print(f"reuse: {old_dir} lacks some of the models, embedding everything")
        return [], [], {}
    old_row = {json.loads(line)["md5"]: i for i, line in enumerate(open(old_manifest))}
    rows = [i for i, r in enumerate(records) if r["md5"] in old_row]
    source = [old_row[records[i]["md5"]] for i in rows]
    old = {}
    for m, p in paths.items():
        with np.load(p) as z:
            assert list(z["crop_names"]) == CROP_NAMES, f"{p}: different crops"
            assert len(z["embeddings"]) == sum(1 for _ in open(old_manifest)), f"{p}: stale manifest"
            old[m] = (z["embeddings"], z["img_stats"], z["stat_names"].tolist())
    return rows, source, old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--clip_models_to_use", nargs="+", required=True)
    ap.add_argument("--reuse", nargs=2, metavar=("OLD_MANIFEST", "OLD_EMBEDDINGS_DIR"))
    ap.add_argument("--batch_size", type=int, default=8, help="images per GPU batch (4 crops each)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    started = time.time()

    records = [json.loads(line) for line in open(args.manifest)]
    os.makedirs(args.out_dir, exist_ok=True)
    # model_name -> npz filename, so selection can map files back to models
    with open(os.path.join(args.out_dir, "index.json"), "w") as f:
        json.dump({m: npz_name(m) for m in args.clip_models_to_use}, f, indent=2)
    models = []
    for m in args.clip_models_to_use:
        if os.path.exists(os.path.join(args.out_dir, npz_name(m))) and not args.force:
            print(f"skip (exists): {m}")
        else:
            models.append(m)
    if not models:
        return

    reused, source, old = load_reusable(records, args.reuse, models)
    rows = sorted(set(range(len(records))) - set(reused))
    print(f"{len(records)} images: {len(reused)} reused, {len(rows)} to embed")
    # All towers at once needs ~3.5 GB free; otherwise one model per pass (same results).
    together = not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] > 5e9
    for group in ([models] if together else [[m] for m in models]):
        embeddings, stats, stat_names = (embed(records, rows, group, args.batch_size, args.workers)
                                         if rows else ({m: None for m in group}, None, None))
        for m in group:
            emb, img_stats, names = embeddings[m], stats, stat_names
            if reused:
                old_emb, old_stats, old_names = old[m]
                if emb is None:
                    emb = np.full((len(records), *old_emb.shape[1:]), np.nan, np.float32)
                if img_stats is None:
                    img_stats, names = np.full((len(records), len(old_names)), np.nan), old_names
                else:
                    img_stats = img_stats.copy()
                assert names == old_names, "img_stat features changed since the reused run"
                emb[reused] = old_emb[source]
                img_stats[reused] = old_stats[source]
            out_path = os.path.join(args.out_dir, npz_name(m))
            tmp = out_path[:-4] + ".tmp.npz"  # never leave a half-written file that would be skipped
            np.savez_compressed(tmp, embeddings=emb, crop_names=np.array(CROP_NAMES),
                                stat_names=np.array(names), img_stats=img_stats)
            os.replace(tmp, out_path)
            print(f"{m}: saved {out_path}")
        failed = np.flatnonzero(np.isnan(emb).any(axis=(1, 2)))
        if len(failed):
            print(f"{len(failed)} images failed (NaN rows): {[records[i]['source_abs'] for i in failed[:20]]}")
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
