"""Score a single fresh (unembedded) image: embed + regress.

Embeds centre_crop + square_padded_crop with each of the 3 CLIP models
(one at a time, CPU -> fp16 -> GPU, freed between models), concatenates
in the regressor's clip_models/crop_names order, and runs the regressor.
Raw sigmoid score is denormalised with label_min/label_max from the
model .json (0..0.8 label scale).

Usage (from the repo root, conda `diffusers`):
  python scripts/predict_one.py --image /path/to/fresh_image.png
  python scripts/predict_one.py --image /path/to/fresh_image.png \
      --model_json results/seed_model/<model>.json
"""
import argparse, gc, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
import torch
from utils.embedder import CLIP_Model, CustomImageDataset  # noqa: E402
import utils.nn_model  # noqa: E402,F401  (needed to unpickle the regressor)

DEFAULT_MODEL_JSON = ("results/seed_model/"
                      "seed_model_combined_2026-12-27_18:24:53_816_imgs_57_epochs.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model_json", default=DEFAULT_MODEL_JSON)
    args = ap.parse_args()

    info = json.load(open(args.model_json))
    cfg = info["config"]
    assert not cfg["use_img_stats"] and not cfg["standardize"], "predict_one expects raw crop features"
    pil = Image.open(args.image).convert("RGB")

    parts = []
    for name in info["clip_models"]:
        enc = CLIP_Model(name, device="cpu")
        if torch.cuda.is_available():
            enc.device = torch.device("cuda"); enc.precision = "fp16"
            enc.clip_model = enc.clip_model.half().to(enc.device)
        ds = CustomImageDataset([args.image], enc.img_resolution, cfg["crops"], enc.device)
        crops, _ = ds.extract_crops(pil)
        parts.append(enc.pt_imgs_to_features(crops).cpu().flatten())
        del enc, ds; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    x = torch.cat(parts, dim=0).float().unsqueeze(0)

    model_path = os.path.join(os.path.dirname(args.model_json), info["model_file"])
    model = torch.load(model_path, map_location="cpu").eval()
    with torch.no_grad():
        raw = model(x).item()
    score = raw * (info["label_max"] - info["label_min"]) + info["label_min"]
    print(f"{args.image}: raw={raw:.4f}  score={score:.4f}  (0-0.8 label scale)")


if __name__ == "__main__":
    main()
