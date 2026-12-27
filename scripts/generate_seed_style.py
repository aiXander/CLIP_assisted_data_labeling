"""Generate new images in the style of the seed set, via ComfyUI HTTP API.

Two batches:
  templates — LoRA stacks resampled (within the ranges found in the
              original graphs) from the top-scoring closeup seed images;
              their own prompt is reused when usable.
  closeups  — 20 hand-written scenes: Subject A, low-angle closeups.

Base graph mirrors the originals: base_turbo_fp8_scaled + qwen3vl_4b
CLIP (type base) + wan_2.1_vae, ModelSamplingAuraFlow shift 4,
8 steps, euler/simple, cfg 1.0, ConditioningZeroOut negative. No LLM
prompt enhancer and no upscale pass (base 1376x768 only).

Usage:
  python scripts/generate_seed_style.py --only all --out_dir <dir>
  python scripts/generate_seed_style.py --only closeups --limit 1  # smoke test
"""
import argparse
import json
import os
import random
import shutil
import time
import urllib.request

from PIL import Image

COMFY_OUTPUT = "/home/rednax/SSD2TB/Github_repos/ComfyUI/output"
SEED_PROMPTS = "/home/rednax/12TBHDD/Datasets/set_01/regressor/seed/prompts.jsonl"

# Top-scoring closeups from zero-shot scoring of the seed embeddings.
TEMPLATE_UUIDS = ["seed_0289", "seed_0393", "seed_0347", "seed_0237",
                  "seed_0333", "seed_0386", "seed_0328", "seed_0244",
                  "seed_0236", "seed_0053", "seed_0065", "seed_0171"]

FALLBACK_CLOSEUPS = [
    "Subject A. Extreme close-up from directly above, face filling the "
    "whole frame, looking up at the camera, candid amateur photograph, "
    "harsh flash.",
    "Subject A. Macro close-up, head thrown back, mouth open, eyes "
    "closed, hands beside the head, unfiltered candid photo.",
    "Subject A. Low camera inches from the face as they lie on the floor, "
    "mouth open, smiling, candid amateur phone photo.",
    "Subject A. Extreme close-up, camera pressed into the face, mouth "
    "open wide, candid flash photograph.",
]

# (name, prompt) — all: Subject A, low-angle.
CLOSEUPS = [
    ("bathroom_tile", "Subject A, lying on a wet bathroom tile floor, "
     "looking up at the camera, candid flash photograph."),
    ("kitchen_floor", "Subject A sprawled on a kitchen floor between "
     "open cupboard doors, looking up at the camera, candid photo."),
    ("bedroom_carpet", "Subject A lying on a bedroom carpet, "
     "looking up at the camera, candid photograph."),
    ("hotel_hallway", "Subject A on their back in a hotel hallway, "
     "looking up at the camera, candid flash photo."),
    ("office_floor", "Subject A lying on an office floor under a desk, "
     "looking up at the camera, candid photo."),
    ("gym_mat", "Subject A on their back on a gym mat, "
     "looking up at the camera, candid flash photograph."),
    ("pool_deck", "Subject A lying on a pool deck, "
     "looking up at the camera, candid poolside photo."),
    ("beach_sand", "Subject A on their back in wet sand, "
     "looking up at the camera, candid beach photo."),
    ("train_floor", "Subject A lying on a train carriage floor, "
     "looking up at the camera, candid flash photo."),
    ("car_footwell", "Subject A in the footwell of a parked car, "
     "looking up at the camera, candid photo."),
    ("elevator_floor", "Subject A on the floor of an elevator, "
     "looking up at the camera, candid flash photograph."),
    ("laundry_room", "Subject A lying between washing machines, "
     "looking up at the camera, candid photo."),
    ("motel_bathroom", "Subject A on a motel bathroom floor, "
     "looking up at the camera, candid flash photograph."),
    ("rooftop", "Subject A on a rooftop, "
     "looking up at the camera, candid photo."),
    ("stage_floor", "Subject A on their back on a stage floor under "
     "harsh lights, looking up at the camera, candid flash photograph."),
    ("hospital_corridor", "Subject A lying on a hospital corridor floor, "
     "looking up at the camera, candid flash photo."),
    ("supermarket_floor", "Subject A on a supermarket floor between "
     "shelves, looking up at the camera, candid photograph."),
    ("locker_room", "Subject A on a locker room floor, "
     "looking up at the camera, candid flash photo."),
    ("balcony_tiles", "Subject A lying on balcony tiles, "
     "looking up at the camera, candid flash photograph."),
    ("warehouse_concrete", "Subject A on warehouse concrete, "
     "looking up at the camera, candid photo."),
]

# Closeup LoRA pool: (file, min, max) — subject identity is mandatory.
SUBJECT_LORA = "loras/subject_a_v2_000005500.safetensors"
CLOSEUP_ALWAYS = [
    ("loras/closeup.safetensors", 0.4, 0.9),
    ("loras/style_a.safetensors", 0.5, 1.0),
    ("loras/expressive_portrait.safetensors", 0.3, 0.9),
    ("loras/realistic-slider.safetensors", 0.5, 2.5),
    ("loras/detail-slider.safetensors", 0.3, 0.8),
    ("loras/prompt_expansion.safetensors", 0.8, 1.0),
]
CLOSEUP_EXTRAS = [
    ("loras/texture_as_material.safetensors", 0.2, 0.7),
    ("loras/closeup_face.safetensors", 0.3, 0.9),
    ("loras/dramatic_style.safetensors", 0.3, 1.0),
    ("loras/centered_portrait.safetensors", 0.3, 0.9),
    ("loras/low_angle.safetensors", 0.3, 0.9),
    ("loras/accessories_pack.safetensors", 0.2, 0.85),
    ("loras/large_scale.safetensors", 0.2, 0.6),
    ("loras/low_detail.safetensors", 0.2, 0.7),
    ("loras/expressions.safetensors", 0.2, 0.8),
    ("loras/style_helper.safetensors", 0.2, 0.75),
]


def http(method, url, body=None):
    req = urllib.request.Request(url, method=method,
                                 data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def lora_exists(name):
    return os.path.isfile(os.path.join(COMFY_OUTPUT, "..", "models", "loras", name)) \
        or os.path.isfile("/home/rednax/SSD2TB/Github_repos/ComfyUI/models/loras/" + name)


def sample_stack(entries, rng):
    """entries: (file, lo, hi) -> {file: strength} for files that exist."""
    out = {}
    for name, lo, hi in entries:
        if not lora_exists(name):
            print(f"  !! missing LoRA, skipping: {name}")
            continue
        out[name] = round(rng.uniform(lo, hi), 2)
    return out


def template_stack(uuid, rng):
    """Extract LoRA entries (with min/max) from a seed image's embedded graph."""
    seed = {r["uuid"]: r for r in
            (json.loads(l) for l in open(SEED_PROMPTS))}[uuid]
    graph = json.loads(Image.open(COMFY_OUTPUT + "/" + seed["source_rel"]).info["prompt"])
    entries = []
    for node in graph.values():
        if node["class_type"] == "PowerLoraLoader":
            for v in node["inputs"].values():
                if isinstance(v, dict) and "lora" in v and v.get("on"):
                    lo, hi = v.get("min"), v.get("max")
                    if lo is None and hi is None:
                        lo = hi = float(v.get("strength", 1.0))
                    entries.append((v["lora"], float(lo), float(hi)))
    return sample_stack(entries, rng), seed


def build_graph(prompt, loras, seed, width, height, prefix):
    """Minimal base graph with a standard LoraLoader chain."""
    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "base_turbo_fp8_scaled.safetensors", "weight_dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen3vl_4b_int8.safetensors",
            "type": "base", "device": "default"}},
        "16": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
    }
    model, clip, next_id = ["1", 0], ["3", 0], 100  # keep clear of fixed ids
    for name, strength in loras.items():
        graph[str(next_id)] = {"class_type": "LoraLoader", "inputs": {
            "lora_name": name, "strength_name": 1.0,
            "strength_model": strength, "strength_clip": strength,
            "model": model, "clip": clip}}
        model, clip = [str(next_id), 0], [str(next_id), 1]
        next_id += 1
    graph["20"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip}}
    graph["21"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["20", 0]}}
    graph["22"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {
        "shift": 4.0, "sampling": "flow", "model": model}}
    graph["23"] = {"class_type": "EmptyLatentImage", "inputs": {
        "width": width, "height": height, "batch_size": 1}}
    graph["24"] = {"class_type": "KSampler", "inputs": {
        "seed": seed, "steps": 8, "cfg": 1.0, "sampler_name": "euler",
        "scheduler": "simple", "denoise": 1.0, "model": ["22", 0],
        "positive": ["20", 0], "negative": ["21", 0], "latent_image": ["23", 0]}}
    graph["25"] = {"class_type": "VAEDecode", "inputs": {
        "samples": ["24", 0], "vae": ["16", 0]}}
    graph["26"] = {"class_type": "SaveImage", "inputs": {
        "filename_prefix": prefix, "images": ["25", 0]}}
    return graph


def generate(base_url, prompt, loras, seed, width, height, prefix, out_dir, meta):
    graph = build_graph(prompt, loras, seed, width, height, prefix)
    prompt_id = http("POST", f"{base_url}/prompt", {"prompt": graph})["prompt_id"]
    for _ in range(120):  # up to ~10 min
        time.sleep(5)
        hist = http("GET", f"{base_url}/history/{prompt_id}")
        if prompt_id in hist:
            for node_out in hist[prompt_id]["outputs"].values():
                for img in node_out.get("images", []):
                    src = os.path.join(COMFY_OUTPUT, img["subfolder"],
                                       img["filename"]) if img.get("subfolder") else \
                        os.path.join(COMFY_OUTPUT, img["filename"])
                    dst = os.path.join(out_dir, img["filename"])
                    if os.path.isfile(src) and os.path.abspath(src) != os.path.abspath(dst):
                        shutil.copy(src, dst)
                    with open(os.path.splitext(dst)[0] + ".json", "w") as f:
                        json.dump(meta, f, indent=2)
                    return dst
            break
    raise RuntimeError(f"no output for prompt {prompt_id}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://127.0.0.1:8188")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--only", choices=["templates", "closeups", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--width", type=int, default=1376)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    rng = random.Random(args.seed or random.randint(0, 2**31 - 1))
    print(f"seed rng: {rng.random():.6f} (seed={args.seed})")

    jobs = []
    if args.only in ("templates", "all"):
        for uuid in TEMPLATE_UUIDS:
            loras, seed_rec = template_stack(uuid, rng)
            prompt = seed_rec["prompt"]
            if len(prompt) < 150 or "I confirm that this image was created by AI" in prompt:
                prompt = FALLBACK_CLOSEUPS[len(jobs) % len(FALLBACK_CLOSEUPS)]
            jobs.append(("templates", f"{uuid}", prompt, loras))
    if args.only in ("closeups", "all"):
        for name, prompt in CLOSEUPS:
            entries = [(SUBJECT_LORA, 0.95, 1.0)] + CLOSEUP_ALWAYS \
                + rng.sample(CLOSEUP_EXTRAS, rng.randint(2, 4))
            jobs.append(("closeups", name, prompt, sample_stack(entries, rng)))
    if args.limit:
        jobs = jobs[:args.limit]

    for sub, tag, prompt, loras in jobs:
        out_dir = os.path.join(args.out_dir, sub)
        os.makedirs(out_dir, exist_ok=True)
        seed = rng.randint(1, 2**31 - 1)
        print(f"[{sub}/{tag}] seed={seed} loras={len(loras)} :: {prompt[:90]}...")
        try:
            dst = generate(args.base_url, prompt, loras, seed, args.width,
                           args.height, f"gen/{sub}/{tag}_{seed}",
                           out_dir, {"tag": tag, "prompt": prompt, "loras": loras,
                                     "seed": seed, "width": args.width,
                                     "height": args.height,
                                     "base": "base_turbo_fp8_scaled"})
            print(f"  -> {dst}")
        except Exception as e:
            print(f"  FAILED {tag}: {e}")


if __name__ == "__main__":
    main()
