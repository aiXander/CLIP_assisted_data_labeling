# Session summary — seed regressor set + generations

Written 2026-12-27. Goal: build a diverse seed set from ComfyUI/output for
manual scoring, fit a CLIP-embedding regressor, then hillclimb new
base-model generations against it. Data lives in
`/home/rednax/12TBHDD/Datasets/set_01/regressor/` (see its `README.md`).
All reusable scripts are in this repo's `scripts/` folder (untracked in git).

## Environment

- CLIP repo: `/home/rednax/SSD2TB/Xander_Tools/CLIP_assisted_data_labeling`
  (origin `github.com/aiXander/CLIP_assisted_data_labeling`, HEAD `df47279`,
  local was 2 commits behind upstream; not pulled).
- Python env for all CLIP work: conda `diffusers`
  (`/home/rednax/SSD2TB/miniconda3/envs/diffusers`, py3.10, torch 2.0).
  No Flask; scripts are stdlib-only where possible.
- ComfyUI: `/home/rednax/SSD2TB/Github_repos/ComfyUI`, venv `.venv` (py3.13).
  **GPU is shared with llama-server (~20.7 GB of 24 GB)** — ComfyUI must run
  `--lowvram`, and CLIP models must be loaded CPU→fp16→GPU
  (see `scripts/embed_images.py`).
- Machine: `rednax-beast`, LAN `192.168.0.202`, Tailscale `100.117.34.17`.
  MacBook `xanders-macbook-pro` (`100.90.235.47`, LAN `192.168.0.244`).

## Seed set (DONE)

- Inventory of `ComfyUI/output`: 5,846 jpg/png (28 GB), 0 unreadable.
  4,542 unique by md5 (1,304 exact duplicates). `h3_lab` (269) is
  non-scored illustrations → excluded; 18 `analysis/*.png` chart PNGs → excluded.
  Candidate pool: **4,255 unique scored images**.
- Embedded all 4,273 unique (pre-exclusion) images with 3 open_clip models
  via `utils.embedder` (4 crops + img_stat features):
  `ViT-L-14-336/openai`, `ViT-H-14/laion2b_s32b_b79k`,
  `ViT-L-14/laion2b_s32b_b82k`. Full embeddings:
  `regressor/embeddings/*.npz` + `index.json` (aligned to `manifest.jsonl`).
- `scripts/select_diverse.py`: greedy farthest-point sampling on the
  equal-weight concatenation of normalized centre_crop + square_padded_crop
  across all 3 models → **400 picks** in `regressor/seed/` (JPG ≤2048px +
  repo-format `.pt`, `seed/prompts.jsonl`, `selection.csv`, contact sheets
  `seed_sheet_*.jpg`). Pick order = most diverse first.
  - Bug found & fixed during this run: FPS initially tracked *minimum*
    similarity; must track similarity to nearest selected neighbor
    (`np.maximum`) and pick `argmin`. Also exclude `/analysis/` files.
  - Verified: `scripts/check_seed_ready.py` OK; all 400 `.pt` load through
    `_4_train_model.py`'s feature path into a uniform 5120-dim vector
    (3 models × 2 crops × dims).
- **Labeling: 238/400 seed labels saved on disk** in
  `regressor/seed.csv` (verified repeatedly). Remaining: finish labeling.
- Then train with:
  `python _4_train_model.py --train_data_dir /home/rednax/12TBHDD/Datasets/set_01/regressor --train_data_names seed --model_name seed_model --test_fraction 0.2`

## Labeling web UI

- `scripts/label_seed_web.py` — stdlib `ThreadingHTTPServer`, writes
  directly to the same CSV as `_3_label_images.py` (atomic tmp+replace,
  per-POST save). Keys 0–9 → 0.0–0.9, `.` → 1.0, arrows navigate,
  auto-advance to next unlabeled; prompt in a collapsed `<details>` below
  the score bar; `Cache-Control: no-store`; HTTP/1.1.
- Instances (both running at summary time, `--https`, self-signed cert in
  `/tmp/label_seed_web_*.pem`):
  - Seed: port **8765** → `https://192.168.0.202:8765/` /
    `https://100.117.34.17:8765/` (labels → `seed.csv`)
  - Closeups: port **8766**, `--id_pattern '^[a-z][a-z0-9_]*_\d+_00001_$'`
    → `https://192.168.0.202:8766/` /
    `https://100.117.34.17:8766/` (labels → `generations/closeups.csv`,
    not yet created — no closeup labels submitted yet)
  - Prompts for closeups come from per-file sidecar JSONs (fallback path in
    `_meta()`); seed uses `seed/prompts.jsonl`.
- **Unresolved:** the MacBook user could not load either URL despite the
  servers returning HTTP 200 on LAN and Tailscale IPs from the beast and
  the MacBook pinging back in 4 ms. Only SSH connections from the MacBook
  were visible in `ss`. Suspected browser HTTPS-first upgrade / stale
  cached error page — hence the `--https` endpoint. No server-side
  cause found. If it recurs, ask the MacBook user to run
  `curl -v https://192.168.0.202:8765/` in Terminal to isolate
  browser vs. network. (Tailscale Serve would need `sudo`, password unknown.)

## Generations (DONE)

- Original images embed full ComfyUI API graphs in PNG metadata
  (`Image.open(...).info["prompt"]`): base_turbo_fp8_scaled +
  qwen3vl_4b CLIP (type base) + wan_2.1_vae, AuraFlow shift 4,
  8 steps euler/simple cfg 1.0, base 1376×768, random-LoRA stacks.
- `scripts/generate_seed_style.py` re-implements this minimally with a
  standard `LoraLoader` chain (no LLM enhancer, no upscale pass).
  ComfyUI was started with `.venv/bin/python main.py --listen 127.0.0.1
  --port 8188 --lowvram`; it may still be running.
- Batch `templates` (12): top-scoring closeups found by zero-shot scoring
  the seed embeddings (ViT-L-336 text prompts) — `TEMPLATE_UUIDS` in the
  script. LoRA stacks extracted from each template's embedded graph and
  resampled within their min/max ranges; template prompt reused when
  usable. Note: `seed_0347`'s graph had no PowerLoraLoader → 0 LoRAs.
- Batch `closeups` (20 prompts, all Subject A, low-angle): `CLOSEUPS`
  list in the script; LoRAs = Subject A v2 (5500) + always-on pool +
  2–4 random extras.
- **Results:** `regressor/generations/templates/` — 12 PNGs, no failures.
  `regressor/generations/closeups/` — **21 PNGs**: the 20 from the run
  plus a smoke-test duplicate `bathroom_tile_55289697_00001_.png`
  (different seed; delete if exactly 20 are wanted). Each PNG has a
  sidecar `.json` (prompt, resolved LoRAs, seed). Run log: `/tmp/gen_run.log`.

## Pending / next steps

1. Label the 20 closeups via port 8766 (resolve MacBook access first if needed).
2. Finish the remaining 162 seed labels; then train the regressor (command above).
3. Embed new generations with `scripts/embed_images.py` (manifest from
   `scripts/build_manifest.py`) and score with `_5_predict_labels.py`
   / `utils.embedder.AestheticRegressor` for hillclimbing.
4. Optional: remove the smoke-test duplicate closeup; commit `scripts/`
   (and this summary) if desired.
