"""Restore degraded images with FLUX.2 and a trained LoRA, K times with different seeds.

Each image is generated from noise conditioned on the degraded
image (and the optional aligned reference image) and
saved as out/seed{s}/<stem>.png. Existing outputs are skipped, so an interrupted run can be
restarted with the same command.

Usage:
    python restore.py --degraded data/degraded [--reference data/depth] --lora runs/lora/lora_step3000 \
        --prompt-embeds prompt.pt --out restored --k 3
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from model import (BASE_MODEL, build_pipeline, check_image_sizes, load_lora, load_prompt_embeds, load_rgb,
                   load_transformer, match_by_stem, pad_to_multiple)


def parse_args():
    """Command-line arguments."""
    ap = argparse.ArgumentParser(description="Restore degraded images with FLUX.2 and a LoRA.")
    ap.add_argument("--degraded", required=True, help="folder of degraded images")
    ap.add_argument("--reference", default=None,
                    help="optional folder of aligned second references (same stems), required if "
                         "the LoRA was trained with one")
    ap.add_argument("--lora", required=True, help="PEFT adapter folder written by train.py")
    ap.add_argument("--prompt-embeds", required=True, help=".pt file written by encode_prompt.py")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--k", type=int, default=3, help="number of restorations per image (seeds)")
    ap.add_argument("--steps", type=int, default=8, help="denoising steps")
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0, help="first seed (seeds are seed .. seed+k-1)")
    ap.add_argument("--transformer", default=BASE_MODEL,
                    help="base model id, or a folder with a saved 4-bit transformer")
    return ap.parse_args()


def restore_one(pipe, paths, seed, args, prompt_embeds):
    """Restore one image with one seed. Returns a PIL image at the input's original size."""
    images = [load_rgb(p) for p in paths]
    w, h = images[0].size
    refs = [pad_to_multiple(im) for im in images]
    pw, ph = refs[0].size
    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        out = pipe(image=refs, prompt_embeds=prompt_embeds, height=ph, width=pw,
                   num_inference_steps=args.steps, guidance_scale=args.guidance,
                   generator=generator).images[0]
    arr = np.asarray(out)
    if not np.isfinite(arr.astype(np.float32)).all():
        raise RuntimeError("the pipeline returned non-finite values")
    if int(arr.max()) == int(arr.min()):
        raise RuntimeError(f"the pipeline returned a constant image (value {int(arr.min())})")
    if out.size != (pw, ph):
        raise RuntimeError(f"output size {out.size} differs from the requested {(pw, ph)}")
    return out.crop((0, 0, w, h))


def main():
    """Restore every degraded image K times."""
    args = parse_args()
    folders = [args.degraded] + ([args.reference] if args.reference else [])
    items = match_by_stem(*folders)
    check_image_sizes(items)
    if not torch.cuda.is_available():
        raise RuntimeError("restoration needs a CUDA GPU")
    seeds = range(args.seed, args.seed + args.k)
    out = Path(args.out)
    todo = [(s, stem) for s in seeds for stem, _ in items
            if not (out / f"seed{s}" / f"{stem}.png").exists()]
    print(f"{len(items)} images x {args.k} seeds, {len(todo)} to render", flush=True)
    if not todo:
        return

    dtype = torch.bfloat16
    transformer = load_transformer(args.transformer, dtype)
    pipe = build_pipeline(transformer, dtype)
    load_lora(transformer, args.lora)
    pipe.set_progress_bar_config(disable=True)
    prompt_embeds, _ = load_prompt_embeds(args.prompt_embeds, "cuda", dtype)

    done = 0
    for s in seeds:
        seed_dir = out / f"seed{s}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for stem, paths in items:
            path = seed_dir / f"{stem}.png"
            if path.exists():
                continue
            img = restore_one(pipe, paths, s, args, prompt_embeds)
            tmp = seed_dir / f".{stem}.tmp.png"
            img.save(tmp)
            os.replace(tmp, path)
            done += 1
            print(f"[{done}/{len(todo)}] {path}", flush=True)


if __name__ == "__main__":
    main()
