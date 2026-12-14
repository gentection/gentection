"""Train a LoRA on FLUX.2 that restores degraded images.

The degraded image is given to the frozen 4-bit transformer as a reference image, and an
optional second, pixel-aligned reference (for example depth or infrared rendered as an
image) as a second one. The adapter learns to generate the clean image from noise with the
flow-matching objective. Images are matched across folders by filename stem and trained at
their own resolution, padded to a multiple of 16.

Usage:
    python train.py --clean data/clean --degraded data/degraded [--reference data/depth] \
        --prompt-embeds prompt.pt --out runs/lora
"""
import argparse
import csv
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from model import (BASE_MODEL, add_lora, build_pipeline, check_image_sizes, encode_image, load_prompt_embeds,
                   load_rgb, load_transformer, match_by_stem, pad_to_multiple)


def parse_args():
    """Command-line arguments."""
    ap = argparse.ArgumentParser(description="Train a restoration LoRA on FLUX.2.")
    ap.add_argument("--clean", required=True, help="folder of clean target images")
    ap.add_argument("--degraded", required=True, help="folder of degraded images (same stems)")
    ap.add_argument("--reference", default=None, help="optional folder of aligned second references")
    ap.add_argument("--prompt-embeds", required=True, help=".pt file written by encode_prompt.py")
    ap.add_argument("--out", required=True, help="output folder for checkpoints and logs")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default: the rank)")
    ap.add_argument("--steps", type=int, default=3000, help="optimizer steps")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=100, help="linear warmup steps")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--blank-degraded-prob", type=float, default=0.0,
                    help="probability of replacing the degraded reference with a black image "
                         "(requires --reference)")
    ap.add_argument("--transformer", default=BASE_MODEL,
                    help="base model id, or a folder with a saved 4-bit transformer")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-resume", action="store_true", help="ignore an existing resume.pt")
    args = ap.parse_args()
    if args.alpha is None:
        args.alpha = args.rank
    if not 0.0 <= args.blank_degraded_prob <= 1.0:
        raise ValueError("--blank-degraded-prob must be between 0 and 1")
    if args.blank_degraded_prob > 0 and not args.reference:
        raise ValueError("--blank-degraded-prob needs --reference: without it nothing would be left")
    return args


def find_samples(clean_dir, degraded_dir, reference_dir=None):
    """Match (degraded, clean[, reference]) paths by stem and check that their sizes agree."""
    folders = [degraded_dir, clean_dir] + ([reference_dir] if reference_dir else [])
    items = match_by_stem(*folders)
    check_image_sizes(items)
    return items


class RestorationPairs(torch.utils.data.Dataset):
    """Samples (clean, degraded[, reference]) as (3, H, W) tensors in [-1, 1], padded to a multiple of 16."""

    def __init__(self, items, image_processor):
        self.items = items
        self.image_processor = image_processor

    def __len__(self):
        return len(self.items)

    def _load(self, path):
        img = pad_to_multiple(load_rgb(path))
        return self.image_processor.preprocess(img, height=img.height, width=img.width)[0]

    def __getitem__(self, i):
        _, (degraded, clean, *reference) = self.items[i]
        return tuple(self._load(p) for p in [clean, degraded] + reference)


def check_position_ids(target_ids, ref_ids, n_refs):
    """Raise unless the generated image sits at T=0 and reference i at T=10*(i+1), on the same grid."""
    n = target_ids.shape[1]
    want = torch.arange(1, n_refs + 1).repeat_interleave(n) * 10
    ok = (ref_ids.shape[1] == n * n_refs
          and not target_ids[0, :, 0].any()
          and torch.equal(ref_ids[0, :, 0].cpu().long(), want)
          and torch.equal(ref_ids[0, :, 1:].cpu().long(), target_ids[0, :, 1:].cpu().long().repeat(n_refs, 1)))
    if not ok:
        raise RuntimeError("unexpected position ids: the generated image must be at T=0 and the "
                           "references at T=10, 20 on the same spatial grid")


def save_checkpoint(out, step, model, opt, sched, gen, blank_gen, loss_ema):
    """Save the adapter as lora_step{step}/ and the training state as resume.pt (atomically)."""
    model.save_pretrained(out / f"lora_step{step}")
    state = {
        "step": step, "loss_ema": loss_ema,
        "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
        "noise_rng": gen.get_state(), "blank_rng": blank_gen.get_state(),
    }
    tmp = out / "resume.pt.tmp"
    torch.save(state, tmp)
    os.replace(tmp, out / "resume.pt")


def resume(out, model, opt, sched, gen, blank_gen):
    """Restore adapter weights and training state from out/resume.pt. Returns (step, loss_ema)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
    weights = out / f"lora_step{state['step']}" / "adapter_model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"resume.pt points to step {state['step']} but {weights} is missing")
    result = set_peft_model_state_dict(model, load_file(str(weights)))
    if getattr(result, "unexpected_keys", None):
        raise RuntimeError(f"adapter weights do not match the model: {result.unexpected_keys[:3]}")
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    gen.set_state(state["noise_rng"])
    blank_gen.set_state(state["blank_rng"])
    print(f"resumed from step {state['step']}", flush=True)
    return state["step"], state["loss_ema"]


def main():
    """Train the adapter."""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "resume.pt").exists() and not args.no_resume:
        done = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)["step"]
        if done >= args.steps:
            print(f"training already finished ({done} steps)")
            return
    items = find_samples(args.clean, args.degraded, args.reference)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    if not torch.cuda.is_available():
        raise RuntimeError("training needs a CUDA GPU")

    from diffusers.image_processor import VaeImageProcessor

    device, dtype = "cuda", torch.bfloat16
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    blank_gen = torch.Generator().manual_seed(args.seed + 1)

    transformer = load_transformer(args.transformer, dtype)
    pipe = build_pipeline(transformer, dtype)
    image_processor = VaeImageProcessor(vae_scale_factor=pipe.vae_scale_factor * 2)
    prompt_embeds, text_ids = load_prompt_embeds(args.prompt_embeds, device, dtype)

    model = add_lora(transformer, args.rank, args.alpha)
    model.enable_gradient_checkpointing()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{len(items)} training samples, {sum(p.numel() for p in params) / 1e6:.1f}M trainable "
          f"parameters", flush=True)

    loader = torch.utils.data.DataLoader(RestorationPairs(items, image_processor), batch_size=1,
                                         shuffle=True, num_workers=args.num_workers, drop_last=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    warmup = max(1, args.warmup)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / warmup))
    step, loss_ema = 0, None
    if (out / "resume.pt").exists() and not args.no_resume:
        step, loss_ema = resume(out, model, opt, sched, gen, blank_gen)

    log_path = out / "loss_log.csv"
    new_log = not log_path.exists() or log_path.stat().st_size == 0
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "loss", "lr"])

    accum, ids_checked = 0, False
    batches = iter(loader)
    while step < args.steps:
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)
        clean, degraded, *reference = batch
        p_blank = args.blank_degraded_prob
        if p_blank > 0 and float(torch.rand((), generator=blank_gen)) < p_blank:
            degraded = torch.full_like(degraded, -1.0)  # an all-black image after preprocessing
        refs = [degraded] + reference

        x0, x0_ids = encode_image(pipe, clean)
        with torch.no_grad():
            # The pipeline places reference i at position T=10*(i+1). The target is at T=0.
            ref_latents, ref_ids = pipe.prepare_image_latents(
                [r.to(device, dtype) for r in refs], 1, gen, device, dtype)
        if not ids_checked:
            check_position_ids(x0_ids, ref_ids, len(refs))
            ids_checked = True

        noise = torch.randn(x0.shape, generator=gen, device=device, dtype=dtype)
        sigma = torch.sigmoid(torch.randn(x0.shape[0], device=device, dtype=dtype))
        s = sigma.view(-1, 1, 1)
        x_t = (1.0 - s) * x0 + s * noise
        hidden = torch.cat([x_t, ref_latents], dim=1)
        ids = torch.cat([x0_ids, ref_ids], dim=1)
        guidance = torch.ones(x0.shape[0], device=device, dtype=dtype)
        hidden.requires_grad_(True)
        pred = model(hidden_states=hidden, encoder_hidden_states=prompt_embeds, timestep=sigma,
                     img_ids=ids, txt_ids=text_ids, guidance=guidance, return_dict=False)[0]
        pred = pred[:, :x_t.shape[1]]  # drop the reference tokens
        loss = F.mse_loss(pred.float(), (noise - x0).float()) / args.grad_accum
        loss.backward()
        accum += 1
        if accum < args.grad_accum:
            continue

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        accum = 0
        step += 1

        loss_value = loss.item() * args.grad_accum
        loss_ema = loss_value if loss_ema is None else 0.98 * loss_ema + 0.02 * loss_value
        lr = sched.get_last_lr()[0]
        log.writerow([step, f"{loss_value:.5f}", f"{lr:.3e}"])
        if step % 20 == 0:
            log_file.flush()
            print(f"step {step}/{args.steps}  loss {loss_value:.4f}  smoothed {loss_ema:.4f}  "
                  f"lr {lr:.2e}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(out, step, model, opt, sched, gen, blank_gen, loss_ema)
            print(f"saved {out / f'lora_step{step}'}", flush=True)
    log_file.close()


if __name__ == "__main__":
    main()
