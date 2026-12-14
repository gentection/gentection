"""Encode a text prompt once with the FLUX.2 text encoder and save the embeddings.

Training and restoration then run without loading the text encoder.

Usage:
    python encode_prompt.py --prompt "Remove the degradation from this photograph." --out prompt.pt
"""
import argparse
import os

# A single forward pass: graph compilation would never pay off.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch  # noqa: E402

from model import BASE_MODEL  # noqa: E402


def main():
    """Parse arguments, encode the prompt and write {"prompt_embeds", "text_ids"} to --out."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prompt", required=True, help="text prompt to encode")
    ap.add_argument("--out", required=True, help="output .pt file")
    args = ap.parse_args()

    from diffusers import Flux2Pipeline

    pipe = Flux2Pipeline.from_pretrained(BASE_MODEL, transformer=None, vae=None,
                                         torch_dtype=torch.bfloat16)
    # The text encoder does not fit on most single GPUs, so it is streamed through module by module.
    pipe.enable_sequential_cpu_offload()
    with torch.no_grad():
        prompt_embeds, text_ids = pipe.encode_prompt(args.prompt, device="cuda")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"prompt_embeds": prompt_embeds.cpu(), "text_ids": text_ids.cpu()}, args.out)
    print(f"saved {args.out}: prompt_embeds {tuple(prompt_embeds.shape)}, "
          f"text_ids {tuple(text_ids.shape)}")


if __name__ == "__main__":
    main()
