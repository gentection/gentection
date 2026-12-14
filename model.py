"""Shared helpers: model loading, LoRA setup, image padding, latent encoding and file matching.

Imported by train.py and restore.py. Not meant to be run directly.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BASE_MODEL = "black-forest-labs/FLUX.2-dev"

# Attention projections and MLP layers of the double-stream blocks, and the fused
# projection of the single-stream blocks. PEFT matches the pattern with re.fullmatch.
LORA_TARGETS = (r"^.*\.(?:to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out"
                r"|linear_in|linear_out|to_qkv_mlp_proj)$")

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")

# Limits of the diffusers pipeline for reference images: references above MAX_AREA
# pixels are resized, and check_image_input rejects small images and extreme aspect ratios.
MAX_AREA = 1024 * 1024
MIN_SIDE = 64
MAX_ASPECT = 8


def load_transformer(path_or_id=BASE_MODEL, dtype=torch.bfloat16):
    """Load the FLUX.2 transformer with 4-bit NF4 weights on the GPU.

    A local folder holding a saved, already quantized transformer is loaded as is. Anything
    else is treated as a base model whose `transformer` subfolder is quantized on load.
    """
    from diffusers import BitsAndBytesConfig, Flux2Transformer2DModel

    if (Path(path_or_id) / "config.json").is_file():
        transformer = Flux2Transformer2DModel.from_pretrained(str(path_or_id), torch_dtype=dtype)
    else:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=dtype)
        transformer = Flux2Transformer2DModel.from_pretrained(
            path_or_id, subfolder="transformer", quantization_config=quant, torch_dtype=dtype)
    if any(p.device.type != "cuda" for p in transformer.parameters()):
        transformer = transformer.to("cuda")
    return transformer


def build_pipeline(transformer, dtype=torch.bfloat16):
    """Assemble a Flux2Pipeline from the given transformer and the base model's VAE and scheduler.

    No text encoder is loaded: prompts are passed as precomputed embeddings.
    """
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2Pipeline

    vae = AutoencoderKLFlux2.from_pretrained(BASE_MODEL, subfolder="vae").to(dtype).to("cuda")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")
    return Flux2Pipeline(scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=None,
                         transformer=transformer)


def expected_lora_modules(transformer):
    """Number of layers LORA_TARGETS adapts: 12 per double-stream block, 1 per single-stream block."""
    return 12 * len(transformer.transformer_blocks) + len(transformer.single_transformer_blocks)


def lora_module_names(model):
    """Names of the modules that carry a LoRA adapter."""
    return {n.rsplit(".lora_A", 1)[0] for n, _ in model.named_modules() if n.endswith("lora_A")}


def add_lora(transformer, rank, alpha):
    """Wrap the transformer with a fresh trainable LoRA adapter and check its coverage."""
    from peft import LoraConfig, get_peft_model

    expected = expected_lora_modules(transformer)
    config = LoraConfig(r=rank, lora_alpha=alpha, target_modules=LORA_TARGETS,
                        lora_dropout=0.0, bias="none")
    model = get_peft_model(transformer, config, autocast_adapter_dtype=False)
    found = len(lora_module_names(model))
    if found != expected:
        raise RuntimeError(f"LoRA adapted {found} modules, expected {expected}")
    frozen_trainable = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    if frozen_trainable:
        raise RuntimeError(f"non-LoRA parameters are trainable, e.g. {frozen_trainable[:3]}")
    return model


def load_lora(transformer, lora_dir):
    """Attach a trained PEFT adapter folder to the transformer (in place) for inference."""
    from peft import PeftModel

    if not (Path(lora_dir) / "adapter_config.json").is_file():
        raise FileNotFoundError(f"no adapter_config.json in {lora_dir}")
    model = PeftModel.from_pretrained(transformer, str(lora_dir), autocast_adapter_dtype=False)
    model.eval()
    return model


def load_rgb(path):
    """Open an image file as an RGB PIL image."""
    with Image.open(path) as im:
        return im.convert("RGB")


def pad_to_multiple(img, multiple=16):
    """Edge-replicate pad a PIL image on the bottom and right up to the next multiple.

    Original pixels keep their coordinates, so cropping the result to the input size undoes it.
    """
    w, h = img.size
    pw, ph = -w % multiple, -h % multiple
    if pw == 0 and ph == 0:
        return img
    a = np.asarray(img)
    pad = [(0, ph), (0, pw)] + [(0, 0)] * (a.ndim - 2)
    return Image.fromarray(np.pad(a, pad, mode="edge"))


def padded_size(w, h, multiple=16):
    """Size of a (w, h) image after pad_to_multiple."""
    return w + (-w % multiple), h + (-h % multiple)


def check_size(w, h, name=""):
    """Raise if a padded (w, h) image would be resized or rejected by the pipeline."""
    if w * h > MAX_AREA:
        raise ValueError(
            f"{name}: padded size {w}x{h} has {w * h} pixels. The pipeline resizes reference images "
            f"above {MAX_AREA} pixels (for example 1024x1024), which would misalign them with the "
            f"output. Use images of at most {MAX_AREA} pixels after padding to a multiple of 16.")
    if min(w, h) < MIN_SIDE or max(w / h, h / w) > MAX_ASPECT:
        raise ValueError(f"{name}: padded size {w}x{h} is not supported (each side must be at "
                         f"least {MIN_SIDE} pixels and the aspect ratio at most {MAX_ASPECT}:1)")


@torch.no_grad()
def encode_image(pipe, pixels):
    """Encode a (1, 3, H, W) pixel tensor in [-1, 1] into packed, normalised latent tokens.

    Returns (tokens of shape (1, H/16 * W/16, 128), position ids of shape (1, N, 4)). The ids
    are those of the generated image: T=0, with the (H, W) grid of the latent.
    """
    vae = pipe.vae
    lat = vae.encode(pixels.to(vae.device, vae.dtype)).latent_dist.mode()
    lat = pipe._patchify_latents(lat)
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    lat = (lat - mean) / std.to(lat.device, lat.dtype)
    ids = pipe._prepare_latent_ids(lat).to(lat.device)
    return pipe._pack_latents(lat), ids


def load_prompt_embeds(path, device="cuda", dtype=torch.bfloat16):
    """Load the prompt embeddings written by encode_prompt.py. Returns (prompt_embeds, text_ids)."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"prompt embeddings not found: {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    return data["prompt_embeds"].to(device, dtype), data["text_ids"].to(device)


def list_images(folder):
    """Map filename stem -> path for every .png/.jpg/.jpeg file in a folder."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"not a folder: {folder}")
    out = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            if p.stem in out:
                raise ValueError(f"two images share the stem '{p.stem}' in {folder}")
            out[p.stem] = p
    if not out:
        raise FileNotFoundError(f"no .png/.jpg/.jpeg images in {folder}")
    return out


def check_image_sizes(items):
    """Raise if the images of a stem differ in size or the pipeline would resize or reject them.

    `items` is the list returned by match_by_stem.
    """
    for stem, paths in items:
        sizes = set()
        for p in paths:
            with Image.open(p) as im:
                sizes.add(im.size)
        if len(sizes) != 1:
            raise ValueError(f"'{stem}': images differ in size across folders: {sorted(sizes)}")
        check_size(*padded_size(*sizes.pop()), name=stem)


def match_by_stem(primary, *others):
    """Pair every image of `primary` with the image of the same stem in each other folder.

    Returns a sorted list of (stem, [path_primary, path_other, ...]). Raises if any is missing.
    """
    first = list_images(primary)
    rest = [list_images(f) for f in others]
    items = []
    for stem, path in first.items():
        paths = [path]
        for folder, imgs in zip(others, rest):
            if stem not in imgs:
                raise FileNotFoundError(f"no image with stem '{stem}' in {folder}")
            paths.append(imgs[stem])
        items.append((stem, paths))
    return items
