# Gentection: Generative Priors for Label-Free Multi-Sensor Detection

Alon Levy, Dov Danon, Lior Wayn, Nathaniel Shimoni, Rimon Shy Molakandov, Amit H. Bermano

[Project page](https://gentection.github.io) | [Paper](#) | [Weights](https://huggingface.co/gentection/gentection)

![Teaser](assets/teaser.png)

Gentection restores a degraded image with a large pretrained generative model before
detection. A small LoRA adapts a frozen generative prior ([FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev)) to the degradation using unlabeled pairs
of clean and degraded images, optionally guided by a second aligned image such as depth or
infrared. At test time the same input is restored several times with different noise
seeds, a frozen detector runs on every restoration, and the detections are fused.

## Install

```bash
pip install -r requirements.txt
```

## Data layout

Images are matched across folders by file name.

```
data/
  clean/      0001.png  0002.png  ...   # training targets
  degraded/   0001.png  0002.png  ...   # same size as the clean image
  reference/  0001.png  0002.png  ...   # optional second image, aligned to the degraded one
```

## Usage

**1. Encode the prompt (once).** The text encoder is used only here.

```bash
python encode_prompt.py --out prompt.pt --prompt "Remove all fog, mist and atmospheric \
scattering from this photograph. Restore perfect visibility with sharp details, natural \
colors and the original lighting. Keep every object exactly in place."
```

**2. Train the adapter.**

```bash
# degraded image only
python train.py --clean data/clean --degraded data/degraded \
    --prompt-embeds prompt.pt --out runs/rgb

# with a second reference, blanking the degraded image for 15% of the samples
python train.py --clean data/clean --degraded data/degraded --reference data/reference \
    --blank-degraded-prob 0.15 --prompt-embeds prompt.pt --out runs/rgb_ref
```

**3. Restore each test image K times.**

```bash
python restore.py --degraded test/degraded --lora runs/rgb/lora_step3000 \
    --prompt-embeds prompt.pt --out restored --k 3
```

Add `--reference test/reference` for an adapter trained with a second reference.
The restorations are written to `restored/seed0`, `restored/seed1`, ...

**4. Detect on every restoration.**

```bash
for s in 0 1 2; do
    python detect.py --images restored/seed$s --weights yolo26x.pt --out preds_seed$s.json
done
```

**5. Fuse the detections.** The per-seed files are the inputs and `--out` is the fused result.

```bash
python fuse.py preds_seed0.json preds_seed1.json preds_seed2.json --out fused.json
```

Boxes of the same class are clustered by overlap. The fused box is the score-weighted mean
of its members and the fused confidence is their noisy-or, `1 - prod(1 - s_k)`.

**6. Score (optional).** Ground truth in COCO format.

```bash
python score.py --gt annotations.json --preds fused.json
```

## Predictions format

`detect.py` and `fuse.py` write, and `fuse.py` and `score.py` read, the same JSON:

```
{"<image name without extension>": [[x1, y1, x2, y2, score, class_index], ...], ...}
```

You can use any detector by writing its output in this format.

## Citation

```bibtex
@article{gentection,
  author = {Levy, Alon and Danon, Dov and Wayn, Lior and Shimoni, Nathaniel and Shy Molakandov, Rimon and Bermano, Amit H.},
  title  = {Gentection: Generative Priors for Label-Free Multi-Sensor Detection},
  year   = {2026},
}
```

## License

The code is released under the [MIT License](LICENSE). The code depends on FLUX.2-dev and other
libraries, which have their own licenses that must also be followed.
