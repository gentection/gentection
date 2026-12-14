"""Score a predictions file against COCO-format ground truth with pycocotools.

Reports mAP50-95, mAP50 and AP for small, medium and large objects.

Usage: python score.py --gt annotations.json --preds preds.json
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

METRICS = ("mAP50-95", "mAP50", "AP_small", "AP_medium", "AP_large")


def to_coco_results(preds, gt):
    """Convert {stem: [[x1, y1, x2, y2, score, class], ...]} to COCO result dicts."""
    stem_to_id = {Path(img["file_name"]).stem: img["id"] for img in gt.dataset["images"]}
    # Assumes the detector's class order matches the sorted category ids (class 0 = lowest id, and so on).
    cat_ids = sorted(gt.getCatIds())
    results, img_ids = [], []
    for stem, dets in preds.items():
        if stem not in stem_to_id:
            raise ValueError(f"image '{stem}' is not in the ground truth")
        img_ids.append(stem_to_id[stem])
        for x1, y1, x2, y2, score, cls in dets:
            cls = int(cls)
            if not 0 <= cls < len(cat_ids):
                raise ValueError(f"class index {cls} out of range for {len(cat_ids)} categories")
            results.append({
                "image_id": stem_to_id[stem],
                "category_id": cat_ids[cls],
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            })
    return results, img_ids


def score(gt_path, preds) -> dict:
    """Return the metrics for a predictions dict (or a path to a predictions JSON)."""
    if not isinstance(preds, dict):
        with open(preds) as f:
            preds = json.load(f)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
    results, img_ids = to_coco_results(preds, gt)
    if not results:
        return {name: 0.0 for name in METRICS}

    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(results)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    stats = [ev.stats[i] for i in (0, 1, 3, 4, 5)]
    # pycocotools reports -1 when a size range has no ground truth.
    return {name: float(v) for name, v in zip(METRICS, stats)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gt", required=True, help="COCO annotation JSON")
    parser.add_argument("--preds", required=True, help="predictions JSON")
    args = parser.parse_args()

    for path in (args.gt, args.preds):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    metrics = score(args.gt, args.preds)
    print("  ".join(f"{name} {value:.4f}" for name, value in metrics.items()))


if __name__ == "__main__":
    main()
