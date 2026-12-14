"""Fuse the detections of K restorations of the same images into one prediction set.

Same-class boxes are clustered greedily by IoU. Each cluster becomes one box whose
coordinates are the score-weighted mean of its members and whose confidence is the
noisy-or of the member scores, 1 - prod(1 - s_k).

Usage: python fuse.py seed0.json seed1.json seed2.json --out fused.json [--iou 0.55]
"""
import argparse
import json
from collections import defaultdict

import numpy as np


def iou_xyxy(a, b) -> float:
    """Intersection over union of two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def cluster(dets, iou_thr):
    """Greedy clustering of score-sorted detections against each cluster's first member."""
    clusters = []
    for det in dets:
        for members in clusters:
            if iou_xyxy(det[:4], members[0][:4]) > iou_thr:
                members.append(det)
                break
        else:
            clusters.append([det])
    return clusters


def merge(members):
    """Score-weighted mean box and noisy-or score of one cluster."""
    coords = np.array([m[:4] for m in members], dtype=float)
    scores = np.array([m[4] for m in members], dtype=float)
    total = float(scores.sum())
    if total > 0.0:
        box = (coords * scores[:, None]).sum(axis=0) / total
    else:
        box = coords.mean(axis=0)
    score = float(1.0 - np.prod([1.0 - s for s in scores.tolist()]))
    return [float(v) for v in box], score


def fuse(preds_list, iou_thr=0.55):
    """Fuse a list of prediction dicts {stem: [[x1, y1, x2, y2, score, class], ...]}."""
    if len(preds_list) < 2:
        raise ValueError("need at least two prediction sets to fuse")
    stems = set(preds_list[0])
    for i, preds in enumerate(preds_list[1:], start=1):
        if set(preds) != stems:
            raise ValueError(f"prediction set {i} does not cover the same images as set 0")

    # Pool in input order so that ties in score keep a deterministic order.
    pool = defaultdict(list)
    for preds in preds_list:
        for stem, dets in preds.items():
            for x1, y1, x2, y2, score, cls in dets:
                pool[(stem, int(cls))].append(
                    [float(x1), float(y1), float(x2), float(y2), float(score)])

    fused = {stem: [] for stem in sorted(stems)}
    for (stem, cls), dets in pool.items():
        dets.sort(key=lambda d: -d[4])
        for members in cluster(dets, iou_thr):
            box, score = merge(members)
            fused[stem].append([*box, score, cls])
    for stem in fused:
        fused[stem].sort(key=lambda d: -d[4])
    return fused


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("preds", nargs="+", help="prediction JSON files, one per restoration")
    parser.add_argument("--out", required=True, help="output JSON file")
    parser.add_argument("--iou", type=float, default=0.55, help="IoU threshold for clustering")
    args = parser.parse_args()

    if len(args.preds) < 2:
        parser.error("need at least two prediction files")
    preds_list = []
    for path in args.preds:
        with open(path) as f:
            preds_list.append(json.load(f))

    fused = fuse(preds_list, args.iou)
    with open(args.out, "w") as f:
        json.dump(fused, f)

    n_in = sum(len(d) for p in preds_list for d in p.values())
    n_out = sum(len(d) for d in fused.values())
    print(f"fused {len(preds_list)} files: {n_in} boxes -> {n_out} boxes "
          f"over {len(fused)} images -> {args.out}")


if __name__ == "__main__":
    main()
