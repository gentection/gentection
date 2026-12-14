"""Run an Ultralytics YOLO detector on a folder of images and save the predictions as JSON.

Output format: {image stem: [[x1, y1, x2, y2, score, class], ...]} in image pixels.

Usage: python detect.py --images DIR --weights yolo26x.pt --out preds.json
"""
import argparse
import json
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def list_images(folder):
    """Sorted image files (png, jpg, jpeg) directly inside a folder."""
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def to_rows(result):
    """Convert one Ultralytics result to [[x1, y1, x2, y2, score, class], ...]."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().tolist()
    conf = boxes.conf.cpu().tolist()
    cls = boxes.cls.cpu().tolist()
    return [[*(round(float(v), 2) for v in box), round(float(s), 5), int(c)]
            for box, s, c in zip(xyxy, conf, cls)]


def detect(images, weights, imgsz=640, conf=0.001, iou=0.7, batch=16, device=""):
    """Detect objects in every image of a folder and return the predictions dict."""
    from ultralytics import YOLO

    files = list_images(images)
    if not files:
        raise ValueError(f"no png/jpg images found in {images}")
    model = YOLO(str(weights))
    preds = {}
    for start in range(0, len(files), batch):
        chunk = files[start:start + batch]
        results = model.predict([str(p) for p in chunk], imgsz=imgsz, conf=conf, iou=iou,
                                device=device, verbose=False)
        for path, result in zip(chunk, results):
            preds[path.stem] = to_rows(result)
        print(f"[{min(start + batch, len(files))}/{len(files)}] images", flush=True)
    return preds


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", required=True, help="folder of input images")
    parser.add_argument("--weights", required=True, help="Ultralytics detection weights (.pt)")
    parser.add_argument("--out", required=True, help="output JSON file")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001, help="confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="", help='e.g. "cpu" or "0", empty = auto')
    args = parser.parse_args()

    if not Path(args.images).is_dir():
        raise FileNotFoundError(args.images)
    if not Path(args.weights).is_file():
        raise FileNotFoundError(args.weights)
    preds = detect(args.images, args.weights, args.imgsz, args.conf, args.iou,
                   args.batch, args.device)
    with open(args.out, "w") as f:
        json.dump(preds, f)
    n_boxes = sum(len(v) for v in preds.values())
    print(f"{n_boxes} boxes over {len(preds)} images -> {args.out}")


if __name__ == "__main__":
    main()
