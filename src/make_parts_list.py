#!/usr/bin/env python
"""
make_parts_list.py - photo of a built model  ->  parts list (part number x colour x quantity).

    python make_parts_list.py house.png --masker yolo --weights runs/lego_1c/weights/best.pt --imgsz 800 ^
           --classifier runs_cls/starter/best.pt --out out_parts

Pipeline: YOLO-seg (one mask per brick) -> part classifier (top-3) -> colour matching -> aggregate.
Writes parts_list.csv, segments.json, overlay_parts.png.   The list covers VISIBLE bricks only (lower bound).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def write_outputs(img, segs, rows, parts, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["part_id", "part_name", "color", "quantity", "mean_confidence", "n_need_review", "n_color_uncertain"]
    with open(out / "parts_list.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(parts)
    (out / "segments.json").write_text(json.dumps(rows, indent=2))
    ov = img.copy()
    for s, r in zip(segs, rows):
        col = (40, 40, 230) if r["needs_review"] else (60, 180, 60)
        cnts, _ = cv2.findContours(s.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, col, 2)
        x, y, w_, h_ = s.bbox
        tag = f"{r['part_id'] or r['part_name'][:16]} {r['color']}"
        cv2.putText(ov, tag, (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(ov, tag, (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "overlay_parts.png"), ov)


def print_table(parts, n_seg):
    print(f"\n{n_seg} bricks detected -> {len(parts)} distinct (part, colour) lines\n")
    print(f"{'qty':>4}  {'part':<8} {'name':<26} {'colour':<13} {'conf':>5}  review")
    for p in parts:
        flag = []
        if p["n_need_review"]:
            flag.append(f"{p['n_need_review']} low-conf")
        if p["n_color_uncertain"]:
            flag.append("colour?")
        print(f"{p['quantity']:>4}  {p['part_id'] or '-':<8} {p['part_name'][:26]:<26} {p['color']:<13} {p['mean_confidence']:>5.2f}  {', '.join(flag)}")
    print("\nNote: visible bricks only - hidden/inner bricks are not counted, so quantities are lower bounds.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--classifier", required=True, help="best.pt from train_classifier.py")
    ap.add_argument("--masker", choices=["yolo", "sam", "classical"], default="yolo")
    ap.add_argument("--weights", help="YOLO-seg weights (for --masker yolo)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--sam-checkpoint")
    ap.add_argument("--sam-type", default="vit_b")
    ap.add_argument("--names", help="csv part_id,name (default: starter_parts.csv)")
    ap.add_argument("--min-conf", type=float, default=0.6, help="part confidence below this is flagged for review")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="out_parts")
    a = ap.parse_args()

    import lego_mask as L
    import part_id as P
    img = L.load_image(a.image)
    if a.masker == "yolo":
        if not a.weights:
            ap.error("--weights is required for --masker yolo")
        masker = L.YoloMasker(a.weights, imgsz=a.imgsz, conf=a.conf, device=a.device)
    elif a.masker == "sam":
        if not a.sam_checkpoint:
            ap.error("--sam-checkpoint is required for --masker sam")
        masker = L.SamMasker(a.sam_checkpoint, a.sam_type, device=a.device)
    else:
        masker = L.ClassicalMasker()
    segs = masker(img)
    clf = P.PartClassifier(a.classifier, device=a.device)
    rows, parts = P.analyze(img, segs, clf, P.load_part_names(a.names), min_conf=a.min_conf)
    write_outputs(img, segs, rows, parts, a.out)
    print_table(parts, len(segs))
    print(f"\nwrote {a.out}/parts_list.csv, segments.json, overlay_parts.png")


if __name__ == "__main__":
    main()
