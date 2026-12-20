#!/usr/bin/env python
"""
make_mock_parts.py - tiny fake "Kaggle-style" dataset (one folder per part number, one isolated part per image)
rendered with the synthetic renderer.  Use it to smoke-test prepare_parts_subset.py / train_classifier.py quickly
before pointing them at the real 2.4M-image dataset.   (It is NOT useful for a real classifier.)

    python make_mock_parts.py --out mock_parts --per-class 40
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import synth_lego as S

LDRAW = {"brick_1x1": "3005", "brick_1x2": "3004", "brick_1x3": "3622", "brick_1x4": "3010", "brick_1x6": "3009",
         "brick_1x8": "3008", "brick_2x2": "3003", "brick_2x3": "3002", "brick_2x4": "3001", "brick_2x6": "2456",
         "plate_1x1": "3024", "plate_1x2": "3023", "plate_1x4": "3710", "plate_1x6": "3666", "plate_2x2": "3022",
         "plate_2x4": "3020", "plate_2x6": "3795", "plate_2x8": "3034", "tile_1x2": "3069b", "tile_1x4": "2431",
         "tile_2x2": "3068b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="mock_parts")
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--by-name", action="store_true", help='folders named "Brick 2 x 4" instead of "3001"')
    a = ap.parse_args()
    from part_names import PartNames
    pn = PartNames().by_id
    colors = list(S.COLORS.values())
    for ci, (cls, pid) in enumerate(LDRAW.items()):
        d = Path(a.out) / (pn[pid][1] if a.by_name and pid in pn else pid)
        d.mkdir(parents=True, exist_ok=True)
        spec = S.CATALOG[cls]
        for k in range(a.per_class):
            rng = np.random.default_rng(a.seed * 100003 + ci * 1009 + k)
            fw, fd = (spec["w"], spec["d"]) if rng.random() < 0.5 else (spec["d"], spec["w"])
            p = S.Placed(cls, 8, 8, 0, fw, fd, colors[int(rng.integers(len(colors)))], spec["h"], 0.0)
            img, _ = S.render_scene([p], rng, a.size)
            cv2.imwrite(str(d / f"{k:04d}.jpg"), img)
    print(f"wrote {len(LDRAW)} classes x {a.per_class} images to {a.out}")


if __name__ == "__main__":
    main()
