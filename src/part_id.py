"""
part_id.py - identify WHICH part (classifier) and WHICH colour (palette match) a segmented brick is,
and aggregate the results into a parts list.

Only PartClassifier / build_model need torch; colour matching, naming and aggregation are plain numpy/cv2.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import crop_aug as ca

# ----------------------------------------------------------------------------- colours
LEGO_COLORS = {  # approximate sRGB of common LEGO colours -> extend freely
    "white": (242, 243, 243), "black": (35, 45, 52), "red": (196, 40, 27), "dark_red": (123, 46, 47),
    "blue": (13, 105, 171), "dark_blue": (32, 58, 86), "yellow": (245, 205, 47), "orange": (218, 133, 64),
    "green": (40, 127, 70), "lime": (164, 189, 70), "light_gray": (163, 162, 165), "dark_gray": (99, 95, 98),
    "tan": (215, 197, 153), "brown": (105, 64, 40), "medium_azure": (54, 174, 191), "pink": (252, 151, 172),
    "purple": (129, 0, 123), "sand_green": (160, 188, 172), "dark_tan": (149, 138, 115),
}


def _lab_of(rgb):
    px = np.array([[rgb]], np.uint8)[..., ::-1]
    L, a, b = cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    return L * 100 / 255, a - 128, b - 128


_PAL = {n: _lab_of(c) for n, c in LEGO_COLORS.items()}
LIT_PCT = 80   # use only the brightest ~20% of the brick's pixels (lit faces; shaded sides/shadows are ignored)
# greys/tans cannot be told apart reliably from brightness alone (exposure!) -> flagged "colour uncertain"
NEUTRAL = {"white", "light_gray", "dark_gray", "black", "tan", "dark_tan", "sand_green"}


def _chroma(lab):
    return float(np.hypot(lab[1], lab[2]))


def classify_color(img_bgr: np.ndarray, mask: np.ndarray, erode: int = 2) -> dict:
    """
    Nearest LEGO colour of a masked brick. Uses the brightest pixels (lit faces; shaded sides and shadows are darker),
    then matches mostly on hue/saturation so that a dim red is not mistaken for dark red; neutrals use lightness.
    Returns {name, rgb, score (0..1, margin to the runner-up)}.
    """
    m = mask.astype(np.uint8)
    if erode:
        e = cv2.erode(m, np.ones((2 * erode + 1,) * 2, np.uint8))
        m = e if e.sum() >= 30 else m
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    px = lab[m.astype(bool)]
    if len(px) == 0:
        return dict(name="unknown", rgb=(0, 0, 0), score=0.0)
    L = px[:, 0] * 100 / 255
    lit = px[L >= np.percentile(L, LIT_PCT)]
    med = np.median(lit, axis=0)
    obs = (med[0] * 100 / 255, med[1] - 128, med[2] - 128)
    c_obs = _chroma(obs)
    h_obs = np.degrees(np.arctan2(obs[2], obs[1]))
    costs = {}
    for name, p in _PAL.items():
        c_p = _chroma(p)
        if c_obs < 9 or c_p < 9:                       # neutral on either side -> compare lightness & chroma
            costs[name] = ((obs[0] - p[0]) / 12.0) ** 2 + ((c_obs - c_p) / 10.0) ** 2
        else:
            dh = (h_obs - np.degrees(np.arctan2(p[2], p[1])) + 180) % 360 - 180
            sat_o, sat_p = c_obs / (obs[0] + 10), c_p / (p[0] + 10)
            costs[name] = (dh / 14.0) ** 2 + ((sat_o - sat_p) / 0.22) ** 2 + ((obs[0] - p[0]) / 45.0) ** 2
    order = sorted(costs, key=costs.get)
    best, second = order[0], order[1]
    margin = (costs[second] - costs[best]) / (costs[second] + 1e-6)
    return dict(name=best, rgb=LEGO_COLORS[best], score=float(np.clip(margin, 0, 1)))


# ----------------------------------------------------------------------------- names
from part_names import PartNames


def load_part_names(path: str | None = None) -> PartNames:
    """Part number <-> name lookup (starter_parts.csv). Works with classifier labels that are names OR numbers."""
    return PartNames(path)


# ----------------------------------------------------------------------------- classifier (torch)
def build_model(arch: str, n_classes: int, pretrained: bool = True):
    import torch.nn as nn
    import torchvision
    w = "DEFAULT" if pretrained else None
    if arch == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights=w)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_classes)
    elif arch == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    elif arch == "resnet50":
        m = torchvision.models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:
        raise ValueError(f"unknown arch {arch}")
    return m


MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor_batch(bgr_images: list):
    """list of BGR uint8 (H,W,3) -> normalised float tensor (N,3,H,W) in RGB."""
    import torch
    x = np.stack([im[..., ::-1] for im in bgr_images]).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


class PartClassifier:
    """Loads a checkpoint written by train_classifier.py. predict(crops) -> [[(part_id, prob), ...top-k], ...]"""

    def __init__(self, ckpt: str, device: str | None = None, topk: int = 3):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.classes, self.size, self.topk = ck["classes"], ck["img_size"], topk
        self.model = build_model(ck["arch"], len(self.classes), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()

    def predict(self, rgba_crops: list, batch: int = 64) -> list:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(rgba_crops), batch):
                xs = [ca.to_input(c, self.size) for c in rgba_crops[i:i + batch]]
                prob = torch.softmax(self.model(to_tensor_batch(xs).to(self.device)).float(), 1).cpu().numpy()
                for p in prob:
                    idx = np.argsort(-p)[:self.topk]
                    out.append([(self.classes[j], float(p[j])) for j in idx])
        return out


# ----------------------------------------------------------------------------- analysis + aggregation
def analyze(img_bgr, segs, classifier, names: dict, min_conf: float = 0.6, min_color_score: float = 0.15):
    """segs: list of lego_mask.Segment. Returns (per-segment rows, aggregated parts list)."""
    from lego_mask import extract_crops
    crops = extract_crops(img_bgr, segs, pad=6, size=None)
    preds = classifier.predict(crops) if segs else []
    rows = []
    for i, (s, pr) in enumerate(zip(segs, preds)):
        col = classify_color(img_bgr, s.mask)
        label, conf = pr[0]
        part_id, part_name = names.resolve(label)
        rows.append(dict(id=i, label=label, part_id=part_id, part_name=part_name, confidence=round(conf, 3),
                         top=[(p, round(c, 3)) for p, c in pr], color=col["name"], color_score=round(col["score"], 2),
                         color_uncertain=col["name"] in NEUTRAL, bbox=list(s.bbox),
                         needs_review=bool(conf < min_conf or col["score"] < min_color_score)))
    return rows, aggregate(rows)


def aggregate(rows: list) -> list:
    g = defaultdict(list)
    for r in rows:
        g[(r["label"], r["color"])].append(r)
    out = []
    for (_label, col), rs in g.items():
        out.append(dict(part_id=rs[0]["part_id"], part_name=rs[0]["part_name"], color=col, quantity=len(rs),
                        mean_confidence=round(float(np.mean([r["confidence"] for r in rs])), 3),
                        n_need_review=sum(r["needs_review"] for r in rs),
                        n_color_uncertain=sum(r["color_uncertain"] for r in rs)))
    return sorted(out, key=lambda d: (-d["quantity"], d["part_name"], d["color"]))
