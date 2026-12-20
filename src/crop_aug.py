"""
crop_aug.py - torch-free image helpers shared by classifier training and inference.

A segmented brick reaches the classifier as an RGBA crop (background transparent, often partly hidden by
neighbouring bricks).  The Kaggle renders show a whole, unobstructed part on a plain background.  To close that gap
every training image is (1) cut out of its background, (2) randomly occluded / rotated / re-lit / re-coloured, and
(3) composited onto the same neutral grey that inference uses.
"""
from __future__ import annotations

import cv2
import numpy as np

BG = 127  # neutral grey every crop is composited onto (training AND inference)


# ----------------------------------------------------------------------------- loading
def estimate_foreground(bgr: np.ndarray) -> np.ndarray:
    """Part mask of a render on a plain background (colour distance from the border colour, Otsu)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(2, int(min(h, w) * 0.03))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    d8 = np.clip(dist / max(1e-6, dist.max()) * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (dist > max(t / 255 * dist.max(), 8.0)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.ones((h, w), bool)
    big = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(big) < 0.0015 * h * w:        # nothing found (e.g. white part on white): keep everything
        return np.ones((h, w), bool)
    out = np.zeros((h, w), np.uint8)
    cv2.drawContours(out, [big], -1, 1, -1)
    return out.astype(bool)


def load_render(path) -> tuple[np.ndarray, np.ndarray]:
    """-> (BGR image, bool part mask). Uses the alpha channel when the file has a real one."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4 and im[..., 3].min() < 250:
        return im[..., :3].copy(), im[..., 3] > 127
    bgr = np.ascontiguousarray(im[..., :3])
    return bgr, estimate_foreground(bgr)


# ----------------------------------------------------------------------------- geometry helpers
def composite(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full_like(bgr, BG)
    out[mask] = bgr[mask]
    return out


def _bbox(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _square_resize(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.full((s, s, 3), BG, np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA if s > size else cv2.INTER_LINEAR)


def _finalize(img, mask, size, pad_frac=0.08):
    out = composite(img, mask)
    x0, y0, x1, y1 = _bbox(mask)
    pad = int(pad_frac * max(x1 - x0, y1 - y0)) + 2
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(mask.shape[1], x1 + pad), min(mask.shape[0], y1 + pad)
    return _square_resize(out[y0:y1, x0:x1], size)


def to_input(crop: np.ndarray, size: int = 224) -> np.ndarray:
    """Inference: RGBA (or BGR) crop -> BGR `size` x `size` image exactly as the network saw it in training."""
    if crop.ndim == 3 and crop.shape[2] == 4:
        bgr, mask = crop[..., :3], crop[..., 3] > 127
    else:
        bgr, mask = crop, np.ones(crop.shape[:2], bool)
    if not mask.any():
        mask = np.ones_like(mask)
    return _finalize(np.ascontiguousarray(bgr), mask, size)


# ----------------------------------------------------------------------------- augmentation
def _random_occluder(shape, mask, rng) -> np.ndarray:
    """Bool region covered by a 'neighbouring brick': half-plane cut or rectangle, usually axis-aligned."""
    h, w = shape
    x0, y0, x1, y1 = _bbox(mask)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    px, py = rng.uniform(x0, x1), rng.uniform(y0, y1)
    if rng.random() < 0.55:       # half plane
        ang = rng.choice([0, 90, 180, 270]) + (0 if rng.random() < 0.6 else rng.uniform(-30, 30))
        nx, ny = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        return ((xx - px) * nx + (yy - py) * ny) > 0
    bw, bh = rng.uniform(0.25, 0.7) * (x1 - x0), rng.uniform(0.25, 0.7) * (y1 - y0)
    return (np.abs(xx - px) < bw / 2) & (np.abs(yy - py) < bh / 2)


def augment_view(bgr, mask, rng, occlude_p=0.6):
    h, w = mask.shape
    img = bgr
    if rng.random() < 0.5:                                         # random recolour (colour must not matter)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + int(rng.integers(0, 180))) % 180
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    f = img.astype(np.float32) * rng.uniform(0.7, 1.2)
    ang = rng.uniform(0, 2 * np.pi)                                # differently lit faces
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = (np.cos(ang) * (xx - w / 2) + np.sin(ang) * (yy - h / 2)) / max(h, w)
    img = np.clip(f * (1 + rng.uniform(0, 0.4) * g)[..., None], 0, 255).astype(np.uint8)

    x0, y0, x1, y1 = _bbox(mask)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    diag = int(np.hypot(x1 - x0, y1 - y0) * 1.3) + 8
    rot = rng.uniform(0, 360) if rng.random() < 0.6 else rng.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((cx, cy), rot, rng.uniform(0.75, 1.1))
    M[0, 2] += diag / 2 - cx
    M[1, 2] += diag / 2 - cy
    img = cv2.warpAffine(img, M, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=(BG, BG, BG))
    m = cv2.warpAffine(mask.astype(np.uint8) * 255, M, (diag, diag), flags=cv2.INTER_LINEAR) > 127

    r = int(rng.integers(-2, 3))                                   # ragged mask edges like a segmenter's
    if r:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(r) + 1,) * 2)
        m = (cv2.dilate if r > 0 else cv2.erode)(m.astype(np.uint8), k).astype(bool)

    if rng.random() < occlude_p and m.any():                       # hide part of the brick
        total = m.sum()
        for _ in range(int(rng.integers(1, 3))):
            for _try in range(6):
                occ = _random_occluder(m.shape, m, rng)
                if (m & ~occ).sum() >= 0.35 * total:
                    m = m & ~occ
                    break
    return img, m


def make_training_view(bgr, mask, rng, size=224, occlude_p=0.6) -> np.ndarray:
    img, m = augment_view(bgr, mask, rng, occlude_p)
    out = _finalize(img, m, size).astype(np.float32)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.2))
    out += rng.normal(0, rng.uniform(0, 4), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_eval_view(bgr, mask, size=224, rng=None) -> np.ndarray:
    """Validation view: no recolour/rotation; occlusion only if an rng is given (fixed seed -> comparable runs)."""
    m = mask
    if rng is not None and m.any():
        total = m.sum()
        for _try in range(6):
            occ = _random_occluder(m.shape, m, rng)
            if (m & ~occ).sum() >= 0.35 * total:
                m = m & ~occ
                break
    return _finalize(bgr, m, size)
