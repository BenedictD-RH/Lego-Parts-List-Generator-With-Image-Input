"""
lego_mask.py - stage 1 of the LEGO parts-list pipeline: image -> one mask per visible brick.

Two interchangeable mask sources share the same interface:
  * ClassicalMasker : background subtraction + gradient edges + watershed (no training, no GPU)
  * SamMasker       : Segment Anything automatic mask generator (optional, needs torch + weights)

Everything downstream (crop, classify, count) only sees `Segment` objects, so the mask
source can be swapped later for a fine-tuned YOLO-seg / Mask R-CNN model.

CLI:
    python lego_mask.py photo.jpg --out out_dir [--backend classical|sam] [--sam-checkpoint sam_vit_b.pth]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


# --------------------------------------------------------------------------- data

@dataclass
class Segment:
    mask: np.ndarray          # bool, full-resolution HxW
    bbox: tuple               # (x, y, w, h)
    area: int
    score: float = 1.0        # backend confidence (1.0 for classical)
    label: str | None = None  # part class, set by the YOLO backend

    @staticmethod
    def from_mask(mask: np.ndarray, score: float = 1.0, label: str | None = None) -> "Segment":
        ys, xs = np.where(mask)
        x, y = int(xs.min()), int(ys.min())
        return Segment(mask, (x, y, int(xs.max()) - x + 1, int(ys.max()) - y + 1),
                       int(mask.sum()), score, label)


# --------------------------------------------------------------------------- helpers

def load_image(path: str) -> np.ndarray:
    """Read an image as BGR. Transparent pixels (PNG/WebP with alpha) are composited onto white, because
    cv2.imread would otherwise turn them black and they would be segmented as objects."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        a = im[..., 3:4].astype(np.float32) / 255.0
        return (im[..., :3] * a + 255.0 * (1.0 - a)).round().astype(np.uint8)
    return im


def _resize_for_work(img: np.ndarray, max_side: int):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s == 1.0:
        return img, 1.0
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), s


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    return ndi.binary_fill_holes(mask)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    return inter / max(1, np.logical_or(a, b).sum())


def nms_masks(segs: list, iou_thr: float = 0.7) -> list:
    """Drop duplicate masks, keeping the higher-scoring (then larger) one."""
    segs = sorted(segs, key=lambda s: (s.score, s.area), reverse=True)
    kept = []
    for s in segs:
        if all(_iou(s.mask, k.mask) < iou_thr for k in kept):
            kept.append(s)
    return kept


# --------------------------------------------------------------------------- backend 1: classical

def _merge_regions(labels, lab, grad, color_thr, seam_thr, min_area, seam_w, seam_pct=30):
    """
    Greedy region-adjacency merging. Two touching regions are merged when their mean LAB colours are
    close AND the gradient along their shared boundary is weak (no brick seam). Regions smaller than
    `min_area` are always absorbed by their cheapest neighbour (these are seams / stud rings / specks).
    """
    ids = [i for i in np.unique(labels) if i > 0]
    cnt = {i: int((labels == i).sum()) for i in ids}
    ssum = {i: lab[labels == i].sum(0) for i in ids}
    bnd = {}  # (a, b) a<b -> list of gradient samples along the shared boundary
    for la, lb, ga, gb in ((labels[:, :-1], labels[:, 1:], grad[:, :-1], grad[:, 1:]),
                           (labels[:-1], labels[1:], grad[:-1], grad[1:])):
        m = (la != lb) & (la > 0) & (lb > 0)
        for a, b, g in zip(la[m], lb[m], np.maximum(ga[m], gb[m])):
            key = (a, b) if a < b else (b, a)
            bnd.setdefault(key, []).append(g)

    def cost(a, b):
        cd = np.linalg.norm(ssum[a] / cnt[a] - ssum[b] / cnt[b])
        # low percentile: a real seam is strong along its whole length, a stud ring only locally
        return cd, float(np.percentile(bnd[(a, b) if a < b else (b, a)], seam_pct))

    parent = {i: i for i in ids}
    while True:
        best, best_pair = None, None
        for (a, b) in bnd:
            cd, sg = cost(a, b)
            # a tiny region (stud, seam, speck) is absorbed by a LARGE neighbour unconditionally;
            # two tiny regions merging with each other must still pass the normal tests,
            # otherwise studs clump together and no longer join their brick face.
            forced = min(cnt[a], cnt[b]) < min_area <= max(cnt[a], cnt[b])
            if not forced and (cd > color_thr or sg > seam_thr):
                continue
            c = cd + seam_w * sg - (1e3 if forced else 0)
            if best is None or c < best:
                best, best_pair = c, (a, b)
        if best_pair is None:
            break
        a, b = best_pair
        if cnt[b] > cnt[a]:
            a, b = b, a            # absorb the smaller one
        ssum[a] = ssum[a] + ssum[b]
        cnt[a] += cnt[b]
        parent[b] = a
        for (x, y) in list(bnd):
            if b in (x, y):
                other = y if x == b else x
                e = bnd.pop((x, y))
                if other == a:
                    continue
                k = (a, other) if a < other else (other, a)
                bnd.setdefault(k, []).extend(e)
        del cnt[b], ssum[b]

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    out = np.zeros_like(labels)
    for i in ids:
        out[labels == i] = root(i)
    return out


class ClassicalMasker:
    """
    No-training baseline.
      1. Background colour from the image border -> foreground = pixels far from it (LAB distance, Otsu).
      2. Oversegment the foreground with a watershed on the smoothed colour gradient.
      3. Merge neighbouring regions that look alike and are not separated by a seam; tiny regions
         (seams, stud rings) are absorbed.
    Best on a plain, evenly lit background. Main knobs: color_thr, seam_thr (higher = merge more).
    """

    def __init__(self, work_size=800, border_frac=0.04, fg_thresh=None, blur=3, grad_sigma=1.5,
                 h_min=2.0, color_thr=22.0, seam_thr=12.0, seam_w=0.5, seam_pct=30,
                 min_region_frac=0.0015, min_area_frac=0.002, max_area_frac=0.5):
        self.__dict__.update(locals())
        del self.__dict__["self"]
        self.debug = {}

    def _foreground(self, lab):
        h, w = lab.shape[:2]
        b = max(2, int(min(h, w) * self.border_frac))
        border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                                 lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(lab - bg, axis=2)
        thr = self.fg_thresh
        if thr is None:
            d8 = np.clip(dist / max(1e-6, dist.max()) * 255, 0, 255).astype(np.uint8)
            t, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thr = max(t / 255 * dist.max(), 15.0)  # floor: don't segment sensor noise in an empty scene
        fg = (dist > thr).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        self.debug.update(bg_color_lab=bg.tolist(), fg_threshold=float(thr))
        return _fill_holes(fg.astype(bool))

    def __call__(self, img_bgr):
        from skimage.morphology import h_minima
        H, W = img_bgr.shape[:2]
        small, s = _resize_for_work(img_bgr, self.work_size)
        k = self.blur | 1
        lab = cv2.cvtColor(cv2.GaussianBlur(small, (k, k), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        fg = self._foreground(lab)
        if not fg.any():
            return []

        grad = np.zeros(fg.shape, np.float32)
        for c in range(3):
            gx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3) / 4
            gy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3) / 4
            grad = np.maximum(grad, np.hypot(gx, gy))
        grad = cv2.GaussianBlur(grad, (0, 0), self.grad_sigma)

        markers, _ = ndi.label(h_minima(np.where(fg, grad, grad.max()), self.h_min) & fg)
        over = watershed(grad, markers, mask=fg)
        area = fg.size
        merged = _merge_regions(over, lab, grad, self.color_thr, self.seam_thr,
                                self.min_region_frac * area, self.seam_w, self.seam_pct)
        self.debug.update(n_initial_regions=int(len(np.unique(over)) - 1), fg=fg, grad=grad, over=over)

        segs = []
        for lab_id in np.unique(merged):
            if lab_id == 0:
                continue
            m = merged == lab_id
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(bool)
            m = _fill_holes(m)
            if not (self.min_area_frac * area <= m.sum() <= self.max_area_frac * area):
                continue
            n, cc, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            if n > 2:
                m = cc == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            if s != 1.0:
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            segs.append(Segment.from_mask(m))
        return nms_masks(segs)


# --------------------------------------------------------------------------- backend 2: SAM

def make_disjoint(segs: list, min_area: int) -> list:
    """SAM masks overlap (brick vs. brick+neighbour). Paint large masks first, smaller ones on top, so every
    pixel belongs to its smallest enclosing mask; drop what shrinks below `min_area`."""
    if not segs:
        return []
    H, W = segs[0].mask.shape
    canvas = np.zeros((H, W), np.int32)
    order = sorted(range(len(segs)), key=lambda i: segs[i].area, reverse=True)
    for rank, i in enumerate(order, 1):
        canvas[segs[i].mask] = rank
    out = []
    for rank, i in enumerate(order, 1):
        m = canvas == rank
        if m.sum() < min_area:
            continue
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
        if m.sum() < min_area:
            continue
        n, cc, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        if n > 2:  # keep the largest piece if painting cut the mask in two
            m = cc == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        out.append(Segment.from_mask(m, segs[i].score))
    return out


class SamMasker:
    """
    Segment Anything automatic mask generator, tuned for dense LEGO scenes.
    Needs:  pip install torch torchvision segment-anything   +  a checkpoint (see setup_sam.sh).

    Post-processing (all switchable):
      * bg_filter  - drop masks that lie mostly on the background (colour distance from the image border)
      * containment - drop masks that swallow several other masks (the whole wall / whole model)
      * nms        - drop near-duplicate masks
      * disjoint   - make masks non-overlapping so one pixel = one brick
    """

    def __init__(self, checkpoint: str, model_type: str = "vit_b", device: str | None = None,
                 work_size: int = 1280, min_area_frac: float = 0.0005, max_area_frac: float = 0.4,
                 points_per_side: int = 48, pred_iou_thresh: float = 0.86, stability_score_thresh: float = 0.90,
                 bg_filter: bool = True, disjoint: bool = True, **gen_kwargs):
        import torch  # imported here so the classical path never needs torch
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[SAM] {model_type} on {device}")
        sam = sam_model_registry[model_type](checkpoint=checkpoint).to(device)
        params = dict(points_per_side=points_per_side, pred_iou_thresh=pred_iou_thresh,
                      stability_score_thresh=stability_score_thresh, min_mask_region_area=50)
        params.update(gen_kwargs)
        self.gen = SamAutomaticMaskGenerator(sam, **params)
        self.work_size, self.min_area_frac, self.max_area_frac = work_size, min_area_frac, max_area_frac
        self.bg_filter, self.disjoint = bg_filter, disjoint

    # -- raw SAM output -> list[Segment] at working resolution
    def _generate(self, small_bgr):
        rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        return [Segment.from_mask(r["segmentation"].astype(bool), float(r["predicted_iou"]))
                for r in self.gen.generate(rgb)]

    def _filter(self, segs, small_bgr):
        area = small_bgr.shape[0] * small_bgr.shape[1]
        segs = [s for s in segs if self.min_area_frac * area <= s.area <= self.max_area_frac * area]

        if self.bg_filter and segs:
            lab = cv2.cvtColor(cv2.GaussianBlur(small_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
            fg = ClassicalMasker()._foreground(lab)
            segs = [s for s in segs if fg[s.mask].mean() > 0.6]

        # drop masks that contain >= 2 clearly smaller masks (whole wall, whole model, ...)
        keep = []
        for s in segs:
            inside = sum(1 for o in segs if o is not s and o.area < 0.6 * s.area
                         and np.logical_and(s.mask, o.mask).sum() > 0.9 * o.area)
            if inside < 2:
                keep.append(s)
        keep = nms_masks(keep, 0.8)
        if self.disjoint:
            keep = make_disjoint(keep, int(self.min_area_frac * area))
        return keep

    def __call__(self, img_bgr: np.ndarray) -> list:
        H, W = img_bgr.shape[:2]
        small, s = _resize_for_work(img_bgr, self.work_size)
        segs = self._filter(self._generate(small), small)
        if s != 1.0:
            for seg in segs:
                m = cv2.resize(seg.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                seg.mask, seg.area = m, int(m.sum())
                seg.bbox = Segment.from_mask(m).bbox
        return segs


# --------------------------------------------------------------------------- backend 3: YOLO-seg

class YoloMasker:
    """
    Fine-tuned YOLO-seg model (see synth_lego.py + train_yolo.py). One mask per brick, with a part-class label
    when the model was trained with per-part classes.  Needs: pip install ultralytics
    """

    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.4, iou: float = 0.5,
                 device: str | None = None, min_area_frac: float = 0.0002, ignore_labels=("other",)):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.iou, self.device = imgsz, conf, iou, device
        self.min_area_frac, self.ignore_labels = min_area_frac, tuple(ignore_labels)

    def __call__(self, img_bgr: np.ndarray) -> list:
        H, W = img_bgr.shape[:2]
        r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device,
                               retina_masks=True, verbose=False)[0]
        if r.masks is None:
            return []
        masks = r.masks.data.cpu().numpy() > 0.5
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        segs = []
        for m, c, k in zip(masks, confs, clss):
            if m.shape != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            label = str(r.names[int(k)])
            if label in self.ignore_labels or m.sum() < self.min_area_frac * H * W:
                continue          # 'other' = doors/windows etc. are detected on purpose, then dropped here
            segs.append(Segment.from_mask(m, float(c), label))
        return segs


# --------------------------------------------------------------------------- outputs

def extract_crops(img_bgr: np.ndarray, segs: list, pad: int = 6, size: int | None = None) -> list:
    """RGBA crops (background transparent) ready for the classifier; optionally resized to size x size."""
    H, W = img_bgr.shape[:2]
    crops = []
    for s in segs:
        x, y, w, h = s.bbox
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        rgba = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2BGRA)
        rgba[..., 3] = s.mask[y0:y1, x0:x1].astype(np.uint8) * 255
        if size:
            side = max(rgba.shape[:2])  # pad to square, then resize (keeps aspect ratio)
            canvas = np.zeros((side, side, 4), np.uint8)
            oy, ox = (side - rgba.shape[0]) // 2, (side - rgba.shape[1]) // 2
            canvas[oy:oy + rgba.shape[0], ox:ox + rgba.shape[1]] = rgba
            rgba = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
        crops.append(rgba)
    return crops


def draw_overlay(img_bgr: np.ndarray, segs: list, alpha: float = 0.45) -> np.ndarray:
    out = img_bgr.copy()
    rng = np.random.default_rng(1)
    for i, s in enumerate(segs):
        color = rng.integers(60, 255, 3).tolist()
        out[s.mask] = (out[s.mask] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
        cnts, _ = cv2.findContours(s.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, 2)
        x, y, _, _ = s.bbox
        text = f"{i}:{s.label}" if s.label else str(i)
        cv2.putText(out, text, (x + 3, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def run(image_path: str, out_dir: str, masker, crop_size: int | None = 224) -> list:
    img = load_image(image_path)
    segs = masker(img)
    out = Path(out_dir)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    cv2.imwrite(str(out / "overlay.png"), draw_overlay(img, segs))
    for i, (s, crop) in enumerate(zip(segs, extract_crops(img, segs, size=crop_size))):
        cv2.imwrite(str(out / "crops" / f"{i:03d}.png"), crop)
        cv2.imwrite(str(out / "masks" / f"{i:03d}.png"), s.mask.astype(np.uint8) * 255)
    meta = [{"id": i, "bbox": s.bbox, "area": s.area, "score": s.score, "label": s.label} for i, s in enumerate(segs)]
    (out / "segments.json").write_text(json.dumps(meta, indent=2))
    return segs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--out", default="mask_out")
    ap.add_argument("--backend", choices=["classical", "sam", "yolo"], default="classical")
    ap.add_argument("--sam-checkpoint")
    ap.add_argument("--weights", help="YOLO-seg weights (best.pt) for --backend yolo")
    ap.add_argument("--conf", type=float, default=0.4, help="YOLO confidence threshold")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO inference size (use the size you trained at, e.g. 800)")
    ap.add_argument("--sam-type", default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    ap.add_argument("--sam-points", type=int, default=48, help="points_per_side: higher finds smaller bricks, slower")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    ap.add_argument("--crop-size", type=int, default=224, help="0 = keep native crop size")
    a = ap.parse_args()
    if a.backend == "sam":
        if not a.sam_checkpoint:
            ap.error("--sam-checkpoint is required for the sam backend")
        masker = SamMasker(a.sam_checkpoint, a.sam_type, device=a.device, points_per_side=a.sam_points)
    elif a.backend == "yolo":
        if not a.weights:
            ap.error("--weights is required for the yolo backend")
        masker = YoloMasker(a.weights, imgsz=a.imgsz, conf=a.conf, device=a.device)
    else:
        masker = ClassicalMasker()
    segs = run(a.image, a.out, masker, a.crop_size or None)
    print(f"{len(segs)} segments written to {a.out}/")