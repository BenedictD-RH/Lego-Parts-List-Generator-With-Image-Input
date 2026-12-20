#!/usr/bin/env python
"""
train_classifier.py - fine-tune an ImageNet-pretrained CNN to name the part in a (possibly half-hidden) brick crop.

    python prepare_parts_subset.py <dataset_root> --starter --per-class 300      # -> subset.json
    python train_classifier.py --subset subset.json --preview 24                 # look at the augmented crops first!
    python train_classifier.py --subset subset.json --epochs 15 --device 0 --out runs_cls/starter

Reports two validation numbers each epoch: top-1 on clean parts and top-1 with random occlusion (closer to real use).
Best checkpoint (by occluded accuracy) -> <out>/best.pt, used by make_parts_list.py --classifier.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import crop_aug as ca


class PartsDataset:
    def __init__(self, items, size, train, occlude_p=0.6):
        self.items, self.size, self.train, self.occlude_p = items, size, train, occlude_p

    def __len__(self):
        return len(self.items)

    def view(self, i, occluded_eval=False):
        path, y = self.items[i]
        bgr, mask = ca.load_render(path)
        if self.train:
            return ca.make_training_view(bgr, mask, np.random.default_rng(), self.size, self.occlude_p), y
        rng = np.random.default_rng(1000 + i) if occluded_eval else None
        return ca.make_eval_view(bgr, mask, self.size, rng), y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="subset.json")
    ap.add_argument("--arch", default="convnext_tiny", choices=["convnext_tiny", "efficientnet_b0", "resnet50"])
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--occlude-p", type=float, default=0.6)
    ap.add_argument("--device", default=None, help="0 = first GPU, cpu")
    ap.add_argument("--workers", type=int, default=None, help="default: 0 on Windows, 4 elsewhere")
    ap.add_argument("--out", default="runs_cls/parts")
    ap.add_argument("--preview", type=int, default=0, help="write N augmented training crops to <out>/aug_preview.jpg and exit")
    a = ap.parse_args()

    sub = json.load(open(a.subset))
    classes = sub["classes"]
    train_items = [(p, c) for p, c, s in sub["items"] if s == "train"]
    val_items = [(p, c) for p, c, s in sub["items"] if s == "val"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(classes)} classes | {len(train_items)} train / {len(val_items)} val images")

    if a.preview:
        ds = PartsDataset(train_items, a.img_size, True, a.occlude_p)
        rng = np.random.default_rng(0)
        picks = rng.choice(len(ds), min(a.preview, len(ds)), replace=False)
        tiles = [cv2.resize(ds.view(int(i))[0], (160, 160)) for i in picks]
        cols = 8
        while len(tiles) % cols:
            tiles.append(np.full_like(tiles[0], 127))
        grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        cv2.imwrite(str(out / "aug_preview.jpg"), grid)
        print("wrote", out / "aug_preview.jpg")
        return

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from part_id import build_model, to_tensor_batch

    device = torch.device(("cuda:" + a.device) if (a.device and a.device.isdigit()) else (a.device or ("cuda" if torch.cuda.is_available() else "cpu")))
    if device.type == "cpu":
        print("WARNING: training on CPU will be very slow (use a GPU / Colab).")
    workers = a.workers if a.workers is not None else (0 if sys.platform.startswith("win") else 4)

    class TorchDS(Dataset):
        def __init__(self, base, occ=False):
            self.base, self.occ = base, occ

        def __len__(self):
            return len(self.base)

        def __getitem__(self, i):
            img, y = self.base.view(i, self.occ)
            return to_tensor_batch([img])[0], y

    tr = DataLoader(TorchDS(PartsDataset(train_items, a.img_size, True, a.occlude_p)), batch_size=a.batch, shuffle=True,
                    num_workers=workers, drop_last=True, pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    mk = lambda occ: DataLoader(TorchDS(PartsDataset(val_items, a.img_size, False), occ), batch_size=a.batch,
                                num_workers=workers, pin_memory=device.type == "cuda")
    va_clean, va_occ = mk(False), mk(True)

    model = build_model(a.arch, len(classes), pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    total = a.epochs * max(1, len(tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    def evaluate(loader):
        model.eval()
        c1 = c5 = n = 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                top = model(x).topk(min(5, len(classes)), 1).indices
                c1 += (top[:, 0] == y).sum().item()
                c5 += (top == y[:, None]).any(1).sum().item()
                n += len(y)
        return c1 / max(n, 1), c5 / max(n, 1)

    best, log = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        for k, (x, y) in enumerate(tr, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            if k % 50 == 0:
                print(f"  ep {ep} it {k}/{len(tr)} loss {run / k:.3f}", flush=True)
        c1, c5 = evaluate(va_clean)
        o1, o5 = evaluate(va_occ)
        log.append(dict(epoch=ep, loss=run / max(1, len(tr)), val_top1=c1, val_top5=c5, val_occ_top1=o1, val_occ_top5=o5))
        print(f"epoch {ep}/{a.epochs}  loss {run / max(1, len(tr)):.3f}  val top1 {c1:.3f} (top5 {c5:.3f})  "
              f"occluded top1 {o1:.3f}  [{time.time() - t0:.0f}s]", flush=True)
        ck = dict(arch=a.arch, classes=classes, img_size=a.img_size, state_dict=model.state_dict(), bg=ca.BG)
        torch.save(ck, out / "last.pt")
        if o1 > best:
            best = o1
            torch.save(ck, out / "best.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))
    print(f"done. best occluded top-1 = {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
