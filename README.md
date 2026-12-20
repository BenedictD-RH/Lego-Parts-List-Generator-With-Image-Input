# LEGO Parts List Generator (Image Input)

Turn a photo of a finished LEGO build into a parts list: **part number × colour × quantity**.

The pipeline finds every visible brick in the photo, identifies what kind of part it is, matches its colour against a LEGO palette, and aggregates the results into a CSV. Low-confidence detections are flagged for manual review.

> **Limitation:** only bricks that are *visible* in the photo are counted. Hidden or interior bricks are not, so all quantities are **lower bounds**.

## How it works

```
photo ──► 1. Segment ──► 2. Classify part ──► 3. Match colour ──► 4. Aggregate ──► parts_list.csv
          (one mask       (CNN, top-3 over      (nearest LEGO        (group by part
           per brick)      cropped brick)        palette colour)      + colour)
```

1. **Segmentation** (`lego_mask.py`): one mask per visible brick. Three interchangeable backends:
   | Backend | Needs training? | Notes |
   |---|---|---|
   | `yolo` | Yes (synthetic data provided) | YOLO11-seg, best results, recommended |
   | `sam` | No | Segment Anything; needs `torch` and a checkpoint (`setup_sam.sh`) |
   | `classical` | No | Background subtraction + edges + watershed; no GPU, no weights |
2. **Part classification** (`part_id.py`, `train_classifier.py`): each masked brick is cropped, cut from its background, and classified by a fine-tuned CNN (`convnext_tiny`, `efficientnet_b0` or `resnet50`). The classifier is trained with heavy occlusion, rotation and lighting augmentation so it copes with half-hidden bricks.
3. **Colour matching** (`part_id.py`): compares the brightest (lit) pixels of each brick against a table of common LEGO colours using hue/saturation in Lab space. Neutrals (white, greys, tan) are flagged as *colour uncertain* because exposure makes them hard to separate.
4. **Aggregation**: groups bricks by (part, colour), counts them, and averages confidence.

## Project structure

```
.
├── input/                     # put your photos here (house.jpg included as an example)
├── output/                    # results
├── requirements.txt
├── setup_sam.sh               # one-time SAM backend setup (venv, torch, weights)
└── src/
    ├── make_parts_list.py     # MAIN ENTRY POINT: photo -> parts list
    ├── lego_mask.py           # stage 1: segmentation backends (classical / SAM / YOLO)
    ├── part_id.py             # stage 2-4: classifier, colour matching, aggregation
    ├── part_names.py          # part number <-> name matching (tolerant of "2 x 4" / "4x2" / "brick_2x4")
    ├── starter_parts.csv      # the 25 starter part numbers and names
    ├── synth_lego.py          # synthetic training data generator (YOLO-seg format)
    ├── train_yolo.py          # train the YOLO-seg brick segmenter
    ├── prepare_parts_subset.py# choose parts/images for classifier training -> subset.json
    ├── train_classifier.py    # train the part classifier
    ├── crop_aug.py            # crop + occlusion/lighting augmentation (shared by train & inference)
    └── make_mock_parts.py     # tiny fake dataset to smoke-test the training scripts
```

## Installation

Requires Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # numpy, opencv-python-headless, scipy, scikit-image
```

`requirements.txt` only covers the classical masker and the colour/aggregation code. Depending on what you want to run, install the extras:

```bash
# Part classifier (required for make_parts_list.py) and YOLO backend
pip install torch torchvision ultralytics

# SAM backend (optional): installs deps and downloads weights into ./weights
bash setup_sam.sh vit_b          # vit_b ~375 MB (CPU ok) | vit_l ~1.2 GB | vit_h ~2.5 GB (GPU recommended)
```

If you have an NVIDIA GPU, install the CUDA build of PyTorch first ([pytorch.org](https://pytorch.org/get-started/locally/)). Training on CPU is very slow; a GPU or Colab is recommended.

> **Note:** the scripts import each other, so run them from inside `src/`.

## Quick start

### 1. Just test the segmentation (no training needed)

```bash
cd src
python lego_mask.py ../input/house.jpg --backend classical --out ../output/mask_test
```

Writes `overlay.png`, `crops/`, `masks/` and `segments.json`.

### 2. Full parts list

You need a trained segmenter (or use `--masker sam` / `classical`) and a trained part classifier (see [Training](#training)).

```bash
cd src
python make_parts_list.py ../input/house.jpg \
    --masker yolo --weights runs/lego_1c/weights/best.pt --imgsz 800 \
    --classifier runs_cls/starter/best.pt \
    --out ../output/house_parts
```

**Outputs** (in `--out`):

| File | Contents |
|---|---|
| `parts_list.csv` | `part_id, part_name, color, quantity, mean_confidence, n_need_review, n_color_uncertain` |
| `segments.json` | per-brick details: top-3 predictions, colour, bounding box, review flag |
| `overlay_parts.png` | the photo with each brick outlined and labelled (green = confident, red = needs review) |

### `make_parts_list.py` options

| Option | Default | Description |
|---|---|---|
| `--classifier` | *(required)* | `best.pt` from `train_classifier.py` |
| `--masker` | `yolo` | `yolo`, `sam` or `classical` |
| `--weights` | | YOLO-seg weights (required for `yolo`) |
| `--sam-checkpoint`, `--sam-type` | | SAM weights and model size (`vit_b` default) |
| `--imgsz` | `640` | YOLO inference size; use the size you trained at |
| `--conf` | `0.4` | YOLO confidence threshold |
| `--min-conf` | `0.6` | part confidence below this is flagged for review |
| `--names` | `starter_parts.csv` | CSV of `part_id,name` |
| `--device` | auto | `cuda` / `cpu` |
| `--out` | `out_parts` | output directory |

## Training

Both models are trained on data you generate or download; no weights ship with the repo.

### Segmenter (YOLO-seg) on synthetic data

`synth_lego.py` procedurally builds LEGO scenes (hollow houses with doors and windows, stepped courses, loose heaps), renders them with a small numpy z-buffer rasteriser (no Blender or GPU needed) and writes YOLO segmentation labels where every visible brick is one mask.

```bash
cd src
python synth_lego.py --out dataset_dbg --n 24 --preview 12                      # quick look at labelled samples
python synth_lego.py --out dataset_1c --n 4000 --size 800 --workers 4 --single-class
python train_yolo.py --data dataset_1c/data.yaml --imgsz 800 --name lego_1c --device 0
```

`--single-class` trains one generic `brick` class (plus `other` for doors/windows); drop it for one class per part type. Use the same `--size` when generating and `--imgsz` when training.

### Part classifier

Expects an image dataset with **one folder per part** (e.g. `root/Brick 2 x 4/*.png` or `root/3001/*.png`). Folders are matched by name or part number, tolerant of formatting differences.

```bash
cd src
python prepare_parts_subset.py /path/to/dataset --list              # see which part folders exist
python prepare_parts_subset.py /path/to/dataset --find "slope 45"   # search folder names
python prepare_parts_subset.py /path/to/dataset --starter --per-class 300   # -> subset.json

python train_classifier.py --subset subset.json --preview 24        # inspect augmented crops first
python train_classifier.py --subset subset.json --epochs 15 --device 0 --out runs_cls/starter
```

Other ways to choose classes: `--classes my_parts.txt` (one name or number per line), `--num-classes N` (random sample), `--all`.

Each epoch reports top-1 accuracy on clean parts and on randomly occluded parts. The best checkpoint (by occluded accuracy) is saved to `<out>/best.pt`.

To smoke-test the training scripts without a real dataset, run `python make_mock_parts.py --out mock_parts --per-class 40`. This only checks that the code runs; a classifier trained on it is not useful.

## Supported parts

The starter set (`src/starter_parts.csv`) covers 25 common parts: bricks (1×1 to 2×6), plates (1×1 to 2×8), grooved tiles, and 45° slopes. To add parts, add rows to the CSV (or pass `--names`) and include those parts in classifier training. Colours are defined in `LEGO_COLORS` in `src/part_id.py` and can be extended freely.

## Known limitations

- Visible bricks only; quantities are lower bounds.
- The colour matcher cannot reliably separate greys, white, black and tans under varying exposure. These rows are marked `colour?` in the console output and counted in `n_color_uncertain`.
- Classification is limited to the parts you train on.
- Check anything flagged `n_need_review > 0` against the overlay image.

## License

No license file is included. Add one before publishing or sharing.