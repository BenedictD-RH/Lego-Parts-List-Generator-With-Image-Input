#!/usr/bin/env bash
# One-time setup for the SAM backend. Usage:  bash setup_sam.sh [vit_b|vit_l|vit_h]
set -euo pipefail
MODEL="${1:-vit_b}"   # vit_b ~375 MB (fast, fine on CPU) | vit_l ~1.2 GB | vit_h ~2.5 GB (best, wants a GPU)

case "$MODEL" in
  vit_b) FILE=sam_vit_b_01ec64.pth ;;
  vit_l) FILE=sam_vit_l_0b3195.pth ;;
  vit_h) FILE=sam_vit_h_4b8939.pth ;;
  *) echo "unknown model '$MODEL' (use vit_b, vit_l or vit_h)"; exit 1 ;;
esac

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# If you have an NVIDIA GPU, install the CUDA build of torch first (see https://pytorch.org/get-started/locally/)
pip install torch torchvision segment-anything

mkdir -p weights
if [ ! -f "weights/$FILE" ]; then
  curl -L -o "weights/$FILE" "https://dl.fbaipublicfiles.com/segment_anything/$FILE"
fi

echo
echo "Done. Try:"
echo "  source .venv/bin/activate"
echo "  python lego_mask.py your_photo.png --backend sam --sam-type $MODEL --sam-checkpoint weights/$FILE --out out_sam"
