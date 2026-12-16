import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from config import BEST_MODEL_PATH, FEWSHOT_CROP_MODEL, FEWSHOT_THRESHOLD
from few_shot import detect_and_crop, embed, load_encoder

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", required=True, type=Path)
    ap.add_argument(
        "--images",
        required=True,
        type=Path,
        help="folder with the N unseen-category images",
    )
    ap.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="override the calibrated no-match threshold",
    )
    ap.add_argument("--out", type=Path, default=Path("individual_test_result.txt"))
    args = ap.parse_args()

    gallery = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in EXTS)
    # never compare the anchor with itself if it sits inside the gallery folder
    gallery = [p for p in gallery if p.resolve() != args.anchor.resolve()]
    if not args.anchor.is_file() or not gallery:
        raise SystemExit("anchor image not found or gallery folder has no images")
    category = lambda p: p.parent.name if p.parent != args.images else p.stem
    threshold = (
        args.threshold
        if args.threshold is not None
        else json.loads(FEWSHOT_THRESHOLD.read_text())["threshold"]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector, model = YOLO(str(BEST_MODEL_PATH)), load_encoder(
        FEWSHOT_CROP_MODEL, device
    )
    crops = [
        detect_and_crop(detector, np.array(Image.open(p).convert("RGB")))[0]
        for p in [args.anchor, *gallery]
    ]
    emb = embed(model, crops, device)
    sims = (emb[1:] @ emb[0]).cpu().numpy()

    order = np.argsort(-sims)
    lines = [
        f"Anchor: {args.anchor.name}",
        f"Threshold: {threshold:.3f}",
        "Ranking (cosine similarity):",
    ]
    lines += [
        f"  {sims[i]:.4f}  {category(gallery[i])}  ({gallery[i].name})" for i in order
    ]
    best = order[0]
    lines.append(
        f"Result: {category(gallery[best])} (most similar: {gallery[best].name}, similarity {sims[best]:.4f})"
        if sims[best] >= threshold
        else f"Result: no match (best similarity {sims[best]:.4f} < {threshold:.3f})"
    )
    print("\n".join(lines))
    args.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
