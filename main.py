import argparse
import time
import cv2
import numpy as np
import tensorflow as tf
import torch
from pathlib import Path
from PIL import Image
from tensorflow import keras
from ultralytics import YOLO

from catdog import load_classifier, predict
from config import PARENT_CLASSIFIER_MODEL
from config import CAT_CLASSIFIER_MODEL
from config import DOG_CLASSIFIER_MODEL
from config import IMG_SIZE
from config import BEST_MODEL_PATH
from config import FEWSHOT_CROP_BANK
from config import FEWSHOT_CROP_MODEL
from config import FEWSHOT_SEG_BANK
from config import FEWSHOT_SEG_MODEL
from segmentation import BIRD
from segmentation import CAT
from segmentation import DOG
from segmentation import colorize
from segmentation import load_segmenter
from segmentation import read_rgb
from segmentation import segment_animal
from few_shot import detect_and_crop
from few_shot import load_encoder
from few_shot import predict_species

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PARENT_NAMES = ["bird", "cat", "dog"]  # same order as the parent classifier outputs
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_models():
    return {
        "parent": keras.models.load_model(PARENT_CLASSIFIER_MODEL),
        "segmenter": load_segmenter(DEVICE),
        "detector": YOLO(str(BEST_MODEL_PATH)),
        "fs_crop": load_encoder(FEWSHOT_CROP_MODEL, DEVICE),
        "fs_seg": load_encoder(FEWSHOT_SEG_MODEL, DEVICE),
        "bank_crop": torch.load(FEWSHOT_CROP_BANK, map_location=DEVICE),
        "bank_seg": torch.load(FEWSHOT_SEG_BANK, map_location=DEVICE),
        "cat": load_classifier(CAT_CLASSIFIER_MODEL / "segmented.pth", DEVICE),
        "dog": load_classifier(DOG_CLASSIFIER_MODEL / "segmented.pth", DEVICE),
    }


def parent_class(model, path):
    image = tf.io.decode_image(
        tf.io.read_file(str(path)), channels=3, expand_animations=False
    )
    image = tf.cast(tf.image.resize_with_pad(image, IMG_SIZE, IMG_SIZE), tf.float32)
    return PARENT_NAMES[int(np.argmax(model.predict(image[None], verbose=0)[0]))]


def draw_box(image_rgb, box, label):
    out = image_rgb.copy()
    if box is None:
        cv2.putText(
            out, "no detection", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2
        )
        return out
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 3)
    cv2.putText(
        out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2
    )
    return out


def process_image(models, path, out_dir):
    image = read_rgb(path)
    kind = parent_class(models["parent"], path)
    out_dir.mkdir(parents=True, exist_ok=True)

    if kind == "bird":
        crop, box = detect_and_crop(models["detector"], image)
        by_crop, _ = predict_species(
            models["fs_crop"], models["bank_crop"], crop, DEVICE
        )
        mask, seg, found = segment_animal(models["segmenter"], image, BIRD, DEVICE)
        by_seg, _ = predict_species(
            models["fs_seg"], models["bank_seg"], seg if found else crop, DEVICE
        )
        subclass = f"detection: {by_crop} | segmentation: {by_seg}"
        Image.fromarray(draw_box(image, box, by_crop)).save(out_dir / "detection.png")
    else:
        class_id = CAT if kind == "cat" else DOG
        mask, seg, found = segment_animal(models["segmenter"], image, class_id, DEVICE)
        subclass = predict(models[kind], seg if found else image, DEVICE)

    Image.fromarray(colorize(mask)).save(out_dir / "segmentation_mask.png")
    (out_dir / "result.txt").write_text(f"{kind}\n{subclass}\n")
    return kind, subclass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in EXTS)
    if not paths:
        raise SystemExit("no images found")
    models = load_models()
    for path in paths:
        t0 = time.time()
        kind, subclass = process_image(models, path, args.out / path.stem)
        print(f"{path.name}: {kind} | {subclass} ({time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
