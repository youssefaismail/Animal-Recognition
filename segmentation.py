"""DeepLabV3 multiclass segmentation inference (0=background, 1=bird, 2=cat, 3=dog)."""

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

from config import ANIMAL_SEGMENTATION_MODEL, IMAGE_SIZE_SEG, NUM_CLASSES_SEG

ImageFile.LOAD_TRUNCATED_IMAGES = True  # the dataset has a few damaged JPEGs

BIRD, CAT, DOG = 1, 2, 3
COLORS = np.array(
    [
        (0, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 0, 0),
    ],
    np.uint8,
)  # RGB


def read_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def load_segmenter(device, path=ANIMAL_SEGMENTATION_MODEL):
    model = deeplabv3_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=NUM_CLASSES_SEG
    )
    model.load_state_dict(torch.load(path, map_location=device)["model_state_dict"])
    return model.to(device).eval()


@torch.inference_mode()
def predict_mask(model, image_rgb, device):
    """Multiclass mask at the original image size. Same preprocessing as training (RGB, /255)."""
    x = (
        cv2.resize(image_rgb, IMAGE_SIZE_SEG, interpolation=cv2.INTER_LINEAR).astype(
            np.float32
        )
        / 255.0
    )
    x = torch.from_numpy(x).permute(2, 0, 1)[None].to(device)
    pred = model(x)["out"].argmax(1)[0].cpu().numpy().astype(np.uint8)
    h, w = image_rgb.shape[:2]
    return cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)


def segment_animal(model, image_rgb, class_id, device):
    """Returns (multiclass mask, image with everything except `class_id` set to black, found)."""
    mask = predict_mask(model, image_rgb, device)
    out = image_rgb.copy()
    out[mask != class_id] = 0
    return mask, out, bool((mask == class_id).any())


def colorize(mask):
    return COLORS[mask]
