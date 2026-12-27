"""Connects the GUI to the existing pipeline. No model code lives here."""
import cv2

import config as c
from catdog import predict_probs
from few_shot import detect_and_crop, embed
from main import DEVICE, PARENT_NAMES, draw_box, load_models, parent_probs
from segmentation import BIRD, CAT, DOG, colorize, read_rgb, segment_animal

MODEL_FILES = [
    c.PARENT_CLASSIFIER_MODEL, c.ANIMAL_SEGMENTATION_MODEL, c.BEST_MODEL_PATH,
    c.FEWSHOT_CROP_MODEL, c.FEWSHOT_SEG_MODEL, c.FEWSHOT_CROP_BANK,
    c.FEWSHOT_SEG_BANK, c.CAT_CLASSIFIER_MODEL / "segmented.pth",
    c.DOG_CLASSIFIER_MODEL / "segmented.pth",
]


def top(names, scores, k=5):
    ranked = sorted(zip(names, scores), key=lambda p: p[1], reverse=True)[:k]
    return [{"name": n, "score": float(s)} for n, s in ranked]


def species(models, key, image):
    bank = models[f"bank_{key}"]
    sims = embed(models[f"fs_{key}"], [image], DEVICE)[0] @ bank["protos"].to(DEVICE).T
    return top(bank["names"], sims.tolist())


def analyze(models, path):
    """Return (summary dict, {stage name: RGB image}) in execution order."""
    image = read_rgb(path)
    probs = parent_probs(models["parent"], path)
    kind = PARENT_NAMES[int(probs.argmax())]
    images = {"Original": image}
    info = {"animal": kind, "animal_probabilities": top(PARENT_NAMES, probs, 3)}

    if kind == "bird":
        crop, box, conf = detect_and_crop(models["detector"], image, return_conf=True)
        by_crop = species(models, "crop", crop)
        label = by_crop[0]["name"]
        images["Detection"] = draw_box(image, box, label)
        images["Crop"] = crop
        info.update(box=box, detection_confidence=conf, from_crop=by_crop)

    class_id = {"bird": BIRD, "cat": CAT, "dog": DOG}[kind]
    mask, seg, found = segment_animal(models["segmenter"], image, class_id, DEVICE)
    color = colorize(mask)
    images["Mask"] = color
    images["Overlay"] = cv2.addWeighted(image, 0.65, color, 0.35, 0)
    images["Segmented"] = seg
    info["mask_found"] = found

    # Same fallbacks as main.process_image
    if kind == "bird":
        info["from_segmentation"] = species(models, "seg", seg if found else crop)
    else:
        classes, p = predict_probs(models[kind], seg if found else image, DEVICE)
        info["breeds"] = top(classes, p)
    return info, images
