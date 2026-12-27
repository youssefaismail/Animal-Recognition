"""Cat / Dog breed classification (transfer learning), on original and segmented images."""
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from config import CAT_CLASSIFIER_MODEL, DATA_DIR, DOG_CLASSIFIER_MODEL
from segmentation import CAT, DOG, read_rgb, segment_animal

ANIMALS = {"Cats": (CAT, CAT_CLASSIFIER_MODEL), "Dogs": (DOG, DOG_CLASSIFIER_MODEL)}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())


train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class Images(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = paths, labels, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def list_images(animal):
    root = DATA_DIR / animal / "images"
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    paths, labels = [], []
    for i, name in enumerate(classes):
        for p in sorted((root / name).glob("*.jpg")):
            paths.append(p)
            labels.append(i)
    return paths, labels, classes


def build_segmented(animal, segmenter, device):
    """Cache the segmented copy of every image, using the PREDICTED mask (same as test time)."""
    class_id = ANIMALS[animal][0]
    paths, labels, classes = list_images(animal)
    out_paths, missed, t0 = [], 0, time.time()
    for p in paths:
        out = DATA_DIR / "catdog_segmented" / animal / p.parent.name / f"{p.stem}.png"
        if not out.exists():
            image = read_rgb(p)
            _, seg, found = segment_animal(segmenter, image, class_id, device)
            if not found:  # no pixel of this animal: keep the original image
                seg, missed = image, missed + 1
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(seg).save(out)
        out_paths.append(out)
    print(f"{animal}: {len(out_paths)} segmented images in {time.time() - t0:.0f}s, {missed} without a mask")
    return out_paths, labels, classes


def build_model(n_classes, pretrained=True):
    model = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def run_epoch(model, loader, device, opt=None):
    model.train(opt is not None)
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(opt is not None), torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return loss_sum / n, correct / n


def train(paths, labels, classes, save_path, device, epochs=10, batch=8, lr=1e-4, pretrained=True, workers=4):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    tr_p, va_p, tr_y, va_y = train_test_split(paths, labels, test_size=0.2, random_state=42, stratify=labels)
    print(f"train {len(tr_p)} / val {len(va_p)} images, {len(classes)} classes")
    tr = DataLoader(Images(tr_p, tr_y, train_tf), batch, shuffle=True, num_workers=workers)
    va = DataLoader(Images(va_p, va_y, eval_tf), batch, num_workers=workers)
    model = build_model(len(classes), pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best, t0 = -1.0, time.time()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        tl, ta = run_epoch(model, tr, device, opt)
        vl, va_acc = run_epoch(model, va, device)
        sched.step()
        for key, value in zip(history, (tl, ta, vl, va_acc)):
            history[key].append(value)
        print(f"epoch {epoch:2d}  train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va_acc:.4f}")
        if va_acc > best:
            best = va_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes}, save_path)
    train_time = time.time() - t0
    model, _ = load_classifier(save_path, device)
    t1 = time.time()
    run_epoch(model, va, device)
    test_ms = (time.time() - t1) / len(va_p) * 1000
    print(f"best val acc {best:.4f} | training {train_time / 60:.1f} min | test {test_ms:.1f} ms/image")
    return history, (va_p, va_y)


def load_classifier(path, device):
    ckpt = torch.load(path, map_location=device)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["classes"]


@torch.inference_mode()
def predict_probs(classifier, image_rgb, device):
    model, classes = classifier
    x = eval_tf(Image.fromarray(image_rgb))[None].to(device)
    return classes, model(x).softmax(1)[0].cpu().tolist()


def predict(classifier, image_rgb, device):
    classes, probs = predict_probs(classifier, image_rgb, device)
    return classes[int(np.argmax(probs))]
