import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from config import FEWSHOT_IMG_SIZE

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = transforms.Compose(
    [
        transforms.RandomResizedCrop(FEWSHOT_IMG_SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)
eval_tf = transforms.Compose(
    [
        transforms.Resize((FEWSHOT_IMG_SIZE, FEWSHOT_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)


class Encoder(nn.Module):
    """ResNet backbone -> L2-normalised embedding. Default: ResNet-18 trained from scratch (no pretrained
    weights, as required for the bird few-shot task). arch="resnet50", pretrained=True is the extra ImageNet trial."""

    def __init__(self, arch="resnet18", pretrained=False):
        super().__init__()
        self.backbone = getattr(models, arch)(weights="IMAGENET1K_V2" if pretrained else None)
        self.backbone.fc = nn.Identity()
        self.scale = nn.Parameter(torch.tensor(10.0))  # learnable cosine temperature

    def forward(self, x):
        return F.normalize(self.backbone(x), dim=-1)


def proto_logits(model, support, support_y, query, n_way):
    """Prototypical-network logits: scaled cosine similarity between queries and class means."""
    protos = torch.stack([support[support_y == c].mean(0) for c in range(n_way)])
    return model.scale * query @ F.normalize(protos, dim=-1).T


# ---------------- data ----------------
class ImageListDataset(torch.utils.data.Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = list(paths), list(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


class EpisodeSampler:
    """Yields index lists for N-way (K-shot + Q-query) episodes: per class [K support..., Q query...]."""

    def __init__(self, labels, n_way, k_shot, q_query, n_episodes, seed=None):
        self.by_class = {}
        for i, y in enumerate(labels):
            self.by_class.setdefault(y, []).append(i)
        self.classes = [
            c for c, idx in self.by_class.items() if len(idx) >= k_shot + q_query
        ]
        self.n_way, self.k, self.q, self.n_episodes, self.seed = (
            n_way,
            k_shot,
            q_query,
            n_episodes,
            seed,
        )

    def __len__(self):
        return self.n_episodes

    def __iter__(self):
        rng = random.Random(
            self.seed
        )  # fixed seed -> identical eval episodes every call
        for _ in range(self.n_episodes):
            batch = []
            for c in rng.sample(self.classes, self.n_way):
                batch += rng.sample(self.by_class[c], self.k + self.q)
            yield batch


def split_episode(x, n_way, k_shot, q_query):
    """x is ordered [class0: K+Q, class1: K+Q, ...] -> support, support_y, query, query_y."""
    x = x.view(n_way, k_shot + q_query, *x.shape[1:])
    support, query = x[:, :k_shot].flatten(0, 1), x[:, k_shot:].flatten(0, 1)
    sy = torch.arange(n_way, device=x.device).repeat_interleave(k_shot)
    qy = torch.arange(n_way, device=x.device).repeat_interleave(q_query)
    return support, sy, query, qy


# ---------------- preprocessing (used for training-data prep AND at test time) ----------------
def crop_box(image_rgb, box, pad=0.1):
    """Crop (x1,y1,x2,y2) from an HxWx3 array with `pad` relative margin."""
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    return image_rgb[y1:y2, x1:x2]


def detect_and_crop(detector, image_rgb, conf=0.25):
    """Crop the highest-confidence YOLO bird box. Returns (crop, box) or (whole image, None) if nothing found."""
    res = detector.predict(image_rgb[:, :, ::-1], conf=conf, verbose=False)[
        0
    ]  # ultralytics expects BGR arrays
    if res.boxes is None or len(res.boxes) == 0:
        return image_rgb, None
    box = res.boxes.xyxy[res.boxes.conf.argmax()].tolist()
    return crop_box(image_rgb, box), box


def apply_mask(image_rgb, mask):
    """Keep foreground pixels, zero everything else (black background)."""
    out = image_rgb.copy()
    out[mask == 0] = 0
    return out


# ---------------- inference helpers ----------------
def load_encoder(path, device):
    state = torch.load(path, map_location=device)
    model = Encoder("resnet50" if "backbone.layer1.0.conv3.weight" in state else "resnet18")
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.inference_mode()
def embed(model, images_rgb, device, batch=32):
    """images_rgb: list of HxWx3 uint8 arrays -> (N, D) embeddings."""
    out = []
    for i in range(0, len(images_rgb), batch):
        x = torch.stack(
            [
                eval_tf(Image.fromarray(np.ascontiguousarray(im)))
                for im in images_rgb[i : i + batch]
            ]
        )
        out.append(model(x.to(device)))
    return torch.cat(out)


def predict_species(model, bank, image_rgb, device):
    """bank = {"names": [...], "protos": (C, D)} saved by the notebook. Returns (species, cosine similarity)."""
    sims = embed(model, [image_rgb], device)[0] @ bank["protos"].to(device).T
    i = int(sims.argmax())
    return bank["names"][i], float(sims[i])
