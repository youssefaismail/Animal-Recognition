# Part D – Bird Recognition with Few-Shot Learning (Member C)

## 1. Data preparation

**Dataset:** the Birds part of CVDatasetFall26 has 195 species and 11,431 images (40–60 per species). Every image
comes with a binary mask and a bounding box.

**Species holdout split (80 / 20 by species, seed 42).** A few-shot model has to recognise categories it never saw
during training. The split is therefore made by species, not by image:

| Split | Species | Images | Used for |
|---|---|---|---|
| Train | 156 | 9,162 | Training (both stages) |
| Validation (unseen) | 39 | 2,269 | Validation only. These species are never seen during training |

The split is saved in `CVDatasetFall26/bird_fewshot/splits.json`.

**Two input variants**, built once and cached on disk:

| Variant | How it is built |
|---|---|
| Detected crop | Every image goes through our trained YOLO11n bird detector (Part C). The highest-confidence box is cropped with 10 % padding. The detector found a bird in 11,426 of 11,431 images. For the 5 misses, the ground-truth box was used so that no image was lost. |
| Segmented bird | The original image is kept as it is for bird pixels, and every non-bird pixel is set to 0 (black background), using the bird mask. |

Data preparation took 10.5 min for all 11,431 images (RTX 3050 Laptop GPU).

**Preprocessing at train and test time:**
- Images are resized to 224 × 224 and normalised with the ImageNet mean and std (only the normalisation constants; no
  ImageNet weights are used, see Section 2).
- Training adds augmentation: random resized crop (scale 0.6–1.0), horizontal flip and colour jitter (0.2).

![Few-shot inputs](figures/fewshot_inputs_original_crop_segmented.png)
*Row 1: original image. Row 2: bird cropped by the detector. Row 3: segmented bird with a black background.*

## 2. Model and technique

**No pretrained weights.** The project rules require the bird few-shot model to be trained from scratch, and the
resulting model is the one used in both test scripts. The encoder is therefore **randomly initialised**. (An extra
trial with an ImageNet-pretrained encoder is reported separately in Section 8. It is not used by the test scripts.)

**Prototypical Network** (Snell et al., 2017) with a metric-learning embedding:

- **Encoder:** ResNet-18, random initialisation. The classification layer is removed, giving a 512-d embedding that
  is L2-normalised.
- **Prototype:** for each class, the mean embedding of its K support images.
- **Classification:** each query image is assigned to the nearest prototype by **cosine similarity**. A learnable
  temperature scales the logits, and the model is trained with cross-entropy over the episode's classes.

**Training has two stages**, both using only the 156 training species. A randomly initialised network cannot learn
useful features from a few hundred episodes alone, so the features are learned first:

| Stage | What happens | Settings |
|---|---|---|
| 1. Classification | The encoder learns features by classifying the 156 training species. A temporary linear head (512 → 156) is used and then discarded. | 40 epochs, batch 64, AdamW (lr 2e-3, one-cycle schedule, weight decay 5e-4), label smoothing 0.1, fp16 |
| 2. Episodic | Prototypical-network training. Every step is one *5-way 5-shot* episode: five random training species, 5 support and 5 query images each. The model learns a similarity metric that transfers to new species. | 10 epochs × 200 episodes, AdamW (lr 1e-4, weight decay 1e-4), cosine schedule, fp16 |

After every episodic epoch, the model is validated on 200 fixed 5-way 5-shot episodes (15 queries per class) drawn from
the 39 **unseen** species, and the best epoch is kept. Epoch 0 is the network right after stage 1.

The same procedure trains two models: one on detected crops (`protonet_crop.pth`) and one on segmented birds
(`protonet_seg.pth`).

## 3. Training and validation results

![Classification stage](figures/fewshot_classification_stage.png)
*Stage 1: loss and training accuracy on the 156 training species. Both models reach about 99.6–99.9 % training
accuracy.*

![Training curves](figures/fewshot_training_curves.png)
*Stage 2: loss and 5-way 5-shot accuracy per episodic epoch. Epoch 0 is the network after stage 1. The segmented model
drops in epoch 1 and recovers from epoch 2.*

| Model | After stage 1 (epoch 0), unseen species | Best val after stage 2 | Best epoch |
|---|---|---|---|
| Detected crop | 92.21 % | **93.03 %** | 10 |
| Segmented bird | 93.37 % | **93.83 %** | 7 |

Most of the accuracy comes from stage 1. The episodic stage adds +0.8 points (crop) and +0.5 points (segmented).

**Final evaluation.** Best checkpoints, 600 fixed episodes per setting, 15 queries per class, ± 95 % confidence
interval:

| Model | Setting | Train species | **Validation (unseen species)** |
|---|---|---|---|
| Detected crop | 5-way 1-shot | 98.09 ± 0.25 % | **83.93 ± 0.77 %** |
| Detected crop | 5-way 5-shot | 99.41 ± 0.09 % | **92.98 ± 0.42 %** |
| Segmented bird | 5-way 1-shot | 97.79 ± 0.27 % | **85.20 ± 0.77 %** |
| Segmented bird | 5-way 5-shot | 99.39 ± 0.09 % | **93.69 ± 0.39 %** |

Two observations:
- **The segmented input is slightly better** than the detected crop (+1.3 points 1-shot, +0.7 points 5-shot on unseen
  species). A plausible reason is that removing the background helps a network that has to learn its features
  from scratch on only 9,162 images, because it cannot use the background to tell species apart. We did not test this.
- **There is a generalisation gap.** Accuracy on the training species is about 99 %, but on unseen species it is 84–85 %
  (1-shot) and 93–94 % (5-shot). The network partly memorises the 156 training species. More training would not close
  this gap; stronger augmentation or more training species would be the next step.

![Validation episode](figures/fewshot_val_episode_1shot.png)
*A 5-way 1-shot validation episode on unseen species. Top row: the single support image per species. Rows 2–3: query
predictions (green = correct, red = wrong).*

## 4. Training and testing times

Measured on an NVIDIA GeForce RTX 3050 6 GB Laptop GPU:

| Model | Training time (stage 1 + stage 2) | Stage 1 per epoch | Stage 2 per epoch | Test time per 1-shot episode (80 images) | Test time per 5-shot episode (100 images) |
|---|---|---|---|---|---|
| Detected crop | 25.6 min | ~21 s | ~65 s | 83 ms | 99 ms |
| Segmented bird | 25.4 min | ~21 s | ~65 s | 90 ms | 114 ms |

Building the 195 species prototypes for the integrated pipeline took 32 s (crop) and 35 s (segmented).

The full training logs are saved in the executed notebook `notebooks/few_shot.ipynb`.

## 5. Individual test script – matching an anchor to unseen birds

`individual_test.py --anchor <image> --images <folder of N images>`

1. Every image (anchor and gallery) is cropped with the YOLO11n detector. If no bird is detected, the full image is
   used.
2. Each crop is embedded with the crop model.
3. The gallery images are ranked by cosine similarity to the anchor.
4. The category of the most similar image is returned, unless its similarity is below the **no-match threshold**, in
   which case the answer is "no match".

The output is printed and also written to a text file.

**Threshold calibration.** The individual test was simulated on the unseen species with 4,000 trials. Each trial uses
one anchor and a gallery of 10 images from 10 different species. In half of the trials the gallery contains another
image of the anchor's species.

| Result | Value |
|---|---|
| Best threshold (saved to `models/bird_fewshot/threshold.json`) | 0.70 |
| Accuracy of the full decision (correct match, or correct "no match") | 67.20 % |
| Top-1 accuracy when the match is present | 75.46 % |

![Threshold](figures/fewshot_threshold.png)
*Left: cosine similarity of same-species and different-species pairs (unseen species). The two distributions overlap.
Right: decision accuracy against threshold.*

**Example runs on unseen species** (anchor = first image of the species; the gallery holds one image each of Bohemian
Waxwing, Blue Grosbeak, American Crow, Arctic Tern and Baird's Sparrow, plus one more image of the anchor's species
when stated):

| Anchor | Gallery contains the same species? | Result |
|---|---|---|
| Anna Hummingbird | Yes | **Correct:** Anna_Hummingbird, similarity 0.8121 (next best 0.5247) |
| Anna Hummingbird | No | **Correct:** `no match (best similarity 0.5247 < 0.700)` |
| Blue Jay | Yes | **Missed:** best similarity 0.6721 is below 0.700, so the answer is `no match` |
| Boat-tailed Grackle | No | **Wrong match:** American Crow, similarity 0.7482 (the grackle lookalike) |

```
Anchor: Anna_Hummingbird      Threshold: 0.700
Ranking (cosine similarity):
  0.8121  Anna_Hummingbird  (Anna_Hummingbird.jpg)
  0.5247  Bohemian_Waxwing  (Bohemian_Waxwing.jpg)
  0.4617  Artic_Tern  (Artic_Tern.jpg)
  0.4253  Blue_Grosbeak  (Blue_Grosbeak.jpg)
  0.3150  American_Crow  (American_Crow.jpg)
  0.2439  Baird_Sparrow  (Baird_Sparrow.jpg)
Result: Anna_Hummingbird (most similar: Anna_Hummingbird.jpg, similarity 0.8121)
```

The two failures illustrate the overlap in the histogram: some same-species pairs score below the threshold, and some
visually similar species (crow and grackle) score above it. The 67.20 % figure above is the overall behaviour; the four
rows are examples, not a benchmark.

## 6. Use in the integrated pipeline

`few_shot.predict_species()` compares a bird to the saved **species prototypes**: the mean embedding of all images of
each of the 195 species (`prototypes_crop.pt`, `prototypes_seg.pt`). The integrated test script calls it twice:
- with the detector crop and the crop model;
- with the segmented bird and the segmented model.

This gives the two bird subclass predictions required by the project.

## 7. Limitations

- **Segmented-model training masks.** The segmented model was trained on the dataset's ground-truth masks. In the
  integrated pipeline it receives masks predicted by the segmentation model, so accuracy there is lower than
  reported in Section 3 (measured in Section 9: 82.8 % 1-shot and 92.5 % 5-shot on unseen species).
- **Generalisation gap.** About 99 % on training species against 84–85 % (1-shot) on unseen species (Section 3).
- **No-match threshold.** The decision accuracy is 67 %, because same-species and different-species similarities
  overlap (Section 5).
- **Detector overlap.** The bird detector was trained on 70 % of the images of all species. Its crops are therefore
  slightly better on those images than on truly new photos. This affects data preparation only, not the species
  holdout used for the few-shot evaluation.

## 8. Extra trial: ImageNet-pretrained encoder (not used by the test scripts)

For comparison, the first version of this work used a **ResNet-50 pretrained on ImageNet**, trained episodically for
10 epochs (5-way 5-shot, same settings as stage 2). Because the project requires the bird few-shot model to be trained
from scratch, these models are kept only as an extra trial (`models/bird_fewshot/*_pretrained.*`). The integrated and
individual test scripts do **not** use them.

| Model | Setting | Train species | Validation (unseen species) |
|---|---|---|---|
| Crop, ImageNet ResNet-50 | 5-way 1-shot | 96.60 ± 0.41 % | 93.13 ± 0.57 % |
| Crop, ImageNet ResNet-50 | 5-way 5-shot | 98.53 ± 0.21 % | 97.19 ± 0.32 % |
| Segmented, ImageNet ResNet-50 | 5-way 1-shot | 94.48 ± 0.53 % | 89.60 ± 0.72 % |
| Segmented, ImageNet ResNet-50 | 5-way 5-shot | 97.73 ± 0.27 % | 95.96 ± 0.36 % |

Training time was 151.4 min (crop) and 141.9 min (segmented), and the test time per episode was about 182–224 ms.
Compared with the from-scratch models, the pretrained encoder is better by 4–9 points on unseen species (1-shot) and
by 2–4 points (5-shot). For the pretrained crop model, the calibrated threshold was 0.60 with 76.38 % decision
accuracy. ImageNet features generalise to new species better than features learned from 9,162 bird images alone.

## 9. Additional evaluation: predicted masks and all 195 species

Run with `notebooks/fewshot_eval.ipynb`. The bird masks come from the segmentation model of Part B (DeepLabV3
MobileNetV3, validation mIoU 0.909). All 11,431 images contained bird pixels, so the crop fallback was never needed.

**9.1 Segmented model with predicted masks** (5-way, 600 episodes, unseen species):

| Input | 5-way 1-shot | 5-way 5-shot |
|---|---|---|
| Segmented, ground-truth masks (Section 3) | 85.20 % | 93.69 % |
| Segmented, **predicted** masks | 82.83 % | 92.50 % |
| Detected crop (Section 3) | 83.93 % | 92.98 % |

Predicted masks cost 2.4 points (1-shot) and 1.2 points (5-shot) because the segmentation model makes mistakes at the
bird's edge. With predicted masks, which is what the integrated pipeline uses, the segmented model is no longer better
than the detected crop.

**9.2 Classification over all 195 species.** For each species, 80 % of its images build the prototype (mean embedding)
and the remaining 20 % are test images. The test image is compared with all 195 prototypes, which is much harder than
a 5-way episode. Training species were seen during training, unseen species were not, so the two groups are reported
separately:

| Model | Species group | Top-1 | Top-5 |
|---|---|---|---|
| Detected crop | All 195 | **85.32 %** | 96.94 % |
| Detected crop | 156 training species | 92.92 % | 99.10 % |
| Detected crop | 39 unseen species | 54.65 % | 88.21 % |
| Segmented (predicted masks) | All 195 | 75.77 % | 93.24 % |
| Segmented (predicted masks) | 156 training species | 83.02 % | 95.90 % |
| Segmented (predicted masks) | 39 unseen species | 46.49 % | 82.54 % |

The crop model is better than the segmented model in every row (about 10 points top-1 overall). For species the
network was trained on, top-1 is 93 % (crop). For species it has never seen, top-1 over 195 candidates is only 55 %,
although the right species is in the top 5 for 88 % of images. This is the generalisation gap from Section 3 in the
harder 195-way setting.
