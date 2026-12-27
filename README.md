# Fine-grained Animal Recognition

A multi-stage computer vision pipeline that classifies an image as a **bird, cat, or dog**, then predicts its **species or breed**. Computer Vision Fall ’26 project.

![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.4-ee4c2c)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%E2%89%A52.18-ff6f00)

> [!NOTE]
> The dataset (`CVDatasetFall26/`) and trained weights (`models/`) are not in the repository because of their size. [Download them from Google Drive](#download-data-and-models).

## Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Technologies](#technologies)
- [Installation](#installation)
- [Usage](#usage)
- [Workflow](#workflow)
- [Modules](#modules)
- [Configuration](#configuration)
- [Testing and Evaluation](#testing-and-evaluation)
- [Known Issues](#known-issues)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Contributing](#contributing)
- [Team](#team)
- [License](#license)

## Overview

Fine-grained recognition separates categories that look alike, such as two bird species. The project splits the problem into stages: find the broad animal class, isolate the animal, then run a model specialised for that class.

| Animal | Categories  | Images | Annotations           | Recognition method          |
| ------ | ----------- | ------ | --------------------- | --------------------------- |
| Bird   | 195 species | 11,431 | Masks, bounding boxes | Few-shot prototype matching |
| Cat    | 9 breeds    | 1,714  | Masks                 | ResNet-50 classifier        |
| Dog    | 21 breeds   | 4,119  | Masks                 | ResNet-50 classifier        |

## Features

- Three-way parent classification (MobileNetV2).
- Four-class segmentation: background, bird, cat, dog (DeepLabV3).
- Single-class bird detection (YOLO11n).
- Bird species recognition with a Prototypical Network trained from random initialisation.
- Two bird predictions per image: one from the detected crop, one from the segmented bird.
- Cat and dog breed classification on segmented images.
- Matching of one anchor bird against a gallery, with a “no match” threshold.

## Architecture

```mermaid
flowchart TD
    A[Input image] --> P[Parent classifier<br/>MobileNetV2]
    P -->|bird| D[Detector<br/>YOLO11n]
    D --> FC[Crop encoder + prototypes]
    P -->|bird| S[Segmenter<br/>DeepLabV3]
    S -->|bird pixels| FS[Segmented encoder + prototypes]
    P -->|cat or dog| S
    S -->|cat pixels| C[Cat ResNet-50]
    S -->|dog pixels| G[Dog ResNet-50]
    FC --> O[Result files]
    FS --> O
    C --> O
    G --> O
```

`main.py` loads all models once and passes NumPy RGB images between stages. The parent classifier runs on TensorFlow/Keras; the other stages use PyTorch (the detector through Ultralytics).

## Project Structure

```text
.
├── main.py                  # Integrated pipeline (command line)
├── individual_test.py       # Anchor-to-gallery bird matching
├── config.py                # Paths and shared constants
├── segmentation.py          # DeepLabV3 inference and mask utilities
├── few_shot.py              # Encoder, episodes, cropping, embeddings
├── catdog.py                # Cat/dog training and inference
├── class_mapping.json       # Parent class index to name (written by a notebook)
├── pyproject.toml           # Dependencies
├── uv.lock                  # Locked versions
├── .python-version          # 3.12
├── notebooks/
│   ├── parent_classifier.ipynb
│   ├── segmentation.ipynb
│   ├── bird_detector.ipynb
│   ├── few_shot.ipynb
│   ├── fewshot_eval.ipynb
│   ├── catdog.ipynb
│   └── runs/detect/val/     # Saved detector evaluation plots
└── report/
    ├── Fine-grained-Animal-Recognition-Report.pdf
    ├── few_shot_section.md
    └── figures/
```

## Technologies

| Category             | Tools                                      | Purpose                                |
| -------------------- | ------------------------------------------ | -------------------------------------- |
| Language             | Python 3.12                                | All code                               |
| Deep learning        | PyTorch, torchvision                       | Segmentation, few-shot, cat/dog models |
|                      | TensorFlow / Keras                         | Parent classifier                      |
|                      | Ultralytics                                | YOLO11n training and inference         |
| Image and data       | OpenCV, Pillow, NumPy                      | Loading, resizing, drawing             |
|                      | scikit-learn                               | Splits and metrics                     |
| Notebooks (optional) | Jupyter, Matplotlib, pandas, seaborn, tqdm | Training and analysis                  |
| Environment          | uv                                         | Dependency management                  |
| Storage              | Local files                                | No database                            |

| Model                                | Architecture                 | Initial weights   |
| ------------------------------------ | ---------------------------- | ----------------- |
| Parent classifier                    | MobileNetV2                  | ImageNet          |
| Segmenter                            | DeepLabV3, MobileNetV3-Large | ImageNet backbone |
| Comparison segmenter (notebook only) | U-Net, ResNet-18             | ImageNet          |
| Bird detector                        | YOLO11n                      | COCO              |
| Bird encoders (crop, segmented)      | ResNet-18                    | Random            |
| Cat and dog classifiers              | ResNet-50                    | ImageNet          |

## Installation

### Prerequisites

- Python 3.12 (`>=3.12,<3.13`)
- [uv](https://docs.astral.sh/uv/)
- The `CVDatasetFall26` dataset (for training), or all trained model files (for inference)
- An NVIDIA GPU is optional. `pyproject.toml` pins PyTorch to the CUDA 12.6 wheel index, so on platforms without those wheels (such as macOS) you may need to change `[tool.uv.sources]`.

### Set up

Clone or extract the project, then run these from its root folder:

```bash
uv sync                      # inference dependencies
uv sync --extra notebooks    # add notebook tools
```

`uv` creates the `.venv` virtual environment automatically. No environment variables are required.

The segmentation notebook also imports a package that is not listed in `pyproject.toml`:

```bash
uv pip install segmentation-models-pytorch
```

### Download data and models

| Download                | Link                                   | Extract to                               |
| ----------------------- | -------------------------------------- | ---------------------------------------- |
| Trained models          | [Google Drive](PASTE_MODELS_LINK_HERE)  | `models/` in the project root          |
| Dataset (training only) | [Google Drive](PASTE_DATASET_LINK_HERE) | `CVDatasetFall26/` in the project root |

After extracting, check that the paths match the layouts below, with no extra nested folder.

### Model files

For `main.py`, place these files under `models/`:

```text
models/
├── CVDatasetFall26_MobileNetV2_parent_classifier.keras
├── seg_models/best_deeplab_mobilenetv3.pth
├── bird_detection/yolo11n_bird/weights/best.pt
├── bird_fewshot/
│   ├── protonet_crop.pth
│   ├── protonet_seg.pth
│   ├── prototypes_crop.pt
│   ├── prototypes_seg.pt
│   └── threshold.json        # used by individual_test.py
└── catdog_models/
    ├── cat_classifier/segmented.pth
    └── dog_classifier/segmented.pth
```

Download these files using the link above, or train them with the notebooks.

### Dataset layout

```text
CVDatasetFall26/
├── Birds/
│   ├── images/<species>/<name>.jpg
│   ├── masks/<species>/<name>.png
│   └── bboxes/<species>/<name>.txt    # xmin ymin xmax ymax, in pixels
├── Cats/
│   ├── images/<breed>/<name>.jpg
│   └── masks/<breed>/<name>.png
└── Dogs/
    ├── images/<breed>/<name>.jpg
    └── masks/<breed>/<name>.png
```

## Usage

Run commands from the project root.

### Integrated pipeline

```bash
uv run python main.py --images path/to/images --out results
```

| Argument     | Required | Default     | Description                                                                              |
| ------------ | -------- | ----------- | ---------------------------------------------------------------------------------------- |
| `--images` | Yes      | —          | Folder of `.jpg`, `.jpeg`, `.png`, or `.bmp` files (subfolders are not searched) |
| `--out`    | No       | `results` | Output folder                                                                            |

Each image gets its own folder, named after the file:

| File                      | Content                                                                                                     |
| ------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `result.txt`            | Line 1: `bird`, `cat`, or `dog`. Line 2: breed, or `detection: <species> \| segmentation: <species>` |
| `segmentation_mask.png` | Colour mask: bird green, cat blue, dog red, background black                                                |
| `detection.png`         | Birds only: bounding box labelled with the crop model’s prediction                                         |

The terminal also prints the prediction and time per image.

### Anchor matching (birds)

```bash
uv run python individual_test.py --anchor path/to/anchor.jpg --images path/to/gallery
```

| Argument        | Required | Default                        | Description                           |
| --------------- | -------- | ------------------------------ | ------------------------------------- |
| `--anchor`    | Yes      | —                             | Query image                           |
| `--images`    | Yes      | —                             | Gallery folder, searched recursively  |
| `--threshold` | No       | Value in `threshold.json`    | Minimum cosine similarity for a match |
| `--out`       | No       | `individual_test_result.txt` | Report file                           |

A gallery image in a subfolder takes the subfolder name as its category; otherwise its filename is used. The script ranks all images and returns the best category or `no match`.

Example output from the project report (gallery list shortened):

```text
Anchor: Anna_Hummingbird.jpg
Threshold: 0.700
Ranking (cosine similarity):
  0.8121  Anna_Hummingbird  (Anna_Hummingbird.jpg)
  0.5247  Bohemian_Waxwing  (Bohemian_Waxwing.jpg)
Result: Anna_Hummingbird (most similar: Anna_Hummingbird.jpg, similarity 0.8121)
```

## Workflow

### Inference

1. The parent classifier pads and resizes the image to 224 × 224 and predicts the animal class.
2. The segmenter predicts a mask from a 256 × 256 input, resized back to the original size.
3. **Birds:** YOLO11n takes the highest-confidence box (threshold 0.25), with 10% padding. The crop and the segmented image are each compared with the 195 species prototypes.
4. **Cats and dogs:** the segmented image goes to the matching breed classifier.
5. Results are written to disk.

Fallbacks: with no detection, the full image is used as the crop. With no mask pixels for the expected animal, birds use the crop and cats or dogs use the original image.

### Training

```mermaid
flowchart LR
    DS[CVDatasetFall26] --> P[parent_classifier]
    DS --> S[segmentation]
    DS --> D[bird_detector]
    D --> F[few_shot]
    F --> E[fewshot_eval]
    S --> E
    S --> CD[catdog]
```

Start Jupyter with `uv run jupyter notebook` and run the notebooks from inside `notebooks/`, since several resolve paths from the current folder.

| Notebook              | Produces                                            | Before you run it                                                                                             |
| --------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `parent_classifier` | Keras models, split CSVs, `class_mapping.json`    | —                                                                                                            |
| `segmentation`      | `best_unet.pth`, `best_deeplab_mobilenetv3.pth` | Install the extra package, then **move the DeepLab file** from `notebooks/` to `models/seg_models/` |
| `bird_detector`     | YOLO dataset and weights                            | Create `data.yaml` (below)                                                                                  |
| `few_shot`          | Encoders, threshold, prototypes                     | See [Known Issues](#known-issues)                                                                              |
| `fewshot_eval`      | Extra metrics                                       | Needs `few_shot` outputs and the segmenter                                                                  |
| `catdog`            | `original.pth` and `segmented.pth` per animal   | Needs the segmenter                                                                                           |

The detector notebook reads `CVDatasetFall26/bird_detection/data.yaml` but does not create it. A file matching its folder layout would be:

```yaml
path: /absolute/path/to/CVDatasetFall26/bird_detection
train: images/train
val: images/val
test: images/test
names:
  0: bird
```

It also loads `yolo11n.pt` from the project root; this file is not included.

## Modules

| Module                 | Responsibility   | Main functions and classes                                                                             | Input → output                    | Uses                                                   |
| ---------------------- | ---------------- | ------------------------------------------------------------------------------------------------------ | ---------------------------------- | ------------------------------------------------------ |
| `main.py`            | Orchestration    | `load_models`, `parent_class`, `process_image`                                                   | Image folder → result folders     | `config`, `catdog`, `few_shot`, `segmentation` |
| `individual_test.py` | Gallery matching | `main`                                                                                               | Anchor, gallery → ranked report   | `config`, `few_shot`                               |
| `segmentation.py`    | Masks            | `load_segmenter`, `predict_mask`, `segment_animal`, `colorize`                                 | RGB array → mask, isolated animal | `config`                                             |
| `few_shot.py`        | Bird embeddings  | `Encoder`, `EpisodeSampler`, `proto_logits`, `detect_and_crop`, `embed`, `predict_species` | RGB array → species, similarity   | `config`                                             |
| `catdog.py`          | Breeds           | `build_segmented`, `train`, `load_classifier`, `predict`                                       | RGB array → breed                 | `config`, `segmentation`                           |
| `config.py`          | Shared settings  | Constants                                                                                              | —                                 | —                                                     |

## Configuration

Edit `config.py`; all paths are relative to the project root.

| Setting              | Default             | Meaning                     |
| -------------------- | ------------------- | --------------------------- |
| `DATA_DIR`         | `CVDatasetFall26` | Dataset root                |
| `MODEL_DIR`        | `models`          | Model root                  |
| `IMG_SIZE`         | `224`             | Parent classifier input     |
| `IMAGE_SIZE_SEG`   | `(256, 256)`      | Segmenter input             |
| `NUM_CLASSES_SEG`  | `4`               | Segmentation classes        |
| `FEWSHOT_IMG_SIZE` | `224`             | Bird encoder training input |

Training hyperparameters live in the notebooks and in `catdog.train()` (10 epochs, batch 8, learning rate 1e-4, seed 42).

## Testing and Evaluation

There is no automated test suite. Evaluation is done in the notebooks. The figures below come from the project report and were not re-run for this README.

| Task                         | Result                                 |
| ---------------------------- | -------------------------------------- |
| Parent classification (test) | 99.81% accuracy*                       |
| Segmentation (validation)    | 90.88% mean IoU, 97.36% pixel accuracy |
| Bird detection (test)        | 0.989 mAP50, 0.903 mAP50-95            |
| Cat breeds (validation)      | 96.50% original, 95.63% segmented      |
| Dog breeds (validation)      | 95.27% original, 94.30% segmented      |

\* Measured before a final six-epoch retraining on all images, so it does not describe the deployed model exactly.

**Few-shot, 39 unseen species:**

| Input                        | 5-way 1-shot | 5-way 5-shot |
| ---------------------------- | ------------ | ------------ |
| Detected crop                | 83.93%       | 92.98%       |
| Segmented, ground-truth mask | 85.20%       | 93.69%       |
| Segmented, predicted mask    | 82.83%       | 92.50%       |

**Across all 195 species** (closer to what `main.py` does):

| Input                     | All species, top-1 | Unseen species, top-1 | Unseen species, top-5 |
| ------------------------- | ------------------ | --------------------- | --------------------- |
| Detected crop             | 85.32%             | 54.65%                | 88.21%                |
| Segmented, predicted mask | 75.77%             | 46.49%                | 82.54%                |

Anchor matching reached **67.20%** decision accuracy on simulated trials at threshold 0.70.

See the [full report](report/Fine-grained-Animal-Recognition-Report.pdf) for methods and timings.

## Known Issues

**1. `few_shot.ipynb` needs files it cannot create.** Its evaluation cell loads `protonet_crop_pretrained.pth` and `protonet_seg_pretrained.pth`, whose training code is not in the repository. Remove the `crop-IN` and `seg-IN` entries so the later threshold and prototype cells can run.

**2. Manual steps in training.** `data.yaml`, the DeepLab file move, and `segmentation-models-pytorch` are not handled by the code.

## Limitations and Future Improvements

### Current limitations

- Only bird, cat, and dog are possible outputs; other images are still assigned to one of them.
- One result per image; multiple animals are not handled separately.
- Unseen bird species are much harder to recognise than trained ones.
- Same-species and different-species similarities overlap, which limits anchor matching.
- The segmented bird encoder was trained on ground-truth masks but receives predicted ones.
- Some reported scores are optimistic: model selection used validation data, and the segmenter and detector saw images later used in downstream experiments.
- Input files with the same name but different extensions share one output folder.

### Proposed improvements (not implemented)

- Add tests, including an import and smoke test for each script.
- Script the training steps, including `data.yaml` generation and model output paths.
- Add an “unknown animal” rejection option.
- Train the segmented encoder on predicted masks.
- Try stronger augmentation or more training species for unseen birds.

## Contributing

1. Create a branch for your change.
2. Keep shared paths and constants in `config.py`.
3. Run `main.py` and `individual_test.py` on sample images.
4. Do not commit datasets, model weights, or `.env` files.
5. Open a pull request describing the change and how you checked it.

## Team

Ahmed Hani · Ahmed Hesham Ahmed · Ahmed Hesham Mohamed · Nadine Hassan · Nour Diaa ElDin · Youssef Ahmed

## License

No license has been specified.

## Graphical Interface

A Streamlit app that runs the same pipeline as `main.py`: upload, classification scores, bird detection, segmentation, pipeline stages, image comparison, history and export.

```bash
uv sync
uv run streamlit run app.py
```

It needs the model files listed under [Installation](#installation). Open the address shown in the terminal. Switch light or dark mode in the app’s Settings menu. History is saved in `results/gui_history/`; delete that folder to clear it.

`app.py` holds the interface and `analysis.py` connects it to the existing inference functions.
