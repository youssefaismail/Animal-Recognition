from pathlib import Path

# PROJECT_ROOT = Path.cwd().parent

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "CVDatasetFall26"
MODEL_DIR = PROJECT_ROOT / "models"
SEG_MODEL_DIR = MODEL_DIR / "seg_models"

PARENT_CLASSIFIER_MODEL=MODEL_DIR / "CVDatasetFall26_MobileNetV2_parent_classifier.keras"

BIRD_CLASSIFIER_MODEL=MODEL_DIR /'bird_classifier'
# DOG_CLASSIFIER_MODEL = MODEL_DIR / "dog_classifier"
# CAT_CLASSIFIER_MODEL = MODEL_DIR / "cat_classifier"

DOG_CLASSIFIER_MODEL = MODEL_DIR / "catdog_models" / "dog_classifier"
CAT_CLASSIFIER_MODEL = MODEL_DIR / "catdog_models" / "cat_classifier"

ANIMAL_SEGMENTATION_MODEL = SEG_MODEL_DIR / "best_deeplab_mobilenetv3.pth"

SPLIT_DIR = DATA_DIR / "splits"

IMAGES_DIR = DATA_DIR / "Birds" / "images"
BBOXES_DIR = DATA_DIR / "Birds" / "bboxes"
MASKS_DIR = DATA_DIR / "Birds" / "masks"

DETECTOR_MODEL = MODEL_DIR / "bird_detection"
WEIGHTS_DIR = DETECTOR_MODEL / "yolo11n_bird" / "weights"
BEST_MODEL_PATH = WEIGHTS_DIR / "best.pt"
DETECTOR_DATA_DIR = DATA_DIR / "bird_detection"

yaml_path = DETECTOR_DATA_DIR / "data.yaml"

CLASSES = ["Birds", "Cats", "Dogs"]
SEG_CLASS_NAMES = {
    0: "Background",
    1: "Bird",
    2: "Cat",
    3: "Dog"
}

NUM_CLASSES = 3
IMG_SIZE = 224

NUM_CLASSES_SEG = 4
IMAGE_SIZE_SEG = (256, 256)


# Few-shot bird recognition (Member C)
FEWSHOT_DATA_DIR = (
    DATA_DIR / "bird_fewshot"
)  # prepared crops/ and segmented/ images + splits.json
FEWSHOT_MODEL_DIR = MODEL_DIR / "bird_fewshot"
FEWSHOT_CROP_MODEL = FEWSHOT_MODEL_DIR / "protonet_crop.pth"
FEWSHOT_SEG_MODEL = FEWSHOT_MODEL_DIR / "protonet_seg.pth"
FEWSHOT_CROP_BANK = (
    FEWSHOT_MODEL_DIR / "prototypes_crop.pt"
)  # per-species prototypes for the integrated pipeline
FEWSHOT_SEG_BANK = FEWSHOT_MODEL_DIR / "prototypes_seg.pt"
FEWSHOT_THRESHOLD = FEWSHOT_MODEL_DIR / "threshold.json"  # "no match" cosine threshold
FEWSHOT_IMG_SIZE = 224
