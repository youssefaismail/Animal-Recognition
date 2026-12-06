from pathlib import Path

# PROJECT_ROOT = Path.cwd().parent

PROJECT_ROOT = Path.cwd()
DATA_DIR = PROJECT_ROOT / "CVDatasetFall26"
MODEL_DIR = PROJECT_ROOT / "models"

PARENT_CLASSIFIER_MODEL=MODEL_DIR / "CVDatasetFall26_MobileNetV2_parent_classifier.keras"

BIRD_CLASSIFIER_MODEL=MODEL_DIR /'bird_classifier'
DOG_CLASSIFIER_MODEL = MODEL_DIR / "dog_classifier"
CAT_CLASSIFIER_MODEL = MODEL_DIR / "cat_classifier"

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

NUM_CLASSES = 3
IMG_SIZE = 224
