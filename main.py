import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
import cv2
import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

# from config import MODEL_DIR
from config import PARENT_CLASSIFIER_MODEL
from config import CAT_CLASSIFIER_MODEL
from config import DOG_CLASSIFIER_MODEL
from config import BIRD_CLASSIFIER_MODEL
from config import ANIMAL_SEGMENTATION_MODEL
from config import CLASSES
from config import IMG_SIZE
from config import IMAGE_SIZE_SEG
from config import NUM_CLASSES_SEG
from config import SEG_CLASS_NAMES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_models():
    """
    take the models path(saved weights) and return all of them
    """

    checkpoint = torch.load(ANIMAL_SEGMENTATION_MODEL, map_location=DEVICE)

    parent_classifier_model = keras.models.load_model(PARENT_CLASSIFIER_MODEL)
    bird_classifier_model = keras.models.load_model(BIRD_CLASSIFIER_MODEL)
    dog_classifier_model = keras.models.load_model(DOG_CLASSIFIER_MODEL)
    cat_classifier_model = keras.models.load_model(CAT_CLASSIFIER_MODEL)
    animals_segmentation_model = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=NUM_CLASSES_SEG).load_state_dict(checkpoint["model_state_dict"])


    return {
        "parent_classifier": parent_classifier_model,
        "animal_segmentation_model": animals_segmentation_model.to(DEVICE),
        # "bird_classifier": bird_classifier_model,
        # "dog_classifier": dog_classifier_model,
        # "cat_classifier": cat_classifier_model,
    }


def parent_class(model, image):
    image = tf.expand_dims(image, axis=0)
    probabilities = model.predict(image, verbose=0)[0]
    predicted_index = np.argmax(probabilities)

    return CLASSES[predicted_index]


def bird_class(models, image):
    """
    - load the bird detection model
    - detect the bird and predict its bounding box
    - crop the detected bird from the original image
    - save the detection visualization

    - load the bird segmentation model
    - predict the segmentation mask
    - generate the segmented bird image
    - save the segmentation visualization

    - load the detection-based few-shot model
    - predict the bird subclass using the detected crop

    - load the segmentation-based few-shot model
    - predict the bird subclass using the segmented bird image

    - return both subclass predictions

    args:
        image

    returns:
        detection_based_subclass
        segmentation_based_subclass
    """
    pass


def dog_class(models, image):
    """
    - load the animal segmentation model
    - predict the segmentation mask
    - generate the segmented dog image
    - save the segmentation visualization

    - load the original-image dog recognition model
    - predict the dog subclass using the original image

    - load the segmented-image dog recognition model
    - predict the dog subclass using the segmented dog image

    - return both subclass predictions

    args:
        image

    returns:
        original_based_subclass
        segmented_based_subclass
    """
    pass


def cat_class(models, image):
    """
    - load the animal segmentation model
    - predict the segmentation mask
    - generate the segmented cat image
    - save the segmentation visualization

    - load the original-image cat recognition model
    - predict the cat subclass using the original image

    - load the segmented-image cat recognition model
    - predict the cat subclass using the segmented cat image

    - return both subclass predictions

    args:
        image

    returns:
        original_based_subclass
        segmented_based_subclass
    """
    pass


def save_results(
    image_name,
    parent_class,
    subclass_predictions,
    detection_visualization=None,
    segmentation_visualization=None,
):
    """
    - save the parent class prediction
    - save the recognized subclass predictions
    - save the detection visualization (bird only)
    - save the segmentation visualization
    - save all outputs in the corresponding image results directory

    args:
        image_name
        parent_class
        subclass_predictions
        detection_visualization
        segmentation_visualization
    """

    pass


def process_image(models, image, image_name):
    pclass = parent_class(models["parent_classifier"], image)

    if pclass == "bird":
        predictions = bird_class(models, image)

    elif pclass == "dog":
        predictions = dog_class(models, image)

    elif pclass == "cat":
        predictions = cat_class(models, image)

    else:
        raise ValueError("Unknown parent class")

    save_results(image_name, pclass, predictions)


def preprocess_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize_with_pad(image, IMG_SIZE, IMG_SIZE)
    image = tf.cast(image, tf.float32)

    return image

def preprocess_image_segmentation(image_rgb, image_size=IMAGE_SIZE_SEG):
    resized_image = cv2.resize(image_rgb, image_size, interpolation=cv2.INTER_LINEAR)
    resized_image = resized_image.astype(np.float32) / 255.0

    image_tensor = torch.from_numpy(resized_image).permute(2, 0, 1) # Convert HWC to CHW

    image_tensor = image_tensor.unsqueeze(0) # Add batch dimension because model expects

    return image_tensor


def segment_animal(model, image_rgb, target_animal, device=DEVICE, image_size=IMAGE_SIZE_SEG):
    # Validate requested animal
    if target_animal not in SEG_CLASS_NAMES:
        raise ValueError(f"Unknown animal: {target_animal}. ", f"Choose from: bird, cat, dog.")

    if target_animal == "background":
        raise ValueError("Target must be bird, cat, or dog.")

    target_class = SEG_CLASS_NAMES[target_animal]

    # Store original dimensions
    original_height, original_width = image_rgb.shape[:2]

    # Preprocess image
    image_tensor = preprocess_image(image_rgb, image_size)
    image_tensor = image_tensor.to(device)

    # Model inference
    model.eval()

    with torch.inference_mode():

        outputs = model(image_tensor)

        # Extract segmentation logits
        logits = outputs["out"]

        # Get predicted class for every pixel
        prediction = torch.argmax(logits, dim=1)

    # Convert prediction to NumPy
    prediction = prediction.squeeze(0).cpu().numpy()

    # Create binary mask for requested animal
    animal_mask = (prediction == target_class).astype(np.uint8)

    # Resize mask back to original dimensions
    animal_mask = cv2.resize(animal_mask, (original_width, original_height), interpolation=cv2.INTER_NEAREST)

    # Apply mask to original RGB image
    segmented_image = image_rgb.copy()
    segmented_image[animal_mask == 0] = 0

    return animal_mask, segmented_image

def load_image(image_path, label):
    image = preprocess_image(image_path)
    return image, label


def load_test_images(path: str):
    image_paths = sorted(
        [
            str(p)
            for p in Path(path).iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
    )

    images = [preprocess_image(image_path) for image_path in image_paths]

    return image_paths, images


def main():

    TEST_IMAGES_DIR='' # imgs folder path

    models = load_models()
    image_paths, images = load_test_images(TEST_IMAGES_DIR)

    for image_path, image in zip(image_paths, images):
        process_image(models, image, image_path)


if __name__ == "__main__":
    main()
