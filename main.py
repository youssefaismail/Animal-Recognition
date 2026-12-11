import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path

# from config import MODEL_DIR
from config import PARENT_CLASSIFIER_MODEL
from config import CAT_CLASSIFIER_MODEL
from config import DOG_CLASSIFIER_MODEL
from config import BIRD_CLASSIFIER_MODEL
from config import CLASSES
from config import IMG_SIZE

def load_models():
    """
    take the models path(saved weights) and return all of them
    """

    parent_classifier_model = keras.models.load_model(PARENT_CLASSIFIER_MODEL)
    bird_classifier_model = keras.models.load_model(BIRD_CLASSIFIER_MODEL)
    dog_classifier_model = keras.models.load_model(DOG_CLASSIFIER_MODEL)
    cat_classifier_model = keras.models.load_model(CAT_CLASSIFIER_MODEL)
    return {
        "parent_classifier": parent_classifier_model,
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
