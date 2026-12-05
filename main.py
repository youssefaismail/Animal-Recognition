
def load_models(path):
    '''
    take the models path(saved weights) and return all of them
    '''

    pass


def parent_class(model, image):
    """
    - load the parent_classifier model
    - preprocess the input image
    - predict the parent class (bird, dog, cat)
    - return the predicted parent class

    args:
        image

    returns:
        parent_class
    """
    pass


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


def save_results(image_name, parent_class, subclass_predictions,
                 detection_visualization=None,
                 segmentation_visualization=None):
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

def load_test_images(path:str):
    '''
    arg: path
    return: image name(file_path), and image
    '''

    pass

def main():
    models = load_models()
    images = load_test_images()

    for image_name, image in images:
        process_image(models, image, image_name)


if __name__ == "__main__":
    main()
