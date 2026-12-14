# Import required libraries
import cv2
import numpy as np

# Preprocess uploaded SEM image for CNN
def preprocess_image(image):
    # Convert image to grayscale
    image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)

    # Resize to the CNN input dimensions
    image = cv2.resize(image, (480, 480))

    # Normalize pixel values
    image = image.astype(np.float32) / 255.0

    # Add channel and batch dimensions
    image = np.expand_dims(image, axis=0)
    image = np.expand_dims(image, axis=0)

    return image