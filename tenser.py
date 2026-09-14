"""
CNN in TensorFlow for MNIST Classification
------------------------------------------
This script builds, trains, and evaluates a Convolutional Neural Network (CNN)
to classify handwritten digits (0–9) from the MNIST dataset with high accuracy.
"""

import tensorflow as tf
from tensorflow.keras import datasets, layers, models

def load_and_preprocess_data():
    """
    Load the MNIST dataset and preprocess it:
    - Normalize pixel values (0–255 → 0–1).
    - Reshape data to fit CNN input (28x28 → 28x28x1).
    Returns:
        x_train, y_train, x_test, y_test (numpy arrays).
    """
    (x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    return x_train, y_train, x_test, y_test

def build_cnn_model():
    """
    Build a CNN model with:
    - Two convolutional + max pooling layers.
    - Flattening and dense layers.
    - Softmax output for 10 classes (digits 0–9).
    Returns:
        Compiled Keras model.
    """
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def train_and_evaluate(model, x_train, y_train, x_test, y_test):
    """
    Train the CNN model and evaluate its performance.
    Args:
        model: Compiled Keras CNN model.
        x_train, y_train: Training data and labels.
        x_test, y_test: Test data and labels.
    Returns:
        test_loss, test_acc (float values).
    """
    model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"Test accuracy: {test_acc:.4f}")
    return test_loss, test_acc

if __name__ == "__main__":
    x_train, y_train, x_test, y_test = load_and_preprocess_data()
    cnn_model = build_cnn_model()
    train_and_evaluate(cnn_model, x_train, y_train, x_test, y_test)
