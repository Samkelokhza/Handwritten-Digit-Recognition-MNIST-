"""
CNN for MNIST Classification
Trains a Convolutional Neural Network on the MNIST dataset using TensorFlow/Keras.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical


def load_and_preprocess_data():
    """Load MNIST dataset and preprocess it for the CNN."""
    (x_train, y_train), (x_test, y_test) = mnist.load_data()


    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0


    x_train = x_train[..., tf.newaxis]
    x_test = x_test[..., tf.newaxis]

s
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    return (x_train, y_train), (x_test, y_test)


def build_cnn(input_shape=(28, 28, 1), num_classes=10):
    """Build a CNN with convolutional, pooling, and dense layers."""
    model = models.Sequential([
   
        layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                      input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),


        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),

   
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])
    return model


def main():
  
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    print(f"Train shape: {x_train.shape}, Test shape: {x_test.shape}")


    model = build_cnn()
    model.summary()

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

  
    history = model.fit(
        x_train, y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=1,
    )


    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}")
    print(f"Test loss:     {test_loss:.4f}")


    model.save("mnist_cnn.keras")
    print("Model saved to mnist_cnn.keras")

    return history, test_acc


if __name__ == "__main__":
    main()
