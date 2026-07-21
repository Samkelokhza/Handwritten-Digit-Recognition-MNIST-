"""CNN in TensorFlow to classify MNIST digits with high accuracy."""

# Import TensorFlow and helper libraries
import tensorflow as tf
from tensorflow.keras import datasets, layers, models

# 1. Load the MNIST dataset (handwritten digits 0–9)
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

# 2. Normalize pixel values (0–255 → 0–1)
x_train, x_test = x_train / 255.0, x_test / 255.0

# 3. Reshape data to fit CNN input (28x28 → 28x28x1)
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# 4. Build the CNN model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')  # 10 classes (digits 0–9)
])

# 5. Compile the model (optimizer, loss, metrics)
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 6. Train the model
model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

# 7. Evaluate performance
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test accuracy: {test_acc:.4f}")
