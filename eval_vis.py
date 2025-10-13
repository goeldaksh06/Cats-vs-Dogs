import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os
import random

# Load model
model = tf.keras.models.load_model("cats_vs_dogs_model.keras")

# Plot accuracy and loss curves
history = np.load("training_history.npy", allow_pickle=True).item()

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history['accuracy'], label='Train Accuracy')
plt.plot(history['val_accuracy'], label='Val Accuracy')
plt.legend()
plt.title("Accuracy over Epochs")

plt.subplot(1,2,2)
plt.plot(history['loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Val Loss')
plt.legend()
plt.title("Loss over Epochs")
plt.show()

# Evaluate on test/validation set
test_data = tf.keras.preprocessing.image_dataset_from_directory(
    "data/validation",
    image_size=(150,150),
    batch_size=32
)
loss, acc = model.evaluate(test_data)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")

# Visualize predictions
class_names = list(test_data.class_names)
plt.figure(figsize=(10,10))
for images, labels in test_data.take(1):
    preds = model.predict(images)
    preds = tf.nn.sigmoid(preds)
    preds = tf.where(preds < 0.5, 0, 1)
    for i in range(9):
        ax = plt.subplot(3,3,i+1)
        plt.imshow(images[i].numpy().astype("uint8"))
        actual = class_names[labels[i]]
        predicted = class_names[int(preds[i])]
        color = "green" if actual == predicted else "red"
        plt.title(f"Pred: {predicted}\nTrue: {actual}", color=color)
        plt.axis("off")
plt.show()
