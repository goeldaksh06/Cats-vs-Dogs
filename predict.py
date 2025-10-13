import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import os

# Load the trained model
model = tf.keras.models.load_model('cats_vs_dogs_model.keras')

# Path to your image (change this)
img_path = "test_images/my_test_image.jpg"

# Load and preprocess image
img = image.load_img(img_path, target_size=(150, 150))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

# Predict
prediction = model.predict(img_array)[0][0]
label = "Dog 🐶" if prediction > 0.5 else "Cat 🐱"
confidence = prediction if prediction > 0.5 else 1 - prediction

print(f"Prediction: {label}")
print(f"Confidence: {confidence*100:.2f}%")

# Show image
plt.imshow(image.load_img(img_path))
plt.title(f"{label} ({confidence*100:.2f}%)")
plt.axis("off")
plt.show()
