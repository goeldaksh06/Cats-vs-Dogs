from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# 🐱🐶 Step 1: Initialize the CNN
model = Sequential()

# Step 2: First Convolution + Pooling
model.add(Conv2D(filters=32, kernel_size=(3,3), activation='relu', input_shape=(150, 150, 3)))
model.add(MaxPooling2D(pool_size=(2,2)))

# Step 3: Second Convolution + Pooling
model.add(Conv2D(filters=64, kernel_size=(3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

# Step 4: Third Convolution + Pooling (optional, deeper features)
model.add(Conv2D(filters=128, kernel_size=(3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

# Step 5: Dropout to prevent overfitting
model.add(Dropout(0.3))

# Step 6: Flatten the feature maps
model.add(Flatten())

# Step 7: Fully Connected Layers
model.add(Dense(128, activation='relu'))  # hidden dense layer
model.add(Dropout(0.3))                  # optional dropout

# Step 8: Output Layer for binary classification
model.add(Dense(1, activation='sigmoid'))  # 1 neuron, sigmoid → cat or dog

# ✅ Summary of the model
model.summary()
