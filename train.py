from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 🗂️ Dataset setup

train_dir = r"C:\Users\daksh\OneDrive\PROJECTS\Cats vs Dogs\dataset\train"
test_dir  = r"C:\Users\daksh\OneDrive\PROJECTS\Cats vs Dogs\dataset\test"

IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32

# 🔄 Data Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

validation_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

print("✅ Data loaded successfully!")
print("Class indices:", train_generator.class_indices)

# 🧠 Step 1: Load MobileNetV2

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(150,150,3))

# Step 2: Freeze base layers
base_model.trainable = False

# Step 3: Add custom top layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(1, activation='sigmoid')(x)

# Step 4: Create the model
model = Model(inputs=base_model.input, outputs=predictions)

# Step 5: Compile
model.compile(
    optimizer=SGD(learning_rate=0.001, momentum=0.9),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 🚀 Step 6: Train the model

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
checkpoint = ModelCheckpoint("cats_vs_dogs_model.keras", save_best_only=True, monitor='val_accuracy')
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=validation_generator,
    callbacks=[early_stop, checkpoint]
)

# Save training history
import numpy as np
np.save("training_history.npy", history.history)
print("✅ Training history saved!")
print("🎉 Training complete!")

print("🎉 Training complete!")

# Save training history
import numpy as np
np.save("training_history.npy", history.history)
print("✅ Training history saved!")

# Save final model
model.save("cats_vs_dogs_model.keras")
print("✅ Model saved as cats_vs_dogs_model.keras!")
