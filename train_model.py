import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
import os

# 1. Folders ke Path
train_dir = 'data/train'
test_dir = 'data/test'

# 2. Data Loading aur Preprocessing
# Hum images ko 48x48 pixel mein convert karenge aur unhe black & white (grayscale) rakhenge
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(48, 48),
    batch_size=64,
    color_mode='grayscale',
    class_mode='categorical'
)

validation_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(48, 48),
    batch_size=64,
    color_mode='grayscale',
    class_mode='categorical'
)

# 3. Model ki Architecture (CNN)
model = Sequential([
    # Layer 1
    Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    # Layer 2
    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    # Layer 3
    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    # Final Layers
    Flatten(),
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(7, activation='softmax') # 7 emotions (Angry, Happy, etc.)
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. Training Shuru karein
print("\n--- Training Shuru ho rahi hai... ---")
history = model.fit(
    train_generator,
    epochs=30, # Aap isse 50 bhi kar sakte hain behtar accuracy ke liye
    validation_data=validation_generator
)

# 5. Model ko save karein
model.save('emotion_model.h5')
print("\n--- Mubarak ho! Model 'emotion_model.h5' ke naam se save ho gaya hai ---")