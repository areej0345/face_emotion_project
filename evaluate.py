import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Model load karein
model = tf.keras.models.load_model('emotion_model.h5')

# Test data load karein
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    'data/test',
    target_size=(48, 48),
    batch_size=64,
    color_mode='grayscale',
    class_mode='categorical'
)

# Accuracy check karein
loss, accuracy = model.evaluate(test_generator)
print(f"Final Test Accuracy: {accuracy*100:.2f}%")