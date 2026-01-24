# IMPROVED DIGIT RECOGNIZER - CNN WITH DATA AUGMENTATION
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("Setting up improved model... Please wait!")

# 1. LOAD DATA
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print(f"Loaded {len(x_train)} training images")
print(f"Loaded {len(x_test)} test images")

# 2. PREPROCESS DATA
x_train = x_train / 255.0
x_test = x_test / 255.0

# Reshape for CNN (add channel dimension)
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# 3. DATA AUGMENTATION
# This helps the model generalize better to variations in handwriting
datagen = ImageDataGenerator(
    rotation_range=10,        # Randomly rotate images by 10 degrees
    width_shift_range=0.1,    # Randomly shift images horizontally
    height_shift_range=0.1,   # Randomly shift images vertically
    zoom_range=0.1,           # Randomly zoom images
    shear_range=0.1           # Randomly shear images
)

datagen.fit(x_train)

# 4. BUILD IMPROVED CNN MODEL
model = tf.keras.Sequential([
    # First Convolutional Block
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.25),
    
    # Second Convolutional Block
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.25),
    
    # Dense Layers
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10, activation='softmax')
])

# 5. COMPILE MODEL
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n📊 Model Architecture:")
model.summary()

print("\n🚀 Starting training with data augmentation...")

# 6. TRAIN MODEL with data augmentation
# Using callbacks for better training
callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=3, verbose=1, factor=0.5),
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, verbose=1, restore_best_weights=True)
]

history = model.fit(
    datagen.flow(x_train, y_train, batch_size=128),
    epochs=20,
    validation_data=(x_test, y_test),
    callbacks=callbacks,
    verbose=1
)

# 7. EVALUATE MODEL
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {test_acc:.4%}")

# 8. PLOT TRAINING HISTORY
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png')
print("\n📈 Training history saved as 'training_history.png'")

# 9. TEST SOME PREDICTIONS
predictions = model.predict(x_test[:10], verbose=0)
print("\n🔍 Sample predictions:")
for i in range(10):
    predicted = np.argmax(predictions[i])
    actual = y_test[i]
    confidence = predictions[i][predicted] * 100
    status = "✅" if predicted == actual else "❌"
    print(f"{status} Image {i+1}: Predicted={predicted} (conf: {confidence:.1f}%), Actual={actual}")

# 10. SAVE IMPROVED MODEL
model.save('improved_digit_model.h5')
print("\n✅ Model saved as 'improved_digit_model.h5'")

# Also save in Keras format
model.save('improved_digit_model.keras')
print("✅ Model also saved as 'improved_digit_model.keras'")

print("\n🎉 IMPROVED MODEL TRAINING COMPLETE! 🎉")
print(f"Final Test Accuracy: {test_acc:.4%}")
