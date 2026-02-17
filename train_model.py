import os
import numpy as np
import cv2
from glob import glob
import matplotlib.pyplot as plt
from skimage.util import random_noise
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split

# === CONFIG ===
IMG_SIZE = 128
DATA_DIR = "data/clean_images"   # <- replace with your image folder
MODEL_PATH = "models/image_denoiser.h5"
SAMPLES = 1000  # limit for faster training

# === Load images from folder ===
def load_images(path, img_size=128, max_count=1000):
    image_files = glob(os.path.join(path, "*"))[:max_count]
    images = []
    for file in image_files:
        img = cv2.imread(file)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (img_size, img_size))
        img = img / 255.0
        images.append(img)
    return np.array(images).reshape(-1, img_size, img_size, 1)

# === Add noise to images ===
def add_noise(images, var=0.01):
    noisy = []
    for img in images:
        noise = random_noise(img, mode='gaussian', var=var)
        noisy.append(np.clip(noise, 0, 1))
    return np.array(noisy)

# === Prepare dataset ===
print("📦 Loading dataset...")
clean_images = load_images(DATA_DIR, IMG_SIZE, max_count=SAMPLES)
noisy_images = add_noise(clean_images)

X_train, X_val, y_train, y_val = train_test_split(noisy_images, clean_images, test_size=0.1)

# === Build autoencoder ===
input_img = Input(shape=(IMG_SIZE, IMG_SIZE, 1))

# Encoder
x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
x = MaxPooling2D((2, 2), padding='same')(x)
x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
encoded = MaxPooling2D((2, 2), padding='same')(x)

# Decoder
x = Conv2D(64, (3, 3), activation='relu', padding='same')(encoded)
x = UpSampling2D((2, 2))(x)
x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
x = UpSampling2D((2, 2))(x)
decoded = Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)

autoencoder = Model(input_img, decoded)
autoencoder.compile(optimizer=Adam(), loss='binary_crossentropy')

# === Train the model ===
os.makedirs("models", exist_ok=True)
checkpoint = ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_loss', verbose=1)

print("🚀 Training model...")
autoencoder.fit(
    X_train, y_train,
    epochs=25,
    batch_size=32,
    shuffle=True,
    validation_data=(X_val, y_val),
    callbacks=[checkpoint]
)

# === Save predictions ===
print("📸 Generating denoised samples...")
decoded_imgs = autoencoder.predict(X_val[:10])

plt.figure(figsize=(20, 4))
for i in range(10):
    # Original clean
    ax = plt.subplot(3, 10, i + 1)
    plt.imshow(y_train[i].reshape(IMG_SIZE, IMG_SIZE), cmap='gray')
    plt.axis('off')

    # Noisy
    ax = plt.subplot(3, 10, i + 1 + 10)
    plt.imshow(X_train[i].reshape(IMG_SIZE, IMG_SIZE), cmap='gray')
    plt.axis('off')

    # Denoised
    ax = plt.subplot(3, 10, i + 1 + 20)
    plt.imshow(decoded_imgs[i].reshape(IMG_SIZE, IMG_SIZE), cmap='gray')
    plt.axis('off')

plt.tight_layout()
plt.savefig("denoising_results.png")
plt.close()

print("✅ Training complete! Model saved to:", MODEL_PATH)
print("🖼  Sample results saved as denoising_results.png")
