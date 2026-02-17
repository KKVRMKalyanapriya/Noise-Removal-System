"""
Advanced image denoising — Residual‑U‑Net style
Predicts the CLEAN patch directly (no residual target).
Trains on random 128×128 RGB crops from DIV2K.
"""

import os, random, pathlib, cv2, numpy as np, tensorflow as tf
from glob import glob
from skimage.util import random_noise
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau

# ─────────────── CONFIG
IMG_SIZE            = 128
PATCHES_PER_IMAGE   = 10
BATCH_SIZE          = 16
EPOCHS              = 40
TRAIN_DIR           = "data/clean_images/DIV2K_train_HR"
VALID_DIR           = "data/clean_images/DIV2K_valid_HR"
MODEL_DIR           = "models/denoiser_best"
os.makedirs(MODEL_DIR, exist_ok=True)
AUTOTUNE            = tf.data.AUTOTUNE

# ─────────────── HELPERS
def load_and_crop(path, patches=PATCHES_PER_IMAGE, size=IMG_SIZE):
    """Read an image and yield random RGB crops as float32 in [0,1]"""
    img = cv2.imread(path)
    if img is None:
        return  # skip invalid images
    img = img[:, :, ::-1]  # BGR→RGB
    h, w, _ = img.shape
    for _ in range(patches):
        y, x = random.randint(0, h - size), random.randint(0, w - size)
        patch = img[y:y+size, x:x+size].astype(np.float32) / 255.0
        yield patch

def add_mixed_noise(clean):
    """Return (noisy, clean) — the target is the CLEAN image"""
    noisy = clean.copy()
    var = np.random.uniform(0.0005, 0.01)
    noisy = random_noise(noisy, mode='gaussian', var=var, clip=True)
    if np.random.rand() < 0.30:
        noisy = random_noise(noisy, mode='poisson', clip=True)
    if np.random.rand() < 0.50:
        q = np.random.randint(30, 95)
        enc = cv2.imencode('.jpg', (noisy*255).astype(np.uint8),
                           [int(cv2.IMWRITE_JPEG_QUALITY), q])[1]
        noisy = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
    noisy = np.clip(noisy, 0, 1).astype(np.float32)
    return noisy, clean.astype(np.float32)

def build_dataset(file_list, training=True):
    def gen():
        for path in file_list:
            for crop in load_and_crop(path):
                yield add_mixed_noise(crop)
    ds = tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32),
        )
    )
    if training:
        ds = ds.shuffle(1024)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

# ─────────────── DATA
train_files = glob(os.path.join(TRAIN_DIR, "*"))
valid_files = glob(os.path.join(VALID_DIR, "*"))

print("✅ Found", len(train_files), "training files.")
print("✅ Found", len(valid_files), "validation files.")

if not train_files or not valid_files:
    raise FileNotFoundError("❌ Check TRAIN_DIR / VALID_DIR — no images found.")

train_ds = build_dataset(train_files, True)
valid_ds = build_dataset(valid_files, False)

# ─────────────── MODEL
def conv_block(x, f):
    x = layers.Conv2D(f, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation('relu')(x)

def dncnn_block(x, f):
    for _ in range(2):
        x = conv_block(x, f)
    return x

def build_denoiser(ch=3):
    inp = layers.Input(shape=(None, None, ch))
    c1 = dncnn_block(inp, 64);    p1 = layers.MaxPooling2D()(c1)
    c2 = dncnn_block(p1, 128);    p2 = layers.MaxPooling2D()(c2)
    c3 = dncnn_block(p2, 256)
    u2 = layers.UpSampling2D()(c3)
    u2 = layers.Concatenate()([u2, c2])
    c4 = dncnn_block(u2, 128)
    u1 = layers.UpSampling2D()(c4)
    u1 = layers.Concatenate()([u1, c1])
    c5 = dncnn_block(u1, 64)
    out = layers.Conv2D(ch, 3, padding='same', activation='sigmoid')(c5)
    return models.Model(inp, out, name="DenoiserUNet")

model = build_denoiser()
model.summary()

def psnr_metric(y_true, y_pred):
    return tf.image.psnr(y_true, y_pred, max_val=1.0)

model.compile(optimizer=Adam(3e-4), loss='mse', metrics=[psnr_metric])

# ─────────────── CALLBACKS
ckpt = ModelCheckpoint(
    os.path.join(MODEL_DIR, "best.keras"),
    monitor='val_psnr_metric', mode='max',
    save_best_only=True, verbose=1)

lr_plateau = ReduceLROnPlateau(monitor='val_psnr_metric', mode='max',
                               factor=0.5, patience=4,
                               verbose=1, min_lr=1e-5)

# ─────────────── TRAIN
history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=EPOCHS,
    callbacks=[ckpt, lr_plateau]
)

print("\n✅ Finished!  Best model saved to:", os.path.join(MODEL_DIR, "best.keras"))
