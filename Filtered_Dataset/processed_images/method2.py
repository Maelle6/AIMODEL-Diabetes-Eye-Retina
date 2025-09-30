import os
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import EfficientNetB0
import numpy as np
from tqdm import tqdm

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# --- Configuration ---
IMG_HEIGHT = 64
IMG_WIDTH = 64
BATCH_SIZE = 64 
CSV_FILE = 'labels_clean.csv' 
VALIDATION_SPLIT = 0.2
EPOCHS = 50
WARMUP_EPOCHS = 15 # Epochs for the first phase
FINETUNE_EPOCHS = 35 # Epochs for the second phase

# --- Load and Verify Data ---
print(f"Loading data from: {CSV_FILE}")
df = pd.read_csv(CSV_FILE)

print("Verifying that all image files exist...")
verified_rows = []
for index, row in tqdm(df.iterrows(), total=df.shape[0]):
    if os.path.exists(row['file_name']):
        verified_rows.append(row)
df = pd.DataFrame(verified_rows)
print(f"\nUsing {len(df)} verified image files.")

file_paths = df['file_name'].values
labels = df['label'].values

indices = np.arange(len(file_paths))
np.random.shuffle(indices)
file_paths = file_paths[indices]
labels = labels[indices]

split_at = int(len(file_paths) * (1 - VALIDATION_SPLIT))
train_paths, val_paths = file_paths[:split_at], file_paths[split_at:]
train_labels, val_labels = labels[:split_at], labels[split_at:]

print(f"{len(train_paths)} training samples, {len(val_paths)} validation samples.")

ds_train = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
ds_val = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))

def read_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    image.set_shape([IMG_HEIGHT, IMG_WIDTH, 3])
    return image, label

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
])

def augment(image, label):
    return data_augmentation(image, training=True), label

def build_pipeline(dataset, is_training=True):
    dataset = dataset.map(read_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.cache()
    if is_training:
        dataset = dataset.shuffle(buffer_size=1000)
        dataset = dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

print("Configuring optimized data pipelines...")
ds_train = build_pipeline(ds_train, is_training=True)
ds_val = build_pipeline(ds_val, is_training=False)

# --- Build the model for Transfer Learning ---
base_model = EfficientNetB0(include_top=False, weights='imagenet', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
base_model.trainable = False # Start with the base frozen

model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10)
])

# --- PHASE 1: WARM-UP TRAINING ---
print("\n--- PHASE 1: WARM-UP ---")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001), 
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'],
)

# Callbacks for the warm-up phase
early_stopping_warmup = EarlyStopping(monitor='val_loss', patience=5, verbose=1)
reduce_lr_warmup = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=0.0001, verbose=1)

model.fit(
    ds_train,
    epochs=WARMUP_EPOCHS,
    validation_data=ds_val,
    verbose=1,
    callbacks=[early_stopping_warmup, reduce_lr_warmup]
)

# --- PHASE 2: FINE-TUNING ---
print("\n--- PHASE 2: FINE-TUNING ---")
# Unfreeze the last 20 layers of the base model
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Re-compile the model with a VERY low learning rate for fine-tuning
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5), # 100x smaller
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'],
)

# Callbacks for the fine-tuning phase
model_checkpoint = ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True, verbose=1)
early_stopping_finetune = EarlyStopping(monitor='val_loss', patience=10, verbose=1, restore_best_weights=True)
reduce_lr_finetune = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6, verbose=1)

model.fit(
    ds_train,
    epochs=EPOCHS, # Use the full total epochs
    initial_epoch=WARMUP_EPOCHS, # Start counting from where we left off
    validation_data=ds_val,
    verbose=1,
    callbacks=[model_checkpoint, early_stopping_finetune, reduce_lr_finetune]
)

print("\n--- Training complete. Best model saved to best_model.keras ---")