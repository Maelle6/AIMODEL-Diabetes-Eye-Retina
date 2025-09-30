import os
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
import numpy as np
from tqdm import tqdm

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# --- Configuration ---
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
CSV_FILE = 'labels_clean.csv' 
VALIDATION_SPLIT = 0.2
EPOCHS = 50

# --- Load and Verify Data ---
print(f"Loading data from: {CSV_FILE}")
try:
    df = pd.read_csv(CSV_FILE)
except FileNotFoundError:
    print(f"ERROR: The file '{CSV_FILE}' was not found. Please ensure it is in the same folder.")
    exit()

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
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    # The official preprocessor for EfficientNet handles all normalization
    return preprocess_input(image), label

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

def augment(image, label):
    return data_augmentation(image, training=True), label

def build_pipeline(dataset, is_training=True):
    dataset = dataset.map(read_image, num_parallel_calls=tf.data.AUTOTUNE)
    if is_training:
        dataset = dataset.shuffle(buffer_size=1000)
        dataset = dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

print("Configuring optimized data pipelines...")
ds_train = build_pipeline(ds_train, is_training=True)
ds_val = build_pipeline(ds_val, is_training=False)

# --- THE DEFINITIVE FIX: Build model first, then load weights ---
print("Building blank model structure to bypass environment bug...")
base_model = EfficientNetB0(
    include_top=False, 
    weights=None, # CRITICAL: Build a "blank" model first
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
)

print("Manually loading pre-trained ImageNet weights...")
weights_path = tf.keras.utils.get_file(
    'efficientnetb0_notop.h5',
    'https://storage.googleapis.com/keras-applications/efficientnetb0_notop.h5',
    cache_subdir='models'
)
base_model.load_weights(weights_path)
# --------------------------------------------------------------------

# --- Set up for Continuous Fine-Tuning ---
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model = keras.Sequential([
    # The preprocessing is now in the data pipeline, not the model
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10)
])

# --- Compile and Train ---
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'],
)

callbacks = [
    ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_loss', patience=8, verbose=1, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6, verbose=1)
]

print("\n--- Model Summary ---")
model.summary()
print("\n--- Starting Training ---")
model.fit(
    ds_train,
    epochs=EPOCHS,
    validation_data=ds_val,
    callbacks=callbacks
)
print("\n--- Training complete. Best model saved to best_model.keras ---")