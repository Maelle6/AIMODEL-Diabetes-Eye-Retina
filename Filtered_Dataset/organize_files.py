# organize_files.py
import pandas as pd
import os
import shutil
from tqdm import tqdm

print("Starting file organization...")

CSV_FILE = 'labels_clean.csv'
SOURCE_DIR = 'images'
DEST_DIR = 'images_sorted'

df = pd.read_csv(CSV_FILE)

if not os.path.exists(DEST_DIR):
    os.makedirs(DEST_DIR)

for index, row in tqdm(df.iterrows(), total=df.shape[0]):
    label = str(row['label'])
    filename = os.path.basename(row['file_name'])
    
    label_dir = os.path.join(DEST_DIR, label)
    if not os.path.exists(label_dir):
        os.makedirs(label_dir)
        
    source_path = os.path.join(SOURCE_DIR, filename)
    dest_path = os.path.join(label_dir, filename)
    
    if os.path.exists(source_path):
        shutil.copy(source_path, dest_path)

print("\nFile organization complete!")