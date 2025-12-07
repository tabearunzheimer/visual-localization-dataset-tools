# utils/preprocess_images.py
import yaml
import argparse
import os
import shutil
from PIL import Image
from tqdm import tqdm

def preprocess_dataset(source_folder, destination_folder, image_size):
    """
    Walks through the source dataset, copies metadata, and saves resized images
    to the destination folder while preserving the original folder structure.
    """
    print(f"Starting preprocessing...")
    print(f"  Source:      {source_folder}")
    print(f"  Destination: {destination_folder}")
    print(f"  Target Size: {image_size}x{image_size}")
    
    if not os.path.isdir(source_folder):
        print(f"Error: Source folder '{source_folder}' not found.")
        return

    # Walk through all subdirectories
    for root, dirs, files in os.walk(source_folder):
        if 'metadata_transformed.json' in files and 'images' in dirs:
            # Compute the relative path from the source folder
            relative_path = os.path.relpath(root, source_folder)
            print(f"\nProcessing: '{relative_path}'")
            
            # --- Setup destination paths ---
            dest_area_path = os.path.join(destination_folder, relative_path)
            dest_images_path = os.path.join(dest_area_path, 'images')
            os.makedirs(dest_images_path, exist_ok=True)
            
            # --- 1. Copy metadata file ---
            source_metadata_path = os.path.join(root, 'metadata_transformed.json')
            dest_metadata_path = os.path.join(dest_area_path, 'metadata_transformed.json')
            print(f"  - Copying metadata...")
            shutil.copy(source_metadata_path, dest_metadata_path)
            
            # --- 2. Resize and save images ---
            source_images_path = os.path.join(root, 'images')
            image_files = [f for f in os.listdir(source_images_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            print(f"  - Resizing {len(image_files)} images...")
            for img_name in tqdm(image_files, desc=f"'{relative_path}'"):
                try:
                    img_path = os.path.join(source_images_path, img_name)
                    dest_img_path = os.path.join(dest_images_path, img_name)
                    
                    with Image.open(img_path) as img:
                        # Resize using LANCZOS
                        img_resized = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
                        # Save image
                        if img_name.lower().endswith(('.jpg', '.jpeg')):
                            img_resized.save(dest_img_path, 'jpeg', quality=95)
                        else:
                            img_resized.save(dest_img_path)
                except Exception as e:
                    print(f"Warning: Could not process image {img_name}. Error: {e}")

    print("\nPreprocessing complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-resize images in a dataset for faster loading.")
    parser.add_argument('--config', type=str, required=True, help="Path to the YAML config file.")
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    preprocess_dataset(config['source_folder'], config['destination_folder'], config['image_size'])