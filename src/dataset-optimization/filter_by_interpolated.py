import os
import shutil
import json

def filter_non_interpolated_images(base_folder, destination_folder):
    """
    Copies non-interpolated images and their metadata to a new folder,
    with an estimation of storage space and a user prompt.

    Args:
        base_folder (str): The root directory containing all the area folders.
        destination_folder (str): The directory where the filtered images and metadata will be saved.
    """
    total_size_bytes = 0
    images_to_copy = []

    print("Analyzing files for non-interpolated images...")

    for root, dirs, files in os.walk(base_folder):
        if 'metadata_transformed.json' in files and 'images' in dirs:
            metadata_file_path = os.path.join(root, 'metadata_transformed.json')
            images_folder_path = os.path.join(root, 'images')

            with open(metadata_file_path, 'r') as f:
                metadata = json.load(f)

            for image_filename, image_data in metadata.items():
                if isinstance(image_data, dict) and image_data.get("was_interpolated") is False:
                    source_image_path = os.path.join(images_folder_path, image_filename)
                    if os.path.exists(source_image_path):
                        images_to_copy.append((source_image_path, image_filename, os.path.basename(os.path.dirname(root))))
                        total_size_bytes += os.path.getsize(source_image_path)

    # Convert bytes to a human-readable format
    size_mb = total_size_bytes / (1024 * 1024)
    size_gb = total_size_bytes / (1024 * 1024 * 1024)
    
    if total_size_bytes > 1024 * 1024 * 1024:
        size_str = f"{size_gb:.2f} GB"
    else:
        size_str = f"{size_mb:.2f} MB"

    print(f"\nFound {len(images_to_copy)} non-interpolated images requiring approximately {size_str} of storage.")
    
    # User confirmation prompt
    response = input("Do you want to proceed with copying these files? (yes/no): ").lower()
    
    if response in ['yes', 'y']:
        print(f"Copying files to '{destination_folder}'...")
        if not os.path.exists(destination_folder):
            os.makedirs(destination_folder)
            os.makedirs(os.path.join(destination_folder, 'images'))

        consolidated_metadata = {}
        for source_image_path, image_filename, area_name in images_to_copy:
            shutil.copy(source_image_path, os.path.join(destination_folder, 'images', image_filename))
            
            # Re-read metadata for this image to get all its data
            # This is to avoid storing huge list in memory for large datasets
            metadata_file_path = os.path.join(os.path.dirname(os.path.dirname(source_image_path)), 'metadata_transformed.json')
            with open(metadata_file_path, 'r') as f:
                metadata = json.load(f)
            
            image_data = metadata.get(image_filename)
            if image_data:
                image_data['area_name'] = area_name
                consolidated_metadata[image_filename] = image_data

        consolidated_metadata_path = os.path.join(destination_folder, 'metadata.json')
        with open(consolidated_metadata_path, 'w') as f:
            json.dump(consolidated_metadata, f, indent=4)

        print(f"Successfully copied {len(images_to_copy)} images.")
        print(f"Metadata saved to '{consolidated_metadata_path}'.")
    else:
        print("Operation cancelled by user.")

# --- Configuration ---
base_folder_path = 'data/transformed/'
destination_folder_path = 'data/filtered_for_colmap/'

# Run the script
filter_non_interpolated_images(base_folder_path, destination_folder_path)