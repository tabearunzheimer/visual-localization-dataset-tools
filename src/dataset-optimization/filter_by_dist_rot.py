import os
import shutil
import json
import numpy as np
import argparse

def quaternion_angular_distance(q1, q2):
    """
    Computes the angular distance between two quaternions in degrees.
    
    Args:
        q1 (np.ndarray): The first quaternion (x, y, z, w).
        q2 (np.ndarray): The second quaternion (x, y, z, w).
        
    Returns:
        float: The angular distance in degrees.
    """
    # The dot product can be slightly outside [-1, 1] due to floating point errors
    dot_product = np.clip(np.dot(q1, q2), -1.0, 1.0)
    
    # Angular distance is twice the arccos of the dot product magnitude.
    # We take the absolute value of the dot product because q and -q represent the same rotation.
    angular_dist_rad = 2 * np.arccos(np.abs(dot_product))
    return np.degrees(angular_dist_rad)

def filter_images_by_pose_and_get_data(metadata, images_folder, distance_threshold, rotation_threshold, area_name):
    """
    Filters images from metadata based on distance and rotation thresholds and
    returns a list of tuples containing file paths and metadata.
    
    Args:
        metadata (dict): The loaded metadata dictionary.
        images_folder (str): Path to the images folder for this area.
        distance_threshold (float): Minimum distance in meters.
        rotation_threshold (float): Minimum angular difference in degrees.
        area_name (str): Name of the current area.

    Returns:
        list: A list of tuples, where each tuple is
              (source_image_path, image_filename, area_name, image_size).
    """
    images_to_copy = []
    
    # Sort images by timestamp to ensure sequential processing
    sorted_image_names = sorted(metadata.keys())

    if not sorted_image_names:
        print("  Warning: Metadata is empty. Skipping area.")
        return []

    # Process the first image, as it's always included
    first_image_name = sorted_image_names[0]
    first_image_data = metadata[first_image_name]
    last_position = np.array([
        first_image_data['gps_data_transformed']['east_m'],
        first_image_data['gps_data_transformed']['north_m'],
        first_image_data['gps_data_transformed']['up_m']
    ])
    last_quaternion = np.array(first_image_data['orientation_quaternion'])
    
    first_image_path = os.path.join(images_folder, first_image_name)
    if os.path.exists(first_image_path):
        images_to_copy.append((first_image_path, first_image_name, area_name, os.path.getsize(first_image_path)))
    else:
        print(f"  Warning: Image file '{first_image_name}' not found. Skipping.")
        return []

    # Iterate through the remaining images
    for image_name in sorted_image_names[1:]:
        image_data = metadata.get(image_name)
        if not image_data or 'gps_data_transformed' not in image_data or 'orientation_quaternion' not in image_data:
            continue
            
        current_position = np.array([
            image_data['gps_data_transformed']['east_m'],
            image_data['gps_data_transformed']['north_m'],
            image_data['gps_data_transformed']['up_m']
        ])
        current_quaternion = np.array(image_data['orientation_quaternion'])

        # Calculate the Euclidean distance and angular difference
        dist = np.linalg.norm(current_position - last_position)
        rot_diff = quaternion_angular_distance(current_quaternion, last_quaternion)
        
        # If either threshold is exceeded, add the image to the filtered list
        if dist >= distance_threshold or rot_diff >= rotation_threshold:
            source_image_path = os.path.join(images_folder, image_name)
            if os.path.exists(source_image_path):
                images_to_copy.append((source_image_path, image_name, area_name, os.path.getsize(source_image_path)))
            
            last_position = current_position
            last_quaternion = current_quaternion

    return images_to_copy

def combine_and_copy_filtered_images(base_folder, destination_folder, distance_threshold, rotation_threshold):
    """
    Main function to walk through the dataset, filter images, estimate size,
    prompt the user, and then copy the files and metadata.
    
    Args:
        base_folder (str): The root directory containing all the area folders.
        destination_folder (str): The directory where the filtered images and metadata will be saved.
        distance_threshold (float): Minimum distance in meters.
        rotation_threshold (float): Minimum angular difference in degrees.
    """
    total_size_bytes = 0
    all_images_to_copy = []
    
    print(f"Analyzing files in '{base_folder}' based on thresholds:")
    print(f"  Distance threshold: {distance_threshold} meters")
    print(f"  Rotation threshold: {rotation_threshold} degrees")

    # Walk the directory to find all areas
    for root, dirs, files in os.walk(base_folder):
        if 'metadata_transformed.json' in files and 'images' in dirs:
            metadata_file_path = os.path.join(root, 'metadata_transformed.json')
            images_folder_path = os.path.join(root, 'images')
            area_name = os.path.basename(root)
            
            # Load the metadata for the current area
            try:
                with open(metadata_file_path, 'r') as f:
                    metadata = json.load(f)
            except (IOError, json.JSONDecodeError) as e:
                print(f"  Error reading metadata from '{metadata_file_path}': {e}. Skipping area.")
                continue
            
            # Filter images for the current area
            print(f"\n- Processing area: {area_name}")
            images_for_area = filter_images_by_pose_and_get_data(
                metadata, images_folder_path, distance_threshold, rotation_threshold, area_name
            )
            
            # Accumulate data and size
            all_images_to_copy.extend(images_for_area)
            total_size_bytes += sum(item[3] for item in images_for_area)

    # Convert bytes to a human-readable format
    size_mb = total_size_bytes / (1024 * 1024)
    size_gb = total_size_bytes / (1024 * 1024 * 1024)
    
    if total_size_bytes > 1024 * 1024 * 1024:
        size_str = f"{size_gb:.2f} GB"
    else:
        size_str = f"{size_mb:.2f} MB"

    print(f"\nFound a total of {len(all_images_to_copy)} images requiring approximately {size_str} of storage.")
    
    # User confirmation prompt
    response = input("Do you want to proceed with copying these files? (yes/no): ").lower()
    
    if response in ['yes', 'y']:
        print(f"Copying files to '{destination_folder}'...")
        if not os.path.exists(destination_folder):
            os.makedirs(destination_folder)
            os.makedirs(os.path.join(destination_folder, 'images'))

        consolidated_metadata = {}
        for source_image_path, image_filename, area_name, _ in all_images_to_copy:
            shutil.copy(source_image_path, os.path.join(destination_folder, 'images', image_filename))
            
            # Find the original metadata for the current area
            area_metadata_path = os.path.join(os.path.dirname(os.path.dirname(source_image_path)), 'metadata_transformed.json')
            if os.path.exists(area_metadata_path):
                try:
                    with open(area_metadata_path, 'r') as f:
                        original_metadata = json.load(f)
                    
                    image_data = original_metadata.get(image_filename)
                    if image_data:
                        image_data['area_name'] = area_name
                        consolidated_metadata[image_filename] = image_data
                except (IOError, json.JSONDecodeError) as e:
                    print(f"  Error reading original metadata for '{image_filename}': {e}. Skipping metadata entry.")
                    continue


        consolidated_metadata_path = os.path.join(destination_folder, 'metadata.json')
        with open(consolidated_metadata_path, 'w') as f:
            json.dump(consolidated_metadata, f, indent=4)

        print(f"\nSuccessfully copied {len(all_images_to_copy)} images.")
        print(f"Metadata saved to '{consolidated_metadata_path}'.")
    else:
        print("Operation cancelled by user.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter images based on pose and rotation and copy them with metadata.")
    parser.add_argument('base_folder', type=str, help="The root directory containing all the area folders.")
    parser.add_argument('destination_folder', type=str, help="The directory where the filtered images and metadata will be saved.")
    parser.add_argument('--distance', type=float, default=2.0, help="Minimum distance in meters between consecutive images to be kept.")
    parser.add_argument('--rotation', type=float, default=5.0, help="Minimum angular difference in degrees between consecutive images to be kept.")
    
    args = parser.parse_args()
    
    combine_and_copy_filtered_images(
        args.base_folder,
        args.destination_folder,
        args.distance,
        args.rotation
    )
