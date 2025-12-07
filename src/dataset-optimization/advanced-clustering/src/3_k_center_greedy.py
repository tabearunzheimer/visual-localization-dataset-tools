# sampling/3_k_center_greedy.py
import yaml
import argparse
import os
import json
import numpy as np
import shutil
from scipy.spatial import distance
from tqdm import tqdm

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.feature_extractor import extract_features_for_dataset
from src.visual_clustering import load_all_image_data 

def k_center_greedy_selection(features_array, num_samples, seed):
    """
    Selects a diverse subset of points using the k-Center Greedy algorithm.
    """
    num_total_points = features_array.shape[0]
    
    # Set a random starting point
    rng = np.random.default_rng(seed)
    selected_indices = [rng.choice(num_total_points)]
    
    # Initialize distances from each point to the nearest selected point
    min_distances = np.full(num_total_points, np.inf)
    first_selected_features = features_array[selected_indices[0]]
    
    for i in range(num_total_points):
        min_distances[i] = distance.euclidean(features_array[i], first_selected_features)
    
    # Iteratively select the point farthest from the current set
    for _ in tqdm(range(1, num_samples), desc="k-Center Greedy Selection"):
        # Find the point with the maximum min_distance
        next_index = np.argmax(min_distances)
        selected_indices.append(next_index)
        
        # This point's distance to the set is now 0
        min_distances[next_index] = 0
        
        # Update min_distances for all other points
        newly_selected_features = features_array[next_index]
        for i in range(num_total_points):
            dist_to_new = distance.euclidean(features_array[i], newly_selected_features)
            min_distances[i] = min(min_distances[i], dist_to_new)
            
    return selected_indices

def main(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    all_data = load_all_image_data(config['data_folder'])
    all_data.sort(key=lambda x: x['path']) 
    if not all_data:
        print("Error: No data found.")
        return

    image_paths = [d['path'] for d in all_data]

    visual_features = extract_features_for_dataset(image_paths, config['feature_cache_path'])
    features_array = np.array([visual_features[p] for p in image_paths])

    # 2. Perform k-Center Greedy selection
    num_samples = config['num_samples']
    selected_indices = k_center_greedy_selection(features_array, num_samples, config['seed'])
    selected_data = [all_data[i] for i in selected_indices]
    
    print(f"Selected {len(selected_data)} diverse images using k-Center Greedy.")

    # 3. Create new dataset directory
    output_folder = config['output_folder']
    print(f"Creating new dataset in '{output_folder}'...")
    
    output_area_folder = os.path.join(output_folder, 'area_sampled')
    output_images_folder = os.path.join(output_area_folder, 'images')
    os.makedirs(output_images_folder, exist_ok=True)

    new_metadata = {}
    for data_point in tqdm(selected_data, desc="Copying files"):
        img_name = os.path.basename(data_point['path'])
        shutil.copy(data_point['path'], os.path.join(output_images_folder, img_name))
        new_metadata[img_name] = data_point['metadata']

    with open(os.path.join(output_area_folder, 'metadata_transformed.json'), 'w') as f:
        json.dump(new_metadata, f, indent=4)
        
    print("Done. Your core-set dataset is ready.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample dataset using k-Center Greedy (Core-set).")
    parser.add_argument('--config', type=str, required=True, help="Path to the YAML config file.")
    args = parser.parse_args()
    main(args.config)