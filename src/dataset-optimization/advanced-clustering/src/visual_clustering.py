# sampling/1_visual_clustering.py
import yaml
import argparse
import os
import json
import numpy as np
import shutil
from sklearn.cluster import KMeans
from scipy.spatial import distance
from tqdm import tqdm

# Adjust import path to find the utils module
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.feature_extractor import extract_features_for_dataset

def load_all_image_data(base_folder):
    """ Loads all image paths and metadata from the dataset structure. """
    all_data_points = []
    print(f"Scanning '{base_folder}' for data...")
    for root, dirs, files in os.walk(base_folder):
        if 'metadata_transformed.json' in files and 'images' in dirs:
            metadata_path = os.path.join(root, 'metadata_transformed.json')
            images_dir = os.path.join(root, 'images')
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            for img_name, meta in metadata.items():
                img_path = os.path.join(images_dir, img_name)
                if os.path.exists(img_path):
                    all_data_points.append({'path': img_path, 'metadata': meta})
    print(f"Found {len(all_data_points)} total images.")
    return all_data_points

def find_cluster_representatives(features_array, labels, n_clusters):
    """ Finds the sample closest to the centroid for each cluster. """
    representative_indices = []
    for i in range(n_clusters):
        cluster_indices = np.where(labels == i)[0]
        if len(cluster_indices) == 0:
            continue
        
        cluster_features = features_array[cluster_indices]
        centroid = np.mean(cluster_features, axis=0)
        
        # Find the point in the cluster closest to the centroid
        closest_point_idx_in_cluster = np.argmin([distance.euclidean(f, centroid) for f in cluster_features])
        original_index = cluster_indices[closest_point_idx_in_cluster]
        representative_indices.append(original_index)
        
    return representative_indices

def main(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 1. Load all data points
    all_data = load_all_image_data(config['data_folder'])
    all_data.sort(key=lambda x: x['path']) 
    if not all_data:
        print("Error: No data found. Check 'data_folder' path.")
        return

    image_paths = [d['path'] for d in all_data]

    # 2. Extract or load cached visual features
    visual_features = extract_features_for_dataset(image_paths, config['feature_cache_path'])
    features_array = np.array([visual_features[p] for p in image_paths])

    # 3. Perform K-Means clustering
    n_clusters = config['n_clusters']
    print(f"Performing K-Means clustering with {n_clusters} clusters...")
    # kmeans = KMeans(n_clusters=n_clusters, random_state=config['seed'], n_init=10)
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=config['seed'], n_init=10, batch_size=2048)
    labels = kmeans.fit_predict(features_array)

    # 4. Find the representative image for each cluster
    print("Finding representative image for each cluster...")
    selected_indices = find_cluster_representatives(features_array, labels, n_clusters)
    selected_data = [all_data[i] for i in selected_indices]
    
    print(f"Selected {len(selected_data)} diverse images.")

    # 5. Create new dataset directory and copy files
    output_folder = config['output_folder']
    print(f"Creating new dataset in '{output_folder}'...")
    
    # We'll create a single "area" in the output
    output_area_folder = os.path.join(output_folder, 'area_sampled')
    output_images_folder = os.path.join(output_area_folder, 'images')
    os.makedirs(output_images_folder, exist_ok=True)

    new_metadata = {}
    for data_point in tqdm(selected_data, desc="Copying files"):
        img_name = os.path.basename(data_point['path'])
        dest_path = os.path.join(output_images_folder, img_name)
        shutil.copy(data_point['path'], dest_path)
        new_metadata[img_name] = data_point['metadata']

    # Write the new metadata file
    with open(os.path.join(output_area_folder, 'metadata_transformed.json'), 'w') as f:
        json.dump(new_metadata, f, indent=4)
        
    print("Done. Your visually diverse dataset is ready.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample dataset using visual clustering.")
    parser.add_argument('--config', type=str, required=True, help="Path to the YAML config file.")
    args = parser.parse_args()
    main(args.config)