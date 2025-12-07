# sampling/2_pose_visual_clustering.py
import yaml
import argparse
import os
import json
import numpy as np
import shutil
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.spatial import distance
from tqdm import tqdm

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.feature_extractor import extract_features_for_dataset
from src.visual_clustering import load_all_image_data, find_cluster_representatives 

def create_hybrid_vectors(data_points, visual_features, pose_weight):
    """ Creates combined and normalized vectors of pose and visual features. """
    # Extract pose data
    positions = np.array([list(d['metadata']['gps_data_transformed'].values()) for d in data_points])
    quaternions = np.array([d['metadata']['orientation_quaternion'] for d in data_points])
    pose_vectors = np.hstack([positions, quaternions])
    
    # Extract visual data
    visual_vectors = np.array([visual_features[d['path']] for d in data_points])

    # Normalize both parts independently
    print("Normalizing pose and visual feature spaces...")
    scaler_pose = StandardScaler()
    scaler_visual = StandardScaler()
    
    pose_vectors_norm = scaler_pose.fit_transform(pose_vectors)
    visual_vectors_norm = scaler_visual.fit_transform(visual_vectors)
    
    # Combine with weighting
    print(f"Combining vectors with pose_weight = {pose_weight}...")
    hybrid_vectors = np.hstack([pose_vectors_norm * pose_weight, visual_vectors_norm * (1.0 - pose_weight)])
    
    return hybrid_vectors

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

    # 2. Create the hybrid vectors
    hybrid_vectors = create_hybrid_vectors(all_data, visual_features, config['pose_weight'])

    # 3. Perform K-Means clustering
    n_clusters = config['n_clusters']
    print(f"Performing K-Means clustering with {n_clusters} clusters on hybrid data...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=config['seed'], n_init=10)
    #kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=config['seed'], n_init=10, batch_size=2048)
    labels = kmeans.fit_predict(hybrid_vectors)

    # 4. Find representative for each cluster
    print("Finding representative image for each cluster...")
    selected_indices = find_cluster_representatives(hybrid_vectors, labels, n_clusters)
    selected_data = [all_data[i] for i in selected_indices]
    
    print(f"Selected {len(selected_data)} diverse images.")

    # 5. Create new dataset directory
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
        
    print("Done. Your pose-visual hybrid dataset is ready.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample dataset using hybrid pose-visual clustering.")
    parser.add_argument('--config', type=str, required=True, help="Path to the YAML config file.")
    args = parser.parse_args()
    main(args.config)