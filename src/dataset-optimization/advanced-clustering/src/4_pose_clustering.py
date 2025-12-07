# sampling/4_pose_clustering.py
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

# Import shared functions from a previous script
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.visual_clustering import load_all_image_data, find_cluster_representatives

def create_pose_vectors(data_points):
    """ Creates combined and normalized vectors of pose features. """
    # Extract pose data (3D position + 4D quaternion)
    print("Extracting 7D pose vectors from metadata...")
    positions = np.array([list(d['metadata']['gps_data_transformed'].values()) for d in data_points])
    quaternions = np.array([d['metadata']['orientation_quaternion'] for d in data_points])
    pose_vectors = np.hstack([positions, quaternions])
    
    # Normalize the pose vectors
    print("Normalizing pose vectors...")
    scaler_pose = StandardScaler()
    pose_vectors_norm = scaler_pose.fit_transform(pose_vectors)
    
    return pose_vectors_norm

def main(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 1. Load all data points (metadata and paths)
    all_data = load_all_image_data(config['data_folder'])
    if not all_data:
        print("Error: No data found.")
        return
        
    # Sort the data by image path to ensure a consistent order across systems
    all_data.sort(key=lambda x: x['path'])

    # 2. Create the normalized pose vectors
    cluster_vectors = create_pose_vectors(all_data)

    # 3. Perform K-Means clustering
    n_clusters = config['n_clusters']
    print(f"Performing K-Means clustering with {n_clusters} clusters on pose data...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=config['seed'], n_init=10)
    labels = kmeans.fit_predict(cluster_vectors)

    # 4. Find the representative image for each cluster
    print("Finding representative image for each cluster...")
    selected_indices = find_cluster_representatives(cluster_vectors, labels, n_clusters)
    selected_data = [all_data[i] for i in selected_indices]
    
    print(f"Selected {len(selected_data)} images with diverse poses.")

    # 5. Create new dataset directory and copy files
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
        
    print("Done. Your pose-diverse dataset is ready.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample dataset using pure pose clustering.")
    parser.add_argument('--config', type=str, required=True, help="Path to the YAML config file.")
    args = parser.parse_args()
    main(args.config)