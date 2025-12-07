# utils/feature_extractor.py
import torch
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os
from tqdm import tqdm
import pickle

# --- ResNet50 Feature Extractor ---
class ResNet50FeatureExtractor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Feature extractor using device: {self.device}")

        # Load pre-trained ResNet50
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2).to(self.device)
        self.model.eval()

        # Remove the final classification layer
        self.feature_layer = self.model._modules.get('avgpool')
        
        # Define image transformations
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def get_feature_vector(self, img_path):
        """ Extracts a feature vector for a single image. """
        image = Image.open(img_path).convert('RGB')
        image_t = self.transform(image).unsqueeze(0).to(self.device)
        
        feature_vector = None
        
        # Hook to capture the output of the avgpool layer
        def hook(module, input, output):
            nonlocal feature_vector
            feature_vector = output.squeeze().cpu().numpy()

        handle = self.feature_layer.register_forward_hook(hook)
        
        with torch.no_grad():
            self.model(image_t)
        
        handle.remove()
        return feature_vector

def extract_features_for_dataset(image_paths, cache_path='features_cache.pkl'):
    """
    Extracts features for a list of image paths, using a cache if available.
    Returns a dictionary mapping image_path -> feature_vector.
    """
    if os.path.exists(cache_path):
        print(f"Loading cached features from '{cache_path}'...")
        with open(cache_path, 'rb') as f:
            features = pickle.load(f)
        
        # Check if all required paths are in the cache
        if all(p in features for p in image_paths):
            print("Cache is valid. Using cached features.")
            # Return only the features for the requested paths
            return {p: features[p] for p in image_paths}
        else:
            print("Cache is incomplete. Re-computing all features.")
    
    print("Extracting features from images (this may take a while)...")
    extractor = ResNet50FeatureExtractor()
    features = {}
    for path in tqdm(image_paths, desc="Extracting Features"):
        features[path] = extractor.get_feature_vector(path)
    
    print(f"Saving features to cache at '{cache_path}'...")
    with open(cache_path, 'wb') as f:
        pickle.dump(features, f)
        
    return features