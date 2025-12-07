import json
import os
import argparse
from pathlib import Path
import datetime
from pyproj import CRS, Transformer
import numpy as np
import logging

# --- Setup Logging ---
logging.basicConfig(
    level=logging.INFO, 
    format='%(levelname)s: %(message)s',
    filename='transform_to_enu.log',
    filemode='w'  # Overwrite log file each run
    )
logger = logging.getLogger(__name__)

# --- Helper Function for Geodetic to ENU Transformation ---
def geodetic_to_enu(lat, lon, alt, ref_lat, ref_lon, ref_alt):
    """
    Converts WGS84 (latitude, longitude, altitude) to a local East-North-Up (ENU) system
    with the origin at the specified reference point.

    Args:
        lat (float): Latitude of the current point in degrees.
        lon (float): Longitude of the current point in degrees.
        alt (float): Altitude of the current point in meters.
        ref_lat (float): Reference latitude in degrees (origin of ENU).
        ref_lon (float): Reference longitude in degrees (origin of ENU).
        ref_alt (float): Reference altitude in meters (origin of ENU).

    Returns:
        tuple: (east, north, up) coordinates in meters relative to the reference point.
    """
    # Define the WGS84 geographic CRS (Latitude, Longitude, Ellipsoidal height)
    crs_wgs84 = CRS("EPSG:4979")

    # Define the WGS84 ECEF (Earth-Centered, Earth-Fixed) Cartesian CRS
    ecef_crs = CRS("EPSG:4978")

    # Transformer from WGS84 geographic to ECEF Cartesian
    transformer_to_ecef = Transformer.from_crs(crs_wgs84, ecef_crs, always_xy=True) # x=lon, y=lat

    # Convert reference point to ECEF
    ref_x, ref_y, ref_z = transformer_to_ecef.transform(ref_lon, ref_lat, ref_alt)

    # Convert current point to ECEF
    curr_x, curr_y, curr_z = transformer_to_ecef.transform(lon, lat, alt)

    # Vector from reference to current in ECEF
    dx = curr_x - ref_x
    dy = curr_y - ref_y
    dz = curr_z - ref_z

    # Convert reference lat/lon to radians for rotation matrix
    ref_lat_rad = np.radians(ref_lat)
    ref_lon_rad = np.radians(ref_lon)

    sin_lat = np.sin(ref_lat_rad)
    cos_lat = np.cos(ref_lat_rad)
    sin_lon = np.sin(ref_lon_rad)
    cos_lon = np.cos(ref_lon_rad)

    # Rotation matrix components from ECEF (dx,dy,dz) to ENU (East, North, Up)
    east = -sin_lon * dx + cos_lon * dy
    north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz

    return east, north, up

# --- Main Script ---
def transform_dataset_coordinates(base_folder, ref_lat, ref_lon, ref_alt, output_suffix="_transformed.json"):
    """
    Processes metadata.json files within a directory structure, transforming GPS coordinates
    to a local East-North-Up (ENU) system with a specified origin (0,0,0).

    Args:
        base_folder (Path): The root directory to start searching for metadata.json files.
        ref_lat (float): Latitude of the point that will be the (0,0,0) origin in ENU.
        ref_lon (float): Longitude of the point that will be the (0,0,0) origin in ENU.
        ref_alt (float): Altitude of the point that will be the (0,0,0) origin in ENU.
        output_suffix (str): Suffix to add to the new transformed metadata filename.
    """
    logger.info(f"Starting coordinate transformation for datasets in: {base_folder}")
    logger.info(f"Reference point (0,0,0) for ENU set at: Lat={ref_lat}, Lon={ref_lon}, Alt={ref_alt}")

    if not base_folder.is_dir():
        logger.error(f"Error: Base folder '{base_folder}' does not exist or is not a directory.")
        return

    found_metadata_files = False
    for root, dirs, files in os.walk(base_folder):
        if "metadata.json" in files:
            found_metadata_files = True
            original_metadata_path = Path(root) / "metadata.json"
            transformed_metadata_path = Path(root) / f"metadata{output_suffix}"

            logger.info(f"Processing: {original_metadata_path}")

            try:
                with open(original_metadata_path, 'r') as f:
                    metadata = json.load(f)

                transformed_metadata = {}
                for frame_filename, data in metadata.items():
                    transformed_data = data.copy() # Copy original data
                    
                    if "gps_data" in transformed_data and \
                       transformed_data["gps_data"] is not None and \
                       transformed_data["gps_data"]["latitude"] is not None and \
                       transformed_data["gps_data"]["longitude"] is not None and \
                       transformed_data["gps_data"]["altitude"] is not None:
                        
                        original_lat = transformed_data["gps_data"]["latitude"]
                        original_lon = transformed_data["gps_data"]["longitude"]
                        original_alt = transformed_data["gps_data"]["altitude"]

                        # Calculate transformed ENU coordinates
                        east, north, up = geodetic_to_enu(
                            original_lat, original_lon, original_alt,
                            ref_lat, ref_lon, ref_alt
                        )

                        transformed_data["gps_data_transformed"] = {
                            "east_m": east,
                            "north_m": north,
                            "up_m": up
                        }
                    else:
                        # If original GPS data is null, set transformed to null as well
                        transformed_data["gps_data_transformed"] = {
                            "east_m": None,
                            "north_m": None,
                            "up_m": None
                        }
                    
                    transformed_metadata[frame_filename] = transformed_data

                with open(transformed_metadata_path, "w") as f:
                    json.dump(transformed_metadata, f, indent=2)
                
                logger.info(f"Successfully saved transformed metadata to: {transformed_metadata_path}")

            except json.JSONDecodeError as e:
                logger.error(f"Error decoding JSON from {original_metadata_path}: {e}. Skipping.")
            except Exception as e:
                logger.error(f"An unexpected error occurred while processing {original_metadata_path}: {e}. Skipping.")
    
    if not found_metadata_files:
        logger.warning(f"No 'metadata.json' files found in '{base_folder}' or its subdirectories.")

    logger.info("Coordinate transformation process completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Transform GPS coordinates in metadata.json files to a local ENU system."
    )
    parser.add_argument(
        "--base_folder",
        type=str,
        required=True,
        help="The base folder containing the dataset (e.g., 'path/to/my/datasets')."
    )
    parser.add_argument(
        "--ref_lat",
        type=float,
        required=True,
        help="Reference Latitude (degrees) for the (0,0,0) origin of the transformed coordinates."
    )
    parser.add_argument(
        "--ref_lon",
        type=float,
        required=True,
        help="Reference Longitude (degrees) for the (0,0,0) origin of the transformed coordinates."
    )
    parser.add_argument(
        "--ref_alt",
        type=float,
        required=True,
        help="Reference Altitude (meters) for the (0,0,0) origin of the transformed coordinates."
    )
    # The output suffix is hardcoded as per your request to "_transformed.json"
    # parser.add_argument(
    #     "--output_suffix",
    #     type=str,
    #     default="_transformed.json",
    #     help="Suffix to add to the new transformed metadata filename (default: _transformed.json)."
    # )

    args = parser.parse_args()

    # Convert base_folder string to Path object
    base_folder_path = Path(args.base_folder)

    # Run the transformation
    transform_dataset_coordinates(
        base_folder_path,
        args.ref_lat,
        args.ref_lon,
        args.ref_alt,
        output_suffix="_transformed.json" # Explicitly set as per requirement
    )