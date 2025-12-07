import cv2
import os
import json
import datetime
import argparse
import glob
import logging
import sys
import shutil
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R, Slerp
import xml.etree.ElementTree as ET

# Setup basic logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='process_and_combine.log',
    filemode='w'  # Overwrite log file each run
    )
logger = logging.getLogger(__name__)

def find_gpx_mp4_pairs_in_folder(folder):
    """
    Finds all matching GPX and MP4 file pairs in the given folder.
    Returns a list of (gpx_path, video_path, base_name) tuples.
    """
    gpx_files = glob.glob(os.path.join(folder, '*.gpx'))
    video_files = glob.glob(os.path.join(folder, '*.mp4'))
    
    found_pairs = []

    for gpx_path in gpx_files:
        base_name = os.path.splitext(os.path.basename(gpx_path))[0]
        expected_video_path = os.path.join(folder, base_name + '.mp4')
        if expected_video_path in video_files:
            found_pairs.append((Path(gpx_path), Path(expected_video_path), base_name))
        else:
            logger.warning(f"No matching MP4 found for GPX: '{gpx_path}' in '{folder}'. Skipping this GPX.")

    for video_path in video_files:
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        expected_gpx_path = os.path.join(folder, base_name + '.gpx')
        if expected_gpx_path not in gpx_files:
            logger.warning(f"No matching GPX found for MP4: '{video_path}' in '{folder}'. Skipping this MP4.")
            
    return found_pairs

def parse_gpx_data_with_extensions(gpx_filepath):
    """
    Parses a GPX file and extracts GPS, IMU (accel, gyro, mag), orientation (azimuth, pitch, roll),
    and converts orientation to quaternion. Also extracts pressure, light, gravity if available.
    Returns a list of dictionaries with parsed data.
    """
    logger.info(f"Parsing GPX file: {gpx_filepath}")
    
    try:
        tree = ET.parse(str(gpx_filepath))
        root = tree.getroot()

        # Remove namespace if present
        for elem in root.iter():
            if '}' in elem.tag:
                elem.tag = elem.tag.split('}', 1)[1]

        data_points = []
        for trkpt in root.findall(".//trkpt"):
            try:
                time_str = trkpt.find("time").text
                # Handle 'Z' for UTC timezone correctly
                timestamp = datetime.datetime.fromisoformat(time_str.replace('Z', '+00:00'))

                ext = trkpt.find("extensions")
                
                # Initialize all optional fields to None
                azimuth, pitch, roll = None, None, None
                accel = [None, None, None]
                gyro = [None, None, None]
                mag = [None, None, None]
                pressure, light, gravity = None, None, None
                
                if ext is not None:
                    orientation_elem = ext.find("orientation")
                    if orientation_elem is not None:
                        azimuth_elem = orientation_elem.find("azimuth")
                        pitch_elem = orientation_elem.find("pitch")
                        roll_elem = orientation_elem.find("roll")
                        if azimuth_elem is not None and azimuth_elem.text: azimuth = float(azimuth_elem.text)
                        if pitch_elem is not None and pitch_elem.text: pitch = float(pitch_elem.text)
                        if roll_elem is not None and roll_elem.text: roll = float(roll_elem.text)

                    accel_elem = ext.find("accel")
                    if accel_elem is not None:
                        for i, k in enumerate(["x", "y", "z"]):
                            if accel_elem.attrib.get(k) is not None: accel[i] = float(accel_elem.attrib[k])
                    
                    gyro_elem = ext.find("gyro")
                    if gyro_elem is not None:
                        for i, k in enumerate(["x", "y", "z"]):
                            if gyro_elem.attrib.get(k) is not None: gyro[i] = float(gyro_elem.attrib[k])

                    mag_elem = ext.find("mag")
                    if mag_elem is not None:
                        for i, k in enumerate(["x", "y", "z"]):
                            if mag_elem.attrib.get(k) is not None: mag[i] = float(mag_elem.attrib[k])

                    pressure_elem = ext.find("pressure")
                    if pressure_elem is not None and pressure_elem.text: pressure = float(pressure_elem.text)
                    
                    light_elem = ext.find("light")
                    if light_elem is not None and light_elem.text: light = float(light_elem.text)
                    
                    gravity_elem = ext.find("gravity")
                    if gravity_elem is not None and gravity_elem.text: gravity = float(gravity_elem.text)

                # Convert Euler angles to quaternion immediately after parsing
                quat = None
                if all(v is not None for v in [azimuth, pitch, roll]):
                    try:
                        quat = R.from_euler("zyx", [azimuth, pitch, roll], degrees=True).as_quat().tolist()
                    except Exception as e:
                        logger.warning(f"Failed to convert Euler to quaternion for point at {timestamp}: {e}")
                else:
                    logger.warning(f"Orientation data (azimuth, pitch, or roll) incomplete for point at {timestamp}. Quaternion will be None.")

                data_points.append({
                    "timestamp": timestamp,
                    "gps": {
                        "lat": float(trkpt.attrib["lat"]),
                        "lon": float(trkpt.attrib["lon"]),
                        "alt": float(trkpt.find("ele").text) if trkpt.find("ele") is not None and trkpt.find("ele").text else None
                    },
                    "original_azimuth": azimuth,
                    "original_pitch": pitch,
                    "original_roll": roll,
                    "original_quat": quat, # Store the quaternion derived from original Euler
                    "accel": accel,
                    "gyro": gyro,
                    "mag": mag,
                    "pressure": pressure,
                    "light": light,
                    "gravity": gravity,
                })
            except Exception as e:
                logger.warning(f"Skipping GPX point due to parsing error: {e}")
                continue

        if not data_points:
            logger.error(f"No valid data points found in the GPX file '{gpx_filepath}'.")
            return []
        
        # Sort data points by timestamp to ensure chronological order for interpolation
        data_points.sort(key=lambda x: x["timestamp"])
        logger.info(f"Finished parsing GPX. Found {len(data_points)} track points.")
        return data_points

    except ET.ParseError as e:
        logger.error(f"Error parsing GPX file '{gpx_filepath}': {e}. Skipping this recording pair.")
        return []
    except Exception as e:
        logger.error(f"An unexpected error occurred during GPX parsing for '{gpx_filepath}': {e}. Skipping this recording pair.")
        return []

def apply_landscape_transformation(data_points):
    """
    Applies the transformation for a phone rotated 90 degrees clockwise from portrait to landscape.
    New Yaw (heading) = Original Azimuth + 90
    New Pitch = Original Roll
    New Roll = -Original Pitch
    Updates the quaternion based on these transformed Euler angles.
    """
    logger.info("Applying landscape orientation transformation to data.")
    transformed_data_points = []
    for dp in data_points:
        transformed_dp = dp.copy() # Start with a copy to preserve original fields
        
        original_azimuth_deg = dp.get('original_azimuth')
        original_pitch_deg = dp.get('original_pitch')
        original_roll_deg = dp.get('original_roll')

        # Only transform if original Euler angles are available
        if all(v is not None for v in [original_azimuth_deg, original_pitch_deg, original_roll_deg]):
            transformed_yaw_deg = (original_azimuth_deg + 90.0) % 360.0
            if transformed_yaw_deg > 180: # Normalize to -180 to 180 if preferred, KITTI is 0-360 usually
                transformed_yaw_deg -= 360.0
            
            transformed_pitch_deg = original_roll_deg
            transformed_roll_deg = -original_pitch_deg

            # Store the transformed Euler angles
            transformed_dp['transformed_yaw'] = transformed_yaw_deg
            transformed_dp['transformed_pitch'] = transformed_pitch_deg
            transformed_dp['transformed_roll'] = transformed_roll_deg

            # Create a new quaternion from the transformed Euler angles
            try:
                transformed_quat = R.from_euler("zyx", [transformed_yaw_deg, transformed_pitch_deg, transformed_roll_deg], degrees=True).as_quat().tolist()
                transformed_dp['current_quat'] = transformed_quat # This is the quaternion to use moving forward
            except Exception as e:
                logger.warning(f"Failed to create transformed quaternion for point at {dp['timestamp']}: {e}. Keeping original or None.")
                transformed_dp['current_quat'] = dp.get('original_quat') # Fallback
        else:
            logger.warning(f"Original Euler angles missing for point at {dp['timestamp']}. No transformation applied to this point.")
            transformed_dp['transformed_yaw'] = None
            transformed_dp['transformed_pitch'] = None
            transformed_dp['transformed_roll'] = None
            transformed_dp['current_quat'] = dp.get('original_quat') # Use original if no transformation was possible
            
        transformed_data_points.append(transformed_dp)
    logger.info(f"Finished transforming {len(transformed_data_points)} data points.")
    return transformed_data_points

def interpolate_data(gpx_data_points, target_timestamp):
    """
    Interpolates sensor data from GPX data points to a target timestamp.
    Uses linear interpolation for scalar values and SLERP for quaternions.
    Returns the interpolated data point and a boolean indicating if interpolation occurred.
    """
    timestamps = np.array([dp["timestamp"].timestamp() for dp in gpx_data_points])
    target_ts_float = target_timestamp.timestamp()

    # Find the two bracketing points
    idx2 = np.searchsorted(timestamps, target_ts_float)
    idx1 = idx2 - 1

    # Handle edge cases where target_ts_float is at the beginning or end
    if idx2 == 0: # Target is before or at the first GPX point
        return gpx_data_points[0], False # Use first point, not interpolated
    if idx1 == len(timestamps) - 1: # Target is at or after the last GPX point
        return gpx_data_points[-1], False # Use last point, not interpolated

    # Regular interpolation between two points
    t0 = timestamps[idx1]
    t1 = timestamps[idx2]
    alpha = (target_ts_float - t0) / (t1 - t0)

    dp1 = gpx_data_points[idx1]
    dp2 = gpx_data_points[idx2]

    interpolated_data = {
        "timestamp": target_timestamp,
        "was_interpolated": True,
        "gps": {},
        "accel": [None, None, None],
        "gyro": [None, None, None],
        "mag": [None, None, None],
        "pressure": None,
        "light": None,
        "gravity": None,
        "transformed_yaw": None,
        "transformed_pitch": None,
        "transformed_roll": None,
        "current_quat": None
    }

    # Linear interpolation for scalar values (GPS, Accel, Gyro, Mag, Pressure, Light, Gravity)
    for field in ["lat", "lon", "alt"]:
        val1 = dp1["gps"].get(field)
        val2 = dp2["gps"].get(field)
        if val1 is not None and val2 is not None:
            interpolated_data["gps"][field] = val1 + (val2 - val1) * alpha
        elif val1 is not None:
            interpolated_data["gps"][field] = val1
        elif val2 is not None:
            interpolated_data["gps"][field] = val2
        else:
            interpolated_data["gps"][field] = None

    for i, _ in enumerate(["x", "y", "z"]): # For accel, gyro, mag components
        for key in ["accel", "gyro", "mag"]:
            val1 = dp1.get(key)
            val2 = dp2.get(key)
            if val1 is not None and val2 is not None and val1[i] is not None and val2[i] is not None:
                interpolated_data[key][i] = val1[i] + (val2[i] - val1[i]) * alpha
            elif val1 is not None and val1[i] is not None:
                interpolated_data[key][i] = val1[i]
            elif val2 is not None and val2[i] is not None:
                interpolated_data[key][i] = val2[i]
            else:
                interpolated_data[key][i] = None

    for field in ["pressure", "light", "gravity"]:
        val1 = dp1.get(field)
        val2 = dp2.get(field)
        if val1 is not None and val2 is not None:
            interpolated_data[field] = val1 + (val2 - val1) * alpha
        elif val1 is not None:
            interpolated_data[field] = val1
        elif val2 is not None:
            interpolated_data[field] = val2
        else:
            interpolated_data[field] = None

    # SLERP for Quaternions
    quat1_list = dp1.get("current_quat") if "current_quat" in dp1 else dp1.get("original_quat")
    quat2_list = dp2.get("current_quat") if "current_quat" in dp2 else dp2.get("original_quat")

    if quat1_list is not None and quat2_list is not None:
        try:
            r1 = R.from_quat(quat1_list)
            r2 = R.from_quat(quat2_list)
            
            times_for_slerp = np.array([t0, t1])
            rotations_for_slerp = R.concatenate([r1, r2])
            slerp_interp = Slerp(times_for_slerp, rotations_for_slerp)
            slerp_rot = slerp_interp(target_ts_float)
            
            interpolated_data["current_quat"] = slerp_rot.as_quat().tolist()

            if 'transformed_yaw' in dp1 and 'transformed_yaw' in dp2 and all(v is not None for v in [dp1['transformed_yaw'], dp2['transformed_yaw']]):
                transformed_eulers = slerp_rot.as_euler("zyx", degrees=True)
                interpolated_data["transformed_yaw"] = transformed_eulers[0]
                interpolated_data["transformed_pitch"] = transformed_eulers[1]
                interpolated_data["transformed_roll"] = transformed_eulers[2]
            
        except Exception as e:
            logger.warning(f"SLERP failed for quaternion at {target_timestamp}: {e}. Quaternion will be None.")
            interpolated_data["current_quat"] = None
    elif quat1_list is not None:
        interpolated_data["current_quat"] = quat1_list
    elif quat2_list is not None:
        interpolated_data["current_quat"] = quat2_list
    else:
        interpolated_data["current_quat"] = None

    return interpolated_data, True # True indicates interpolation occurred

def process_single_recording_pair(gpx_path, video_path, recording_name, output_parent_folder,
                                  transform_orientation, interpolate_data_flag):
    """
    Processes a single GPX/MP4 pair.
    Extracts frames and metadata to a subfolder named after the recording_name within output_parent_folder,
    with images going into a 'images' subfolder within that.
    Applies orientation transformation and/or data interpolation based on flags.
    This version prioritizes exact GPX points, then fills in gaps with interpolation,
    and cuts off processing at the last GPX timestamp.
    """
    logger.info(f"🎬 Processing recording: {recording_name}")
    logger.info(f"   - GPX: {gpx_path}")
    logger.info(f"   - Video: {video_path}")
    
    # Define the specific output folder for THIS recording (e.g., output/area1/REC1)
    current_recording_output_folder = output_parent_folder / recording_name
    # Define the images subfolder (e.g., output/area1/REC1/images)
    images_output_folder = current_recording_output_folder / "images"

    try:
        images_output_folder.mkdir(parents=True, exist_ok=True) # Create both parent and images subfolder
    except Exception as e:
        logger.error(f"Failed to create output directory '{images_output_folder}': {e}. Skipping this recording pair.")
        return False

    metadata_output_path = current_recording_output_folder / "metadata.json"
    logger.info(f"   - Output will be saved to: {current_recording_output_folder} (images in {images_output_folder})")

    gpx_data_points = parse_gpx_data_with_extensions(gpx_path)
    if not gpx_data_points:
        logger.error(f"No valid data points found in '{gpx_path}'. Skipping this recording pair.")
        return False

    if transform_orientation:
        gpx_data_points = apply_landscape_transformation(gpx_data_points)
        for dp in gpx_data_points:
            if 'current_quat' not in dp or dp['current_quat'] is None:
                dp['current_quat'] = dp.get('original_quat')
    else:
        for dp in gpx_data_points:
            dp['current_quat'] = dp.get('original_quat')

    logger.info(f" Syncing frames with GPX data for {recording_name}...")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error(f"Could not open video file {video_path}. Skipping this recording pair.")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Assume video start time is aligned with the first GPX point for calculations
    # This acts as the anchor for converting frame indices to timestamps.
    video_start_time = gpx_data_points[0]["timestamp"]

    metadata = {}
    processed_frame_indices = set()
    processed_frames_count = 0

    # --- Pass 1: Process Exact GPX Points ---
    # Prioritize and ensure all GPX points are recorded with was_interpolated: False
    logger.info("  Processing exact GPX data points...")
    for dp_current in gpx_data_points:
        frame_idx_for_gpx = int(round((dp_current["timestamp"] - video_start_time).total_seconds() * fps))

        if not (0 <= frame_idx_for_gpx < total_frames):
            logger.warning(f"GPX point at {dp_current['timestamp']} falls outside video frame range. Skipping exact match for frame {frame_idx_for_gpx}.")
            continue
        
        # Only process if this frame index hasn't been added yet (shouldn't happen for exact points with this new order)
        if frame_idx_for_gpx not in processed_frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx_for_gpx)
            ret, frame = cap.read()
            if ret:
                frame_filename = f"image_{frame_idx_for_gpx:05d}.jpg"
                cv2.imwrite(str(images_output_folder / frame_filename), frame)

                final_quat = dp_current.get('current_quat')
                final_azimuth = dp_current.get('transformed_yaw', dp_current.get('original_azimuth'))
                final_pitch = dp_current.get('transformed_pitch', dp_current.get('original_pitch'))
                final_roll = dp_current.get('transformed_roll', dp_current.get('original_roll'))

                metadata[frame_filename] = {
                    "timestamp_utc": dp_current["timestamp"].isoformat(),
                    "original_recording_filename": recording_name,
                    "was_interpolated": False, # Explicitly False for exact GPX point alignment
                    "gps_data": {
                        "latitude": dp_current["gps"]["lat"],
                        "longitude": dp_current["gps"]["lon"],
                        "altitude": dp_current["gps"]["alt"]
                    },
                    "imu_data": {
                        "accelerometer": dp_current["accel"],
                        "gyroscope": dp_current["gyro"],
                        "magnetometer": dp_current["mag"],
                        "pressure_hpa": dp_current["pressure"],
                        "light_lux": dp_current["light"],
                        "gravity_mss": dp_current["gravity"]
                    },
                    "orientation_quaternion": final_quat,
                    "orientation_euler_degrees": {
                        "yaw_azimuth": final_azimuth,
                        "pitch": final_pitch,
                        "roll": final_roll
                    }
                }
                # logger.info(f"  Processed frame {frame_idx_for_gpx} (Exact GPX point)")
                processed_frame_indices.add(frame_idx_for_gpx)
                processed_frames_count += 1
            else:
                logger.warning(f"Could not read frame {frame_idx_for_gpx} for exact GPX point {dp_current['timestamp']}. Skipping.")
    
    # --- Pass 2: Fill in Gaps (Interpolated or Null at beginning) ---
    # Determine the last frame index to process based on the last GPX timestamp
    last_gpx_timestamp = gpx_data_points[-1]["timestamp"]
    max_frame_idx_to_process = int(round((last_gpx_timestamp - video_start_time).total_seconds() * fps))
    # Ensure this max index is not beyond the actual total frames of the video
    max_frame_idx_to_process = min(max_frame_idx_to_process, total_frames - 1)


    logger.info(f"  Processing remaining video frames up to frame {max_frame_idx_to_process} (interpolation/nulling at beginning)...")
    # Iterate through all video frames up to the last GPX point's associated frame
    for current_frame_idx in range(max_frame_idx_to_process + 1):
        if current_frame_idx in processed_frame_indices:
            continue # This frame was already handled by an exact GPX point

        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
        ret, frame = cap.read()
        if not ret:
            logger.warning(f"Could not read frame {current_frame_idx}. Skipping.")
            continue

        frame_timestamp = video_start_time + datetime.timedelta(seconds=current_frame_idx / fps)
        
        gps_data = {"latitude": None, "longitude": None, "altitude": None}
        imu_data = {
            "accelerometer": [None, None, None], "gyroscope": [None, None, None],
            "magnetometer": [None, None, None], "pressure_hpa": None,
            "light_lux": None, "gravity_mss": None
        }
        orientation_quat = None
        orientation_euler = {"yaw_azimuth": None, "pitch": None, "roll": None}
        was_interpolated_flag = None # Default to null

        first_gpx_timestamp = gpx_data_points[0]["timestamp"]
        

        if interpolate_data_flag and (first_gpx_timestamp <= frame_timestamp <= last_gpx_timestamp):
            # Frame is within GPX time range and interpolation is enabled
            processed_data_point, _ = interpolate_data(gpx_data_points, frame_timestamp)
            
            gps_data["latitude"] = processed_data_point["gps"]["lat"]
            gps_data["longitude"] = processed_data_point["gps"]["lon"]
            gps_data["altitude"] = processed_data_point["gps"]["alt"]

            imu_data["accelerometer"] = processed_data_point["accel"]
            imu_data["gyroscope"] = processed_data_point["gyro"]
            imu_data["magnetometer"] = processed_data_point["mag"]
            imu_data["pressure_hpa"] = processed_data_point["pressure"]
            imu_data["light_lux"] = processed_data_point["light"]
            imu_data["gravity_mss"] = processed_data_point["gravity"]
            
            orientation_quat = processed_data_point.get('current_quat')
            orientation_euler["yaw_azimuth"] = processed_data_point.get('transformed_yaw', processed_data_point.get('original_azimuth'))
            orientation_euler["pitch"] = processed_data_point.get('transformed_pitch', processed_data_point.get('original_pitch'))
            orientation_euler["roll"] = processed_data_point.get('transformed_roll', processed_data_point.get('original_roll'))
            
            was_interpolated_flag = True # Explicitly True for interpolated data
        else:
            # Frame is before GPX time range: Data remains null, was_interpolated_flag remains None (null in JSON)
            # Frames after last GPX timestamp are excluded by the loop range now.
            pass 

        frame_filename = f"image_{current_frame_idx:05d}.jpg"
        cv2.imwrite(str(images_output_folder / frame_filename), frame)

        metadata[frame_filename] = {
            "timestamp_utc": frame_timestamp.isoformat(),
            "original_recording_filename": recording_name,
            "was_interpolated": was_interpolated_flag,
            "gps_data": gps_data,
            "imu_data": imu_data,
            "orientation_quaternion": orientation_quat,
            "orientation_euler_degrees": orientation_euler
        }
        # logger.info(f"  Processed frame {current_frame_idx} (Interpolated: {was_interpolated_flag})")
        processed_frame_indices.add(current_frame_idx)
        processed_frames_count += 1

    cap.release()

    if metadata:
        try:
            # Sort metadata by image filename (which implies sorting by frame index) before writing
            sorted_metadata = {k: metadata[k] for k in sorted(metadata.keys())}
            with open(metadata_output_path, "w") as f:
                json.dump(sorted_metadata, f, indent=2)
            logger.info(f"✅ Done. Saved {processed_frames_count} frames and metadata to {metadata_output_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save metadata to '{metadata_output_path}': {e}. Data might be incomplete.")
            return False
    else:
        logger.warning(f"No frames were processed for {recording_name}. Metadata file will not be created.")
        return False

# Removed combine_processed_datasets function as it's no longer needed for the desired output structure.

def main():
    parser = argparse.ArgumentParser(
        description="Synchronize GPX and Video data to create structured datasets.",
        formatter_class=argparse.RawTextHelpFormatter
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '-i', '--input-folder', type=Path,
        help="Path to a single input folder (e.g., './my_recording_2025-06-20'). "
             "This folder should contain one or more matching MP4 and GPX file pairs."
    )
    input_group.add_argument(
        '-b', '--base-input-folder', type=Path,
        help="Path to a base folder (e.g., './raw_recordings'). "
             "The script will iterate over all its immediate subfolders, "
             "expecting each subfolder to contain one or more MP4/GPX pairs."
    )

    parser.add_argument(
        '-o', '--output-folder', type=Path, required=True,
        help="Path to the root output folder where the structured datasets will be created."
             "The output structure will mirror the input structure (e.g., output/area1/REC1/images and metadata.json)."
    )
    
    # Removed --combine-output argument as per user's request for structured output

    parser.add_argument(
        '--transform-orientation', action='store_true',
        help="If set, applies a 90-degree clockwise rotation transformation to "
             "the orientation data (azimuth, pitch, roll) from the GPX file. "
             "New Yaw = Original Azimuth + 90, New Pitch = Original Roll, New Roll = -Original Pitch. "
             "The output quaternion will reflect this transformation."
    )

    parser.add_argument(
        '--interpolate-data', action='store_true',
        help="If set, interpolates GPS and IMU data to precisely match video frame timestamps. "
             "Linear interpolation is used for scalar values (GPS, accel, gyro, mag, pressure, light, gravity). "
             "Spherical Linear Interpolation (SLERP) is used for orientation quaternions. "
             "A 'was_interpolated' flag will be added to the metadata for each frame."
    )
    
    args = parser.parse_args()

    # --- Argument Validation and Output Path Determination ---
    # Store tuples of (input_recording_folder_path, relative_output_subpath_component)
    # relative_output_subpath_component will be used to construct the output path within args.output_folder
    processing_units = [] 
    
    if args.input_folder:
        if not args.input_folder.is_dir():
            logger.error(f"Input folder '{args.input_folder}' does not exist or is not a directory.")
            sys.exit(1)
        # For a single input folder, use its name as the relative output component
        processing_units.append((args.input_folder, args.input_folder.name)) 
    elif args.base_input_folder:
        if not args.base_input_folder.is_dir():
            logger.error(f"Base input folder '{args.base_input_folder}' does not exist or is not a directory.")
            sys.exit(1)
        for subfolder in args.base_input_folder.iterdir():
            if subfolder.is_dir():
                processing_units.append((subfolder, subfolder.name))
    
    if not processing_units:
        logger.warning("No input folders/recordings found to process. Exiting.")
        sys.exit(0)

    logger.info(f"Starting synchronization process for {len(processing_units)} input folder(s)...")
    
    total_successful_pairs = 0

    for input_rec_folder, relative_output_component in processing_units:
        logger.info(f"\n--- Processing recordings in: {input_rec_folder} ---")
        
        current_folder_pairs = find_gpx_mp4_pairs_in_folder(str(input_rec_folder))
        
        if not current_folder_pairs:
            logger.warning(f"No MP4/GPX pairs found in '{input_rec_folder}'. Skipping this folder.")
            continue
            
        # This will be the parent folder for REC1, REC2 etc. (e.g., args.output_folder / area1)
        current_output_parent_for_recordings = args.output_folder / relative_output_component
        
        for gpx_path, video_path, recording_name in current_folder_pairs:
            success = process_single_recording_pair(
                gpx_path, video_path, recording_name, current_output_parent_for_recordings, # Pass this as the parent
                args.transform_orientation, args.interpolate_data
            )
            if success:
                total_successful_pairs += 1

    logger.info(f"\n--- Synchronization process complete. ---")
    logger.info(f"Successfully processed {total_successful_pairs} recording pair(s).")

    if total_successful_pairs == 0 and len(processing_units) > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()