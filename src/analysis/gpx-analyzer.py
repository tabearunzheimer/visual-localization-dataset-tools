import xml.etree.ElementTree as ET
import numpy as np
from pyproj import Transformer, CRS
from datetime import datetime
import os
import argparse
import matplotlib.pyplot as plt
import math

# --- Helper Functions (adapted from previous scripts) ---

def parse_gpx_file(file_path):
    """
    Parses a GPX file and extracts relevant track point data.
    Handles GPX files where elements are in the "null namespace".

    Args:
        file_path (str): The path to the GPX file.

    Returns:
        list: A list of dictionaries, each representing a track point with:
              'timestamp', 'lat', 'lon', 'ele', 'azimuth', 'pitch', 'roll',
              'has_orientation_data' (boolean).
              Returns an empty list if parsing fails or no valid data found.
    """
    track_points_data = []
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
        # Debugging: Print the actual root tag, including its namespace if present
        print(f"DEBUG: Successfully parsed XML for {os.path.basename(file_path)}. Root tag: {root.tag}")
        # Debugging: Print immediate children of the root
        print(f"DEBUG: Root children tags: {[elem.tag for elem in root]}")

    except FileNotFoundError:
        print(f"Error: GPX file not found at {file_path}")
        return []
    except ET.ParseError as e:
        print(f"Error: Could not parse GPX file {file_path}. Check XML format. Error: {e}")
        return []

    # Elements are assumed to be in the "null namespace" based on previous debugging
    # We directly use tag names for find operations.
    trk_element = root.find('trk')
    if trk_element is None:
        print(f"DEBUG: <trk> element not found directly under root in {os.path.basename(file_path)}. Returning empty data.")
        return []
    print(f"DEBUG: Found <trk> element. Children tags: {[elem.tag for elem in trk_element]}")

    trkseg_element = trk_element.find('trkseg')
    if trkseg_element is None:
        print(f"DEBUG: <trkseg> element not found directly under <trk> in {os.path.basename(file_path)}. Returning empty data.")
        return []
    print(f"DEBUG: Found <trkseg> element. Children tags: {[elem.tag for elem in trkseg_element]}")


    trkpt_elements = trkseg_element.findall('trkpt') # Changed from root.findall directly
    print(f"DEBUG: Found {len(trkpt_elements)} <trkpt> elements in {os.path.basename(file_path)} using direct tag names under trk/trkseg.")

    for idx, trkpt in enumerate(trkpt_elements):
        print(f"DEBUG: Processing trkpt index {idx} in {os.path.basename(file_path)}")
        try:
            lat = float(trkpt.get('lat'))
            lon = float(trkpt.get('lon'))
            print(f"DEBUG:   lat={lat}, lon={lon}")

            ele_element = trkpt.find('ele')
            ele = float(ele_element.text) if ele_element is not None else 0.0 # Default to 0.0 if elevation missing
            print(f"DEBUG:   Found <ele>: {ele}")

            time_element = trkpt.find('time')
            timestamp_str = time_element.text if time_element is not None else None
            timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00')) if timestamp_str else None
            print(f"DEBUG:   Found <time>: {timestamp_str}")

            azimuth, pitch, roll = None, None, None
            has_orientation_data = False

            extensions = trkpt.find('extensions')
            if extensions is not None:
                print(f"DEBUG:   Found <extensions>.")
                orientation = extensions.find('orientation')
                if orientation is not None:
                    print(f"DEBUG:     Found <orientation>.")
                    azimuth_element = orientation.find('azimuth')
                    pitch_element = orientation.find('pitch')
                    roll_element = orientation.find('roll')

                    if all(elem is not None for elem in [azimuth_element, pitch_element, roll_element]):
                        azimuth = float(azimuth_element.text)
                        pitch = float(pitch_element.text)
                        roll = float(roll_element.text)
                        has_orientation_data = True
                        print(f"DEBUG:     Found azimuth={azimuth}, pitch={pitch}, roll={roll}")
                    else:
                        print(f"DEBUG:     Warning: Incomplete orientation data for trkpt {idx} in {os.path.basename(file_path)}. Skipping point.")
                        if azimuth_element is None: print("DEBUG:       - azimuth element missing")
                        if pitch_element is None: print("DEBUG:       - pitch element missing")
                        if roll_element is None: print("DEBUG:       - roll element missing")
                        continue
                else:
                    print(f"DEBUG:     Warning: Orientation tag not found for trkpt {idx} in {os.path.basename(file_path)}. Skipping point.")
                    continue
            else:
                print(f"DEBUG:   Warning: Extensions tag not found for trkpt {idx} in {os.path.basename(file_path)}. Skipping point.")
                continue

            if timestamp: # Only add if timestamp is valid
                track_points_data.append({
                    'timestamp': timestamp,
                    'lat': lat,
                    'lon': lon,
                    'ele': ele,
                    'azimuth': azimuth,
                    'pitch': pitch,
                    'roll': roll,
                    'has_orientation_data': has_orientation_data
                })
            else:
                print(f"DEBUG:   Warning: Timestamp missing or invalid for trkpt {idx} in {os.path.basename(file_path)}. Skipping point.")
        except (AttributeError, ValueError) as e:
            print(f"DEBUG: Warning: Malformed track point encountered (index {idx}) in {os.path.basename(file_path)}. Skipping. Error: {e}")
            continue
    
    # Sort by timestamp to ensure correct time differences
    track_points_data.sort(key=lambda x: x['timestamp'])
    return track_points_data

def calculate_geodesic_distance(lat1, lon1, lat2, lon2):
    """
    Calculates the geodesic distance between two points using the Haversine formula.
    Returns distance in meters.
    """
    R = 6371000  # Radius of Earth in meters

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = math.sin(delta_phi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c

# --- Analysis Function ---

def analyze_gpx_data(gpx_data, file_name="Unknown"):
    """
    Analyzes extracted GPX data to compute various metrics.

    Args:
        gpx_data (list): List of dictionaries from parse_gpx_file.
        file_name (str): Name of the GPX file being analyzed for reporting.

    Returns:
        dict: A dictionary containing analysis results.
    """
    analysis_results = {
        'file_name': file_name,
        'num_points': len(gpx_data),
        'start_time': None,
        'end_time': None,
        'duration_seconds': 0,
        'time_diffs': [],
        'avg_freq_hz': 0,
        'spatial_distances_meters': [],
        'total_distance_meters': 0,
        'elevation_range': {'min': None, 'max': None},
        'lat_range': {'min': None, 'max': None},
        'lon_range': {'min': None, 'max': None},
        'azimuth_range': {'min': None, 'max': None},
        'pitch_range': {'min': None, 'max': None},
        'roll_range': {'min': None, 'max': None},
        'orientation_completeness_percent': 0,
        'has_orientation_data_points': 0,
        'trajectory_lat_lon': [] # For plotting
    }

    if not gpx_data:
        return analysis_results

    analysis_results['start_time'] = gpx_data[0]['timestamp']
    analysis_results['end_time'] = gpx_data[-1]['timestamp']
    analysis_results['duration_seconds'] = (analysis_results['end_time'] - analysis_results['start_time']).total_seconds()

    # Lists to collect values for min/max/avg/std
    all_lats = []
    all_lons = []
    all_eles = []
    all_azimuths = []
    all_pitches = []
    all_rolls = []

    prev_point = None
    for i, point in enumerate(gpx_data):
        analysis_results['trajectory_lat_lon'].append((point['lat'], point['lon']))

        all_lats.append(point['lat'])
        all_lons.append(point['lon'])
        all_eles.append(point['ele'])

        if point['has_orientation_data']:
            analysis_results['has_orientation_data_points'] += 1
            all_azimuths.append(point['azimuth'])
            all_pitches.append(point['pitch'])
            all_rolls.append(point['roll'])

        if prev_point:
            time_diff = (point['timestamp'] - prev_point['timestamp']).total_seconds()
            if time_diff > 0: # Avoid division by zero or negative time diffs
                analysis_results['time_diffs'].append(time_diff)

            # Calculate geodesic distance between consecutive points
            dist = calculate_geodesic_distance(
                prev_point['lat'], prev_point['lon'],
                point['lat'], point['lon']
            )
            analysis_results['spatial_distances_meters'].append(dist)
            analysis_results['total_distance_meters'] += dist
        prev_point = point

    # Calculate statistics
    if analysis_results['time_diffs']:
        avg_time_diff = np.mean(analysis_results['time_diffs'])
        if avg_time_diff > 0:
            analysis_results['avg_freq_hz'] = 1.0 / avg_time_diff

    # Ranges
    if all_lats:
        analysis_results['lat_range']['min'] = np.min(all_lats)
        analysis_results['lat_range']['max'] = np.max(all_lats)
    if all_lons:
        analysis_results['lon_range']['min'] = np.min(all_lons)
        analysis_results['lon_range']['max'] = np.max(all_lons)
    if all_eles:
        analysis_results['elevation_range']['min'] = np.min(all_eles)
        analysis_results['elevation_range']['max'] = np.max(all_eles)
    if all_azimuths:
        analysis_results['azimuth_range']['min'] = np.min(all_azimuths)
        analysis_results['azimuth_range']['max'] = np.max(all_azimuths)
    if all_pitches:
        analysis_results['pitch_range']['min'] = np.min(all_pitches)
        analysis_results['pitch_range']['max'] = np.max(all_pitches)
    if all_rolls:
        analysis_results['roll_range']['min'] = np.min(all_rolls)
        analysis_results['roll_range']['max'] = np.max(all_rolls)

    if analysis_results['num_points'] > 0:
        analysis_results['orientation_completeness_percent'] = (
            analysis_results['has_orientation_data_points'] / analysis_results['num_points']
        ) * 100

    return analysis_results

# --- Output Generation Functions ---

def generate_text_report(analysis_results, output_dir, filename="analysis_report.txt"):
    """Generates a plain text report of the analysis results."""
    report_path = os.path.join(output_dir, filename)
    with open(report_path, 'w') as f:
        f.write(f"--- GPX Data Analysis Report for {analysis_results['file_name']} ---\n\n")
        f.write(f"Total Track Points: {analysis_results['num_points']}\n")
        if analysis_results['start_time'] and analysis_results['end_time']:
            f.write(f"Recording Start: {analysis_results['start_time'].isoformat()}\n")
            f.write(f"Recording End: {analysis_results['end_time'].isoformat()}\n")
            f.write(f"Total Duration: {analysis_results['duration_seconds']:.2f} seconds\n")
        else:
            f.write("Recording time information not available.\n")

        if analysis_results['time_diffs']:
            f.write("\nTime Differences Between Consecutive Points (seconds):\n")
            f.write(f"  Min: {np.min(analysis_results['time_diffs']):.4f}\n")
            f.write(f"  Max: {np.max(analysis_results['time_diffs']):.4f}\n")
            f.write(f"  Mean: {np.mean(analysis_results['time_diffs']):.4f}\n")
            f.write(f"  Std Dev: {np.std(analysis_results['time_diffs']):.4f}\n")
            f.write(f"Average Frequency: {analysis_results['avg_freq_hz']:.2f} Hz\n")
        else:
            f.write("\nNot enough data points to calculate time differences.\n")

        if analysis_results['spatial_distances_meters']:
            f.write("\nSpatial Distances Between Consecutive Points (meters):\n")
            f.write(f"  Min: {np.min(analysis_results['spatial_distances_meters']):.4f}\n")
            f.write(f"  Max: {np.max(analysis_results['spatial_distances_meters']):.4f}\n")
            f.write(f"  Mean: {np.mean(analysis_results['spatial_distances_meters']):.4f}\n")
            f.write(f"  Std Dev: {np.std(analysis_results['spatial_distances_meters']):.4f}\n")
            f.write(f"Total Traveled Distance: {analysis_results['total_distance_meters']:.2f} meters\n")
        else:
            f.write("\nNot enough data points to calculate spatial distances.\n")


        f.write("\nGeographic Ranges:\n")
        if analysis_results['lat_range']['min'] is not None:
            f.write(f"  Latitude: {analysis_results['lat_range']['min']:.6f} to {analysis_results['lat_range']['max']:.6f}\n")
        if analysis_results['lon_range']['min'] is not None:
            f.write(f"  Longitude: {analysis_results['lon_range']['min']:.6f} to {analysis_results['lon_range']['max']:.6f}\n")
        if analysis_results['elevation_range']['min'] is not None:
            f.write(f"  Elevation: {analysis_results['elevation_range']['min']:.2f} to {analysis_results['elevation_range']['max']:.2f} meters\n")

        f.write("\nOrientation Data:\n")
        f.write(f"  Points with Orientation Data: {analysis_results['has_orientation_data_points']} / {analysis_results['num_points']} ({analysis_results['orientation_completeness_percent']:.2f}%)\n")
        if analysis_results['azimuth_range']['min'] is not None:
            f.write(f"  Azimuth (degrees): {analysis_results['azimuth_range']['min']:.2f} to {analysis_results['azimuth_range']['max']:.2f}\n")
        if analysis_results['pitch_range']['min'] is not None:
            f.write(f"  Pitch (degrees): {analysis_results['pitch_range']['min']:.2f} to {analysis_results['pitch_range']['max']:.2f}\n")
        if analysis_results['roll_range']['min'] is not None:
            f.write(f"  Roll (degrees): {analysis_results['roll_range']['min']:.2f} to {analysis_results['roll_range']['max']:.2f}\n")

    print(f"Text report saved to: {report_path}")

def generate_latex_report(analysis_results, output_dir, filename="analysis_report.tex"):
    """Generates a LaTeX report of the analysis results."""
    report_path = os.path.join(output_dir, filename)
    with open(report_path, 'w') as f:
        f.write(r"\documentclass{article}" + "\n")
        f.write(r"\usepackage{amsmath}" + "\n")
        f.write(r"\usepackage{amssymb}" + "\n")
        f.write(r"\usepackage{graphicx}" + "\n")
        f.write(r"\usepackage{geometry}" + "\n")
        f.write(r"\geometry{a4paper, margin=1in}" + "\n")
        f.write(r"\title{GPX Data Analysis Report}" + "\n")
        f.write(r"\author{Automated Script}" + "\n")
        f.write(r"\date{\today}" + "\n")
        f.write(r"\begin{document}" + "\n")
        f.write(r"\maketitle" + "\n")
        f.write(r"\section*{Analysis for: " + f"{analysis_results['file_name']}" + r"}" + "\n")

        f.write(r"\subsection*{General Statistics}" + "\n")
        f.write(r"\begin{itemize}" + "\n")
        f.write(r"  \item Total Track Points: $" + f"{analysis_results['num_points']}" + r"$\\" + "\n")
        if analysis_results['start_time'] and analysis_results['end_time']:
            f.write(r"  \item Recording Start: \texttt{" + f"{analysis_results['start_time'].isoformat()}" + r"}\\" + "\n")
            f.write(r"  \item Recording End: \texttt{" + f"{analysis_results['end_time'].isoformat()}" + r"}\\" + "\n")
            f.write(r"  \item Total Duration: $" + f"{analysis_results['duration_seconds']:.2f}$ seconds\\" + "\n")
        else:
            f.write(r"  \item Recording time information not available.\\" + "\n")
        f.write(r"\end{itemize}" + "\n")

        if analysis_results['time_diffs']:
            f.write(r"\subsection*{Time Differences}" + "\n")
            f.write(r"\begin{itemize}" + "\n")
            f.write(r"  \item Min: $" + f"{np.min(analysis_results['time_diffs']):.4f}$ s\\" + "\n")
            f.write(r"  \item Max: $" + f"{np.max(analysis_results['time_diffs']):.4f}$ s\\" + "\n")
            f.write(r"  \item Mean: $" + f"{np.mean(analysis_results['time_diffs']):.4f}$ s\\" + "\n")
            f.write(r"  \item Std Dev: $" + f"{np.std(analysis_results['time_diffs']):.4f}$ s\\" + "\n")
            f.write(r"  \item Average Frequency: $" + f"{analysis_results['avg_freq_hz']:.2f}$ Hz\\" + "\n")
            f.write(r"\end{itemize}" + "\n")
        else:
            f.write(r"\subsection*{Time Differences}" + "\n")
            f.write(r"Not enough data points to calculate time differences." + "\n")

        if analysis_results['spatial_distances_meters']:
            f.write(r"\subsection*{Spatial Distances}" + "\n")
            f.write(r"\begin{itemize}" + "\n")
            f.write(r"  \item Min: $" + f"{np.min(analysis_results['spatial_distances_meters']):.4f}$ m\\" + "\n")
            f.write(r"  \item Max: $" + f"{np.max(analysis_results['spatial_distances_meters']):.4f}$ m\\" + "\n")
            f.write(r"  \item Mean: $" + f"{np.mean(analysis_results['spatial_distances_meters']):.4f}$ m\\" + "\n")
            f.write(r"  \item Std Dev: $" + f"{np.std(analysis_results['spatial_distances_meters']):.4f}$ m\\" + "\n")
            f.write(r"  \item Total Traveled Distance: $" + f"{analysis_results['total_distance_meters']:.2f}$ m\\" + "\n")
            f.write(r"\end{itemize}" + "\n")
        else:
            f.write(r"\subsection*{Spatial Distances}" + "\n")
            f.write(r"Not enough data points to calculate spatial distances." + "\n")

        f.write(r"\subsection*{Geographic Ranges}" + "\n")
        f.write(r"\begin{itemize}" + "\n")
        if analysis_results['lat_range']['min'] is not None:
            f.write(r"  \item Latitude: $" + f"{analysis_results['lat_range']['min']:.6f}$ to $" + f"{analysis_results['lat_range']['max']:.6f}$ degrees\\" + "\n")
        if analysis_results['lon_range']['min'] is not None:
            f.write(r"  \item Longitude: $" + f"{analysis_results['lon_range']['min']:.6f}$ to $" + f"{analysis_results['lon_range']['max']:.6f}$ degrees\\" + "\n")
        if analysis_results['elevation_range']['min'] is not None:
            f.write(r"  \item Elevation: $" + f"{analysis_results['elevation_range']['min']:.2f}$ to $" + f"{analysis_results['elevation_range']['max']:.2f}$ meters\\" + "\n")
        f.write(r"\end{itemize}" + "\n")

        f.write(r"\subsection*{Orientation Data}" + "\n")
        f.write(r"\begin{itemize}" + "\n")
        # Fix for SyntaxWarning: invalid escape sequence '\%'
        f.write(r"  \item Points with Orientation Data: $" + f"{analysis_results['has_orientation_data_points']}" + r"$ / $" + f"{analysis_results['num_points']}" + r"$ ($" + f"{analysis_results['orientation_completeness_percent']:.2f}" + r"\%)\\" + "\n")
        # Fix for SyntaxWarning: invalid escape sequence '\i' etc.
        if analysis_results['azimuth_range']['min'] is not None:
            f.write(r"  \item Azimuth (degrees): $" + f"{analysis_results['azimuth_range']['min']:.2f}$ to $" + f"{analysis_results['azimuth_range']['max']:.2f}$\\" + "\n")
        if analysis_results['pitch_range']['min'] is not None:
            f.write(r"  \item Pitch (degrees): $" + f"{analysis_results['pitch_range']['min']:.2f}$ to $" + f"{analysis_results['pitch_range']['max']:.2f}$\\" + "\n")
        if analysis_results['roll_range']['min'] is not None:
            f.write(r"  \item Roll (degrees): $" + f"{analysis_results['roll_range']['min']:.2f}$ to $" + f"{analysis_results['roll_range']['max']:.2f}$\\" + "\n")
        f.write(r"\end{itemize}" + "\n")

        # Include plots
        if analysis_results['time_diffs']:
            f.write(r"\begin{figure}[h!]" + "\n")
            f.write(r"  \centering" + "\n")
            f.write(r"  \includegraphics[width=0.8\textwidth]{" + f"{os.path.splitext(filename)[0]}_time_diffs.png" + r"}" + "\n")
            f.write(r"  \caption{Histogram of Time Differences Between Consecutive Points}" + "\n")
            f.write(r"  \label{fig:time_diffs}" + "\n")
            f.write(r"\end{figure}" + "\n")

        if analysis_results['trajectory_lat_lon'] and len(analysis_results['trajectory_lat_lon']) > 1:
            f.write(r"\begin{figure}[h!]" + "\n")
            f.write(r"  \centering" + "\n")
            f.write(r"  \includegraphics[width=0.8\textwidth]{" + f"{os.path.splitext(filename)[0]}_trajectory.png" + r"}" + "\n")
            f.write(r"  \caption{2D Trajectory (Latitude vs. Longitude)}" + "\n")
            f.write(r"  \label{fig:trajectory}" + "\n")
            f.write(r"\end{figure}" + "\n")

        f.write(r"\end{document}" + "\n")
    print(f"LaTeX report saved to: {report_path}")

def generate_plots(analysis_results, output_dir, base_filename="analysis_report"):
    """Generates plots based on analysis results."""
    # Plot 1: Histogram of Time Differences
    if analysis_results['time_diffs']:
        plt.figure(figsize=(10, 6))
        plt.hist(analysis_results['time_diffs'], bins=50, edgecolor='black')
        plt.title(f"Time Differences Between Consecutive Points\n({analysis_results['file_name']})")
        plt.xlabel("Time Difference (seconds)")
        plt.ylabel("Frequency")
        plt.grid(True, linestyle='--', alpha=0.7)
        plot_path = os.path.join(output_dir, f"{base_filename}_time_diffs.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Time differences plot saved to: {plot_path}")
    else:
        print(f"Not enough time difference data to generate plot for {analysis_results['file_name']}.")

    # Plot 2: 2D Trajectory (Latitude vs. Longitude)
    if analysis_results['trajectory_lat_lon'] and len(analysis_results['trajectory_lat_lon']) > 1:
        lats = [p[0] for p in analysis_results['trajectory_lat_lon']]
        lons = [p[1] for p in analysis_results['trajectory_lat_lon']]

        plt.figure(figsize=(10, 8))
        plt.plot(lons, lats, marker='.', linestyle='-', markersize=2, linewidth=0.5)
        plt.title(f"2D Trajectory (Latitude vs. Longitude)\n({analysis_results['file_name']})")
        plt.xlabel("Longitude (degrees)")
        plt.ylabel("Latitude (degrees)")
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.gca().set_aspect('equal', adjustable='box') # Maintain aspect ratio
        plot_path = os.path.join(output_dir, f"{base_filename}_trajectory.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Trajectory plot saved to: {plot_path}")
    else:
        print(f"Not enough trajectory data to generate plot for {analysis_results['file_name']}.")


# --- Main Execution ---

def main():
    parser = argparse.ArgumentParser(description="Analyze GPX data for various metrics.")
    parser.add_argument('--input-file', type=str, help="Path to a single GPX file.")
    parser.add_argument('--input-folder', type=str, help="Path to a folder containing GPX files.")
    parser.add_argument('--output-dir', type=str, default="gpx_analysis_output",
                        help="Directory to save analysis reports and plots. Creates if it doesn't exist.")
    parser.add_argument('--combine-reports', action='store_true',
                        help="Generate a single combined report and plots for all GPX files in a folder. This option is only valid with --input-folder.")
    parser.add_argument('--preserve-structure', action='store_true',
                        help="When using --input-folder (without --combine-reports), replicate the input folder structure in the output directory.")
    parser.add_argument('--max-gap-threshold', type=float, default=180.0,
                        help="Threshold in seconds for identifying large gaps in data. Files with any single time difference >= this value will be flagged as outliers. Default is 180 seconds (3 minutes).")


    args = parser.parse_args()

    if not args.input_file and not args.input_folder:
        parser.error("Either --input-file or --input-folder must be provided.")
    if args.input_file and args.input_folder:
        parser.error("Cannot specify both --input-file and --input-folder.")
    if args.combine_reports and not args.input_folder:
        parser.error("--combine-reports can only be used with --input-folder.")
    if args.preserve_structure and not args.input_folder:
        parser.error("--preserve-structure can only be used with --input-folder.")
    if args.preserve_structure and args.combine_reports:
        parser.error("--preserve-structure cannot be used with --combine-reports as combined reports are always flat.")


    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)

    gpx_files_to_process = []
    if args.input_file:
        if not os.path.exists(args.input_file):
            print(f"Error: Input file not found: {args.input_file}")
            return
        gpx_files_to_process.append(args.input_file)
    elif args.input_folder:
        if not os.path.isdir(args.input_folder):
            print(f"Error: Input folder not found: {args.input_folder}")
            return
        for root, _, files in os.walk(args.input_folder):
            for file in files:
                # Modified to also include .txt files, assuming they might be GPX
                if file.lower().endswith(('.gpx', '.txt')):
                    gpx_files_to_process.append(os.path.join(root, file))
        if not gpx_files_to_process:
            print(f"No GPX or TXT files found in the specified folder: {args.input_folder}")
            return

    if args.input_folder and args.combine_reports:
        combined_gpx_data = []
        print("\n--- Parsing data for combined report from all GPX files ---")
        for gpx_file_path in gpx_files_to_process:
            gpx_data = parse_gpx_file(gpx_file_path)
            if gpx_data:
                combined_gpx_data.extend(gpx_data)
            else:
                print(f"No valid data points found in {os.path.basename(gpx_file_path)} for combined analysis.")

        if combined_gpx_data:
            # Sort combined data by timestamp to ensure correct time differences and trajectory
            combined_gpx_data.sort(key=lambda x: x['timestamp'])
            print("\n--- Generating Combined Report ---")
            combined_analysis_results = analyze_gpx_data(combined_gpx_data, "All GPX Files Combined")
            generate_text_report(combined_analysis_results, args.output_dir, "combined_analysis_report.txt")
            generate_latex_report(combined_analysis_results, args.output_dir, "combined_analysis_report.tex")
            generate_plots(combined_analysis_results, args.output_dir, "combined_analysis_report")
        else:
            print("No valid data found across all GPX files to generate a combined report.")
    else: # Process individual files (default for --input-folder if --combine-reports is not set, or for --input-file)
        all_analysis_results = [] # Keep this for potential future aggregate summary if needed
        for gpx_file_path in gpx_files_to_process:
            print(f"\n--- Processing {os.path.basename(gpx_file_path)} ---")
            gpx_data = parse_gpx_file(gpx_file_path)
            if gpx_data:
                analysis_results = analyze_gpx_data(gpx_data, os.path.basename(gpx_file_path))
                all_analysis_results.append(analysis_results) # Store if needed for a higher-level summary later

                base_filename = os.path.splitext(os.path.basename(gpx_file_path))[0]

                # Determine the output subdirectory based on --preserve-structure
                current_output_dir = args.output_dir
                if args.preserve_structure and args.input_folder:
                    # Calculate the relative path from the input folder to the current GPX file's directory
                    # Example: input_folder = "data/raw", gpx_file_path = "data/raw/session1/track.gpx"
                    # relative_path = "session1/track.gpx"
                    # relative_dir = "session1"
                    relative_path_from_input = os.path.relpath(gpx_file_path, args.input_folder)
                    relative_dir = os.path.dirname(relative_path_from_input)
                    current_output_dir = os.path.join(args.output_dir, relative_dir)
                    os.makedirs(current_output_dir, exist_ok=True) # Ensure the nested directory exists

                generate_text_report(analysis_results, current_output_dir, f"{base_filename}_analysis_report.txt")
                generate_latex_report(analysis_results, current_output_dir, f"{base_filename}_analysis_report.tex")
                generate_plots(analysis_results, current_output_dir, base_filename)
            else:
                print(f"Skipping analysis for {os.path.basename(gpx_file_path)} due to no valid data points.")

    if not gpx_files_to_process:
        print("No GPX files were found or successfully processed.")
    else:
        print("\n--- Analysis Complete ---")
        print(f"Reports and plots saved to: {os.path.abspath(args.output_dir)}")

    # --- New: Identify and Report Outlier Files based on MAX gap ---
    if all_analysis_results and not args.combine_reports:
        outlier_files_max_gap = []
        for result in all_analysis_results:
            if result['time_diffs']:
                max_time_diff = np.max(result['time_diffs'])
                if max_time_diff >= args.max_gap_threshold:
                    # Get the full path of the original file for reporting
                    original_file_path = next((f for f in gpx_files_to_process if os.path.basename(f) == result['file_name']), result['file_name'])
                    
                    # If input_folder was used, show relative path for clarity
                    if args.input_folder and os.path.exists(original_file_path):
                        display_path = os.path.relpath(original_file_path, args.input_folder)
                    else:
                        display_path = original_file_path

                    outlier_files_max_gap.append({
                        'file': display_path,
                        'max_time_diff': max_time_diff
                    })
        
        if outlier_files_max_gap:
            print(f"\n--- Files with Individual Time Gap >= {args.max_gap_threshold:.2f} seconds (Potential Outliers) ---")
            for outlier in outlier_files_max_gap:
                print(f"  File: {outlier['file']}, Maximum Time Gap: {outlier['max_time_diff']:.2f} seconds")
            print("-----------------------------------------------------------------------------")
        else:
            print(f"\n--- No files found with any individual time gap >= {args.max_gap_threshold:.2f} seconds. ---")

if __name__ == "__main__":
    main()