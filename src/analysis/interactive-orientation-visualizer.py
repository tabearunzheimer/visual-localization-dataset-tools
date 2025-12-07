import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import logging
import sys
from pathlib import Path
import xml.etree.ElementTree as ET # Import ElementTree for direct XML parsing

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_gpx_data(gpx_filepath):
    """
    Parses a GPX file manually using xml.etree.ElementTree and extracts GPS, orientation data.
    Assumes custom extensions for orientation (azimuth, pitch, roll) within <trkpt><extensions>.
    """
    logger.info(f"Parsing GPX file: {gpx_filepath}")
    
    try:
        tree = ET.parse(str(gpx_filepath))
        root = tree.getroot()

        # Strip namespaces from all elements for easier access
        # This allows us to find elements like 'trkpt' directly without namespace prefixes
        for elem in root.iter():
            if '}' in elem.tag:
                elem.tag = elem.tag.split('}', 1)[1]
        
    except ET.ParseError as e:
        logger.error(f"Error parsing GPX file '{gpx_filepath}': {e}. Please check XML validity.")
        return []
    except Exception as e:
        logger.error(f"An unexpected error occurred during GPX parsing for '{gpx_filepath}': {e}.")
        return []

    data_points = []

    # Find all 'trkpt' elements
    for trkpt in root.findall(".//trkpt"): # Use findall to get all track points
        lat, lon, ele, timestamp = None, None, None, None
        azimuth, pitch, roll = None, None, None
        extensions_elem = None # Initialize here to prevent UnboundLocalError
        current_ext_xml = "" # Initialize here to prevent UnboundLocalError

        try:
            # Extract core GPS data from attributes and children
            lat = float(trkpt.get('lat'))
            lon = float(trkpt.get('lon'))
            
            ele_elem = trkpt.find('ele')
            if ele_elem is not None and ele_elem.text:
                ele = float(ele_elem.text)
            
            time_elem = trkpt.find('time')
            if time_elem is not None and time_elem.text:
                # Handle 'Z' for UTC timezone correctly
                timestamp = datetime.fromisoformat(time_elem.text.replace('Z', '+00:00'))

            # Extract orientation data from extensions
            extensions_elem = trkpt.find('extensions')
            if extensions_elem is not None:
                current_ext_xml = ET.tostring(extensions_elem, encoding='unicode').strip() # Capture XML for logging
                
                orientation_elem = extensions_elem.find('orientation') # Direct child find
                
                if orientation_elem is not None:
                    azimuth_elem = orientation_elem.find('azimuth')
                    pitch_elem = orientation_elem.find('pitch')
                    roll_elem = orientation_elem.find('roll')

                    if azimuth_elem is not None and azimuth_elem.text:
                        azimuth = float(azimuth_elem.text)
                    if pitch_elem is not None and pitch_elem.text:
                        pitch = float(pitch_elem.text)
                    if roll_elem is not None and roll_elem.text:
                        roll = float(roll_elem.text)

        except (TypeError, ValueError, AttributeError) as e:
            logger.warning(f"Skipping GPX point at {timestamp} due to data parsing error: {e}. Point data might be incomplete.")
            # Continue to next point, values will remain None and be defaulted to 0.0 later
        except Exception as e:
            logger.error(f"An unexpected error occurred while processing a GPX point: {e}. Skipping point.")
            # Continue to next point

        # Log if orientation data is missing for a point (after trying to parse)
        if azimuth is None or pitch is None or roll is None:
            logger.warning(f"Orientation data (azimuth, pitch, or roll) missing for point at {timestamp}.")
            if extensions_elem is not None: # Only log XML if extensions element was actually found
                logger.warning(f"  Full extensions for this point: {current_ext_xml}")
            else:
                logger.warning(f"  No <extensions> element found for logging at {timestamp}.")


        data_points.append({
            'timestamp': timestamp,
            'lat': lat,
            'lon': lon,
            'ele': ele,
            'azimuth': azimuth,
            'pitch': pitch,
            'roll': roll,
        })
    logger.info(f"Finished parsing GPX. Found {len(data_points)} track points.")
    return data_points

def apply_landscape_transformation(data_points):
    """
    Applies the transformation for a phone rotated 90 degrees clockwise from portrait to landscape.
    New Yaw (heading) = Original Azimuth + 90
    New Pitch = Original Roll
    New Roll = -Original Pitch
    """
    logger.info("Applying landscape orientation transformation to data.")
    transformed_data = []
    for dp in data_points:
        # Ensure values are not None before transformation, default to 0.0 if None
        original_azimuth_deg = dp['azimuth'] if dp['azimuth'] is not None else 0.0
        original_pitch_deg = dp['pitch'] if dp['pitch'] is not None else 0.0
        original_roll_deg = dp['roll'] if dp['roll'] is not None else 0.0

        # Apply the transformation logic
        # Yaw (heading): Original Azimuth + 90 degrees (to account for 90 deg clockwise phone rotation)
        transformed_yaw_deg = (original_azimuth_deg + 90.0) % 360.0
        # Ensure yaw is in -180 to 180 range if preferred, or 0-360. KITTI typically uses 0-360.
        if transformed_yaw_deg > 180:
            transformed_yaw_deg -= 360.0

        # Pitch becomes the original roll
        transformed_pitch_deg = original_roll_deg
        # Roll becomes the negative of the original pitch
        transformed_roll_deg = -original_pitch_deg

        transformed_data.append({
            'timestamp': dp['timestamp'],
            'lat': dp['lat'],
            'lon': dp['lon'],
            'ele': dp['ele'],
            'original_azimuth': original_azimuth_deg,
            'original_pitch': original_pitch_deg,
            'original_roll': original_roll_deg,
            'transformed_yaw': transformed_yaw_deg,
            'transformed_pitch': transformed_pitch_deg,
            'transformed_roll': transformed_roll_deg,
        })
    logger.info(f"Finished transforming {len(transformed_data)} data points.")
    return transformed_data

def plot_orientation_and_trajectory(data_points, filename_prefix, use_transformed_data=True):
    """
    Plots the trajectory (lat/lon) and orientation (roll, pitch, yaw) over time.
    This version is interactive, allowing manual stepping through data points.
    
    Args:
        data_points (list): List of dictionaries containing parsed and transformed data.
        filename_prefix (str): Prefix for the saved plot filename.
        use_transformed_data (bool): If True, plots transformed yaw/pitch/roll.
                                     If False, plots original azimuth/pitch/roll.
    """
    if not data_points:
        logger.warning("No data points to plot.")
        return

    # Select which data to use for plotting based on the flag
    if use_transformed_data:
        plot_yaw_label = 'Transformed Yaw (Heading, deg)'
        plot_pitch_label = 'Transformed Pitch (deg)'
        plot_roll_label = 'Transformed Roll (deg)'
        yaws_to_plot = [dp['transformed_yaw'] for dp in data_points]
        pitches_to_plot = [dp['transformed_pitch'] for dp in data_points]
        rolls_to_plot = [dp['transformed_roll'] for dp in data_points]
        main_plot_title_suffix = " (Transformed Orientation)"
    else:
        plot_yaw_label = 'Original Azimuth (deg)'
        plot_pitch_label = 'Original Pitch (deg)'
        plot_roll_label = 'Original Roll (deg)'
        yaws_to_plot = [dp['original_azimuth'] for dp in data_points]
        pitches_to_plot = [dp['original_pitch'] for dp in data_points]
        rolls_to_plot = [dp['original_roll'] for dp in data_points]
        main_plot_title_suffix = " (Original Orientation)"


    # Convert timestamps to a format matplotlib handles robustly
    timestamps = np.array([dp['timestamp'] for dp in data_points], dtype='datetime64[ns]')
    
    latitudes = [dp['lat'] for dp in data_points]
    longitudes = [dp['lon'] for dp in data_points]
    
    # Set up the figure and subplots
    fig, axes = plt.subplots(4, 1, figsize=(12, 18))
    fig.patch.set_facecolor('white')

    # --- Plot 1: Trajectory (Latitude vs. Longitude) ---
    ax_traj = axes[0]
    ax_traj.set_facecolor('white')
    ax_traj.plot(longitudes, latitudes, marker='.', linestyle='-', markersize=4, alpha=0.7, color='blue', label='Trajectory')
    ax_traj.set_xlabel('Longitude', color='black')
    ax_traj.set_ylabel('Latitude', color='black')
    ax_traj.set_title(f'GPS Trajectory for {filename_prefix}{main_plot_title_suffix}', color='black')
    ax_traj.grid(True, color='lightgray')
    ax_traj.tick_params(axis='x', colors='black')
    ax_traj.tick_params(axis='y', colors='black')
    ax_traj.set_aspect('equal', adjustable='box')

    # Initialize current point marker and orientation arrow
    current_point_marker, = ax_traj.plot([], [], 'o', color='red', markersize=10, label='Current Point', zorder=5)
    
    # Use a list to hold orientation arrows so we can clear them easily
    orientation_arrows = [] 

    # --- Plot 2: Roll over Time ---
    ax_roll = axes[1]
    ax_roll.set_facecolor('white')
    ax_roll.plot(timestamps, rolls_to_plot, color='purple', label=plot_roll_label)
    ax_roll.set_xlabel('Time', color='black')
    ax_roll.set_ylabel('Roll (deg)', color='black')
    ax_roll.set_title(f'{plot_roll_label} Over Time', color='black')
    ax_roll.grid(True, color='lightgray')
    ax_roll.legend(facecolor='white', edgecolor='black')
    ax_roll.tick_params(axis='x', colors='black')
    ax_roll.tick_params(axis='y', colors='black')
    plt.setp(ax_roll.get_xticklabels(), rotation=45, ha="right")
    current_time_line_roll = ax_roll.axvline(timestamps[0], color='red', linestyle='--', linewidth=1)

    # --- Plot 3: Pitch over Time ---
    ax_pitch = axes[2]
    ax_pitch.set_facecolor('white')
    ax_pitch.plot(timestamps, pitches_to_plot, color='orange', label=plot_pitch_label)
    ax_pitch.set_xlabel('Time', color='black')
    ax_pitch.set_ylabel('Pitch (deg)', color='black')
    ax_pitch.set_title(f'{plot_pitch_label} Over Time', color='black')
    ax_pitch.grid(True, color='lightgray')
    ax_pitch.legend(facecolor='white', edgecolor='black')
    ax_pitch.tick_params(axis='x', colors='black')
    ax_pitch.tick_params(axis='y', colors='black')
    plt.setp(ax_pitch.get_xticklabels(), rotation=45, ha="right")
    current_time_line_pitch = ax_pitch.axvline(timestamps[0], color='red', linestyle='--', linewidth=1)

    # --- Plot 4: Yaw (Heading) over Time ---
    ax_yaw = axes[3]
    ax_yaw.set_facecolor('white')
    ax_yaw.plot(timestamps, yaws_to_plot, color='green', label=plot_yaw_label)
    ax_yaw.set_xlabel('Time', color='black')
    ax_yaw.set_ylabel('Yaw (deg)', color='black')
    ax_yaw.set_title(f'{plot_yaw_label} Over Time', color='black')
    ax_yaw.grid(True, color='lightgray')
    ax_yaw.legend(facecolor='white', edgecolor='black')
    ax_yaw.tick_params(axis='x', colors='black')
    ax_yaw.tick_params(axis='y', colors='black')
    plt.setp(ax_yaw.get_xticklabels(), rotation=45, ha="right")
    current_time_line_yaw = ax_yaw.axvline(timestamps[0], color='red', linestyle='--', linewidth=1)

    plt.tight_layout(rect=[0, 0.03, 1, 0.98])

    # --- Interactive elements ---
    current_index = 0
    num_points = len(data_points)

    # Text display for current values
    info_text = fig.text(0.02, 0.99, '', transform=fig.transFigure, fontsize=10, verticalalignment='top', color='black')

    def draw_orientation_on_trajectory(ax, lat, lon, yaw_deg):
        """
        Draws an arrow representing yaw (heading) on the trajectory plot.
        Args:
            ax (matplotlib.axes.Axes): The axes to draw on.
            lat (float): Latitude of the current point.
            lon (float): Longitude of the current point.
            yaw_deg (float): Yaw (heading) in degrees.
        """
        # Clear previous arrows
        for arrow in orientation_arrows:
            arrow.remove()
        orientation_arrows.clear()

        # Define arrow properties
        arrow_total_length = 0.00005 # Total length of the arrow in data coordinates
        head_width_ratio = 0.4 # Increased head width ratio
        head_length_ratio = 0.6 # Increased head length ratio
        body_linewidth = 0.7 # Line width of the arrow body

        # Convert yaw to radians for trigonometric functions
        # Yaw is typically clockwise from North (0 deg North, 90 deg East)
        # In matplotlib, angle=0 is positive x-axis (East), angle=90 is positive y-axis (North)
        # So, convert yaw (clockwise from North) to matplotlib angle (counter-clockwise from East)
        # Matplotlib angle = 90 - yaw_deg
        arrow_angle_deg = 90 - yaw_deg
        
        # Calculate arrow end point based on yaw
        # Arrow points "forward" from the current location
        # Use polar to cartesian conversion for arrow direction
        dx = arrow_total_length * np.cos(np.deg2rad(arrow_angle_deg))
        dy = arrow_total_length * np.sin(np.deg2rad(arrow_angle_deg))

        # Draw the arrow
        arrow = ax.arrow(lon, lat, dx, dy, 
                                     head_width=arrow_total_length * head_width_ratio, 
                                     head_length=arrow_total_length * head_length_ratio,
                                     fc='green', ec='green', linewidth=body_linewidth, 
                                     length_includes_head=True, # Ensure total length includes head
                                     zorder=6)
        orientation_arrows.append(arrow)


    def update_plot():
        nonlocal current_index
        
        # Ensure index is within bounds
        current_index = max(0, min(current_index, num_points - 1))
        
        current_dp = data_points[current_index]
        current_timestamp = current_dp['timestamp']
        current_lat = current_dp['lat']
        current_lon = current_dp['lon']
        
        # Select data based on use_transformed_data flag
        # For the arrow, we always use the 'current_yaw' which is derived from the chosen plotting data
        current_roll = rolls_to_plot[current_index]
        current_pitch = pitches_to_plot[current_index]
        current_yaw = yaws_to_plot[current_index]


        # Update current point marker on trajectory
        current_point_marker.set_data([current_lon], [current_lat])

        # Update time lines on time series plots
        current_time_line_roll.set_xdata([current_timestamp, current_timestamp])
        current_time_line_pitch.set_xdata([current_timestamp, current_timestamp])
        current_time_line_yaw.set_xdata([current_timestamp, current_timestamp])

        # Redraw orientation arrow on trajectory plot
        draw_orientation_on_trajectory(ax_traj, current_lat, current_lon, current_yaw)

        # Update info text
        info_text.set_text(
            f"Index: {current_index}/{num_points-1}\n"
            f"Time: {current_timestamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} UTC\n"
            f"Lat: {current_lat:.6f}, Lon: {current_lon:.6f}\n"
            f"{plot_yaw_label.replace('(Heading, deg)', '').strip()}: {current_yaw:.2f} deg\n"
            f"{plot_pitch_label.replace('(deg)', '').strip()}: {current_pitch:.2f} deg\n"
            f"{plot_roll_label.replace('(deg)', '').strip()}: {current_roll:.2f} deg"
        )
        
        fig.canvas.draw_idle() # Redraw the canvas

    def on_key_press(event):
        nonlocal current_index
        if event.key == 'right':
            current_index += 1
            update_plot()
        elif event.key == 'left':
            current_index -= 1
            update_plot()
        elif event.key == 'home':
            current_index = 0
            update_plot()
        elif event.key == 'end':
            current_index = num_points - 1
            update_plot()
        elif event.key == 'escape': # Allow closing with escape key
            plt.close(fig)

    # Connect keyboard events
    fig.canvas.mpl_connect('key_press_event', on_key_press)

    # Initial plot update
    update_plot()
    ax_traj.legend(facecolor='white', edgecolor='black') # Add legend after marker is initialized

    plt.show() # Show the interactive plot


def main():
    parser = argparse.ArgumentParser(
        description="Visualize GPS trajectory and transformed orientation from a GPX file.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--gpx_file', type=Path, required=True,
                        help="Path to the input GPX file.")
    parser.add_argument('--no-transform', action='store_true',
                        help='Do not apply the 90-degree landscape orientation transformation. '
                             'Plots original azimuth, pitch, and roll instead.')
    
    args = parser.parse_args()

    if not args.gpx_file.is_file():
        logger.error(f"Error: GPX file '{args.gpx_file}' not found or is not a file.")
        sys.exit(1)

    # Parse data
    gpx_data = parse_gpx_data(args.gpx_file)
    if not gpx_data:
        logger.error("No data parsed from GPX file. Exiting.")
        sys.exit(1)

    # Always apply transformation to get both original and transformed values in the data structure
    transformed_data = apply_landscape_transformation(gpx_data)
    if not transformed_data:
        logger.error("No data after transformation. Exiting.")
        sys.exit(1)

    # Plot the data, passing the flag to control which data is displayed
    filename_prefix = args.gpx_file.stem # Get filename without extension
    plot_orientation_and_trajectory(transformed_data, filename_prefix, use_transformed_data=not args.no_transform)

    logger.info("Script finished.")

if __name__ == '__main__':
    main()
