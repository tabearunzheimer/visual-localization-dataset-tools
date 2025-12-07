import os
import sys
import argparse
import logging
import json
import folium
import math
import matplotlib.pyplot as plt

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def find_json_files(base_folder):
    """
    Recursively finds all JSON files (.json extension) within a base folder and its subfolders.

    Args:
        base_folder (str): The root directory to start searching from.

    Returns:
        list: A list of full paths to all found JSON files.
    """
    json_files = []
    if not os.path.isdir(base_folder):
        logger.error(f"Error: Base folder '{base_folder}' not found or is not a directory.")
        return json_files

    for root, _, files in os.walk(base_folder):
        for file in files:
            if file.lower().endswith('.json'):
                json_files.append(os.path.join(root, file))
    return json_files

def process_all_metadata(json_file_paths):
    """
    Reads a list of JSON files, extracts GPS data, and returns a list of dictionaries
    where each dictionary contains the original and transformed coordinates for a single file.

    Args:
        json_file_paths (list): A list of paths to JSON metadata files.

    Returns:
        list: A list of dictionaries, where each dictionary contains 'untransformed_points',
              'transformed_points', and 'source_file' for a single JSON file.
    """
    all_data = []

    for json_data_file in json_file_paths:
        if not os.path.exists(json_data_file):
            logger.warning(f"JSON file not found: {json_data_file}. Skipping this file.")
            continue

        untransformed_points = []
        transformed_points = []

        try:
            with open(json_data_file, 'r') as f:
                metadata = json.load(f)

            for key, value in metadata.items():
                if 'gps_data' in value and 'gps_data_transformed' in value:
                    gps = value['gps_data']
                    transformed_gps = value['gps_data_transformed']

                    untransformed_points.append({
                        'lat': gps['latitude'],
                        'lon': gps['longitude'],
                        'alt': gps['altitude'],
                        'filename': key
                    })

                    transformed_points.append({
                        'x': transformed_gps['east_m'],
                        'y': transformed_gps['north_m'],
                        'z': transformed_gps['up_m'],
                        'filename': key
                    })

            if untransformed_points and transformed_points:
                # --- CHANGE 1: Use the parent folder name for the label ---
                parent_folder_name = os.path.basename(os.path.dirname(json_data_file))
                all_data.append({
                    'untransformed_points': untransformed_points,
                    'transformed_points': transformed_points,
                    'source_file': parent_folder_name
                })
                logger.info(f"Successfully processed {len(untransformed_points)} points from '{os.path.basename(json_data_file)}'.")
            else:
                logger.warning(f"No valid GPS data found in '{os.path.basename(json_data_file)}'. Skipping.")

        except json.JSONDecodeError as e:
            logger.error(f"Error decoding JSON from '{json_data_file}': {e}. Skipping.")
        except Exception as e:
            logger.error(f"An unexpected error occurred while processing '{json_data_file}': {e}. Skipping.")

    return all_data

def plot_untransformed_map(all_data, output_map_file):
    """
    Plots untransformed GPS data from multiple files on a single interactive Folium map.

    Args:
        all_data (list): A list of dictionaries, where each dict contains 'untransformed_points'.
        output_map_file (str): The full path and name of the HTML file to save the map to.
    """
    if not all_data:
        logger.warning("No GPS data found. No map will be generated.")
        return

    first_point_loc = [all_data[0]['untransformed_points'][0]['lat'], all_data[0]['untransformed_points'][0]['lon']]
    m = folium.Map(location=first_point_loc, zoom_start=15)
    
    all_points_flat = []

    for data in all_data:
        untransformed_points = data['untransformed_points']
        source_file = data['source_file']
        
        track_points = [(p['lat'], p['lon']) for p in untransformed_points]
        all_points_flat.extend(track_points)

        # Draw a line connecting all the points for each file
        folium.PolyLine(track_points, color='blue', weight=5, opacity=0.7,
                        tooltip=source_file).add_to(m)

        # Add markers for each point with its filename as a popup
        for p in untransformed_points:
            folium.CircleMarker(
                location=(p['lat'], p['lon']),
                radius=3,
                color='red',
                fill=True,
                fill_color='#ff0000',
                fill_opacity=0.7,
                popup=p['filename']
            ).add_to(m)

    if all_points_flat:
        lats = [p[0] for p in all_points_flat]
        lons = [p[1] for p in all_points_flat]
        m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])
    else:
        logger.warning("No valid GPS data was processed to display on the map.")
        return

    try:
        output_dir = os.path.dirname(output_map_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        m.save(output_map_file)
        logger.info(f"\nUntransformed map saved to: {output_map_file}")
        logger.info(f"Open this file in your web browser to view the geographic tracks.")
    except Exception as e:
        logger.error(f"Error saving map to {output_map_file}: {e}")

def create_transformed_visualization(all_data, output_file):
    """
    Generates an HTML file with a 3D visualization using three.js for the transformed data.

    Args:
        all_data (list): A list of dictionaries, each containing 'transformed_points'.
        output_file (str): The full path and name of the HTML file to save the visualization to.
    """
    if not all_data:
        logger.warning("No transformed data found. No visualization will be generated.")
        return

    json_data = json.dumps(all_data)
    
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Multiple Transformed Metadata Visualization (ENU)</title>
    <style>
        body {{ margin: 0; overflow: hidden; font-family: sans-serif; }}
        canvas {{ display: block; }}
        #info {{
            position: absolute;
            top: 10px;
            left: 10px;
            color: white;
            font-size: 14px;
            background: rgba(0, 0, 0, 0.5);
            padding: 10px;
            border-radius: 5px;
            max-width: 300px;
        }}
    </style>
</head>
<body>
    <div id="info">
        <h1>ENU 3D Visualization</h1>
        <p>Visualization of multiple metadata files in a local East-North-Up (ENU) coordinate system.</p>
        <p>Each track is represented by a different color.</p>
        <p>Drag the mouse to rotate, scroll to zoom.</p>
        <p>Tracks:</p>
        <ul id="track-list"></ul>
    </div>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three/examples/js/controls/OrbitControls.js"></script>
    <script>
        window.onload = function() {{
            const data = {json_data};
            
            // Set up scene, camera, and renderer
            const scene = new THREE.Scene();
            scene.background = new THREE.Color(0x222222);
            
            const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 100000);
            camera.position.z = 100;
            
            const renderer = new THREE.WebGLRenderer();
            renderer.setSize(window.innerWidth, window.innerHeight);
            document.body.appendChild(renderer.domElement);
            
            // Add OrbitControls for user interaction
            const controls = new THREE.OrbitControls(camera, renderer.domElement);
            controls.autoRotate = true;
            controls.autoRotateSpeed = 1.0;
            
            // Add lighting
            const ambientLight = new THREE.AmbientLight(0x404040); // soft white light
            scene.add(ambientLight);
            const directionalLight = new THREE.DirectionalLight(0xffffff, 0.5);
            directionalLight.position.set(1, 1, 1);
            scene.add(directionalLight);

            // Create a visual representation of the origin (0,0,0)
            const axesHelper = new THREE.AxesHelper(100); // Axis length
            scene.add(axesHelper);

            const trackListElement = document.getElementById('track-list');
            const colors = [
                0xff0000, 0x00ff00, 0x0000ff, 0xffff00, 0xff00ff, 0x00ffff, 0xffa500, 0x800080,
                0x808000, 0x4b0082, 0xffd700, 0xadff2f, 0x00ced1, 0xff69b4, 0xdaa520, 0x87ceeb
            ];

            // Loop through each metadata file's data and plot
            data.forEach((track, index) => {{
                const points = track.transformed_points;
                const trackColor = colors[index % colors.length];

                const listItem = document.createElement('li');
                listItem.style.color = '#' + trackColor.toString(16).padStart(6, '0');
                listItem.textContent = track.source_file;
                trackListElement.appendChild(listItem);
                
                const positions = [];
                points.forEach(p => {{
                    positions.push(p.x, p.y, p.z);
                    const pointGeometry = new THREE.SphereGeometry(2, 16, 16);
                    const pointMaterial = new THREE.MeshBasicMaterial({{ color: trackColor }});
                    const sphere = new THREE.Mesh(pointGeometry, pointMaterial);
                    sphere.position.set(p.x, p.y, p.z);
                    scene.add(sphere);
                }});
                
                // Create a line connecting the points
                const lineGeometry = new THREE.BufferGeometry();
                lineGeometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
                const lineMaterial = new THREE.LineBasicMaterial({{ color: trackColor }});
                const line = new THREE.Line(lineGeometry, lineMaterial);
                scene.add(line);
            }});

            const bbox = new THREE.Box3().setFromObject(scene);
            const center = bbox.getCenter(new THREE.Vector3());
            
            const maxDimension = Math.max(bbox.max.x - bbox.min.x, bbox.max.y - bbox.min.y, bbox.max.z - bbox.min.z);
            const fitFactor = 1.2;
            const distance = maxDimension * fitFactor / (2 * Math.tan(camera.fov * Math.PI / 360));
            
            camera.position.set(center.x + distance, center.y + distance, center.z + distance);
            camera.lookAt(center);

            // Animation loop
            function animate() {{
                requestAnimationFrame(animate);
                controls.update();
                renderer.render(scene, camera);
            }}
            
            // Handle window resize
            window.addEventListener('resize', () => {{
                camera.aspect = window.innerWidth / window.innerHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(window.innerWidth, window.innerHeight);
            }});
            
            animate();
        }};
    </script>
</body>
</html>
    """
    
    try:
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        with open(output_file, 'w') as f:
            f.write(html_content)
        logger.info(f"Transformed 3D visualization saved to: {output_file}")
        logger.info(f"Open this file in your web browser to view the 3D tracks.")
    except Exception as e:
        logger.error(f"Error saving visualization to {output_file}: {e}")

def create_transformed_2d_plot(all_data, output_file):
    """
    Generates a 2D plot of the transformed data using matplotlib.
    Args:
        all_data (list): A list of dictionaries, each containing 'transformed_points'.
        output_file (str): The full path and name of the image file to save the plot to.
    """
    if not all_data:
        logger.warning("No transformed data found. No plot will be generated.")
        return

    # --- CHANGE 2: Increase the figure size for a larger graphic ---
    plt.figure(figsize=(12, 10))
    # Using a cyclical color map to ensure we have enough colors
    colors = plt.cm.get_cmap('hsv', len(all_data))

    for i, track in enumerate(all_data):
        x_points = [p['x'] for p in track['transformed_points']]
        y_points = [p['y'] for p in track['transformed_points']]

        # --- CHANGE 3: Reduce the line width and marker size ---
        plt.plot(x_points, y_points, marker='o', linestyle='-', label=track['source_file'], color=colors(i), linewidth=0.5, markersize=2)

    plt.title('Transformed Data Visualization (ENU - Top-down View)')
    plt.xlabel('East (meters)')
    plt.ylabel('North (meters)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()

    try:
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        plt.savefig(output_file)
        logger.info(f"Transformed 2D plot saved to: {output_file}")
    except Exception as e:
        logger.error(f"Error saving plot to {output_file}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate an interactive HTML map and a 3D visualization from metadata.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '-b', '--base-folder', type=str, required=True,
        help="Path to the base folder containing JSON files."
    )
    
    args = parser.parse_args()

    base_folder = args.base_folder
    
    # Construct output filenames
    folder_name = os.path.basename(os.path.normpath(base_folder))
    untransformed_map_filename = os.path.join(base_folder, f"{folder_name}_untransformed_map.html")
    transformed_viz_filename = os.path.join(base_folder, f"{folder_name}_transformed_visualization.html")   
    transformed_plot_filename = os.path.join(base_folder, f"{folder_name}_transformed_plot.png")


    logger.info(f"Searching for JSON files in: '{base_folder}'")
    json_files_found = find_json_files(base_folder)

    if not json_files_found:
        logger.warning(f"No JSON files found in '{base_folder}' or its subfolders.")
        sys.exit(0)
    
    # Process all metadata and get both original and transformed points
    all_metadata_data = process_all_metadata(json_files_found)

    if not all_metadata_data:
        logger.warning("No valid metadata with GPS data found. Exiting.")
        sys.exit(0)
    
    # Create and save the untransformed map
    #plot_untransformed_map(all_metadata_data, untransformed_map_filename)
    
    # Create and save the transformed 3D visualization
    #create_transformed_visualization(all_metadata_data, transformed_viz_filename)
    create_transformed_2d_plot(all_metadata_data, transformed_plot_filename)