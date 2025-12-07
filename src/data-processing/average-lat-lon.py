import os
import xml.etree.ElementTree as ET

def calculate_average_lat_lon(base_folder):
    """
    Calculates the average latitude and longitude from all GPX files
    within a specified base folder and its subfolders.

    Args:
        base_folder (str): The path to the base directory containing
                           your area subfolders and GPX files.

    Returns:
        tuple: A tuple containing (average_latitude, average_longitude)
               If no coordinates are found, returns (None, None).
    """
    all_latitudes = []
    all_longitudes = []
    gpx_files_found = 0

    print(f"Searching for GPX files in: {base_folder}\n")

    # Walk through the base folder and its subdirectories
    for root, _, files in os.walk(base_folder):
        for file in files:
            if file.lower().endswith('.gpx'):
                gpx_filepath = os.path.join(root, file)
                gpx_files_found += 1
                print(f"Processing: {gpx_filepath}")

                try:
                    tree = ET.parse(gpx_filepath)
                    root_element = tree.getroot()

                    # GPX namespaces can be tricky. We'll try to find trkpt tags
                    # regardless of namespace, or explicitly define it if needed.
                    # Common GPX namespace: '{[http://www.topografix.com/GPX/1/0](http://www.topografix.com/GPX/1/0)}' or '{[http://www.topografix.com/GPX/1/1](http://www.topografix.com/GPX/1/1)}'
                    # We'll use a wildcard search for simplicity with common GPX files.
                    for trkpt in root_element.findall('.//{*}trkpt'):
                        lat = trkpt.get('lat')
                        lon = trkpt.get('lon')

                        if lat is not None and lon is not None:
                            try:
                                all_latitudes.append(float(lat))
                                all_longitudes.append(float(lon))
                            except ValueError:
                                print(f"  Warning: Could not convert lat/lon to float in {file} for trkpt: lat='{lat}', lon='{lon}'")
                        else:
                            print(f"  Warning: Missing lat or lon attribute in {file} for a trkpt.")

                except ET.ParseError as e:
                    print(f"  Error parsing GPX file {file}: {e}")
                except Exception as e:
                    print(f"  An unexpected error occurred while processing {file}: {e}")

    if not all_latitudes:
        print("\nNo valid latitude/longitude coordinates found in any GPX files.")
        return None, None

    avg_latitude = sum(all_latitudes) / len(all_latitudes)
    avg_longitude = sum(all_longitudes) / len(all_longitudes)

    print(f"\n--- Summary ---")
    print(f"Total GPX files processed: {gpx_files_found}")
    print(f"Total track points found: {len(all_latitudes)}")
    print(f"Average Latitude: {avg_latitude}")
    print(f"Average Longitude: {avg_longitude}")

    return avg_latitude, avg_longitude

if __name__ == "__main__":
    # IMPORTANT: Replace 'path/to/your/base_folder' with the actual path
    # where your 'area1', 'area2', etc. folders are located.
    # For example: base_directory = '/home/user/my_campus_data'
    # Or, if this script is in the same directory as 'base_folder', you can use '.'
    base_directory = './data/sorted/paths/post-processing-humans/' # Assuming the script is run from the parent directory of area1, area2 etc.
    # base_directory = '/path/to/your/actual/base_folder' # Uncomment and modify if needed

    avg_lat, avg_lon = calculate_average_lat_lon(base_directory)

    if avg_lat is not None:
        print(f"\nYour calculated campus center is approximately:")
        print(f"Latitude: {avg_lat}")
        print(f"Longitude: {avg_lon}")
        print("\nThis point can serve as your (0,0,0) origin for local Cartesian conversions.")
    else:
        print("\nCould not determine an average latitude and longitude.")

