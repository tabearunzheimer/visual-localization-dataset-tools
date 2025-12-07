import argparse
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pyproj import Transformer
from pathlib import Path
from itertools import chain
from datetime import timedelta


def nmea_to_decimal(coord, direction):
    if not coord or not direction:
        return None
    deg_len = 2 if direction in ['N', 'S'] else 3
    degrees = float(coord[:deg_len])
    minutes = float(coord[deg_len:])
    decimal = degrees + minutes / 60
    return -decimal if direction in ['S', 'W'] else decimal


def parse_gga_lines(lines):
    gga_data = []
    for line in lines:
        parts = line.strip().split(',')
        if len(parts) < 15:
            continue
        time = parts[1]
        lat = nmea_to_decimal(parts[2], parts[3])
        lon = nmea_to_decimal(parts[4], parts[5])
        try:
            fix_quality = int(parts[6])
        except:
            fix_quality = None
        try:
            num_sats = int(parts[7])
        except:
            num_sats = None
        try:
            hdop = float(parts[8])
        except:
            hdop = None
        try:
            alt = float(parts[9])
        except:
            alt = None

        gga_data.append((time, lat, lon, alt, fix_quality, num_sats, hdop))

    return pd.DataFrame(gga_data, columns=['time', 'lat', 'lon', 'alt', 'fix_quality', 'num_sats', 'hdop'])


def process_file(filepath):
    with open(filepath, 'r', errors='ignore') as f:
        lines = f.readlines()
    gga_lines = [line for line in lines if line.startswith('$GNGGA')]
    df = parse_gga_lines(gga_lines)
    df.dropna(subset=['lat', 'lon', 'alt'], inplace=True)
    return df if not df.empty else None


def evaluate_and_plot(df, output_dir, time_offset_hours=0):
    if df.empty:
        return None, None

    transformer = Transformer.from_crs("epsg:4326", "epsg:3857", always_xy=True)
    df['x'], df['y'] = transformer.transform(df['lon'].values, df['lat'].values)
    df['x_rel'] = df['x'] - df['x'].mean()
    df['y_rel'] = df['y'] - df['y'].mean()
    df['z_rel'] = df['alt'] - df['alt'].mean()
    df['hpe'] = np.sqrt(df['x_rel']**2 + df['y_rel']**2)
    df['3d_error'] = np.sqrt(df['hpe']**2 + df['z_rel']**2)
    
    df['time_dt'] = pd.to_datetime(df['time'], format='%H%M%S.%f', errors='coerce')
    df.dropna(subset=['time_dt'], inplace=True)
    
    if time_offset_hours != 0:
        df['time_dt'] = df['time_dt'] + timedelta(hours=time_offset_hours)
    
    fix_quality_map = {
        0: ('Invalid', 'black'),
        1: ('SPS', '#E41A1C'),
        2: ('DGPS', '#FF7F00'),
        4: ('RTK Fixed', '#4DAF4A'),
        5: ('RTK Float', '#377EB8'),
    }

    stats = {
        'mean_hpe': df['hpe'].mean(),
        'std_hpe': df['hpe'].std(),
        'rmse_hpe': np.sqrt((df['hpe']**2).mean()),
        'mean_3d': df['3d_error'].mean(),
        'std_3d': df['3d_error'].std(),
        'rmse_3d': np.sqrt((df['3d_error']**2).mean()),
        'cep50': df['hpe'].quantile(0.50),
        'cep95': df['hpe'].quantile(0.95),
        'fix_counts': df['fix_quality'].value_counts().to_dict()
    }

    # --- Standard Plots (unchanged) ---
    plt.figure(figsize=(10, 6))
    plt.hist(df['hpe'], bins=50, alpha=0.7, label='Horizontal Position Error (HPE)')
    plt.axvline(stats['mean_hpe'], color='r', linestyle='--', label=f"Mean HPE: {stats['mean_hpe']:.3f} m")
    plt.xlabel('HPE (m)'), plt.ylabel('Frequency'), plt.title('Horizontal Position Error Distribution')
    plt.legend(), plt.grid(True), plt.tight_layout()
    hpe_plot_path = os.path.join(output_dir, 'hpe_distribution.png')
    plt.savefig(hpe_plot_path)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.hist(df['z_rel'], bins=50, alpha=0.7, color='orange', label='Altitude Error')
    plt.axvline(df['z_rel'].mean(), color='r', linestyle='--', label=f"Mean Altitude Error: {df['z_rel'].mean():.3f} m")
    plt.xlabel('Altitude Error (m)'), plt.ylabel('Frequency'), plt.title('Altitude (Vertical) Error Distribution')
    plt.legend(), plt.grid(True), plt.tight_layout()
    alt_plot_path = os.path.join(output_dir, 'altitude_error.png')
    plt.savefig(alt_plot_path)
    plt.close()

    plt.figure(figsize=(8, 8))
    plt.scatter(df['x_rel'], df['y_rel'], s=1, alpha=0.5)
    circle_50 = plt.Circle((0, 0), stats['cep50'], color='green', fill=False, linestyle='--', label=f"CEP50: {stats['cep50']:.2f} m")
    circle_95 = plt.Circle((0, 0), stats['cep95'], color='red', fill=False, linestyle='--', label=f"CEP95: {stats['cep95']:.2f} m")
    plt.gca().add_patch(circle_50), plt.gca().add_patch(circle_95)
    plt.axhline(0, color='gray', linewidth=0.5), plt.axvline(0, color='gray', linewidth=0.5)
    plt.title('CEP Plot (2D error circles)'), plt.xlabel('Relative X (m)'), plt.ylabel('Relative Y (m)')
    plt.legend(), plt.grid(True), plt.tight_layout()
    cep_plot_path = os.path.join(output_dir, 'cep_plot.png')
    plt.savefig(cep_plot_path)
    plt.close()

    plt.figure(figsize=(11, 8))
    for quality, group in df.groupby('fix_quality'):
        label, color = fix_quality_map.get(quality, (f'Unknown ({quality})', 'grey'))
        plt.scatter(group['lon'], group['lat'], color=color, s=10, alpha=0.7, label=label)
    plt.xlabel('Longitude'), plt.ylabel('Latitude'), plt.title('Raw Latitude and Longitude by GPS Fix Quality')
    plt.grid(True), plt.legend(title='GPS Fix Quality', markerscale=2), plt.tight_layout()
    lat_lon_plot_path = os.path.join(output_dir, 'lat_lon_quality_plot.png')
    plt.savefig(lat_lon_plot_path)
    plt.close()

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor('white'), ax.set_facecolor('white')

    for quality, group in df.groupby('fix_quality'):
        label_text, color = fix_quality_map.get(quality, (f'Unknown ({quality})', 'grey'))
        
        min_hpe = group['hpe'].min()
        max_hpe = group['hpe'].max()
        
        legend_label = f"{label_text} (min: {min_hpe:.3f}m, max: {max_hpe:.3f}m)"
        
        ax.scatter(group['time_dt'], group['hpe'], color=color, s=10, alpha=0.7, label=legend_label, edgecolors='none')

    ax.set_xlabel('Time', color='black')
    ax.set_ylabel('Horizontal Position Error (m)', color='black')
    ax.set_title('Horizontal Accuracy Over Time by GPS Fix Quality', color='black')
    ax.grid(False)
    
    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator), ax.xaxis.set_major_formatter(formatter)

    ax.tick_params(axis='x', colors='black'), ax.tick_params(axis='y', colors='black')
    for spine in ax.spines.values():
        spine.set_edgecolor('black')

    ax.legend(title='GPS Fix (HPE Stats)', markerscale=2, fontsize='small')
    fig.tight_layout()
    hpe_time_plot_path = os.path.join(output_dir, 'hpe_over_time_by_quality.png')
    plt.savefig(hpe_time_plot_path)
    plt.close()
    
    df[['time', 'lat', 'lon', 'alt', 'x_rel', 'y_rel', 'z_rel', 'hpe', '3d_error']].to_csv(os.path.join(output_dir, 'evaluated_data.csv'), index=False)

    with open(os.path.join(output_dir, 'evaluation_table.tex'), 'w') as f:
        f.write("\\begin{tabular}{lr}\n")
        f.write("\\toprule\n"), f.write("Metric & Value \\\\ \n"), f.write("\\midrule\n")
        for k, v in stats.items():
            if isinstance(v, dict):
                for subk, subv in v.items():
                    label, _ = fix_quality_map.get(subk, (f'Unknown ({subk})', ''))
                    f.write(f"Fix Quality {label} Count & {subv} \\\\ \n")
            else:
                f.write(f"{k.replace('_', ' ').title()} & {v:.3f} \\\\ \n")
        f.write("\\bottomrule\n"), f.write("\\end{tabular}\n")

    return stats, [hpe_plot_path, alt_plot_path, cep_plot_path, hpe_time_plot_path, lat_lon_plot_path]


def main():
    parser = argparse.ArgumentParser(description="Evaluate RTK accuracy from NMEA files.")
    parser.add_argument('-i', '--input', required=True, help='Input file or folder')
    parser.add_argument('-o', '--output', required=True, help='Output folder for results')
    parser.add_argument('--time-offset', type=float, default=0.0, help='Hour offset to add to time data (e.g., 2 for UTC+2)')
    parser.add_argument('--no-separate-files', action='store_false', dest='separate_files', default=True,
                        help='Process all files in the input folder (and subfolders) as a single dataset. '
                             'By default, files are processed separately, retaining folder structure.')
    args = parser.parse_args()

    input_path = Path(args.input)
    base_output_path = Path(args.output)
    base_output_path.mkdir(parents=True, exist_ok=True)

    if input_path.is_file():
        df = process_file(input_path)
        if df is not None and not df.empty:
            output_dir = base_output_path / input_path.stem
            output_dir.mkdir(parents=True, exist_ok=True)
            stats, plot_paths = evaluate_and_plot(df, output_dir, args.time_offset)
            with open(output_dir / "evaluation_report.txt", 'w') as f:
                f.write("RTK Accuracy Evaluation:\n\n")
                if stats:
                    for k, v in stats.items():
                        if k == 'fix_counts':
                            f.write("Fix Quality Counts:\n")
                            fix_quality_map_report = {0: 'Invalid', 1: 'SPS', 2: 'DGPS', 4: 'RTK Fixed', 5: 'RTK Float'}
                            for quality, count in v.items():
                                label = fix_quality_map_report.get(quality, f'Unknown ({quality})')
                                f.write(f"  - {label}: {count}\n")
                        else:
                            f.write(f"{k}: {v}\n")
                    f.write("\nPlots saved to:\n")
                    for path in plot_paths:
                        f.write(f"- {path}\n")
                else:
                    f.write("No valid GGA data found for plotting.\n")
        else:
            with open(base_output_path / f"{input_path.stem}_report.txt", 'w') as f:
                f.write(f"No valid GGA data found in {input_path.name}.\n")
    else: # input_path is a directory
        file_patterns = chain(
            input_path.rglob("*.txt"), input_path.rglob("*.nmea"),
            input_path.rglob("*.log"), input_path.rglob("*.bin"),
        )
        all_files = [file for file in file_patterns]

        if args.separate_files:
            for file_path in all_files:
                relative_path = file_path.relative_to(input_path)
                output_dir = base_output_path / relative_path.parent / file_path.stem
                output_dir.mkdir(parents=True, exist_ok=True)
                
                df = process_file(file_path)
                if df is not None and not df.empty:
                    stats, plot_paths = evaluate_and_plot(df, output_dir, args.time_offset)
                    with open(output_dir / "evaluation_report.txt", 'w') as f:
                        f.write(f"RTK Accuracy Evaluation for {file_path.name}:\n\n")
                        if stats:
                            for k, v in stats.items():
                                if isinstance(v, dict):
                                    f.write("Fix Quality Counts:\n")
                                    fix_quality_map_report = {0: 'Invalid', 1: 'SPS', 2: 'DGPS', 4: 'RTK Fixed', 5: 'RTK Float'}
                                    for quality, count in v.items():
                                        label = fix_quality_map_report.get(quality, f'Unknown ({quality})')
                                        f.write(f"  - {label}: {count}\n")
                                else:
                                    f.write(f"{k}: {v}\n")
                            f.write("\nPlots saved to:\n")
                            for path in plot_paths:
                                f.write(f"- {path}\n")
                        else:
                            f.write("No valid GGA data found for plotting.\n")
                else:
                    with open(output_dir / "evaluation_report.txt", 'w') as f:
                        f.write(f"No valid GGA data found in {file_path.name}.\n")
        else: # Process all files concatenated
            dfs = [process_file(file) for file in all_files if process_file(file) is not None]
            df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

            if df.empty:
                with open(base_output_path / "evaluation_report_combined.txt", 'w') as f:
                    f.write("No valid GGA data found across all files.\n")
                return

            stats, plot_paths = evaluate_and_plot(df, base_output_path, args.time_offset)
            with open(base_output_path / "evaluation_report_combined.txt", 'w') as f:
                f.write("RTK Accuracy Evaluation (Combined Data):\n\n")
                if stats:
                    for k, v in stats.items():
                        if k == 'fix_counts':
                            f.write("Fix Quality Counts:\n")
                            fix_quality_map_report = {0: 'Invalid', 1: 'SPS', 2: 'DGPS', 4: 'RTK Fixed', 5: 'RTK Float'}
                            for quality, count in v.items():
                                label = fix_quality_map_report.get(quality, f'Unknown ({quality})')
                                f.write(f"  - {label}: {count}\n")
                        else:
                            f.write(f"{k}: {v}\n")
                    f.write("\nPlots saved to:\n")
                    for path in plot_paths:
                        f.write(f"- {path}\n")
                else:
                    f.write("No valid GGA data found for plotting in combined data.\n")


if __name__ == '__main__':
    main()