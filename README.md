# 6-DOF Visual Localization: Data Acquisition & Processing Toolkit

This repository contains the complete software pipeline used to acquire, process, optimize, and evaluate the Fulda University of Applied Sciences Campus Dataset. It includes instructions for hardware setup, app configuration, and the Python scripts used to generate the results presented in the thesis.



## 📂 Repository Structure

The source code is organized into four main modules located in `src/`:

* **`src/data-acquisition/`**: Tools for recording raw GNSS streams from GNSS Master App.
* **`src/data-processing/`**: The main pipeline for synchronizing video/GPX data, coordinate transformation (ENU), and GDPR anonymization.
* **`src/dataset-optimization/`**: Scripts for trajectory-aware filtering and advanced downsampling experiments.
* **`src/analysis/`**: Evaluation scripts for generating ground truth statistics (CEP/HPE), coverage maps, and converting data for metric evaluation.



## 📱 Hardware & App Setup

To replicate the data collection methodology, the following setup is required.

### Hardware Requirements
* **Android Smartphone:** Equipped with a back-facing camera and USB-C.
* **RTK-capable GNSS Receiver:** U-Blox ZED-F9P (or similar) for centimeter-level accuracy.
* **USB OTG Adapter & Cables:** To connect the receiver to the phone.
* **NTRIP Caster Data:** Credentials for RTK correction data (e.g., SAPOS).

### App Installation & Configuration
1.  **Connect Hardware:** Connect the ZED-F9P to your smartphone via USB OTG.
2.  **Install Apps:**
    * **GNSS Master:** Manages the receiver and NTRIP connection and can be found [here](https://play.google.com/store/apps/details?id=com.gnssmaster&hl=de&pli=1).
    * **GPS Video Logger:** modified version used for synchronized Video+GPX recording can be found [here](https://github.com/tabearunzheimer/gps-video-logger-modified).
3.  **Configure GNSS Master:**
    * **Receiver:** Set to "USB Serial".
    * **Correction Input:** Enter your NTRIP credentials and connect.
    * **Mock Location:** Enable "Developer Options" on Android and set GNSS Master as the "Mock Location App".
4.  **For Accuracy Validation (Static Logs):**
    * In GNSS Master, set **Receiver Data Output** to **TCP Server** (Port 2000).
    * Use `src/data-acquisition/tcp-gnss-logger.py` on a laptop connected to the same network to record the raw NMEA stream.



## 🚀 Usage: The Software Pipeline

It is recommended to use a Python virtual environment.

```bash
python -m venv venv
source venv/bin/activate  # or .\venv\Scripts\activate on Windows
pip install numpy pandas scipy matplotlib opencv-python folium pyproj ultralytics retinaface
````

### 1\. Data Processing (`src/data-processing`)

**`process-and-combine.py` (Master Pipeline)** This script performs the core data preparation described in **Thesis Section 3.1.1**. It synchronizes video frames with GPX timestamps, performs linear/SLERP interpolation for missing data, and extracts the frames.

```bash
python src/data-processing/process-and-combine.py \
  --base-input-folder ./raw_data \
  --output-folder ./processed_data \
  --interpolate-data \
  --transform-orientation
```

**`anonymize-humans.py` (GDPR Compliance)** Detects and blurs faces (RetinaFace) and persons (YOLOv11) to ensure data privacy.

```bash
python src/data-processing/anonymize-humans.py \
  --base-folder ./processed_data \
  --output-base-folder ./anonymized_data \
  --target person --method blur
```

**`transform-to-enu.py`** Converts WGS84 Geodetic coordinates (Lat/Lon) to the Local East-North-Up (ENU) Cartesian system.

```bash
# Reference Lat/Lon/Alt should be the dataset centroid (calculated via average-lat-lon.py)
python src/data-processing/transform-to-enu.py \
  --base_folder ./anonymized_data \
  --ref_lat 50.565 --ref_lon 9.687 --ref_alt 305.8
```

### 2\. Dataset Optimization (`src/dataset-optimization`)

**`filter_by_dist_rot.py` (Trajectory-Aware Filtering)** Implements the optimization strategy selected for the final thesis results (Section 3.1.1). It filters frames based on Euclidean distance and angular rotation thresholds to reduce redundancy.

```bash
python src/dataset-optimization/filter_by_dist_rot.py \
  ./processed_data ./optimized_dataset \
  --distance 2.0 --rotation 3.0
```

**`advanced-clustering/`** Contains the experimental code for K-Means and K-Center Greedy sampling strategies discussed in **Appendix A**.

### 3\. Analysis & Evaluation (`src/analysis`)

**`rtk-accuracy-evaluation.py` (Ground Truth Validation)** Generates **Table 3.1** and **Figure 3.4**. It parses raw NMEA logs to calculate Horizontal Position Error (HPE), Circular Error Probable (CEP), and fix quality distribution.

```bash
python src/analysis/rtk-accuracy-evaluation.py -i ./raw_gnss_logs/ -o ./analysis_output/
```

**`gpx-analyzer.py` (Dataset Statistics)** Calculates the **cumulative path length** (using the Haversine formula) and checks for temporal gaps.

```bash
python src/analysis/gpx-analyzer.py --input-folder ./raw_data/
```

**`kitty-evo-creator.py` (Metric Generation)** Converts the custom `metadata.json` format into standard KITTI `poses.txt` files. This is required to use the **evo** package for calculating Mean Position Error (MPE) and Mean Orientation Error (MOE) as presented in **Chapter 4**.

```bash
python src/analysis/kitty-evo-creator.py --base-folder ./optimized_dataset
```


## 📄 License

This code is submitted in partial fulfillment of the requirements for the Master's Thesis at Fulda University of Applied Sciences, Germany, and Linnaeus University (LNU), Sweden.
External libraries (YOLO, RetinaFace) are subject to their respective AGPL/GPL licenses.
