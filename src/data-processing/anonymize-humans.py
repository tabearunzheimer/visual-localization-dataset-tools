import cv2
import numpy as np
import os
import sys
import argparse
import logging
from pathlib import Path

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import RetinaFace
try:
    from retinaface import RetinaFace
    RETINAFACE_AVAILABLE = True
    logger.info("RetinaFace library imported successfully.")
except ImportError:
    logger.error("Error: RetinaFace library not found. Please install it using 'pip install retinaface'.")
    RETINAFACE_AVAILABLE = False
    # Do not exit here; allow script to run for 'person' anonymization if RetinaFace is not the target.

# Import YOLO (for person detection)
try:
    from ultralytics import YOLO
    logger.info("Ultralytics YOLO library imported successfully.")
except ImportError:
    logger.error("Error: ultralytics library not found. Please install it using 'pip install ultralytics'.")
    sys.exit(1) # Exit if YOLO is not available as it's required for person detection.

# --- LICENSE AND ATTRIBUTION ---
# YOLOv11 models: Ultralytics AGPLv3 License (https://ultralytics.com/license)
# RetinaFace: GNU General Public License v3.0 (GPLv3) (https://github.com/alitourani/yolo-license-plate-detection/blob/master/LICENSE)
# -------------------------------

# --- Anonymization Functions ---
def anonymize_region_pixelate(image, blocks=15):
    """
    Anonymizes a region by pixelating it.
    Args:
        image (numpy.array): The region (ROI) to pixelate.
        blocks (int): The number of blocks to divide the region into for pixelation.
    Returns:
        numpy.array: The pixelated region.
    """
    (h, w) = image.shape[:2]
    if h == 0 or w == 0: return image
    xSteps = np.linspace(0, w, blocks + 1, dtype="int")
    ySteps = np.linspace(0, h, blocks + 1, dtype="int")

    for i in range(1, len(ySteps)):
        for j in range(1, len(xSteps)):
            startX, startY = xSteps[j - 1], ySteps[i - 1]
            endX, endY = xSteps[j], ySteps[i]
            roi = image[startY:endY, startX:endX]
            if roi.size > 0:
                (B, G, R) = [int(x) for x in cv2.mean(roi)[:3]]
                cv2.rectangle(image, (startX, startY), (endX, endY), (B, G, R), -1)
    return image

def anonymize_region_blur(image, kernel_size=(99, 99)):
    """
    Anonymizes a region by applying a Gaussian blur.
    Args:
        image (numpy.array): The region (ROI) to blur.
        kernel_size (tuple): The size of the Gaussian kernel. Must be odd and positive.
    Returns:
        numpy.array: The blurred region.
    """
    if image.shape[0] == 0 or image.shape[1] == 0: return image
    return cv2.GaussianBlur(image, kernel_size, 0)

def anonymize_region_black_box(image):
    """
    Anonymizes a region by filling it with a black color.
    Args:
        image (numpy.array): The region (ROI) to black out.
    Returns:
        numpy.array: The blacked out region.
    """
    black_image = np.zeros_like(image)
    return black_image

def process_single_video_for_anonymization(input_video_path, output_video_path, yolo_person_model, face_detector,
                                            target_anonymization, anonymization_method, confidence_threshold):
    """
    Processes a single video to detect and anonymize specified targets (faces or full persons).

    Args:
        input_video_path (Path): Path object to the input MP4 video file.
        output_video_path (Path): Path object to save the anonymized MP4 video file.
        yolo_person_model (ultralytics.YOLO): Pre-loaded YOLOv11 model for person detection.
        face_detector (RetinaFace module): RetinaFace module for face detection.
        target_anonymization (str): 'face' or 'person'.
        anonymization_method (str): "blur", "pixelate", or "black_box".
        confidence_threshold (float): Minimum confidence to consider a detection valid.
    """
    logger.info(f"Processing video: {input_video_path}")

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        logger.error(f"Could not open video file {input_video_path}. Skipping.")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for MP4
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (frame_width, frame_height))

    if not out.isOpened():
        logger.error(f"Could not create video writer for {output_video_path}. Check permissions. Skipping.")
        cap.release()
        return

    frame_count = 0
    total_anonymized_objects = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 100 == 0: # Log progress less frequently for CLI
            logger.info(f"  Processed {frame_count} frames for {input_video_path.name}...")

        boxes_to_anonymize = []

        if target_anonymization == 'face':
            if not RETINAFACE_AVAILABLE or face_detector is None:
                logger.error("RetinaFace is not available or not loaded. Cannot anonymize faces.")
                break # Exit current video processing if face detector isn't ready.
            
            try:
                faces = face_detector.detect_faces(frame)
                if isinstance(faces, dict):
                    for face_id, face_data in faces.items():
                        if isinstance(face_data, dict) and 'score' in face_data and face_data['score'] >= confidence_threshold:
                            box = face_data['facial_area']
                            boxes_to_anonymize.append(box)
            except Exception as e:
                logger.warning(f"Error during RetinaFace detection on frame {frame_count}: {e}")

        elif target_anonymization == 'person':
            results_yolo_person = yolo_person_model.predict(source=frame, imgsz=640, conf=confidence_threshold, verbose=False)
            for r in results_yolo_person:
                if hasattr(r, 'names') and 'person' in r.names.values():
                    person_class_id = list(r.names.keys())[list(r.names.values()).index('person')]
                    for box in r.boxes:
                        if int(box.cls[0]) == person_class_id and float(box.conf[0]) >= confidence_threshold:
                            boxes_to_anonymize.append(box.xyxy[0])
        
        total_anonymized_objects += len(boxes_to_anonymize)

        # Apply anonymization to all collected boxes
        for box_coords in boxes_to_anonymize:
            x1, y1, x2, y2 = map(int, box_coords)
            
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame_width, x2)
            y2 = min(frame_height, y2)
            
            w_actual = x2 - x1
            h_actual = y2 - y1

            if w_actual > 0 and h_actual > 0:
                roi = frame[y1:y2, x1:x2].copy()
                
                if anonymization_method == "pixelate":
                    anonymized_roi = anonymize_region_pixelate(roi, blocks=15)
                elif anonymization_method == "blur":
                    anonymized_roi = anonymize_region_blur(roi, kernel_size=(99, 99))
                elif anonymization_method == "black_box":
                    anonymized_roi = anonymize_region_black_box(roi)
                else:
                    logger.warning(f"Unknown anonymization method '{anonymization_method}'. Skipping ROI.")
                    anonymized_roi = roi 

                frame[y1:y2, x1:x2] = anonymized_roi
                    
        out.write(frame)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    logger.info(f"Finished {input_video_path.name}. Total frames: {frame_count}, Total objects anonymized: {total_anonymized_objects}")

def find_mp4_files(base_folder):
    """Recursively finds all MP4 files within a base folder."""
    mp4_files = []
    for root, _, files in os.walk(base_folder):
        for file in files:
            if file.lower().endswith('.mp4'):
                mp4_files.append(Path(root) / file)
    return mp4_files

def main():
    parser = argparse.ArgumentParser(
        description="Anonymize faces or full persons in video(s) using RetinaFace and YOLOv11.",
        formatter_class=argparse.RawTextHelpFormatter
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '-i', '--input', type=Path,
        help="Path to a single input MP4 video file."
    )
    input_group.add_argument(
        '-b', '--base-folder', type=Path,
        help="Path to a base folder. All MP4 files in this folder and its subfolders will be processed."
    )

    output_group = parser.add_mutually_exclusive_group(required=True)
    output_group.add_argument(
        '-o', '--output', type=Path,
        help="Path for the single output MP4 video file (required with -i)."
    )
    output_group.add_argument(
        '-O', '--output-base-folder', type=Path,
        help="Base folder for output videos. Maintains input folder structure (required with -b)."
    )

    parser.add_argument(
        '--target', type=str, choices=['face', 'person'], required=True,
        help="Specify what to anonymize: 'face' (uses RetinaFace) or 'person' (uses YOLOv11)."
    )
    parser.add_argument(
        '-m', '--method', type=str, choices=['blur', 'pixelate', 'black_box'], default='blur',
        help="Anonymization method to apply. Choices: blur, pixelate, black_box (default: blur)."
    )
    parser.add_argument(
        '-c', '--confidence', type=float, default=0.6,
        help="Minimum confidence threshold for detection (default: 0.6)."
    )
    parser.add_argument(
        '--yolo-person-model', type=Path,
        help="Path to the YOLOv11 model weights (.pt file) for person detection. Required if --target is 'person'."
    )

    args = parser.parse_args()

    # Validate input/output combinations
    if args.input and not args.output:
        parser.error("Argument -o/--output is required when -i/--input is used.")
    if args.base_folder and not args.output_base_folder:
        parser.error("Argument -O/--output-base-folder is required when -b/--base-folder is used.")
    
    # Validate YOLO person model path if target is 'person'
    if args.target == 'person':
        if not args.yolo_person_model:
            parser.error("--yolo-person-model is required when --target is 'person'.")
        if not args.yolo_person_model.is_file():
            logger.critical(f"YOLO person model file '{args.yolo_person_model}' not found.")
            sys.exit(1)
    
    # Check if RetinaFace is available if target is 'face'
    if args.target == 'face' and not RETINAFACE_AVAILABLE:
        logger.critical("Cannot anonymize faces: RetinaFace library is not available. Please install it.")
        sys.exit(1)

    # Load YOLOv11 person model once if needed
    yolo_person_model_instance = None
    if args.target == 'person':
        logger.info("Loading YOLOv11 person detection model...")
        try:
            yolo_person_model_instance = YOLO(str(args.yolo_person_model))
            logger.info(f"YOLOv11 Person model loaded from: {args.yolo_person_model}")
            logger.info(f"YOLO Person model will run on: {'GPU' if next(yolo_person_model_instance.parameters()).is_cuda else 'CPU'}")
        except Exception as e:
            logger.critical(f"Failed to load YOLOv11 person model: {e}")
            sys.exit(1)
    
    # RetinaFace doesn't need to be loaded explicitly here as it's called as a static method
    face_detector_instance = RetinaFace if RETINAFACE_AVAILABLE else None

    video_files_to_process = []
    if args.input:
        video_files_to_process.append((args.input, args.output))
    elif args.base_folder:
        if not args.base_folder.is_dir():
            logger.error(f"Input base folder '{args.base_folder}' does not exist or is not a directory.")
            sys.exit(1)
        
        input_mp4s = find_mp4_files(args.base_folder)
        if not input_mp4s:
            logger.warning(f"No MP4 files found in '{args.base_folder}' or its subfolders. Exiting.")
            sys.exit(0)

        logger.info(f"Found {len(input_mp4s)} MP4 files in '{args.base_folder}'.")
        
        for input_path in input_mp4s:
            relative_path = input_path.relative_to(args.base_folder)
            output_path = args.output_base_folder / relative_path
            video_files_to_process.append((input_path, output_path))
    
    if not video_files_to_process:
        logger.error("No input videos to process based on provided arguments. Exiting.")
        sys.exit(1)

    logger.info(f"Starting anonymization process for {len(video_files_to_process)} video(s)...")

    for input_file, output_file in video_files_to_process:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        if not input_file.is_file():
            logger.warning(f"Input video file '{input_file}' does not exist. Skipping.")
            continue

        process_single_video_for_anonymization(
            input_file,
            output_file,
            yolo_person_model_instance,
            face_detector_instance,
            target_anonymization=args.target,
            anonymization_method=args.method,
            confidence_threshold=args.confidence
        )
    
    logger.info("All video anonymization tasks completed.")

if __name__ == "__main__":
    main()
