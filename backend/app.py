from flask import Flask, request, render_template, redirect, url_for, session, flash
import cv2
import numpy as np
import time
from ultralytics import YOLO
import os
import sys
from PIL import Image
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__, 
            template_folder='../frontend/templates',
            static_folder='../frontend/static')
app.secret_key = os.environ.get('SECRET_KEY', 'your_secret_key_here_change_in_production')

# Load the YOLO model from Models directory
model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Models', 'yolov8x.pt')

try:
    model = YOLO(model_path)
    logger.info(f"Primary model loaded from {model_path}")
except Exception as e:
    logger.warning(f"Could not load model from {model_path}, downloading YOLOv8x...")
    model = YOLO('yolov8x.pt')
    logger.info("YOLOv8x model downloaded successfully")

# Try to load segmentation model for enhanced accuracy
try:
    seg_model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Models', 'yolov8x-seg.pt')
    seg_model = YOLO(seg_model_path)
    logger.info("Segmentation model loaded successfully")
    USE_SEGMENTATION = True
except Exception as e:
    logger.warning(f"Segmentation model not available: {str(e)}")
    USE_SEGMENTATION = False
    seg_model = None

# Vehicle classes
vehicle_classes = [
    "car", "motorcycle", "motorbike", "truck", "bus", "auto", "bicycle", 
    "ambulance", "fire truck", "police car", "van", "suv"
]

# Priority levels - AMBULANCE gets ABSOLUTE PRIORITY
PRIORITY_LEVELS = {
    "ambulance": 1,      # HIGHEST PRIORITY - ALWAYS FIRST
    "fire truck": 2,     # Second priority
    "police car": 3,     # Third priority
    "bus": 4,
    "truck": 5,
    "car": 6,
    "motorcycle": 6,
    "motorbike": 6,
    "auto": 6,
    "bicycle": 6,
    "van": 6,
    "suv": 6
}

# Supported image formats - comprehensive list
SUPPORTED_FORMATS = {
    # Common formats
    '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif',
    # Modern formats
    '.webp', '.avif', '.heic', '.heif',
    # RAW formats
    '.raw', '.cr2', '.nef', '.arw', '.dng',
    # Other formats
    '.svg', '.ico', '.psd', '.xcf'
}

def is_supported_image(filename):
    """Check if the image format is supported."""
    if not filename:
        return False
    ext = os.path.splitext(filename.lower())[1]
    return ext in SUPPORTED_FORMATS

def convert_image_to_opencv(file_path):
    """
    Universal image converter supporting ALL image formats.
    Uses PIL for maximum compatibility.
    """
    try:
        logger.info(f"Converting image: {file_path}")
        
        # Open with PIL - supports virtually all image formats
        pil_image = Image.open(file_path)
        
        # Convert to RGB if needed (handles RGBA, L, CMYK, etc.)
        if pil_image.mode not in ('RGB', 'L'):
            logger.info(f"Converting from {pil_image.mode} to RGB")
            pil_image = pil_image.convert('RGB')
        elif pil_image.mode == 'L':
            # Grayscale to RGB
            pil_image = pil_image.convert('RGB')
        
        # Convert to numpy array
        image_array = np.array(pil_image)
        
        # Convert RGB to BGR (OpenCV format)
        if len(image_array.shape) == 3 and image_array.shape[2] == 3:
            image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image_array
        
        logger.info(f"Image converted successfully: shape={image_bgr.shape}, dtype={image_bgr.dtype}")
        return image_bgr
        
    except Exception as e:
        logger.error(f"Error converting image {file_path}: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def detect_fire_truck_advanced(image, bbox):
    """
    Advanced fire truck detection using multiple color ranges and patterns.
    Enhanced with more comprehensive color detection.
    """
    x1, y1, x2, y2 = bbox
    roi = image[y1:y2, x1:x2]
    
    if roi.size == 0:
        return False, 0
    
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # Expanded red ranges for fire trucks
    red_ranges = [
        ([0, 100, 50], [10, 255, 255]),
        ([170, 100, 50], [180, 255, 255]),
        ([0, 50, 80], [15, 255, 255]),
        ([165, 50, 80], [180, 255, 255]),
        ([0, 80, 100], [8, 255, 255]),
        ([172, 80, 100], [180, 255, 255]),
    ]
    
    total_red = 0
    for lower, upper in red_ranges:
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        total_red += np.sum(mask > 0)
    
    red_ratio = total_red / (roi.shape[0] * roi.shape[1] * len(red_ranges))
    
    # Detect bright/reflective areas
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bright_pixels = np.sum(gray > 200)
    bright_ratio = bright_pixels / (roi.shape[0] * roi.shape[1])
    
    # Detect yellow (warning lights)
    yellow_mask = cv2.inRange(hsv, np.array([20, 100, 100]), np.array([30, 255, 255]))
    yellow_ratio = np.sum(yellow_mask > 0) / (roi.shape[0] * roi.shape[1])
    
    # More lenient thresholds for better detection
    is_fire_truck = (red_ratio > 0.12 and bright_ratio > 0.03) or \
                    (red_ratio > 0.15) or \
                    (red_ratio > 0.10 and yellow_ratio > 0.02)
    
    score = red_ratio + bright_ratio * 0.5 + yellow_ratio * 0.3
    
    return is_fire_truck, score

def detect_ambulance_advanced(image, bbox):
    """
    Advanced ambulance detection using white color and patterns.
    Enhanced with multiple validation methods.
    """
    x1, y1, x2, y2 = bbox
    roi = image[y1:y2, x1:x2]
    
    if roi.size == 0:
        return False, 0
    
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # Expanded white ranges
    white_ranges = [
        ([0, 0, 170], [180, 30, 255]),
        ([0, 0, 150], [180, 40, 255]),
        ([0, 0, 180], [180, 25, 255]),
        ([0, 0, 140], [180, 50, 255]),
    ]
    
    total_white = 0
    for lower, upper in white_ranges:
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        total_white += np.sum(mask > 0)
    
    white_ratio = total_white / (roi.shape[0] * roi.shape[1] * len(white_ranges))
    
    # Red accents
    red_mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
    red_mask2 = cv2.inRange(hsv, np.array([170, 100, 100]), np.array([180, 255, 255]))
    red_accent = np.sum(red_mask1 > 0) + np.sum(red_mask2 > 0)
    red_accent_ratio = red_accent / (roi.shape[0] * roi.shape[1])
    
    # Blue accents
    blue_mask = cv2.inRange(hsv, np.array([100, 100, 100]), np.array([130, 255, 255]))
    blue_ratio = np.sum(blue_mask > 0) / (roi.shape[0] * roi.shape[1])
    
    # Orange/yellow accents
    orange_mask = cv2.inRange(hsv, np.array([10, 100, 100]), np.array([25, 255, 255]))
    orange_ratio = np.sum(orange_mask > 0) / (roi.shape[0] * roi.shape[1])
    
    # More lenient thresholds
    is_ambulance = white_ratio > 0.20 or \
                   (white_ratio > 0.15 and red_accent_ratio > 0.02) or \
                   (white_ratio > 0.18 and blue_ratio > 0.02) or \
                   (white_ratio > 0.17 and orange_ratio > 0.02)
    
    score = white_ratio + red_accent_ratio * 2 + blue_ratio + orange_ratio
    
    return is_ambulance, score

def detect_police_car_advanced(image, bbox):
    """
    Advanced police car detection using blue/white patterns.
    Enhanced with multiple color detection.
    """
    x1, y1, x2, y2 = bbox
    roi = image[y1:y2, x1:x2]
    
    if roi.size == 0:
        return False, 0
    
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # Expanded blue ranges
    blue_ranges = [
        ([100, 80, 80], [130, 255, 255]),
        ([90, 100, 100], [120, 255, 255]),
        ([105, 60, 80], [125, 255, 255]),
        ([95, 80, 60], [135, 255, 255]),
    ]
    
    total_blue = 0
    for lower, upper in blue_ranges:
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        total_blue += np.sum(mask > 0)
    
    blue_ratio = total_blue / (roi.shape[0] * roi.shape[1] * len(blue_ranges))
    
    # White detection
    white_mask = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 30, 255]))
    white_ratio = np.sum(white_mask > 0) / (roi.shape[0] * roi.shape[1])
    
    # Black detection
    black_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 50]))
    black_ratio = np.sum(black_mask > 0) / (roi.shape[0] * roi.shape[1])
    
    # More lenient thresholds
    is_police = blue_ratio > 0.08 or \
                (blue_ratio > 0.05 and white_ratio > 0.20) or \
                (white_ratio > 0.25 and black_ratio > 0.20 and blue_ratio > 0.03)
    
    score = blue_ratio * 2 + (white_ratio if blue_ratio > 0.03 else 0)
    
    return is_police, score

def analyze_vehicle_shape(bbox):
    """Analyze vehicle shape for classification assistance."""
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    aspect_ratio = width / height if height > 0 else 0
    area = width * height
    
    return {
        'width': width,
        'height': height,
        'aspect_ratio': aspect_ratio,
        'area': area,
        'is_large': area > 40000,
        'is_very_large': area > 80000,
        'is_tall': aspect_ratio < 1.8,
        'is_medium': 30000 < area < 80000,
        'is_small': area < 30000
    }

def preprocess_image(image_path):
    """
    Preprocess image with universal format support.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Convert using PIL for universal support
    image = convert_image_to_opencv(image_path)
    if image is None:
        raise ValueError(f"Could not load image from: {image_path}")
    
    # Convert to RGB for processing
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize to optimal size for YOLO
    image_resized = cv2.resize(image_rgb, (1280, 1280))
    
    return image_resized

def calculate_time(vehicle_counts):
    """
    Calculate estimated green light time based on vehicle counts.
    Emergency vehicles get priority time allocation.
    """
    time_per_vehicle = {
        "car": 1,
        "motorcycle": 1,
        "motorbike": 1,
        "truck": 2,
        "bus": 2,
        "auto": 1,
        "bicycle": 1,
        "van": 1,
        "suv": 1,
        "ambulance": 10,    # Maximum time for ambulance
        "fire truck": 8,    # High priority time
        "police car": 7     # High priority time
    }
    
    total_time = 0
    
    # Give maximum priority to ambulance
    if vehicle_counts.get('ambulance', 0) > 0:
        total_time += time_per_vehicle['ambulance'] * vehicle_counts['ambulance']
        total_time += 5  # Additional buffer for emergency
    
    # Add other vehicles
    for vehicle, count in vehicle_counts.items():
        if vehicle != 'ambulance':
            total_time += time_per_vehicle.get(vehicle, 1) * count
    
    return max(total_time, 10)  # Minimum 10 seconds

def detect_vehicles_ensemble(image):
    """
    Enhanced vehicle detection using ensemble approach.
    """
    start_time = time.time()
    
    # Primary detection
    results = model(image, imgsz=1280, conf=0.15, iou=0.35, verbose=False)
    
    all_detections = []
    
    # Process primary model results
    for box, conf, cls in zip(results[0].boxes.xyxy, results[0].boxes.conf, results[0].boxes.cls):
        x1, y1, x2, y2 = box.cpu().numpy()
        bbox = (int(x1), int(y1), int(x2), int(y2))
        confidence = float(conf.cpu().numpy())
        class_name = results[0].names[int(cls)].lower()
        
        all_detections.append({
            'bbox': bbox,
            'confidence': confidence,
            'class_name': class_name,
            'source': 'primary'
        })
    
    # Segmentation model detection (if available)
    if USE_SEGMENTATION and seg_model is not None:
        try:
            seg_results = seg_model(image, imgsz=1280, conf=0.15, iou=0.35, verbose=False)
            for box, conf, cls in zip(seg_results[0].boxes.xyxy, 
                                     seg_results[0].boxes.conf, 
                                     seg_results[0].boxes.cls):
                x1, y1, x2, y2 = box.cpu().numpy()
                bbox = (int(x1), int(y1), int(x2), int(y2))
                confidence = float(conf.cpu().numpy())
                class_name = seg_results[0].names[int(cls)].lower()
                
                all_detections.append({
                    'bbox': bbox,
                    'confidence': confidence,
                    'class_name': class_name,
                    'source': 'segmentation'
                })
        except Exception as e:
            logger.warning(f"Segmentation detection failed: {str(e)}")
    
    # Merge detections using NMS
    if all_detections:
        boxes = np.array([d['bbox'] for d in all_detections], dtype=np.float32)
        scores = np.array([d['confidence'] for d in all_detections], dtype=np.float32)
        
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            scores.tolist(),
            score_threshold=0.15,
            nms_threshold=0.4
        )
        
        if len(indices) > 0:
            indices = indices.flatten()
            all_detections = [all_detections[i] for i in indices]
    
    return all_detections

def detect_vehicles(image):
    """
    Main vehicle detection function with advanced emergency vehicle classification.
    """
    start_time = time.time()
    
    # Get ensemble detections
    all_detections = detect_vehicles_ensemble(image)
    
    vehicle_counts = {vehicle: 0 for vehicle in vehicle_classes}
    emergency_detections = []
    processed_boxes = []
    
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    for detection in all_detections:
        bbox = detection['bbox']
        confidence = detection['confidence']
        class_name = detection['class_name']
        
        # Normalize class names
        if class_name == "motorcycle":
            class_name = "motorbike"
        elif class_name in ["fire engine", "firetruck"]:
            class_name = "fire truck"
        elif class_name in ["police", "police vehicle"]:
            class_name = "police car"
        
        # Shape analysis
        shape_info = analyze_vehicle_shape(bbox)
        
        # Advanced emergency detection
        emergency_detected = False
        
        # Fire truck detection
        is_fire, fire_score = detect_fire_truck_advanced(image_bgr, bbox)
        if is_fire and (class_name in ["truck", "bus", "car", "fire truck"] or shape_info['is_large']):
            if fire_score > 0.25 or (shape_info['is_large'] and fire_score > 0.18):
                class_name = "fire truck"
                emergency_detected = True
                emergency_detections.append(('fire truck', fire_score, bbox))
                logger.info(f"Fire truck detected with score: {fire_score:.3f}")
        
        # Ambulance detection
        is_ambulance, amb_score = detect_ambulance_advanced(image_bgr, bbox)
        if is_ambulance and (class_name in ["car", "truck", "bus", "van", "ambulance"]):
            if amb_score > 0.25:
                class_name = "ambulance"
                emergency_detected = True
                emergency_detections.append(('ambulance', amb_score, bbox))
                logger.info(f"Ambulance detected with score: {amb_score:.3f}")
        
        # Police car detection
        is_police, police_score = detect_police_car_advanced(image_bgr, bbox)
        if is_police and (class_name in ["car", "truck", "suv", "police car"]):
            if police_score > 0.20:
                class_name = "police car"
                emergency_detected = True
                emergency_detections.append(('police car', police_score, bbox))
                logger.info(f"Police car detected with score: {police_score:.3f}")
        
        # Count vehicles
        if class_name in vehicle_counts:
            vehicle_counts[class_name] += 1
            processed_boxes.append((bbox, class_name, confidence, emergency_detected))
    
    detection_time = time.time() - start_time
    
    # Remove zero counts
    vehicle_counts = {k: v for k, v in vehicle_counts.items() if v > 0}
    
    # Calculate time and priority
    estimated_time = calculate_time(vehicle_counts)
    priority = get_road_priority(vehicle_counts)
    
    # Create result image
    result_image = image.copy()
    
    logger.info(f"Detection complete: {vehicle_counts}")
    logger.info(f"Emergency vehicles: {len(emergency_detections)}")
    
    return vehicle_counts, result_image, detection_time, estimated_time, priority

def get_road_priority(vehicle_counts):
    """
    Get road priority based on vehicle counts.
    AMBULANCE gets absolute priority (Priority 1).
    """
    if vehicle_counts.get('ambulance', 0) > 0:
        return 1  # HIGHEST PRIORITY - AMBULANCE PRESENT
    elif vehicle_counts.get('fire truck', 0) > 0:
        return 2  # Second priority - Fire truck
    elif vehicle_counts.get('police car', 0) > 0:
        return 3  # Third priority - Police car
    else:
        return 4  # Normal traffic

@app.route("/", methods=["GET", "POST"])
def upload_files():
    """
    Main upload and processing route.
    """
    if request.method == "POST":
        uploaded_files = []
        uploads_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads")
        results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "static", "results")
        
        # Create directories
        os.makedirs(uploads_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        
        # Process uploaded files
        for i in range(1, 5):
            file = request.files.get(f"file{i}")
            if file and file.filename:
                # Check if file format is supported
                if not is_supported_image(file.filename):
                    logger.warning(f"Unsupported file format: {file.filename}")
                    flash(f"Warning: {file.filename} may not be supported. Attempting to process...", "warning")
                
                # Save file
                file_path = os.path.join(uploads_dir, f"road_{i}_{file.filename}")
                try:
                    file.save(file_path)
                    
                    if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                        uploaded_files.append((i, file_path))
                        logger.info(f"File uploaded: {file.filename} -> road {i}")
                except Exception as e:
                    logger.error(f"Error saving file {file.filename}: {str(e)}")
                    flash(f"Error uploading {file.filename}", "error")

        if not uploaded_files:
            flash("No valid image files uploaded", "error")
            return render_template("upload.html")

        results = []
        
        for road_num, file_path in uploaded_files:
            try:
                logger.info(f"Processing road {road_num}: {file_path}")
                
                # Preprocess image
                image = preprocess_image(file_path)
                
                # Detect vehicles
                vehicle_counts, result_image, detection_time, estimated_time, priority = detect_vehicles(image)

                total_count = sum(vehicle_counts.values())
                
                # Save result image
                result_path = os.path.join("static", "results", f"result_{road_num}.jpg")
                full_result_path = os.path.join(results_dir, f"result_{road_num}.jpg")
                cv2.imwrite(full_result_path, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
                
                # Prepare result data
                result_data = {
                    "road_number": road_num,
                    "vehicle_counts": vehicle_counts,
                    "result_image": result_path,
                    "detection_time": round(detection_time, 2),
                    "total_count": total_count,
                    "estimated_time": estimated_time,
                    "priority": priority,
                    "has_ambulance": vehicle_counts.get('ambulance', 0) > 0,
                    "has_fire_truck": vehicle_counts.get('fire truck', 0) > 0,
                    "has_police": vehicle_counts.get('police car', 0) > 0,
                    "ambulance_count": vehicle_counts.get('ambulance', 0),
                    "fire_truck_count": vehicle_counts.get('fire truck', 0),
                    "police_count": vehicle_counts.get('police car', 0)
                }
                
                results.append(result_data)
                logger.info(f"Road {road_num} processed successfully: Priority {priority}")
                
            except Exception as e:
                logger.error(f"Error processing road {road_num} ({file_path}): {str(e)}")
                import traceback
                logger.error(traceback.format_exc())
                flash(f"Error processing road {road_num}", "error")
                continue
            finally:
                # Clean up uploaded file
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except:
                        pass

        if not results:
            flash("Failed to process any images", "error")
            return render_template("upload.html")

        # Sort results by priority
        # Priority 1 (ambulance) always comes first
        results = sorted(results, key=lambda x: (
            x['priority'],           # Primary: Priority level
            -x['ambulance_count'],   # Secondary: More ambulances first
            -x['fire_truck_count'],  # Tertiary: More fire trucks
            -x['police_count'],      # Quaternary: More police cars
            -x['total_count']        # Finally: Total vehicle count
        ))
        
        # Log final priority order
        logger.info("=" * 50)
        logger.info("FINAL TRAFFIC SIGNAL PRIORITY ORDER:")
        for idx, result in enumerate(results, 1):
            logger.info(f"Position {idx}: Road {result['road_number']} - "
                       f"Priority {result['priority']} - "
                       f"Ambulance: {result['ambulance_count']}, "
                       f"Fire Truck: {result['fire_truck_count']}, "
                       f"Police: {result['police_count']}, "
                       f"Total: {result['total_count']}")
        logger.info("=" * 50)
        
        session['detection_results'] = results
        
        return render_template("result.html", results=results)

    return render_template("upload.html")

@app.route("/output")
def output_page():
    """Display final output with priority order."""
    results = session.get('detection_results', [])
    return render_template("output.html", results=results)

@app.route("/health")
def health():
    """Health check endpoint for deployment platforms."""
    return {"status": "ok", "service": "traffic-optimization", "model": "YOLOv8x"}, 200

if __name__ == "__main__":
    logger.info("Starting Enhanced Traffic Management System")
    logger.info(f"Primary model: YOLOv8x")
    logger.info(f"Segmentation model: {'Enabled' if USE_SEGMENTATION else 'Disabled'}")
    logger.info(f"Supported image formats: {len(SUPPORTED_FORMATS)}")
    
    # Get port from environment variable (Hugging Face uses 7860)
    port = int(os.environ.get('PORT', 7860))
    logger.info(f"Starting server on port {port}")
    
    app.run(debug=False, host='0.0.0.0', port=port)
