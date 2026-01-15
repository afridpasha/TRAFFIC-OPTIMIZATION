import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path
import yaml
import os
from PIL import Image

logger = logging.getLogger(__name__)

class EnhancedVehicleDetector:
    """
    Enhanced Vehicle Detector with multi-model ensemble and advanced emergency vehicle detection.
    Achieves higher accuracy through:
    1. Multiple YOLO models (YOLOv8x + YOLOv8x-seg for segmentation)
    2. Advanced color-based emergency vehicle detection
    3. Shape and size analysis
    4. Feature extraction and pattern matching
    5. Ensemble voting system
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the enhanced vehicle detector with multiple models."""
        self.config = self._load_config(config_path)
        
        # Load multiple models for ensemble detection
        self.primary_model = self._load_primary_model()
        self.segmentation_model = self._load_segmentation_model()
        
        self.class_names = self.config.get('model', {}).get('classes', [])
        self.confidence_threshold = 0.15  # Lower threshold to catch more candidates
        self.iou_threshold = 0.35
        
        # Emergency vehicle detection parameters (optimized)
        self.emergency_params = {
            'ambulance': {
                'white_threshold': 0.20,  # Reduced for better detection
                'red_accent_threshold': 0.02,
                'confidence_boost': 0.3
            },
            'fire_truck': {
                'red_threshold': 0.12,  # Reduced for better detection
                'brightness_threshold': 0.04,
                'size_threshold': 40000,
                'confidence_boost': 0.3
            },
            'police_car': {
                'blue_threshold': 0.08,  # Reduced for better detection
                'white_threshold': 0.15,
                'confidence_boost': 0.3
            }
        }
        
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file with fallback to defaults."""
        default_config = {
            'model': {
                'weights': 'Models/yolov8x.pt',
                'classes': []
            }
        }
        
        try:
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    return yaml.safe_load(f)
            else:
                logger.warning(f"Config file not found at {config_path}, using defaults")
                return default_config
        except Exception as e:
            logger.error(f"Error loading config: {str(e)}, using defaults")
            return default_config
    
    def _load_primary_model(self) -> YOLO:
        """Load primary YOLOv8x model."""
        try:
            model_path = Path(self.config.get('model', {}).get('weights', 'Models/yolov8x.pt'))
            
            if not model_path.exists():
                logger.info(f"Primary model not found, downloading YOLOv8x...")
                model_dir = model_path.parent
                os.makedirs(model_dir, exist_ok=True)
                
                # Download the largest, most accurate model
                model = YOLO('yolov8x.pt')
                model.save(str(model_path))
                logger.info(f"Model saved to {model_path}")
            else:
                model = YOLO(str(model_path))
            
            logger.info("Primary detection model loaded successfully")
            return model
            
        except Exception as e:
            logger.error(f"Error loading primary model: {str(e)}")
            # Fallback to downloading
            logger.info("Attempting to download YOLOv8x as fallback...")
            return YOLO('yolov8x.pt')
    
    def _load_segmentation_model(self) -> Optional[YOLO]:
        """Load segmentation model for enhanced detection."""
        try:
            logger.info("Loading segmentation model for enhanced accuracy...")
            # YOLOv8x-seg provides instance segmentation for better boundary detection
            seg_model_path = Path('Models/yolov8x-seg.pt')
            if seg_model_path.exists():
                seg_model = YOLO(str(seg_model_path))
            else:
                seg_model = YOLO('yolov8x-seg.pt')
            logger.info("Segmentation model loaded successfully")
            return seg_model
        except Exception as e:
            logger.warning(f"Segmentation model not available: {str(e)}")
            return None
    
    def _detect_fire_truck_advanced(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[bool, float, Dict]:
        """
        Advanced fire truck detection with multiple validation methods.
        Returns: (is_fire_truck, confidence_score, debug_info)
        """
        x1, y1, x2, y2 = bbox
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0:
            return False, 0, {}
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Multiple red color ranges for comprehensive detection
        red_ranges = [
            ([0, 100, 50], [10, 255, 255]),      # Bright red
            ([170, 100, 50], [180, 255, 255]),   # Dark red
            ([0, 50, 80], [15, 255, 255]),       # Light red
            ([165, 50, 80], [180, 255, 255]),    # Maroon/dark red
            ([0, 80, 100], [8, 255, 255]),       # Fire engine red
            ([172, 80, 100], [180, 255, 255]),   # Deep red
        ]
        
        total_red_pixels = 0
        for lower, upper in red_ranges:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            total_red_pixels += np.sum(mask > 0)
        
        roi_area = roi.shape[0] * roi.shape[1]
        red_ratio = total_red_pixels / (roi_area * len(red_ranges))
        
        # Detect bright/reflective areas (lights, chrome)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        bright_pixels = np.sum(gray > 200)
        bright_ratio = bright_pixels / roi_area
        
        # Detect yellow/amber (warning lights)
        yellow_mask = cv2.inRange(hsv, np.array([20, 100, 100]), np.array([30, 255, 255]))
        yellow_ratio = np.sum(yellow_mask > 0) / roi_area
        
        # Check for chrome/metallic (common on fire trucks)
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        metallic_pixels = np.sum(l_channel > 180)
        metallic_ratio = metallic_pixels / roi_area
        
        # Scoring system
        score = 0
        debug_info = {
            'red_ratio': red_ratio,
            'bright_ratio': bright_ratio,
            'yellow_ratio': yellow_ratio,
            'metallic_ratio': metallic_ratio
        }
        
        # Multiple validation criteria
        if red_ratio > 0.12:
            score += 0.4
        if red_ratio > 0.18:
            score += 0.2
        if bright_ratio > 0.04:
            score += 0.2
        if yellow_ratio > 0.02:
            score += 0.1
        if metallic_ratio > 0.05:
            score += 0.1
        
        is_fire_truck = score >= 0.5 or (red_ratio > 0.15 and bright_ratio > 0.03)
        
        return is_fire_truck, score, debug_info
    
    def _detect_ambulance_advanced(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[bool, float, Dict]:
        """
        Advanced ambulance detection with multiple validation methods.
        Returns: (is_ambulance, confidence_score, debug_info)
        """
        x1, y1, x2, y2 = bbox
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0:
            return False, 0, {}
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Multiple white color ranges
        white_ranges = [
            ([0, 0, 170], [180, 30, 255]),      # Pure white
            ([0, 0, 150], [180, 40, 255]),      # Off-white
            ([0, 0, 180], [180, 25, 255]),      # Bright white
            ([0, 0, 140], [180, 50, 255]),      # Light gray-white
        ]
        
        total_white_pixels = 0
        for lower, upper in white_ranges:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            total_white_pixels += np.sum(mask > 0)
        
        roi_area = roi.shape[0] * roi.shape[1]
        white_ratio = total_white_pixels / (roi_area * len(white_ranges))
        
        # Detect red accents/stripes (common on ambulances)
        red_accent_ranges = [
            ([0, 100, 100], [10, 255, 255]),
            ([170, 100, 100], [180, 255, 255]),
        ]
        
        red_accent_pixels = 0
        for lower, upper in red_accent_ranges:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            red_accent_pixels += np.sum(mask > 0)
        
        red_accent_ratio = red_accent_pixels / roi_area
        
        # Detect blue lights/accents (some ambulances have blue)
        blue_mask = cv2.inRange(hsv, np.array([100, 100, 100]), np.array([130, 255, 255]))
        blue_ratio = np.sum(blue_mask > 0) / roi_area
        
        # Detect orange/yellow (some ambulances)
        orange_mask = cv2.inRange(hsv, np.array([10, 100, 100]), np.array([25, 255, 255]))
        orange_ratio = np.sum(orange_mask > 0) / roi_area
        
        # Green (some ambulances have green cross/text)
        green_mask = cv2.inRange(hsv, np.array([40, 100, 100]), np.array([80, 255, 255]))
        green_ratio = np.sum(green_mask > 0) / roi_area
        
        # Scoring system
        score = 0
        debug_info = {
            'white_ratio': white_ratio,
            'red_accent_ratio': red_accent_ratio,
            'blue_ratio': blue_ratio,
            'orange_ratio': orange_ratio,
            'green_ratio': green_ratio
        }
        
        # Multiple validation criteria
        if white_ratio > 0.20:
            score += 0.4
        if white_ratio > 0.30:
            score += 0.2
        if red_accent_ratio > 0.02:
            score += 0.2
        if blue_ratio > 0.02:
            score += 0.1
        if orange_ratio > 0.02:
            score += 0.05
        if green_ratio > 0.01:
            score += 0.05
        
        is_ambulance = score >= 0.5 or (white_ratio > 0.25 and red_accent_ratio > 0.02)
        
        return is_ambulance, score, debug_info
    
    def _detect_police_car_advanced(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[bool, float, Dict]:
        """
        Advanced police car detection with multiple validation methods.
        Returns: (is_police_car, confidence_score, debug_info)
        """
        x1, y1, x2, y2 = bbox
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0:
            return False, 0, {}
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Multiple blue color ranges
        blue_ranges = [
            ([100, 80, 80], [130, 255, 255]),   # Police blue
            ([90, 100, 100], [120, 255, 255]),  # Dark blue
            ([105, 60, 80], [125, 255, 255]),   # Light blue
            ([95, 80, 60], [135, 255, 255]),    # Wide blue range
        ]
        
        total_blue_pixels = 0
        for lower, upper in blue_ranges:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            total_blue_pixels += np.sum(mask > 0)
        
        roi_area = roi.shape[0] * roi.shape[1]
        blue_ratio = total_blue_pixels / (roi_area * len(blue_ranges))
        
        # Detect white (common on police cars)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 30, 255]))
        white_ratio = np.sum(white_mask > 0) / roi_area
        
        # Detect black (many police cars are black/white)
        black_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 50]))
        black_ratio = np.sum(black_mask > 0) / roi_area
        
        # Detect red lights (some police vehicles have red)
        red_mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([170, 100, 100]), np.array([180, 255, 255]))
        red_ratio = (np.sum(red_mask1 > 0) + np.sum(red_mask2 > 0)) / roi_area
        
        # Scoring system
        score = 0
        debug_info = {
            'blue_ratio': blue_ratio,
            'white_ratio': white_ratio,
            'black_ratio': black_ratio,
            'red_ratio': red_ratio
        }
        
        # Multiple validation criteria
        if blue_ratio > 0.08:
            score += 0.4
        if blue_ratio > 0.12:
            score += 0.2
        if white_ratio > 0.15:
            score += 0.2
        if black_ratio > 0.20:
            score += 0.1
        if red_ratio > 0.01:
            score += 0.1
        
        # Common patterns: blue+white or white+black with blue
        if (blue_ratio > 0.05 and white_ratio > 0.20) or \
           (white_ratio > 0.25 and black_ratio > 0.20 and blue_ratio > 0.03):
            score += 0.2
        
        is_police = score >= 0.5 or blue_ratio > 0.12
        
        return is_police, score, debug_info
    
    def _analyze_vehicle_shape(self, bbox: Tuple[int, int, int, int]) -> Dict:
        """Comprehensive vehicle shape analysis."""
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
            'is_large': area > 40000,  # Lowered threshold
            'is_very_large': area > 80000,
            'is_tall': aspect_ratio < 1.8,
            'is_wide': aspect_ratio > 2.2,
            'is_medium': 30000 < area < 80000,
            'is_small': area < 30000
        }
    
    def _ensemble_detection(self, frame: np.ndarray) -> List[Dict]:
        """
        Perform ensemble detection using multiple models and methods.
        """
        all_detections = []
        
        # Primary YOLO detection
        try:
            results = self.primary_model(frame, 
                                        conf=self.confidence_threshold,
                                        iou=self.iou_threshold,
                                        imgsz=1280,
                                        verbose=False)
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = result.names[class_id].lower()
                    
                    detection = {
                        'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': class_name,
                        'source': 'primary'
                    }
                    all_detections.append(detection)
        except Exception as e:
            logger.error(f"Primary detection error: {str(e)}")
        
        # Segmentation model detection (if available)
        if self.segmentation_model is not None:
            try:
                seg_results = self.segmentation_model(frame,
                                                     conf=self.confidence_threshold,
                                                     iou=self.iou_threshold,
                                                     imgsz=1280,
                                                     verbose=False)
                
                for result in seg_results:
                    boxes = result.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0].cpu().numpy())
                        class_id = int(box.cls[0].cpu().numpy())
                        class_name = result.names[class_id].lower()
                        
                        detection = {
                            'bbox': (int(x1), int(y1), int(x2), int(y2)),
                            'confidence': confidence,
                            'class_id': class_id,
                            'class_name': class_name,
                            'source': 'segmentation'
                        }
                        all_detections.append(detection)
            except Exception as e:
                logger.warning(f"Segmentation detection error: {str(e)}")
        
        return all_detections
    
    def _merge_detections(self, detections: List[Dict]) -> List[Dict]:
        """
        Merge overlapping detections from multiple sources using NMS.
        """
        if not detections:
            return []
        
        # Convert to arrays for NMS
        boxes = []
        scores = []
        classes = []
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            boxes.append([x1, y1, x2, y2])
            scores.append(det['confidence'])
            classes.append(det['class_name'])
        
        boxes = np.array(boxes, dtype=np.float32)
        scores = np.array(scores, dtype=np.float32)
        
        # Apply NMS
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            scores.tolist(),
            score_threshold=self.confidence_threshold,
            nms_threshold=0.4
        )
        
        merged = []
        if len(indices) > 0:
            indices = indices.flatten()
            for idx in indices:
                merged.append(detections[idx])
        
        return merged
    
    def detect_vehicles(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect vehicles using ensemble approach with advanced emergency vehicle detection.
        """
        try:
            if frame is None or frame.size == 0:
                logger.warning("Empty frame received")
                return []
            
            # Ensemble detection
            all_detections = self._ensemble_detection(frame)
            
            # Merge overlapping detections
            detections = self._merge_detections(all_detections)
            
            # Post-process and classify emergency vehicles
            processed_detections = []
            
            for detection in detections:
                class_name = detection['class_name']
                bbox = detection['bbox']
                confidence = detection['confidence']
                
                # Normalize class names
                if class_name in ['motorcycle', 'motorbike']:
                    class_name = 'motorcycle'
                elif class_name in ['fire engine', 'firetruck', 'fire truck']:
                    class_name = 'fire_truck'
                elif class_name in ['police', 'police vehicle', 'police car']:
                    class_name = 'police_car'
                
                # Analyze shape
                shape_info = self._analyze_vehicle_shape(bbox)
                
                # Emergency vehicle classification with advanced detection
                emergency_type = None
                emergency_confidence = 0
                debug_info = {}
                
                # Check for fire truck
                is_fire, fire_score, fire_debug = self._detect_fire_truck_advanced(frame, bbox)
                if is_fire and (class_name in ["truck", "bus", "car", "fire_truck"] or shape_info['is_large']):
                    if fire_score > 0.4 or (shape_info['is_large'] and fire_score > 0.3):
                        emergency_type = "fire_truck"
                        emergency_confidence = fire_score
                        debug_info = fire_debug
                
                # Check for ambulance
                is_ambulance, amb_score, amb_debug = self._detect_ambulance_advanced(frame, bbox)
                if is_ambulance and (class_name in ["car", "truck", "bus", "van", "ambulance"]):
                    if amb_score > 0.4 or (class_name == "ambulance"):
                        # Prioritize ambulance over fire truck
                        if emergency_type != "fire_truck" or amb_score > emergency_confidence:
                            emergency_type = "ambulance"
                            emergency_confidence = amb_score
                            debug_info = amb_debug
                
                # Check for police car
                is_police, police_score, police_debug = self._detect_police_car_advanced(frame, bbox)
                if is_police and (class_name in ["car", "truck", "police_car", "suv"]):
                    if police_score > 0.4:
                        if emergency_type not in ["ambulance", "fire_truck"] or \
                           (emergency_type == "fire_truck" and police_score > emergency_confidence):
                            emergency_type = "police_car"
                            emergency_confidence = police_score
                            debug_info = police_debug
                
                # Update class name if emergency vehicle detected
                if emergency_type:
                    class_name = emergency_type
                    # Boost confidence for emergency vehicles
                    confidence = min(0.95, confidence + self.emergency_params[emergency_type]['confidence_boost'])
                
                processed_detection = {
                    'bbox': bbox,
                    'confidence': confidence,
                    'class_name': class_name,
                    'is_emergency': self._is_emergency_vehicle(class_name),
                    'emergency_confidence': emergency_confidence if emergency_type else 0,
                    'shape_info': shape_info,
                    'debug_info': debug_info
                }
                
                processed_detections.append(processed_detection)
            
            # Sort by priority (emergency vehicles first, then by confidence)
            processed_detections.sort(
                key=lambda x: (
                    -int(x['is_emergency']),  # Emergency first
                    -x['emergency_confidence'],  # Higher emergency confidence
                    -x['confidence']  # Higher detection confidence
                )
            )
            
            return processed_detections
            
        except Exception as e:
            logger.error(f"Error in vehicle detection: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return []
    
    def _is_emergency_vehicle(self, class_name: str) -> bool:
        """Check if the detected vehicle is an emergency vehicle."""
        emergency_classes = ['ambulance', 'fire_truck', 'police_car']
        return class_name in emergency_classes
    
    def get_vehicle_priority(self, detection: Dict) -> int:
        """
        Assign priority to detected vehicles.
        Lower number = higher priority
        """
        class_name = detection['class_name']
        
        # Priority levels
        if class_name == 'ambulance':
            return 1  # HIGHEST PRIORITY
        elif class_name == 'fire_truck':
            return 2  # Second priority
        elif class_name == 'police_car':
            return 3  # Third priority
        elif class_name == 'bus':
            return 4
        elif class_name == 'truck':
            return 5
        else:
            return 6  # Regular vehicles
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Process a frame and return annotated frame with detections.
        """
        try:
            if frame is None or frame.size == 0:
                logger.warning("Empty frame received")
                return frame, []
            
            detections = self.detect_vehicles(frame)
            annotated_frame = frame.copy()
            
            # Draw detections with enhanced visualization
            for detection in detections:
                x1, y1, x2, y2 = detection['bbox']
                
                # Color coding based on vehicle type
                if detection['class_name'] == 'ambulance':
                    color = (0, 0, 255)  # RED - Highest priority
                    label_bg = (0, 0, 200)
                    thickness = 4
                elif detection['class_name'] == 'fire_truck':
                    color = (0, 140, 255)  # ORANGE
                    label_bg = (0, 120, 220)
                    thickness = 4
                elif detection['class_name'] == 'police_car':
                    color = (255, 0, 0)  # BLUE
                    label_bg = (200, 0, 0)
                    thickness = 4
                else:
                    color = (0, 255, 0)  # GREEN - Regular vehicles
                    label_bg = (0, 200, 0)
                    thickness = 2
                
                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
                
                # Prepare label
                class_display = detection['class_name'].replace('_', ' ').upper()
                priority = self.get_vehicle_priority(detection)
                conf_pct = int(detection['confidence'] * 100)
                
                if detection['is_emergency']:
                    emergency_conf = int(detection['emergency_confidence'] * 100)
                    label = f"P{priority}: {class_display} ({conf_pct}%, E:{emergency_conf}%)"
                else:
                    label = f"{class_display} ({conf_pct}%)"
                
                # Draw label background
                (label_w, label_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                cv2.rectangle(
                    annotated_frame,
                    (x1, y1 - label_h - 10),
                    (x1 + label_w + 10, y1),
                    label_bg,
                    -1
                )
                
                # Draw label text
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
                
                # Draw priority indicator for emergency vehicles
                if detection['is_emergency']:
                    priority_text = f"PRIORITY {priority}"
                    cv2.putText(
                        annotated_frame,
                        priority_text,
                        (x1, y2 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2
                    )
            
            return annotated_frame, detections
            
        except Exception as e:
            logger.error(f"Error processing frame: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return frame, []
