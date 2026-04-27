import streamlit as st
import os
import tempfile
import shutil
from PIL import Image, ImageDraw
import cv2
from datetime import datetime, timezone, timedelta
import requests
import json
import zipfile
from tqdm import tqdm
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch
from ultralytics import YOLO
import numpy as np
from super_image import DrlnModel, ImageLoader
import threading
import time
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Traffic Violation Detection System - YOLO",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Hardcoded model paths - UPDATE THESE PATHS
HELMET_MODEL_PATH = "best_helmetdetection.pt"  # Update with your actual path
FACE_MODEL_PATH = "best_face.pt"      # Update with your actual path (optional)
LANE_MODEL_PATH = "best_front_rear.pt"      # Update with your actual path (optional)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .model-status {
        background-color: #e6f3ff;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .violation-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #ff4b4b;
        margin: 0.5rem 0;
    }
    .success-card {
        background-color: #f0f8f0;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #00cc44;
        margin: 0.5rem 0;
    }
    .performance-metrics {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #ffc107;
        margin: 0.5rem 0;
    }
    .realtime-status {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #28a745;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

class YOLOTrafficDetector:
    def __init__(self):
        self.helmet_model = None
        self.face_model = None
        self.lane_model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.temp_dir = None
        self.results = []
        self.processing_times = []
        self.realtime_running = False
        self.current_frame = None
        self.current_detections = []
        self.realtime_stats = {'violations': 0, 'frames_processed': 0, 'fps': 0}
        self.output_video_path = None
        self.processed_frames = []
        
    def load_models(self):
        """Load hardcoded YOLO models"""
        try:
            # Load helmet/motorcycle detection model (required)
            if os.path.exists(HELMET_MODEL_PATH):
                self.helmet_model = YOLO(HELMET_MODEL_PATH)
                self.helmet_model.to(self.device)
                st.success(f"✅ Helmet model loaded successfully from {HELMET_MODEL_PATH}")
            else:
                st.error(f"❌ Helmet model not found at {HELMET_MODEL_PATH}")
                return False
            
            # Load face detection model (optional)
            if os.path.exists(FACE_MODEL_PATH):
                self.face_model = YOLO(FACE_MODEL_PATH)
                self.face_model.to(self.device)
                st.success(f"✅ Face model loaded successfully from {FACE_MODEL_PATH}")
            else:
                st.warning(f"⚠️ Face model not found at {FACE_MODEL_PATH} - using helmet model for people counting")
            
            # Load lane detection model (optional)
            if os.path.exists(LANE_MODEL_PATH):
                self.lane_model = YOLO(LANE_MODEL_PATH)
                self.lane_model.to(self.device)
                st.success(f"✅ Lane model loaded successfully from {LANE_MODEL_PATH}")
            else:
                st.warning(f"⚠️ Lane model not found at {LANE_MODEL_PATH} - wrong lane detection disabled")
            
            return True
            
        except Exception as e:
            st.error(f"❌ Error loading models: {e}")
            return False
    
    def get_model_info(self):
        """Get information about loaded models"""
        info = {
            'device': self.device,
            'gpu_available': torch.cuda.is_available(),
            'helmet_model_loaded': self.helmet_model is not None,
            'face_model_loaded': self.face_model is not None,
            'lane_model_loaded': self.lane_model is not None,
            'helmet_model_path': HELMET_MODEL_PATH,
            'face_model_path': FACE_MODEL_PATH,
            'lane_model_path': LANE_MODEL_PATH
        }
        
        if torch.cuda.is_available():
            info['gpu_name'] = torch.cuda.get_device_name()
            info['gpu_memory'] = f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        
        return info
    
    def upscale_image(self, image_path, scale=4):
        """Upscale image for better OCR results"""
        try:
            image = Image.open(image_path)
            image_name = os.path.splitext(image_path)[0]
            
            model = DrlnModel.from_pretrained('eugenesiow/drln', scale=scale)
            inputs = ImageLoader.load_image(image)
            preds = model(inputs)
            
            output_path = f'{image_name}_{scale}x.png'
            ImageLoader.save_image(preds, output_path)
            return output_path
        except Exception as e:
            st.warning(f"Image upscaling failed: {e}")
            return image_path
    
    def ocr_space_file(self, filename, api_key, language='eng'):
        """Extract text from license plate using OCR.Space API"""
        if not api_key:
            return ""
            
        try:
            payload = {
                'isOverlayRequired': False,
                'apikey': api_key,
                'language': language,
                'OCREngine': 2,
            }
            with open(filename, 'rb') as f:
                r = requests.post('https://api.ocr.space/parse/image',
                                  files={filename: f},
                                  data=payload,
                                  timeout=30)
            
            r.raise_for_status()
            data = json.loads(r.content.decode())
            
            if len(data.get("ParsedResults", [])) == 0:
                return ""
            
            lpnum = data["ParsedResults"][0]["ParsedText"].replace('\n', '').replace('\\n', '').replace(' ', '')
            return lpnum
        except Exception as e:
            st.warning(f"OCR processing failed: {e}")
            return ""
    
    def calculate_overlap_ratio(self, box1, box2):
        """Calculate IoU overlap between two bounding boxes"""
        x1, y1, x2, y2 = box1
        x3, y3, x4, y4 = box2
        
        # Calculate intersection
        xi1 = max(x1, x3)
        yi1 = max(y1, y3)
        xi2 = min(x2, x4)
        yi2 = min(y2, y4)
        
        if xi1 >= xi2 or yi1 >= yi2:
            return 0.0
        
        intersection = (xi2 - xi1) * (yi2 - yi1)
        box1_area = (x2 - x1) * (y2 - y1)
        
        if box1_area <= 0:
            return 0.0
        
        return intersection / box1_area
    
    def run_helmet_model_with_class_confidence(self, input_data, helmet_conf, motorcyclist_conf, license_plate_conf, verbose=True):
        """Run helmet model with class-specific confidence thresholds"""
        # First run with the lowest confidence to get all detections
        min_conf = min(helmet_conf, motorcyclist_conf, license_plate_conf)
        results = self.helmet_model(input_data, conf=min_conf, verbose=verbose)
        
        # Filter results based on class-specific confidence
        filtered_results = []
        for r in results:
            if r.boxes is not None:
                filtered_boxes = []
                filtered_classes = []
                filtered_confs = []
                
                for i, box in enumerate(r.boxes):
                    cls_id = int(box.cls[0])
                    class_name = self.helmet_model.names[cls_id]
                    conf = float(box.conf[0])
                    
                    # Apply class-specific confidence threshold
                    required_conf = min_conf  # default
                    if class_name == 'helmet':
                        required_conf = helmet_conf
                    elif class_name == 'motorcyclist':
                        required_conf = motorcyclist_conf
                    elif class_name == 'license_plate':
                        required_conf = license_plate_conf
                    
                    # Keep detection if confidence meets class-specific threshold
                    if conf >= required_conf:
                        filtered_boxes.append(box)
                
                # Create new result object with filtered boxes
                if filtered_boxes:
                    import copy
                    filtered_result = copy.deepcopy(r)
                    # Update the boxes tensor with filtered results
                    import torch
                    if filtered_boxes:
                        # Stack the filtered boxes back into tensor format
                        filtered_result.boxes.data = torch.stack([box.data[0] for box in filtered_boxes])
                        filtered_result.boxes.orig_shape = r.boxes.orig_shape
                    else:
                        filtered_result.boxes = None
                    filtered_results.append(filtered_result)
                else:
                    # No boxes passed the threshold, create empty result
                    import copy
                    filtered_result = copy.deepcopy(r)
                    filtered_result.boxes = None
                    filtered_results.append(filtered_result)
            else:
                filtered_results.append(r)
        
        return filtered_results
    
    def draw_detections(self, image, detections, class_names):
        """Draw bounding boxes on image"""
        colors = {
            'motorcycle': (0, 255, 0),      # Green
            'helmet': (0, 0, 255),          # Blue  
            'no-helmet': (255, 0, 0),       # Red
            'person': (255, 0, 255),        # Magenta
            'license_plate': (255, 255, 0), # Yellow
            'front': (255, 165, 0),         # Orange
            'rear': (128, 0, 128)           # Purple
        }
        
        img_array = np.array(image)
        
        for detection in detections:
            x1, y1, x2, y2 = map(int, detection['bbox'])
            class_name = detection['class']
            confidence = detection['confidence']
            
            color = colors.get(class_name, (0, 255, 0))
            
            # Draw bounding box
            cv2.rectangle(img_array, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            
            cv2.rectangle(img_array, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
            cv2.putText(img_array, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return Image.fromarray(img_array)
    
    def process_image(self, image_path, helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence, ocr_api_key=""):
        """Process single image for traffic violations"""
        self.results = []
        
        try:
            # Load image
            pil_image = Image.open(image_path)
            
            # Create temporary directory
            self.temp_dir = tempfile.mkdtemp()
            
            # Run helmet/motorcycle detection with class-specific confidence
            results = self.run_helmet_model_with_class_confidence(
                image_path, helmet_confidence, motorcyclist_confidence, license_plate_confidence
            )
            
            all_detections = []
            image_violations = []
            
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        class_name = self.helmet_model.names[cls_id]
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        
                        # Add to detections list
                        all_detections.append({
                            'class': class_name,
                            'confidence': conf,
                            'bbox': [x1, y1, x2, y2]
                        })
                        
                        # Process motorcycles for violations
                        if class_name in ['motorcycle', 'motorcyclist']:
                            result = self.process_motorcycle_image(
                                box, pil_image, helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence, ocr_api_key
                            )
                            if result:
                                self.results.append(result)
                                image_violations.extend(result['violations'])
            
            # Create annotated image
            annotated_image = self.draw_image_detections(pil_image, all_detections, image_violations)
            
            return {
                'original_image': pil_image,
                'annotated_image': annotated_image,
                'detections': all_detections,
                'violations': self.results,
                'violation_summary': image_violations
            }
            
        except Exception as e:
            st.error(f"Error processing image: {e}")
            return None
    
    def process_motorcycle_image(self, motorcycle_box, pil_image, helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence, ocr_api_key):
        """Process individual motorcycle detection in image"""
        # Extract motorcycle coordinates
        x1, y1, x2, y2 = map(int, motorcycle_box.xyxy[0])
        
        # Crop motorcycle region
        motorcycle_img = pil_image.crop((x1, y1, x2, y2))
        motorcycle_path = os.path.join(self.temp_dir, f"motorcycle_image.jpg")
        motorcycle_img.save(motorcycle_path)
        
        # Initialize violation tracking
        violations = []
        detections_for_drawing = []
        num_faces = 0
        num_helmets = 0
        
        try:
            # Run helmet detection on cropped motorcycle with class-specific confidence
            helmet_results = self.run_helmet_model_with_class_confidence(
                motorcycle_path, helmet_confidence, motorcyclist_confidence, license_plate_confidence
            )
            
            helmets = []
            license_plates = []
            people = []
            
            for r in helmet_results:
                if r.boxes is not None:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        class_name = self.helmet_model.names[cls_id]
                        conf = float(box.conf[0])
                        bbox = box.xyxy[0].tolist()
                        
                        detection = {
                            'class': class_name,
                            'confidence': conf,
                            'bbox': bbox
                        }
                        detections_for_drawing.append(detection)
                        
                        if class_name in ['helmet']:
                            helmets.append(detection)
                        elif class_name in ['license_plate', 'license-plate']:
                            license_plates.append(detection)
                        elif class_name in ['person', 'no-helmet']:
                            people.append(detection)
            
            # Face detection (if face model available)
            if self.face_model:
                print(motorcycle_path)  # Use print instead of st.text
                face_results = self.face_model(motorcycle_path, conf=face_confidence)
                for r in face_results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            class_name = self.face_model.names[cls_id]
                            if class_name == 'face':
                                conf = float(box.conf[0])
                                bbox = box.xyxy[0].tolist()
                                people.append({
                                    'class': 'face',
                                    'confidence': conf,
                                    'bbox': bbox
                                })
                                detections_for_drawing.append({
                                    'class': 'face',
                                    'confidence': conf,
                                    'bbox': bbox
                                })
            
            # Lane detection (if lane model available)
            if self.lane_model:
                lane_results = self.lane_model(motorcycle_path, conf=lane_confidence)
                for r in lane_results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            class_name = self.lane_model.names[cls_id]
                            if class_name == 'rear':
                                violations.append('Wrong Lane')
                                conf = float(box.conf[0])
                                bbox = box.xyxy[0].tolist()
                                detections_for_drawing.append({
                                    'class': 'rear',
                                    'confidence': conf,
                                    'bbox': bbox
                                })
            
            # Count helmets and people
            num_helmets = len(helmets)
            
            # Adjust people count by removing helmet-person overlaps
            adjusted_people = []
            for person in people:
                person_bbox = person['bbox']
                overlap_found = False
                
                for helmet in helmets:
                    helmet_bbox = helmet['bbox']
                    overlap_ratio = self.calculate_overlap_ratio(person_bbox, helmet_bbox)
                    
                    if overlap_ratio > 0.5:  # 50% overlap threshold
                        overlap_found = True
                        break
                
                if not overlap_found:
                    adjusted_people.append(person)
            
            num_faces = len(adjusted_people)
            
            # Determine violations
            helmet_detected = num_helmets > 0
            face_detected = num_faces > 0
            
            if not helmet_detected or face_detected:
                violations.append('No Helmet')
            
            if num_faces + num_helmets > 2:
                violations.append('Triple Riding')
            
            # Process license plate if violations found
            license_plate_text = ""
            license_plate_img = None
            
            if violations and license_plates:
                # Use the first detected license plate
                lp = license_plates[0]
                lp_bbox = lp['bbox']
                x1_lp, y1_lp, x2_lp, y2_lp = map(int, lp_bbox)
                
                license_plate_img = motorcycle_img.crop((x1_lp, y1_lp, x2_lp, y2_lp))
                lp_path = os.path.join(self.temp_dir, f"lp_image.jpg")
                license_plate_img.save(lp_path)
                
                # Upscale and OCR
                if ocr_api_key:
                    upscaled_path = self.upscale_image(lp_path, 4)
                    license_plate_text = self.ocr_space_file(upscaled_path, ocr_api_key)
            
            # Draw detections on motorcycle image
            if detections_for_drawing:
                annotated_img = self.draw_detections(motorcycle_img, detections_for_drawing, self.helmet_model.names)
            else:
                annotated_img = motorcycle_img
            
            if violations:
                timestamp = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=5, minutes=30)))
                
                return {
                    'timestamp': timestamp,
                    'violations': violations,
                    'license_plate': license_plate_text,
                    'num_faces': max(0, num_faces),
                    'num_helmets': num_helmets,
                    'motorcycle_image': annotated_img,
                    'license_plate_image': license_plate_img,
                    'total_people': num_faces + num_helmets
                }
        
        except Exception as e:
            st.warning(f"Error processing motorcycle in image: {e}")
        
        return None
    
    def draw_image_detections(self, image, detections, violations):
        """Draw detections and violations on image"""
        colors = {
            'motorcycle': (0, 255, 0),      # Green
            'motorcyclist': (0, 255, 0),    # Green
            'helmet': (0, 0, 255),          # Blue  
            'no-helmet': (255, 0, 0),       # Red
            'person': (255, 0, 255),        # Magenta
            'license_plate': (255, 255, 0), # Yellow
            'front': (255, 165, 0),         # Orange
            'rear': (128, 0, 128)           # Purple
        }
        
        # Convert PIL to numpy array
        img_array = np.array(image)
        
        # Draw detections
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class']
            confidence = detection['confidence']
            
            color = colors.get(class_name, (0, 255, 0))
            
            # Draw bounding box
            cv2.rectangle(img_array, (x1, y1), (x2, y2), color, 3)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            
            # Background for text
            cv2.rectangle(img_array, (x1, y1 - text_height - 15), (x1 + text_width + 10, y1), color, -1)
            cv2.putText(img_array, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Draw violation alerts
        if violations:
            violation_text = f"VIOLATIONS DETECTED: {', '.join(set(violations))}"
            # Large red text for violations
            (text_width, text_height), _ = cv2.getTextSize(violation_text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 4)
            
            # Background rectangle
            cv2.rectangle(img_array, (10, 10), (text_width + 20, text_height + 20), (0, 0, 255), -1)
            cv2.putText(img_array, violation_text, (15, text_height + 15), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
        
        return Image.fromarray(img_array)
    
    # Keep all the existing video processing and real-time methods unchanged
    def process_realtime_frame(self, frame, helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence):
        """Process a single frame for real-time detection - OPTIMIZED VERSION"""
        start_time = time.time()
        
        try:
            # Resize frame for faster processing
            height, width = frame.shape[:2]
            if width > 640:
                scale = 640 / width
                new_width = 640
                new_height = int(height * scale)
                frame_resized = cv2.resize(frame, (new_width, new_height))
            else:
                frame_resized = frame
                scale = 1.0
            
            # Run helmet/motorcycle detection with lower confidence for real-time
            # Use slightly lower confidence for real-time to be more responsive
            real_helmet_conf = max(0.3, helmet_confidence - 0.1)
            real_motor_conf = max(0.3, motorcyclist_confidence - 0.1)
            real_plate_conf = max(0.2, license_plate_confidence - 0.1)
            
            results = self.run_helmet_model_with_class_confidence(
                frame_resized, real_helmet_conf, real_motor_conf, real_plate_conf, verbose=False
            )
            
            violations_found = []
            all_detections = []
            
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        class_name = self.helmet_model.names[cls_id]
                        conf = float(box.conf[0])
                        bbox = box.xyxy[0].tolist()
                        
                        # Scale bbox back to original frame size if resized
                        if scale != 1.0:
                            bbox = [coord / scale for coord in bbox]
                        
                        detection = {
                            'class': class_name,
                            'confidence': conf,
                            'bbox': bbox
                        }
                        all_detections.append(detection)
                        
                        # Quick violation check for motorcycles
                        if class_name in ['motorcycle', 'motorcyclist']:
                            # Simplified violation detection for real-time
                            violations_found.append('Vehicle Detected')  # Basic detection
            
            # Draw all detections on original frame
            annotated_frame = self.draw_realtime_detections(frame, all_detections, violations_found)
            
            processing_time = time.time() - start_time
            fps = 1.0 / processing_time if processing_time > 0 else 0
            
            return annotated_frame, violations_found, fps
            
        except Exception as e:
            print(f"Error in real-time processing: {e}")
            return frame, [], 0
    
    def quick_violation_check(self, motorcycle_box, pil_frame, helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence):
        """Quick violation check for real-time processing"""
        violations = []
        
        try:
            # Extract motorcycle coordinates
            x1, y1, x2, y2 = map(int, motorcycle_box.xyxy[0])
            
            # Crop motorcycle region
            motorcycle_img = pil_frame.crop((x1, y1, x2, y2))
            motorcycle_array = np.array(motorcycle_img)
            
            # Run helmet detection on cropped motorcycle with class-specific confidence
            helmet_results = self.run_helmet_model_with_class_confidence(
                motorcycle_array, helmet_confidence, motorcyclist_confidence, license_plate_confidence, verbose=False
            )
            
            helmets = []
            people = []
            
            for r in helmet_results:
                if r.boxes is not None:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        class_name = self.helmet_model.names[cls_id]
                        
                        if class_name in ['helmet']:
                            helmets.append(box)
                        elif class_name in ['person', 'no-helmet']:
                            people.append(box)
            
            # Face detection (if available)
            if self.face_model:
                face_results = self.face_model(motorcycle_array, conf=face_confidence, verbose=False)
                for r in face_results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            class_name = self.face_model.names[cls_id]
                            if class_name == 'face':
                                people.append(box)
            
            # Lane detection (if available)
            if self.lane_model:
                lane_results = self.lane_model(motorcycle_array, conf=lane_confidence, verbose=False)
                for r in lane_results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            class_name = self.lane_model.names[cls_id]
                            if class_name == 'rear':
                                violations.append('Wrong Lane')
            
            # Simple violation logic
            num_helmets = len(helmets)
            num_people = len(people)
            
            # Adjust for overlaps (simplified)
            if num_people > 0 and num_helmets == 0:
                violations.append('No Helmet')
            
            if num_people + num_helmets > 2:
                violations.append('Triple Riding')
            
            return violations
            
        except Exception as e:
            return []
    
    def draw_realtime_detections(self, frame, detections, violations):
        """Draw detections and violations on frame for real-time display - IMPROVED VERSION"""
        colors = {
            'motorcycle': (0, 255, 0),
            'motorcyclist': (0, 255, 0),
            'helmet': (0, 0, 255),
            'no-helmet': (255, 0, 0),
            'person': (255, 0, 255),
            'license_plate': (255, 255, 0),
            'face': (255, 255, 0),
            'rear': (128, 0, 128)
        }
        
        # Draw detections
        for detection in detections:
            try:
                x1, y1, x2, y2 = map(int, detection['bbox'])
                class_name = detection['class']
                confidence = detection['confidence']
                
                color = colors.get(class_name, (0, 255, 0))
                
                # Ensure coordinates are within frame bounds
                height, width = frame.shape[:2]
                x1 = max(0, min(x1, width))
                y1 = max(0, min(y1, height))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label with background
                label = f"{class_name}: {confidence:.2f}"
                (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                
                # Draw background rectangle for text
                cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            except Exception as e:
                print(f"Error drawing detection: {e}")
                continue
        
        # Draw violation alerts
        if violations:
            violation_text = f"DETECTIONS: {len(detections)}"
            cv2.putText(frame, violation_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Draw FPS and frame info
        fps_text = f"FPS: {self.realtime_stats.get('fps', 0):.1f}"
        cv2.putText(frame, fps_text, (10, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        frames_text = f"Frames: {self.realtime_stats.get('frames_processed', 0)}"
        cv2.putText(frame, frames_text, (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def start_realtime_detection(self, camera_source, helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence):
        """Start real-time detection from camera - FIXED VERSION"""
        self.realtime_running = True
        self.realtime_stats = {'violations': 0, 'frames_processed': 0, 'fps': 0}
        
        # Handle string camera sources that might be numeric
        if isinstance(camera_source, str) and camera_source.isdigit():
            camera_source = int(camera_source)
        
        # Try different camera backends for better compatibility
        cap = None
        
        # Try regular VideoCapture first
        cap = cv2.VideoCapture(camera_source)
        
        # If that fails, try with DirectShow backend (Windows)
        if not cap.isOpened():
            try:
                cap = cv2.VideoCapture(camera_source, cv2.CAP_DSHOW)
            except:
                pass
        
        # If still fails, try with V4L2 backend (Linux)
        if not cap.isOpened():
            try:
                cap = cv2.VideoCapture(camera_source, cv2.CAP_V4L2)
            except:
                pass
        
        if not cap.isOpened():
            print(f"Failed to open camera {camera_source}")
            self.realtime_running = False
            return
        
        # Set camera properties for better performance
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to minimize latency
        except:
            pass  # Some cameras don't support these properties
        
        print(f"Camera {camera_source} opened successfully")
        
        frame_count = 0
        start_time = time.time()
        
        while self.realtime_running:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera")
                break
            
            frame_count += 1
            
            # Process every 3rd frame for better performance
            if frame_count % 3 == 0:
                # Process frame
                annotated_frame, violations, fps = self.process_realtime_frame(
                    frame, helmet_confidence, motorcyclist_confidence, 
                    license_plate_confidence, face_confidence, lane_confidence
                )
                
                # Convert BGR to RGB for Streamlit display
                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                
                # Store current frame and update stats
                self.current_frame = rgb_frame
                self.realtime_stats['frames_processed'] += 1
                
                # Calculate actual FPS
                elapsed_time = time.time() - start_time
                if elapsed_time > 0:
                    self.realtime_stats['fps'] = frame_count / elapsed_time
                
                if violations:
                    self.realtime_stats['violations'] += len(violations)
            else:
                # For non-processed frames, just convert and store
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.current_frame = rgb_frame
            
            # Small delay to prevent overwhelming the system
            time.sleep(0.033)  # ~30 FPS
        
        cap.release()
        print("Camera released")
    
    def stop_realtime_detection(self):
        """Stop real-time detection"""
        self.realtime_running = False
    
    def get_realtime_status(self):
        """Get current real-time detection status - thread-safe"""
        return {
            'running': self.realtime_running,
            'stats': self.realtime_stats.copy(),
            'current_frame': self.current_frame,
            'current_detections': self.current_detections.copy() if self.current_detections else []
        }
        
    def test_camera_connection(self, camera_source):
        """Test camera connection before starting real-time detection"""
        try:
            # Handle string camera sources that might be numeric
            if isinstance(camera_source, str) and camera_source.isdigit():
                camera_source = int(camera_source)
            
            cap = cv2.VideoCapture(camera_source)
            
            # Set buffer size to reduce latency
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Try different backends for better compatibility
            if not cap.isOpened():
                # Try with DirectShow backend on Windows
                cap = cv2.VideoCapture(camera_source, cv2.CAP_DSHOW)
            
            if cap.isOpened():
                # Try to read a frame to ensure camera is working
                ret, frame = cap.read()
                cap.release()
                
                if ret and frame is not None:
                    print(f"Camera {camera_source} connected successfully")
                    return True
                else:
                    print(f"Camera {camera_source} opened but failed to read frame")
                    return False
            else:
                print(f"Failed to open camera {camera_source}")
                cap.release()
                return False
                
        except Exception as e:
            print(f"Error testing camera connection: {e}")
            return False

    
    def process_video(self, video_path, frame_interval, helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence, ocr_api_key="", progress_callback=None):
        """Process video for traffic violations using YOLO models"""
        self.results = []
        self.processing_times = []
        self.processed_frames = []  # Store processed frames for video creation
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError("Could not open video file")
        
        # Get video details
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create temporary directory
        self.temp_dir = tempfile.mkdtemp()
        
        # Create output video writer with web-compatible codec
        output_video_path = os.path.join(self.temp_dir, "inference_output.mp4")
        
        # Try different codecs for better web compatibility
        fourcc_options = [
            cv2.VideoWriter_fourcc(*'H264'),  # H.264 - best web compatibility
            cv2.VideoWriter_fourcc(*'XVID'),  # XVID - good compatibility  
            cv2.VideoWriter_fourcc(*'MJPG'),  # MJPEG - universal support
            cv2.VideoWriter_fourcc(*'mp4v')   # mp4v - fallback
        ]
        
        # Prevent division by zero
        output_fps = fps / frame_interval if frame_interval > 0 else fps
        
        out = None
        for fourcc in fourcc_options:
            try:
                out = cv2.VideoWriter(output_video_path, fourcc, output_fps, (width, height))
                # Test if the writer was initialized successfully
                if out.isOpened():
                    break
                else:
                    out.release()
                    out = None
            except:
                if out:
                    out.release()
                    out = None
                continue
        
        if out is None:
            raise RuntimeError("Could not initialize video writer with any codec")
        
        # Process frames
        frame_numbers = range(0, total_frames, frame_interval)
        
        for i, frame_number in enumerate(frame_numbers):
            if progress_callback:
                progress = (i + 1) / len(frame_numbers)
                progress_callback(progress)
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()
            
            if not ret:
                continue
            
            try:
                start_time = datetime.now()
                
                # Convert frame to PIL image
                pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frame_path = os.path.join(self.temp_dir, f"frame_{frame_number}.jpg")
                pil_frame.save(frame_path)
                
                # Create annotated frame for output video
                annotated_frame = frame.copy()
                frame_violations = []
                
                # Run helmet/motorcycle detection with class-specific confidence
                results = self.run_helmet_model_with_class_confidence(
                    frame_path, helmet_confidence, motorcyclist_confidence, license_plate_confidence
                )
                
                # Draw all detections on frame
                all_detections = []
                for r in results:
                    boxes = r.boxes
                    if boxes is not None:
                        for box in boxes:
                            cls_id = int(box.cls[0])
                            class_name = self.helmet_model.names[cls_id]
                            conf = float(box.conf[0])
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            
                            # Add to detections list
                            all_detections.append({
                                'class': class_name,
                                'confidence': conf,
                                'bbox': [x1, y1, x2, y2]
                            })
                            
                            # Process motorcycles for violations
                            if class_name in ['motorcycle', 'motorcyclist']:
                                result = self.process_motorcycle_yolo(
                                    box, pil_frame, frame_number, fps, 
                                    helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence, ocr_api_key
                                )
                                if result:
                                    processing_time = (datetime.now() - start_time).total_seconds()
                                    result['processing_time'] = processing_time
                                    self.processing_times.append(processing_time)
                                    self.results.append(result)
                                    frame_violations.extend(result['violations'])
                
                # Draw detections on frame
                annotated_frame = self.draw_video_detections(annotated_frame, all_detections, frame_violations)
                
                # Write frame to output video
                out.write(annotated_frame)
                
                # Store frame info
                self.processed_frames.append({
                    'frame_number': frame_number,
                    'detections': all_detections,
                    'violations': frame_violations
                })
                
            except Exception as e:
                print(f"Error processing frame {frame_number}: {e}")  # Use print instead of st.warning
                # Write original frame if processing fails
                out.write(frame)
                continue
        
        cap.release()
        out.release()
        
        # Convert to web-compatible format
        web_compatible_path = self.convert_to_web_compatible(output_video_path)
        
        # Store output video path
        self.output_video_path = web_compatible_path
        
        return self.results
    
    def convert_to_web_compatible(self, input_path):
        """Convert video to web-compatible format for Streamlit"""
        try:
            import subprocess
            import os
            
            # Output path with web-compatible format
            output_path = input_path.replace('.mp4', '_web.mp4')
            
            # Try using ffmpeg if available (most reliable)
            try:
                subprocess.run([
                    'ffmpeg', '-i', input_path,
                    '-c:v', 'libx264',      # H.264 video codec
                    '-preset', 'fast',       # Fast encoding
                    '-crf', '23',           # Good quality
                    '-c:a', 'aac',          # AAC audio codec
                    '-movflags', '+faststart',  # Web optimization
                    '-y',                   # Overwrite output
                    output_path
                ], check=True, capture_output=True)
                
                return output_path
            except (subprocess.CalledProcessError, FileNotFoundError):
                # ffmpeg not available, try OpenCV conversion
                return self.opencv_web_convert(input_path)
                
        except Exception as e:
            print(f"Video conversion failed: {e}")  # Use print instead of st.warning
            return input_path
    
    def opencv_web_convert(self, input_path):
        """Convert video using OpenCV for web compatibility"""
        try:
            output_path = input_path.replace('.mp4', '_web.mp4')
            
            # Read input video
            cap = cv2.VideoCapture(input_path)
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Use H.264 codec for web compatibility
            fourcc = cv2.VideoWriter_fourcc(*'H264')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            if not out.isOpened():
                # Fallback to XVID if H.264 fails
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            # Copy frames
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                out.write(frame)
            
            cap.release()
            out.release()
            
            return output_path
            
        except Exception as e:
            print(f"OpenCV video conversion failed: {e}")  # Use print instead of st.warning
            return input_path
    
    def draw_video_detections(self, frame, detections, violations):
        """Draw detections and violations on frame for video output"""
        colors = {
            'motorcycle': (0, 255, 0),      # Green
            'motorcyclist': (0, 255, 0),    # Green
            'helmet': (0, 0, 255),          # Blue  
            'no-helmet': (255, 0, 0),       # Red
            'person': (255, 0, 255),        # Magenta
            'license_plate': (255, 255, 0), # Yellow
            'front': (255, 165, 0),         # Orange
            'rear': (128, 0, 128)           # Purple
        }
        
        # Draw detections
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class']
            confidence = detection['confidence']
            
            color = colors.get(class_name, (0, 255, 0))
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            # Background for text
            cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width + 10, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw violation alerts
        if violations:
            violation_text = f"VIOLATIONS: {', '.join(set(violations))}"
            # Large red text for violations
            (text_width, text_height), _ = cv2.getTextSize(violation_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
            
            # Background rectangle
            cv2.rectangle(frame, (10, 10), (text_width + 20, text_height + 20), (0, 0, 255), -1)
            cv2.putText(frame, violation_text, (15, text_height + 15), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def process_motorcycle_yolo(self, motorcycle_box, pil_frame, frame_number, fps, helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence, ocr_api_key):
        """Process individual motorcycle detection using YOLO"""
        # Extract motorcycle coordinates
        x1, y1, x2, y2 = map(int, motorcycle_box.xyxy[0])
        
        # Crop motorcycle region
        motorcycle_img = pil_frame.crop((x1, y1, x2, y2))
        motorcycle_path = os.path.join(self.temp_dir, f"motorcycle_{frame_number}.jpg")
        motorcycle_img.save(motorcycle_path)
        
        # Initialize violation tracking
        violations = []
        detections_for_drawing = []
        helmet_detected = False
        face_detected = False
        rear_detected = False
        num_faces = 0
        num_helmets = 0
        
        try:
            # Run helmet detection on cropped motorcycle with class-specific confidence
            helmet_results = self.run_helmet_model_with_class_confidence(
                motorcycle_path, helmet_confidence, motorcyclist_confidence, license_plate_confidence
            )
            
            helmets = []
            license_plates = []
            people = []
            
            for r in helmet_results:
                if r.boxes is not None:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        class_name = self.helmet_model.names[cls_id]
                        conf = float(box.conf[0])
                        bbox = box.xyxy[0].tolist()
                        
                        detection = {
                            'class': class_name,
                            'confidence': conf,
                            'bbox': bbox
                        }
                        detections_for_drawing.append(detection)
                        
                        if class_name in ['helmet']:
                            helmets.append(detection)
                        elif class_name in ['license_plate', 'license-plate']:
                            license_plates.append(detection)
                        elif class_name in ['person', 'no-helmet']:
                            people.append(detection)
            
            # Face detection (if face model available)
            if self.face_model:
                face_results = self.face_model(motorcycle_path, conf=face_confidence)
                for r in face_results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            class_name = self.face_model.names[cls_id]
                            if class_name == 'face':
                                conf = float(box.conf[0])
                                bbox = box.xyxy[0].tolist()
                                people.append({
                                    'class': 'face',
                                    'confidence': conf,
                                    'bbox': bbox
                                })
                                detections_for_drawing.append({
                                    'class': 'face',
                                    'confidence': conf,
                                    'bbox': bbox
                                })
            
            # Lane detection (if lane model available)
            if self.lane_model:
                lane_results = self.lane_model(motorcycle_path, conf=lane_confidence)
                for r in lane_results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            class_name = self.lane_model.names[cls_id]
                            if class_name == 'rear':
                                rear_detected = True
                                violations.append('Wrong Lane')
                                conf = float(box.conf[0])
                                bbox = box.xyxy[0].tolist()
                                detections_for_drawing.append({
                                    'class': 'rear',
                                    'confidence': conf,
                                    'bbox': bbox
                                })
            
            # Count helmets and people
            num_helmets = len(helmets)
            
            # Adjust people count by removing helmet-person overlaps
            adjusted_people = []
            for person in people:
                person_bbox = person['bbox']
                overlap_found = False
                
                for helmet in helmets:
                    helmet_bbox = helmet['bbox']
                    overlap_ratio = self.calculate_overlap_ratio(person_bbox, helmet_bbox)
                    
                    if overlap_ratio > 0.5:  # 50% overlap threshold
                        overlap_found = True
                        break
                
                if not overlap_found:
                    adjusted_people.append(person)
            
            num_faces = len(adjusted_people)
            
            # Determine violations
            helmet_detected = num_helmets > 0
            face_detected = num_faces > 0
            
            if not helmet_detected or face_detected:
                violations.append('No Helmet')
            
            if num_faces + num_helmets > 2:
                violations.append('Triple Riding')
            
            # Process license plate if violations found
            license_plate_text = ""
            license_plate_img = None
            
            if violations and license_plates:
                # Use the first detected license plate
                lp = license_plates[0]
                lp_bbox = lp['bbox']
                x1_lp, y1_lp, x2_lp, y2_lp = map(int, lp_bbox)
                
                license_plate_img = motorcycle_img.crop((x1_lp, y1_lp, x2_lp, y2_lp))
                lp_path = os.path.join(self.temp_dir, f"lp_{frame_number}.jpg")
                license_plate_img.save(lp_path)
                
                # Upscale and OCR
                if ocr_api_key:
                    upscaled_path = self.upscale_image(lp_path, 4)
                    license_plate_text = self.ocr_space_file(upscaled_path, ocr_api_key)
            
            # Draw detections on motorcycle image
            if detections_for_drawing:
                annotated_img = self.draw_detections(motorcycle_img, detections_for_drawing, self.helmet_model.names)
            else:
                annotated_img = motorcycle_img
            
            if violations:
                # Calculate timestamp
                timestamp = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=5, minutes=30)))
                # Prevent division by zero
                time_in_video = frame_number / fps if fps > 0 else 0
                
                return {
                    'frame_number': frame_number,
                    'time_in_video': time_in_video,
                    'timestamp': timestamp,
                    'violations': violations,
                    'license_plate': license_plate_text,
                    'num_faces': max(0, num_faces),
                    'num_helmets': num_helmets,
                    'motorcycle_image': annotated_img,
                    'license_plate_image': license_plate_img,
                    'total_people': num_faces + num_helmets
                }
        
        except Exception as e:
            print(f"Error processing motorcycle in frame {frame_number}: {e}")  # Use print instead of st.warning
        
        return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🚦 Traffic Violation Detection System - YOLO</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'detector' not in st.session_state:
        st.session_state.detector = YOLOTrafficDetector()
    if 'models_loaded' not in st.session_state:
        st.session_state.models_loaded = False
    if 'processing_complete' not in st.session_state:
        st.session_state.processing_complete = False
    if 'results' not in st.session_state:
        st.session_state.results = []
    if 'realtime_active' not in st.session_state:
        st.session_state.realtime_active = False
    if 'image_processed' not in st.session_state:
        st.session_state.image_processed = False
    if 'image_results' not in st.session_state:
        st.session_state.image_results = None
    if 'helmet_confidence' not in st.session_state:
        st.session_state.helmet_confidence = 0.75
    if 'motorcyclist_confidence' not in st.session_state:
        st.session_state.motorcyclist_confidence = 0.55
    if 'license_plate_confidence' not in st.session_state:
        st.session_state.license_plate_confidence = 0.3
    if 'face_confidence' not in st.session_state:
        st.session_state.face_confidence = 0.85
    if 'lane_confidence' not in st.session_state:
        st.session_state.lane_confidence = 0.3
    # Sidebar for configuration
    with st.sidebar:
        st.header("🔧 Model Configuration")
        
        # Load models button
        if st.button("🚀 Load Models", type="primary"):
            with st.spinner("Loading YOLO models..."):
                if st.session_state.detector.load_models():
                    st.session_state.models_loaded = True
                    st.success("🎉 Models loaded successfully!")
                else:
                    st.error("❌ Failed to load models!")
        
        # Model information
        if st.session_state.models_loaded:
            st.subheader("📊 Model Information")
            model_info = st.session_state.detector.get_model_info()
            
            st.markdown(f"""
            <div class="model-status">
            <strong>🖥️ Device:</strong> {model_info['device'].upper()}<br>
            <strong>🎯 Helmet Model:</strong> {'✅' if model_info['helmet_model_loaded'] else '❌'}<br>
            <strong>👤 Face Model:</strong> {'✅' if model_info['face_model_loaded'] else '❌'}<br>
            <strong>🛣️ Lane Model:</strong> {'✅' if model_info['lane_model_loaded'] else '❌'}
            </div>
            """, unsafe_allow_html=True)
            
            # Show model paths
            st.subheader("📁 Model Paths")
            st.text(f"Helmet: {model_info['helmet_model_path']}")
            st.text(f"Face: {model_info['face_model_path']}")
            st.text(f"Lane: {model_info['lane_model_path']}")
            
            if model_info['gpu_available']:
                st.markdown(f"""
                <div class="performance-metrics">
                <strong>🚀 GPU Acceleration:</strong> Available<br>
                <strong>💾 GPU:</strong> {model_info.get('gpu_name', 'Unknown')}<br>
                <strong>🔋 Memory:</strong> {model_info.get('gpu_memory', 'Unknown')}
                </div>
                """, unsafe_allow_html=True)
        
        # Processing Settings
        if st.session_state.models_loaded:
            st.subheader("⚙️ Processing Settings")
            frame_interval = st.slider("Frame Interval", min_value=10, max_value=300, value=30, 
                                       help="Process every Nth frame (lower = more accurate, higher = faster)")
            
            # Individual confidence thresholds for each model
            st.subheader("🎯 Model Confidence Thresholds")
            
            # Helmet Detection Model - Class-specific confidence
            st.markdown("**🏍️ Helmet Detection Model Classes**")
            col1, col2, col3 = st.columns(3)
            with col1:
                helmet_confidence = st.slider("Helmet", min_value=0.1, max_value=0.9, value=0.75, step=0.05,
                                            help="Confidence threshold for helmet detection")
            with col2:
                motorcyclist_confidence = st.slider("Motorcyclist", min_value=0.1, max_value=0.9, value=0.55, step=0.05,
                                                   help="Confidence threshold for motorcyclist detection")
            with col3:
                license_plate_confidence = st.slider("License Plate", min_value=0.1, max_value=0.9, value=0.3, step=0.05,
                                                    help="Confidence threshold for license plate detection")
            
            # Other models
            st.markdown("**👤 Face Detection Model**")
            face_confidence = st.slider("Face Model Confidence", min_value=0.1, max_value=0.9, value=0.85, step=0.05,
                                      help="Confidence threshold for face detection")
            
            st.markdown("**🛣️ Lane Detection Model**")
            lane_confidence = st.slider("Lane Model Confidence", min_value=0.1, max_value=0.9, value=0.3, step=0.05,
                                      help="Confidence threshold for lane/wrong direction detection")
            
            # Optional OCR
            st.subheader("🔤 OCR Settings (Optional)")
            ocr_api = st.text_input("OCR.Space API Key", type="password", 
                                   help="Optional: For license plate text extraction",value="K88405004088957")
            if st.session_state.models_loaded:
                # In your sidebar section, update session state when sliders change:
                st.session_state.helmet_confidence = helmet_confidence
                st.session_state.motorcyclist_confidence = motorcyclist_confidence
                st.session_state.license_plate_confidence = license_plate_confidence
                st.session_state.face_confidence = face_confidence
                st.session_state.lane_confidence = lane_confidence
    # Main content area
    # tab1, tab2, tab3 = st.tabs(["🖼️ Image Detection", "📹 Video Processing", "📺 Real-time Detection"])
    tab2, tab3 = st.tabs(["📹 Video Processing", "📺 Real-time Detection"])
    
    # with tab1:
    #     col1, col2 = st.columns([2, 1])
        
    #     with col1:
    #         st.header("🖼️ Image Detection")
            
    #         if not st.session_state.models_loaded:
    #             st.warning("⚠️ Please load YOLO models first using the sidebar")
    #         else:
    #             # Image uploader
    #             uploaded_image = st.file_uploader(
    #                 "Choose an image file",
    #                 type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
    #                 help="Upload a traffic image for violation detection"
    #             )
                
    #             if uploaded_image is not None:
    #                 # Save uploaded image
    #                 with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
    #                     tmp_file.write(uploaded_image.read())
    #                     image_path = tmp_file.name
                    
    #                 # Display original image
    #                 st.subheader("📸 Original Image")
    #                 st.image(uploaded_image, caption="Uploaded Image", use_column_width=True)
                    
    #                 # Get sidebar values
    #                 if 'helmet_confidence' not in locals():
    #                     helmet_confidence = 0.25
    #                 if 'motorcyclist_confidence' not in locals():
    #                     motorcyclist_confidence = 0.25
    #                 if 'license_plate_confidence' not in locals():
    #                     license_plate_confidence = 0.3
    #                 if 'face_confidence' not in locals():
    #                     face_confidence = 0.6
    #                 if 'lane_confidence' not in locals():
    #                     lane_confidence = 0.3
    #                 if 'ocr_api' not in locals():
    #                     ocr_api = ""
                    
    #                 # Process button
    #                 if st.button("🔍 Analyze Image", type="primary"):
    #                     with st.spinner("Processing image with YOLO..."):
    #                         start_time = datetime.now()
                            
    #                         result = st.session_state.detector.process_image(
    #                             image_path, helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence, ocr_api
    #                         )
                            
    #                         processing_time = (datetime.now() - start_time).total_seconds()
                        
    #                     if result:
    #                         st.session_state.image_results = result
    #                         st.session_state.image_processed = True
                            
    #                         st.markdown(f"""
    #                         <div class="performance-metrics">
    #                         <strong>⚡ Processing Time:</strong> {processing_time:.2f} seconds<br>
    #                         <strong>📊 Objects Detected:</strong> {len(result['detections'])}<br>
    #                         <strong>⚠️ Violations Found:</strong> {len(result['violations'])}
    #                         </div>
    #                         """, unsafe_allow_html=True)
                            
    #                         # Show annotated image
    #                         st.subheader("🎯 Detection Results")
    #                         st.image(result['annotated_image'], caption="Annotated Image with Detections", use_column_width=True)
                        
    #                     # Clean up
    #                     os.unlink(image_path)
        
    #     with col2:
    #         st.header("📊 Image Stats")
            
    #         if st.session_state.image_processed and st.session_state.image_results:
    #             result = st.session_state.image_results
                
    #             # Detection summary
    #             detection_counts = {}
    #             for detection in result['detections']:
    #                 class_name = detection['class']
    #                 detection_counts[class_name] = detection_counts.get(class_name, 0) + 1
                
    #             st.subheader("🎯 Detections")
    #             for class_name, count in detection_counts.items():
    #                 st.metric(class_name.title(), count)
                
    #             # Violations summary
    #             if result['violations']:
    #                 st.subheader("⚠️ Violations")
    #                 for violation in result['violations']:
    #                     violation_list = ', '.join(violation['violations'])
    #                     st.markdown(f"""
    #                     <div class="violation-card">
    #                     <strong>Violations:</strong> {violation_list}<br>
    #                     <strong>People Count:</strong> {violation['total_people']}<br>
    #                     <strong>License Plate:</strong> {violation['license_plate'] or 'Not detected'}
    #                     </div>
    #                     """, unsafe_allow_html=True)
    #             else:
    #                 st.markdown('<div class="success-card">✅ No violations detected!</div>', unsafe_allow_html=True)
    #         else:
    #             st.info("Upload and analyze an image to see statistics")
    
    with tab2:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.header("📹 Video Processing")
            
            if not st.session_state.models_loaded:
                st.warning("⚠️ Please load YOLO models first using the sidebar")
            else:
                # File uploader
                uploaded_file = st.file_uploader(
                    "Choose a video file",
                    type=['mp4', 'avi', 'mov', 'mkv'],
                    help="Upload a traffic video for violation detection"
                )
                
                if uploaded_file is not None:
                    # Save uploaded file
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        video_path = tmp_file.name
                    
                    # Display video info
                    st.video(uploaded_file)
                    
                    # Get sidebar values
                    if 'frame_interval' not in locals():
                        frame_interval = 30
                    if 'helmet_confidence' not in locals():
                        helmet_confidence = 0.25
                    if 'motorcyclist_confidence' not in locals():
                        motorcyclist_confidence = 0.25
                    if 'license_plate_confidence' not in locals():
                        license_plate_confidence = 0.3
                    if 'face_confidence' not in locals():
                        face_confidence = 0.6
                    if 'lane_confidence' not in locals():
                        lane_confidence = 0.3
                    if 'ocr_api' not in locals():
                        ocr_api = ""
                    
                    # Process button
                    if st.button("🔍 Start Detection", type="primary"):
                        # Process video
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        def update_progress(progress):
                            progress_bar.progress(progress)
                            status_text.text(f"Processing: {progress:.1%} complete")
                        
                        try:
                            start_time = datetime.now()
                            
                            with st.spinner("Processing video with YOLO..."):
                                results = st.session_state.detector.process_video(
                                    video_path, frame_interval, helmet_confidence, motorcyclist_confidence, license_plate_confidence, face_confidence, lane_confidence, ocr_api, update_progress
                                )
                            
                            processing_time = (datetime.now() - start_time).total_seconds()
                            
                            st.session_state.results = results
                            st.session_state.processing_complete = True
                            progress_bar.progress(1.0)
                            
                            if st.session_state.detector.processing_times:
                                avg_frame_time = np.mean(st.session_state.detector.processing_times)
                                fps_equivalent = 1/avg_frame_time if avg_frame_time > 0 else 0
                            else:
                                avg_frame_time = 0
                                fps_equivalent = 0

                            st.markdown(f"""
                            <div class="performance-metrics">
                            <strong>⚡ Total Processing Time:</strong> {processing_time:.1f} seconds<br>
                            <strong>🎯 Average Frame Processing:</strong> {avg_frame_time:.3f} seconds<br>
                            <strong>🚀 Processing Speed:</strong> {fps_equivalent:.1f} FPS equivalent
                            </div>
                            """, unsafe_allow_html=True)
                            
                            status_text.text("✅ Processing complete!")
                            
                            # Show inference video
                            if hasattr(st.session_state.detector, 'output_video_path') and os.path.exists(st.session_state.detector.output_video_path):
                                st.subheader("🎬 Inference Video")
                                
                                # Display the processed video
                                with open(st.session_state.detector.output_video_path, 'rb') as video_file:
                                    video_bytes = video_file.read()
                                    st.video(video_bytes)
                                
                                # Download button for inference video
                                st.download_button(
                                    label="📥 Download Inference Video",
                                    data=video_bytes,
                                    file_name=f"inference_video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                                    mime="video/mp4"
                                )
                            
                            # Clean up
                            os.unlink(video_path)
                            
                        except Exception as e:
                            st.error(f"Error processing video: {e}")
                            st.stop()
        
        with col2:
            st.header("📊 Quick Stats")
            
            if st.session_state.processing_complete and st.session_state.results:
                results = st.session_state.results
                
                # Summary metrics
                total_violations = len(results)
                violation_types = {}
                
                for result in results:
                    for violation in result['violations']:
                        violation_types[violation] = violation_types.get(violation, 0) + 1
                
                st.metric("Total Violations", total_violations)
                
                if violation_types:
                    st.subheader("Violation Breakdown")
                    for violation, count in violation_types.items():
                        st.metric(violation, count)
                
                # Performance info
                if st.session_state.detector.processing_times:
                    avg_time = np.mean(st.session_state.detector.processing_times)
                    fps_equiv = 1/avg_time if avg_time > 0 else 0
                    st.metric("Avg Frame Time", f"{avg_time:.3f}s")
                    st.metric("Equivalent FPS", f"{fps_equiv:.1f}")
            else:
                st.info("Load models and process a video to see statistics")
    
    with tab3:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.header("📺 Real-time Detection")
            
            if not st.session_state.models_loaded:
                st.warning("⚠️ Please load YOLO models first using the sidebar")
            else:
                # Camera source selection
                camera_options = [0, 1, 2]
                camera_labels = ["Camera 0 (Default)", "Camera 1", "Camera 2"]
                
                selected_camera = st.selectbox(
                    "Select Camera Source",
                    options=camera_options,
                    format_func=lambda x: camera_labels[camera_options.index(x)],
                    help="Select camera index. Try different cameras if one doesn't work."
                )
                
                # Add IP camera option
                use_ip_camera = st.checkbox("Use IP Camera instead")
                if use_ip_camera:
                    camera_url = st.text_input(
                        "Camera URL", 
                        placeholder="http://192.168.1.100:8080/video",
                        help="Enter IP camera stream URL"
                    )
                    camera_source = camera_url if camera_url else selected_camera
                else:
                    camera_source = selected_camera
                
                # Get settings from sidebar (with defaults if not set)
                helmet_confidence = getattr(st.session_state, 'helmet_confidence', 0.75)
                motorcyclist_confidence = getattr(st.session_state, 'motorcyclist_confidence', 0.55)
                license_plate_confidence = getattr(st.session_state, 'license_plate_confidence', 0.3)
                face_confidence = getattr(st.session_state, 'face_confidence', 0.85)
                lane_confidence = getattr(st.session_state, 'lane_confidence', 0.3)
                
                # Real-time controls
                col_start, col_stop, col_test = st.columns(3)
                
                with col_test:
                    if st.button("🔍 Test Camera", help="Test if camera is working"):
                        with st.spinner("Testing camera..."):
                            if st.session_state.detector.test_camera_connection(camera_source):
                                st.success("✅ Camera is working!")
                            else:
                                st.error("❌ Camera test failed!")
                
                with col_start:
                    if st.button("🎥 Start Real-time Detection", type="primary", disabled=st.session_state.realtime_active):
                        if camera_source is not None:
                            # Start real-time detection
                            with st.spinner("Starting camera..."):
                                if st.session_state.detector.test_camera_connection(camera_source):
                                    st.session_state.realtime_active = True
                                    
                                    # Start real-time detection in a separate thread
                                    thread = threading.Thread(
                                        target=st.session_state.detector.start_realtime_detection,
                                        args=(camera_source, helmet_confidence, motorcyclist_confidence, 
                                            license_plate_confidence, face_confidence, lane_confidence),
                                        daemon=True
                                    )
                                    thread.start()
                                    st.success("✅ Real-time detection started!")
                                    st.rerun()  # Refresh to show live feed
                                else:
                                    st.error("❌ Failed to connect to camera. Please try a different camera or check connections.")
                        else:
                            st.error("Please select a valid camera source")
                
                with col_stop:
                    if st.button("⏹️ Stop Detection", disabled=not st.session_state.realtime_active):
                        st.session_state.detector.stop_realtime_detection()
                        st.session_state.realtime_active = False
                        st.success("✅ Real-time detection stopped!")
                        st.rerun()
                
                # Real-time display
                if st.session_state.realtime_active:
                    st.markdown("""
                    <div class="realtime-status">
                    <strong>🔴 LIVE:</strong> Real-time detection is active
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Create placeholder for live feed
                    live_feed_placeholder = st.empty()
                    
                    # Display current frame if available
                    status = st.session_state.detector.get_realtime_status()
                    if status['current_frame'] is not None:
                        live_feed_placeholder.image(
                            status['current_frame'],
                            caption="🔴 LIVE: Real-time Traffic Violation Detection",
                            use_column_width=True,
                            channels="RGB"
                        )
                    else:
                        live_feed_placeholder.info("📹 Waiting for video feed...")
                    
                    # Auto-refresh every 0.5 seconds for smoother video
                    time.sleep(0.5)
                    if st.session_state.realtime_active:  # Check if still active before rerunning
                        st.rerun()
                else:
                    st.info("Click 'Start Real-time Detection' to begin live monitoring")
                    
                    # Show camera selection help
                    st.markdown("""
                    **Camera Troubleshooting:**
                    - Try different camera numbers (0, 1, 2)
                    - Make sure no other application is using the camera
                    - Check camera permissions in your system settings
                    - For IP cameras, ensure the URL is correct and accessible
                    """)
        
        with col2:
            st.header("📊 Live Stats")
            
            if st.session_state.realtime_active:
                # Get real-time statistics
                status = st.session_state.detector.get_realtime_status()
                stats = status['stats']
                
                st.metric("📊 Frames Processed", stats.get('frames_processed', 0))
                st.metric("⚡ Current FPS", f"{stats.get('fps', 0):.1f}")
                st.metric("⚠️ Total Detections", stats.get('violations', 0))
                
                # Real-time performance indicator
                fps = stats.get('fps', 0)
                if fps > 15:
                    st.success("🟢 Excellent Performance")
                elif fps > 10:
                    st.warning("🟡 Good Performance")
                elif fps > 5:
                    st.warning("🟠 Moderate Performance")
                else:
                    st.error("🔴 Low Performance")
                
                # Current detections info
                current_detections = status.get('current_detections', [])
                if current_detections:
                    st.subheader("🎯 Current Detections")
                    detection_counts = {}
                    for det in current_detections:
                        class_name = det['class']
                        detection_counts[class_name] = detection_counts.get(class_name, 0) + 1
                    
                    for class_name, count in detection_counts.items():
                        st.metric(class_name.title(), count)
                
            else:
                st.info("Start real-time detection to see live statistics")
                
                # Show system info
                st.subheader("💻 System Info")
                st.text(f"Device: {st.session_state.detector.device}")
                st.text(f"GPU Available: {torch.cuda.is_available()}")
                if torch.cuda.is_available():
                    st.text(f"GPU: {torch.cuda.get_device_name()}")
    
    # Results section for image processing
    if st.session_state.image_processed and st.session_state.image_results:
        st.header("🖼️ Image Analysis Results")
        
        result = st.session_state.image_results
        
        if not result['violations']:
            st.markdown('<div class="success-card">✅ No violations detected in this image!</div>', unsafe_allow_html=True)
        else:
            # Violation details
            st.subheader("⚠️ Detailed Violations")
            
            for i, violation in enumerate(result['violations']):
                with st.expander(f"Violation #{i+1} - {', '.join(violation['violations'])}"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown(f"""
                        **📅 Detection Time:** {violation['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}  
                        **⚠️ Violations:** {', '.join(violation['violations'])}  
                        **🚗 License Plate:** {violation['license_plate'] or 'Not detected'}  
                        **👥 People Count:** {violation['num_faces']} faces, {violation['num_helmets']} helmets  
                        **👥 Total People:** {violation['total_people']}
                        """)
                    
                    with col2:
                        if violation['motorcycle_image']:
                            st.image(violation['motorcycle_image'], caption="Detected Motorcycle with Annotations", use_column_width=True)
                        
                        if violation['license_plate_image']:
                            st.image(violation['license_plate_image'], caption="License Plate", use_column_width=True)
            
            # Download results for image
            st.header("💾 Download Image Results")
            
            # Prepare CSV data for image
            csv_data = []
            for i, violation in enumerate(result['violations']):
                csv_data.append({
                    'Violation Number': i + 1,
                    'Detection Timestamp': violation['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
                    'Violations': '; '.join(violation['violations']),
                    'License Plate': violation['license_plate'] or '',
                    'Number of Faces': violation['num_faces'],
                    'Number of Helmets': violation['num_helmets'],
                    'Total People': violation['total_people']
                })
            
            if csv_data:
                df_download = pd.DataFrame(csv_data)
                csv = df_download.to_csv(index=False)
                
                st.download_button(
                    label="📊 Download Image Results as CSV",
                    data=csv,
                    file_name=f"image_violations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
    
    # Results section for video processing
    if st.session_state.processing_complete and st.session_state.results:
        st.header("🔍 Video Detection Results")
        
        results = st.session_state.results
        
        if not results:
            st.markdown('<div class="success-card">✅ No violations detected in this video!</div>', unsafe_allow_html=True)
        else:
            # Performance comparison
            if st.session_state.detector.processing_times:
                avg_processing_time = np.mean(st.session_state.detector.processing_times)
                estimated_api_time = 2.0  # Estimated API call time
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("YOLO Speed", f"{avg_processing_time:.3f}s/frame")
                with col2:
                    st.metric("API Speed (Est.)", f"{estimated_api_time:.1f}s/frame")
                with col3:
                    speedup = estimated_api_time / avg_processing_time if avg_processing_time > 0 else 0
                    st.metric("Speed Improvement", f"{speedup:.1f}x faster")
            
            # Violation summary chart
            violation_data = {}
            for result in results:
                for violation in result['violations']:
                    violation_data[violation] = violation_data.get(violation, 0) + 1
            
            if violation_data:
                fig = px.pie(
                    values=list(violation_data.values()),
                    names=list(violation_data.keys()),
                    title="Violation Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Timeline chart
            timeline_data = []
            for result in results:
                timeline_data.append({
                    'Time (seconds)': result['time_in_video'],
                    'Violations': ', '.join(result['violations']),
                    'License Plate': result['license_plate'] or 'Not detected',
                    'Total People': result['total_people']
                })
            
            if timeline_data:
                df = pd.DataFrame(timeline_data)
                fig = px.scatter(
                    df, x='Time (seconds)', y='Violations',
                    size='Total People',
                    title="Violations Timeline",
                    hover_data=['License Plate', 'Total People']
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Detailed results
            st.subheader("📋 Detailed Video Violations")
            
            for i, result in enumerate(results):
                with st.expander(f"Violation #{i+1} - {', '.join(result['violations'])} (Frame: {result['frame_number']})"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown(f"""
                        **🕐 Time in Video:** {result['time_in_video']:.1f} seconds  
                        **📅 Detection Time:** {result['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}  
                        **⚠️ Violations:** {', '.join(result['violations'])}  
                        **🚗 License Plate:** {result['license_plate'] or 'Not detected'}  
                        **👥 People Count:** {result['num_faces']} faces, {result['num_helmets']} helmets  
                        **⚡ Processing Time:** {result.get('processing_time', 0):.3f}s
                        """)
                    
                    with col2:
                        if result['motorcycle_image']:
                            st.image(result['motorcycle_image'], caption="Detected Motorcycle with Annotations", use_column_width=True)
                        
                        if result['license_plate_image']:
                            st.image(result['license_plate_image'], caption="License Plate", use_column_width=True)
            
            # Download results
            st.header("💾 Download Video Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Prepare CSV data
                csv_data = []
                for result in results:
                    csv_data.append({
                        'Frame Number': result['frame_number'],
                        'Time in Video (seconds)': result['time_in_video'],
                        'Detection Timestamp': result['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
                        'Violations': '; '.join(result['violations']),
                        'License Plate': result['license_plate'] or '',
                        'Number of Faces': result['num_faces'],
                        'Number of Helmets': result['num_helmets'],
                        'Total People': result['total_people'],
                        'Processing Time (seconds)': result.get('processing_time', 0)
                    })
                
                df_download = pd.DataFrame(csv_data)
                csv = df_download.to_csv(index=False)
                
                st.download_button(
                    label="📊 Download Results as CSV",
                    data=csv,
                    file_name=f"traffic_violations_YOLO_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
            
            with col2:
                # Download inference video if available
                if hasattr(st.session_state.detector, 'output_video_path') and os.path.exists(st.session_state.detector.output_video_path):
                    with open(st.session_state.detector.output_video_path, 'rb') as video_file:
                        video_bytes = video_file.read()
                        st.download_button(
                            label="🎬 Download Inference Video",
                            data=video_bytes,
                            file_name=f"inference_video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                            mime="video/mp4"
                        )

if __name__ == "__main__":
    main()