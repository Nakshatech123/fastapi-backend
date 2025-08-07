
import os
import re
from database import get_connection

# Set environment variables to ensure CPU compatibility for torchvision operations
os.environ['FORCE_TORCHVISION_CPU'] = '1'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, BackgroundTasks, Form
from fastapi.responses import FileResponse
from auth_utils import get_current_user 
import threading
import uuid
import shutil
# import sqlite3
import cv2
import numpy as np
from ultralytics import YOLO
import pysrt
import subprocess
from typing import Optional
import pandas as pd
from shapely.geometry import Polygon, Point
from shapely.ops import nearest_points, unary_union
import json
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
try:
    import torch
    # Force CPU operations for torchvision NMS to avoid CUDA compatibility issues
    if hasattr(torch, 'ops') and hasattr(torch.ops, 'torchvision'):
        # Override torchvision operations to use CPU backend
        torch.backends.cudnn.enabled = False
    print(f"PyTorch version: {torch.__version__ if torch else 'Not available'}")
except ImportError:
    torch = None  # Graceful fallback if torch is not available
    print("PyTorch not available - using CPU-only mode")
import matplotlib.pyplot as plt
import io
import base64
import requests
import time
import asyncio

router = APIRouter()

async def get_location_name(lat, lon):
    """Get location name from coordinates using reverse geocoding."""
    try:
        url = f"https://nominatim.openstreetmap.org/reverse?format=json&lat={lat}&lon={lon}&zoom=18&addressdetails=1"
        headers = {'User-Agent': 'GeoVideo-LocationApp/1.0'}
        
        # Add a small delay to respect rate limits
        time.sleep(0.1)
        
        response = requests.get(url, headers=headers, timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data.get('display_name', f"{lat:.4f}, {lon:.4f}")
        else:
            return f"{lat:.4f}, {lon:.4f}"
    except Exception as e:
        print(f"Error getting location name: {e}")
        return f"{lat:.4f}, {lon:.4f}"

# --- Configuration ---
UPLOAD_DIR = "static/uploads"
PROCESSED_DIR = "static/processed"
REPORTS_DIR = "static/reports"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Force model to use CPU to avoid CUDA compatibility issues
model = YOLO("models/best.pt")
model.to('cpu')  # Explicitly set to CPU mode

MASK_CLASSES = {
    3: (0, 0, 255), 4: (0, 255, 0), 8: (255, 0, 0),
}

# Configuration for Yolo9.pt model metrics
YOLO9_CLASSES = {
    'Building': (139, 0, 0),
    'bridge': (0, 165, 255), 
    'Natural-drinage': (255, 255, 255),
    'Manmade-drinage': (255, 204, 229),
    'vegitation inside the river': (144, 238, 255),
    'silts': (229, 150, 255),
    'obstacles': (1, 236, 204),
    'cultverts': (255, 51, 153),
    'potholes': (68, 242, 0),
    'Garbage': (255, 180, 0),
    'rocks': (0, 255, 255),
    'river': (255, 0, 0)
}

# Default GSD (Ground Sample Distance) - meters per pixel
DEFAULT_GSD = 0.05  # 5cm per pixel (can be made configurable)
DRONE_SPEED_M_S = 2  # Default drone speed in m/s
BUFFER_DISTANCE_M = 30  # Buffer distance around river in meters

def sanitize_filename(filename: str) -> str:
    """Sanitizes a filename to be URL-safe."""
    filename = re.sub(r'[\\/*?:"<>|]', "", filename)
    filename = re.sub(r'\s+', '_', filename)
    return filename

def mask_to_polygon(mask):
    """Convert mask to Shapely polygon."""
    try:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        if largest.shape[0] < 3:
            return None
        return Polygon(largest.squeeze())
    except:
        return None

def calculate_metrics_for_yolo9(result, frame, frame_idx, fps, gsd=DEFAULT_GSD):
    """Calculate detailed metrics for Yolo9.pt model."""
    metrics = {
        'frame': frame_idx,
        'time_s': round(frame_idx / fps, 3),
        'distance_from_start_m': round((frame_idx / fps) * DRONE_SPEED_M_S, 2),
        'detections': []
    }
    
    if result.masks is None or result.boxes is None:
        return metrics, frame
    
    # Get detection data
    if hasattr(result.boxes, 'id') and result.boxes.id is not None:
        ids = result.boxes.id.cpu().numpy().astype(int)
    else:
        ids = list(range(len(result.boxes.cls)))
    
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    boxes = result.boxes.xyxy.cpu().numpy()
    masks = result.masks.data.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    
    H, W = frame.shape[:2]
    
    # Create overlays for visualization
    overlay = frame.copy()
    mask_overlay = np.zeros_like(frame)
    
    # Find river polygons first for distance calculations
    river_polygons = []
    for i, cls_id in enumerate(cls_ids):
        cls_name = result.names.get(cls_id, f"class_{cls_id}")
        if cls_name == 'river':
            mask = masks[i].astype(np.uint8)
            full_mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
            poly = mask_to_polygon(full_mask)
            if poly:
                river_polygons.append(poly)
    
    # Create buffer zone around rivers
    buffer_zone = None
    if river_polygons:
        buffer_dist_px = BUFFER_DISTANCE_M / gsd
        buffer_zone = unary_union([r.buffer(buffer_dist_px) for r in river_polygons])
        
        # Draw buffer zone
        if hasattr(buffer_zone, 'geoms'):
            polys = buffer_zone.geoms
        else:
            polys = [buffer_zone]
            
        for poly in polys:
            if hasattr(poly, 'exterior'):
                coords = np.array(poly.exterior.coords).round().astype(np.int32)
                cv2.polylines(overlay, [coords], isClosed=True, color=(0, 255, 255), thickness=2)
    
    # Process each detection
    for i, obj_id in enumerate(ids):
        cls_name = result.names.get(cls_ids[i], f"class_{cls_ids[i]}")
        x1, y1, x2, y2 = boxes[i].astype(int)
        w, h = x2 - x1, y2 - y1
        confidence = confidences[i]
        
        # Calculate mask area
        mask = masks[i].astype(np.uint8)
        full_mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
        mask_area_px = np.count_nonzero(full_mask)
        area_m2 = round(mask_area_px * (gsd ** 2), 2)
        
        # Calculate center point and polygon
        obj_center = Point((x1 + x2) // 2, (y1 + y2) // 2)
        obj_poly = mask_to_polygon(full_mask)
        
        # Check if object is in buffer zone
        inside_buffer = True
        if buffer_zone:
            inside_buffer = (
                (obj_poly and buffer_zone.intersects(obj_poly)) or
                (not obj_poly and buffer_zone.contains(obj_center))
            )
        
        # Calculate distance from riverbank
        dist_from_riverbank_m = None
        if river_polygons and cls_name not in ['river', 'vegitation inside the river']:
            if obj_poly:
                min_poly = min(river_polygons, key=lambda r: obj_poly.distance(r))
                p1, p2 = nearest_points(obj_poly, min_poly)
            else:
                min_poly = min(river_polygons, key=lambda r: r.distance(obj_center))
                p1, p2 = nearest_points(obj_center, min_poly)
            
            dist_px = p1.distance(p2)
            dist_from_riverbank_m = round(dist_px * gsd, 2)
            
            # Draw distance line if close enough
            if dist_from_riverbank_m < 30:
                cv2.line(overlay, (int(p1.x), int(p1.y)), (int(p2.x), int(p2.y)), (0, 255, 255), 2)
                mid = ((int(p1.x + p2.x) // 2), (int(p1.y + p2.y) // 2))
                cv2.putText(overlay, f"{dist_from_riverbank_m}m", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Calculate specific metrics based on class
        bridge_length_m = None
        if cls_name == 'bridge':
            bridge_length_m = round(max(w, h) * gsd, 2)
        
        # Store detection data
        detection = {
            'id': obj_id,
            'class': cls_name,
            'confidence': round(confidence, 3),
            'bbox': [x1, y1, x2, y2],
            'area_m2': area_m2,
            'bridge_length_m': bridge_length_m,
            'dist_from_riverbank_m': dist_from_riverbank_m,
            'inside_buffer': inside_buffer
        }
        metrics['detections'].append(detection)
        
        # Draw visualization
        color = YOLO9_CLASSES.get(cls_name, (255, 255, 255))
        
        # Draw filled mask for certain classes
        if cls_name in ['Natural-drinage', 'Manmade-drinage', 'silts']:
            contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(mask_overlay, contours, -1, color, thickness=cv2.FILLED)
        
        # Draw bounding box
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        
        # Calculate center point for metric display
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        # Display metrics inside bounding box
        metric_text = ""
        if bridge_length_m:
            metric_text = f"{bridge_length_m}m"
        elif area_m2 > 0 and cls_name in ['Natural-drinage', 'Manmade-drinage', 'silts', 'vegitation inside the river']:
            metric_text = f"{area_m2}m²"
        elif dist_from_riverbank_m and cls_name == 'Building':
            metric_text = f"d:{dist_from_riverbank_m}m"
        elif cls_name == 'potholes' and area_m2 > 0:
            metric_text = f"{area_m2}m²"
        
        # Draw metric text in center of bounding box with background
        if metric_text:
            (metric_w, metric_h), _ = cv2.getTextSize(metric_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
            # Create background rectangle for better visibility
            cv2.rectangle(overlay, 
                         (center_x - metric_w//2 - 5, center_y - metric_h//2 - 5), 
                         (center_x + metric_w//2 + 5, center_y + metric_h//2 + 5), 
                         (0, 0, 0), -1)
            cv2.rectangle(overlay, 
                         (center_x - metric_w//2 - 5, center_y - metric_h//2 - 5), 
                         (center_x + metric_w//2 + 5, center_y + metric_h//2 + 5), 
                         color, 2)
            # Draw the metric text in white
            cv2.putText(overlay, metric_text, 
                       (center_x - metric_w//2, center_y + metric_h//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        
        # Create label for top of bounding box (simplified)
        label_parts = [f"ID:{obj_id}", cls_name, f"{confidence:.2f}"]
        label = " | ".join(label_parts)
        
        # Draw label with background
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(overlay, (x1, y1-text_h-10), (x1+text_w, y1), color, -1)
        cv2.putText(overlay, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    # Combine overlays
    final_frame = cv2.addWeighted(mask_overlay, 0.4, overlay, 1.0, 0)
    
    # Add frame info and summary
    summary_counts = {}
    for det in metrics['detections']:
        cls = det['class']
        summary_counts[cls] = summary_counts.get(cls, 0) + 1
    
    # Draw frame info
    frame_info = f"Frame: {frame_idx} | Time: {metrics['time_s']}s | Distance: {metrics['distance_from_start_m']}m"
    cv2.rectangle(final_frame, (0, 0), (W, 30), (0, 0, 0), -1)
    cv2.putText(final_frame, frame_info, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Draw summary counts
    if summary_counts:
        summary_text = " | ".join([f"{k}: {v}" for k, v in summary_counts.items()])
        cv2.rectangle(final_frame, (0, H-60), (W, H), (0, 0, 128), -1)
        cv2.putText(final_frame, summary_text, (10, H-35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return metrics, final_frame

def calculate_metrics_for_yolo9_fast(result, frame, frame_idx, fps, scale_factor=1.0):
    """Fast optimized version of metrics calculation for Yolo9 model."""
    H, W = frame.shape[:2]
    
    # Initialize metrics
    metrics = {
        'frame': frame_idx,
        'time_s': round(frame_idx / fps, 2),
        'distance_from_start_m': round((frame_idx / fps) * 50, 2),  # Assuming 50m/s speed
        'detections': []
    }
    
    # Quick return if no detections
    if result.masks is None or result.boxes is None:
        return metrics, frame
    
    # Get detection data - optimized tensor operations
    boxes = result.boxes.xyxy.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()
    
    # Generate IDs if not available
    if hasattr(result.boxes, 'id') and result.boxes.id is not None:
        ids = result.boxes.id.cpu().numpy().astype(int)
    else:
        ids = list(range(len(cls_ids)))
    
    # Create overlay for visualization - simplified
    overlay = frame.copy()
    
    # Fast processing for each detection
    for i, obj_id in enumerate(ids):
        cls_name = result.names.get(cls_ids[i], f"class_{cls_ids[i]}")
        x1, y1, x2, y2 = (boxes[i] / scale_factor).astype(int)  # Scale back to original size
        w, h = x2 - x1, y2 - y1
        confidence = confidences[i]
        
        # Simplified area calculation
        area_m2 = round(w * h * (0.01 ** 2), 2)  # Approximate area
        
        # Simplified bridge length calculation
        bridge_length_m = None
        if cls_name == 'bridge':
            bridge_length_m = round(max(w, h) * 0.01, 2)  # Simplified GSD calculation
        
        # Store detection data
        detection = {
            'id': obj_id,
            'class': cls_name,
            'confidence': round(confidence, 3),
            'bbox': [x1, y1, x2, y2],
            'area_m2': area_m2,
            'bridge_length_m': bridge_length_m,
            'dist_from_riverbank_m': None,  # Skip complex calculations for speed
            'inside_buffer': True
        }
        metrics['detections'].append(detection)
        
        # Simplified visualization
        color = YOLO9_CLASSES.get(cls_name, (255, 255, 255))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        
        # Display metrics inside bounding box (simplified)
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        metric_text = ""
        if bridge_length_m:
            metric_text = f"{bridge_length_m}m"
        elif area_m2 > 0 and cls_name in ['Natural-drinage', 'Manmade-drinage', 'silts']:
            metric_text = f"{area_m2}m²"
        
        # Draw metric text (simplified)
        if metric_text:
            cv2.putText(overlay, metric_text, 
                       (center_x - 20, center_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Simplified label
        label = f"{cls_name} {confidence:.1f}"
        cv2.putText(overlay, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Add frame info (simplified)
    frame_info = f"Frame: {frame_idx} | Objects: {len(metrics['detections'])}"
    cv2.putText(overlay, frame_info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return metrics, overlay

def process_result_frame_fast(result, frame, scale_factor=1.0):
    """Fast optimized frame processing for non-Yolo9 models."""
    if result.boxes is None:
        return frame
    
    overlay = frame.copy()
    boxes = result.boxes.xyxy.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()
    
    # Fast processing
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        # Scale back to original size
        x1, y1, x2, y2 = (np.array([x1, y1, x2, y2]) / scale_factor).astype(int)
        
        cls_name = result.names.get(cls_ids[i], f"class_{cls_ids[i]}")
        confidence = confidences[i]
        
        # Simple visualization
        color = (0, 255, 0)  # Green for all detections
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        
        # Simple label
        label = f"{cls_name} {confidence:.1f}"
        cv2.putText(overlay, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return overlay

# Original functions remain for compatibility

def process_result_frame(result, img):
    """Helper function to draw masks and bounding boxes on a single frame."""
    if result.masks is not None:
        for mask, cls in zip(result.masks.data.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int)):
            if cls in MASK_CLASSES:
                color = MASK_CLASSES[cls]
                binary = (mask * 255).astype("uint8")
                binary_resized = cv2.resize(binary, (img.shape[1], img.shape[0]))
                colored_mask = np.zeros_like(img, dtype=np.uint8)
                for j in range(3):
                    colored_mask[..., j] = binary_resized * (color[j] / 255.0)
                img = cv2.addWeighted(img, 1.0, colored_mask, 0.4, 0)

    if result.boxes is not None:
        for box, cls_id in zip(result.boxes.data, result.boxes.cls):
            if int(cls_id) not in MASK_CLASSES:
                xyxy = box[:4].cpu().numpy().astype(int)
                conf = box[4].cpu().item()
                label = f"{model.names[int(cls_id)]} {conf:.2f}"
                hue = int(180 * int(cls_id) / len(model.names))
                color = tuple(int(c) for c in cv2.cvtColor(
                    np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0])
                cv2.rectangle(img, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), color, 2)
                cv2.putText(img, label, (xyxy[0], xyxy[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img

def generate_metrics_report(all_metrics, timeline_data, filename, format='csv'):
    """Generate CSV or PDF report from metrics data."""
    try:
        # Group detections by frame
        frame_groups = {}
        summary_totals = {
            'Building': {},
            'bridge': 0,
            'Natural-drinage': {'count': 0},
            'Manmade-drinage': {'count': 0},
            'potholes': {}
        }
        
        building_counter = 0
        pothole_counter = 0
        seen_ids = set()
        
        # First pass: group by frame and collect all detections
        for frame_metrics in all_metrics:
            frame_idx = frame_metrics['frame']
            time_s = frame_metrics['time_s']
            distance_from_start_m = frame_metrics['distance_from_start_m']
            
            # Get location data for this timestamp
            location = None
            if timeline_data:
                for loc in timeline_data:
                    if loc['start'] <= time_s <= loc['end']:
                        location = {'lat': loc['lat'], 'lon': loc['lon']}
                        break
            
            if frame_idx not in frame_groups:
                frame_groups[frame_idx] = {
                    'frame': frame_idx,
                    'time_s': time_s,
                    'distance_from_start_m': distance_from_start_m,
                    'location': location,
                    'classes': [],
                    'detections': []
                }
            
            for detection in frame_metrics['detections']:
                obj_id = detection['id']
                cls_name = detection['class']
                
                # Update counters for new objects
                if obj_id not in seen_ids:
                    seen_ids.add(obj_id)
                    if cls_name == 'bridge':
                        summary_totals['bridge'] += 1
                    elif cls_name == 'Building':
                        building_counter += 1
                        summary_totals['Building'][obj_id] = building_counter
                    elif cls_name in ['Natural-drinage', 'Manmade-drinage']:
                        summary_totals[cls_name]['count'] += 1
                    elif cls_name == 'potholes':
                        pothole_counter += 1
                        summary_totals['potholes'][obj_id] = pothole_counter
                
                # Add class to frame group if not already present
                if cls_name not in frame_groups[frame_idx]['classes']:
                    frame_groups[frame_idx]['classes'].append(cls_name)
                
                # Store detection details for potential use
                frame_groups[frame_idx]['detections'].append(detection)
        
        # Create rows with grouped classes per frame
        rows = []
        for frame_idx in sorted(frame_groups.keys()):
            frame_data = frame_groups[frame_idx]
            
            # Join all classes found in this frame
            classes_found = ', '.join(frame_data['classes'])
            
            # Calculate aggregate metrics for the frame
            total_area = sum(det['area_m2'] for det in frame_data['detections'])
            avg_confidence = sum(det['confidence'] for det in frame_data['detections']) / len(frame_data['detections']) if frame_data['detections'] else 0
            
            # Get bridge length if bridge is present
            bridge_length = None
            for det in frame_data['detections']:
                if det['class'] == 'bridge' and det['bridge_length_m']:
                    bridge_length = det['bridge_length_m']
                    break
            
            # Get distance from riverbank if available
            dist_from_riverbank = None
            for det in frame_data['detections']:
                if det['dist_from_riverbank_m']:
                    dist_from_riverbank = det['dist_from_riverbank_m']
                    break
            
            row = {
                'frame': frame_data['frame'],
                'classes_found': classes_found,
                'time_s': frame_data['time_s'],
                'total_area_m2': total_area,
                'bridge_length_m': bridge_length,
                'dist_from_riverbank_m': dist_from_riverbank,
                'dist_from_starting_m': frame_data['distance_from_start_m'],
                'avg_confidence': avg_confidence,
                'object_count': len(frame_data['detections']),
                'latitude': frame_data['location']['lat'] if frame_data['location'] else None,
                'longitude': frame_data['location']['lon'] if frame_data['location'] else None,
                'location_name': None  # Will be filled later
            }
            rows.append(row)
        
        base_filename = os.path.splitext(filename)[0]
        
        if format == 'csv':
            # Add location names to rows with coordinates
            print("Resolving location names for CSV report...")
            unique_locations = {}
            
            # Get unique lat/lon pairs to minimize API calls
            for row in rows:
                if row['latitude'] and row['longitude']:
                    coord_key = f"{row['latitude']:.4f},{row['longitude']:.4f}"
                    if coord_key not in unique_locations:
                        unique_locations[coord_key] = None
            
            # Resolve location names for unique coordinates
            import asyncio
            
            async def resolve_locations():
                for coord_key in unique_locations:
                    lat, lon = coord_key.split(',')
                    location_name = await get_location_name(float(lat), float(lon))
                    unique_locations[coord_key] = location_name
            
            # Run the async function
            try:
                asyncio.run(resolve_locations())
            except Exception as e:
                print(f"Error resolving locations: {e}")
            
            # Apply location names to rows
            for row in rows:
                if row['latitude'] and row['longitude']:
                    coord_key = f"{row['latitude']:.4f},{row['longitude']:.4f}"
                    row['location_name'] = unique_locations.get(coord_key, f"{row['latitude']:.4f}, {row['longitude']:.4f}")
            
            report_path = os.path.join(REPORTS_DIR, f"{base_filename}_metrics.csv")
            df = pd.DataFrame(rows)
            df.to_csv(report_path, index=False)
            return report_path
        
        elif format == 'pdf':
            report_path = os.path.join(REPORTS_DIR, f"{base_filename}_metrics.pdf")
            generate_pdf_report(rows, summary_totals, timeline_data, report_path, filename)
            return report_path
        
    except Exception as e:
        print(f"Error generating report: {e}")
        return None

def generate_pdf_report(rows, summary_totals, timeline_data, report_path, original_filename):
    """Generate PDF report with metrics and location data."""
    try:
        doc = SimpleDocTemplate(report_path, pagesize=A4)
        styles = getSampleStyleSheet()
        story = []
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=16,
            spaceAfter=30,
            alignment=1  # Center
        )
        story.append(Paragraph(f"Video Analysis Report: {original_filename}", title_style))
        story.append(Spacer(1, 20))
        
        # Summary Statistics
        story.append(Paragraph("Summary Statistics", styles['Heading2']))
        summary_data = [
            ['Metric', 'Count'],
            ['Total Buildings', len(summary_totals['Building'])],
            ['Total Bridges', summary_totals['bridge']],
            ['Natural Drainage', summary_totals['Natural-drinage']['count']],
            ['Manmade Drainage', summary_totals['Manmade-drinage']['count']],
            ['Total Potholes', len(summary_totals['potholes'])],
            ['Total Detections', len(rows)]
        ]
        
        summary_table = Table(summary_data)
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 20))
        
        # Location Summary
        if timeline_data:
            story.append(Paragraph("Location Data Summary", styles['Heading2']))
            location_data = [['Start Time (s)', 'End Time (s)', 'Latitude', 'Longitude']]
            for loc in timeline_data[:10]:  # Show first 10 locations
                location_data.append([
                    f"{loc['start']:.1f}",
                    f"{loc['end']:.1f}",
                    f"{loc['lat']:.6f}",
                    f"{loc['lon']:.6f}"
                ])
            
            location_table = Table(location_data)
            location_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(location_table)
            story.append(Spacer(1, 20))
        
        # Detailed Metrics (first 50 rows)
        story.append(Paragraph("Detailed Metrics (Sample)", styles['Heading2']))
        if rows:
            # Select key columns for the detailed table
            detail_data = [['ID', 'Class', 'Frame', 'Time(s)', 'Area(m²)', 'Bridge Length(m)', 'Distance from River(m)']]
            for row in rows[:50]:  # Show first 50 detections
                detail_data.append([
                    str(row['id']),
                    row['class'],
                    str(row['frame']),
                    f"{row['time_s']:.1f}",
                    f"{row['mask_area_m2']:.2f}" if row['mask_area_m2'] else '-',
                    f"{row['bridge_length_m']:.2f}" if row['bridge_length_m'] else '-',
                    f"{row['dist_from_riverbank_m']:.2f}" if row['dist_from_riverbank_m'] else '-'
                ])
            
            detail_table = Table(detail_data)
            detail_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTSIZE', (0, 1), (-1, -1), 8)
            ]))
            story.append(detail_table)
        
        doc.build(story)
        return True
    except Exception as e:
        print(f"Error generating PDF: {e}")
        return False


# --- Job Status Store ---

job_status = {}
job_cancel_flags = {}
job_cancel_lock = threading.Lock()

def process_video_job(job_id, filename, upload_path, processed_path, current_user, timeline_data=None, model_file=None):
    # Load the appropriate model based on model_file
    try:
        if model_file:
            # Use the model file directly
            model_path = os.path.join("models", model_file)
            if os.path.exists(model_path):
                current_model = YOLO(model_path)
            else:
                # Fallback to default model if specified model doesn't exist
                current_model = YOLO("models/best.pt")
        else:
            # Use default model
            current_model = YOLO("models/best.pt")
        
        # GPU optimization - use GPU if available and compatible
        device = 'cpu'  # Default to CPU to avoid torchvision CUDA compatibility issues
        
        if torch and torch.cuda.is_available():
            try:
                # Test CUDA compatibility with a simple operation
                test_tensor = torch.tensor([1.0]).cuda()
                test_result = test_tensor + 1
                device = 'cuda'
                print(f"CUDA compatibility test passed - using GPU")
            except Exception as cuda_error:
                print(f"CUDA compatibility test failed, using CPU: {cuda_error}")
                device = 'cpu'
        
        current_model.to(device)
        print(f"Using device: {device}")
        
        # Model optimization for speed (only if GPU available and compatible)
        if device == 'cuda' and torch:
            try:
                current_model.model.half()  # Use half precision for faster inference
                print("Half precision enabled for GPU inference")
            except Exception as half_error:
                print(f"Half precision failed, using full precision: {half_error}")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        current_model = YOLO("models/best.pt")  # Fallback to default
        device = 'cpu'  # Use CPU for fallback to ensure compatibility
        current_model.to(device)
    
    # Check if this is the Yolo9.pt model for detailed metrics
    is_yolo9_model = model_file and 'yolo9' in model_file.lower()
    
    # Create a proper temporary file path with timestamp to avoid conflicts
    import time as time_module
    import gc
    timestamp = str(int(time_module.time() * 1000))  # millisecond timestamp
    base_name = os.path.splitext(processed_path)[0]
    temp_processed_path = f"{base_name}_temp_{timestamp}.avi"
    
    # Initialize metrics storage
    all_metrics = []
    
    try:
        cap = cv2.VideoCapture(upload_path)
        if not cap.isOpened():
            job_status[job_id] = {"status": "error", "detail": "Unable to open uploaded video."}
            return
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # SPEED OPTIMIZATION: Resize frame for faster inference (but keep full output quality)
        max_inference_size = 640  # Reduce inference resolution for speed
        scale_factor = min(max_inference_size / width, max_inference_size / height, 1.0)
        
        # Ensure dimensions are divisible by 32 (YOLO stride requirement)
        raw_width = int(width * scale_factor)
        raw_height = int(height * scale_factor)
        inference_width = ((raw_width + 31) // 32) * 32  # Round up to nearest multiple of 32
        inference_height = ((raw_height + 31) // 32) * 32  # Round up to nearest multiple of 32
        
        print(f"Inference optimization: {inference_width}x{inference_height} (scale: {scale_factor:.3f})")
        
        # Initialize progress tracking
        job_status[job_id] = {
            "status": "processing", 
            "frames_processed": 0, 
            "total_frames": total_frames,
            "progress_percent": 0
        }
        
        # Use H.264 codec for better compression and speed
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(temp_processed_path, fourcc, fps, (width, height))
        
        frame_idx = 0
        
        # Process ALL frames individually for accuracy - no skipping
        print(f"Processing {total_frames} frames at full quality...")
        
        while True:
            # Check for cancellation
            with job_cancel_lock:
                if job_cancel_flags.get(job_id):
                    job_status[job_id] = {"status": "cancelled"}
                    break
            
            ret, frame = cap.read()
            if not ret:
                print(f"End of video reached at frame {frame_idx}")
                break
            
            try:
                # SPEED OPTIMIZATION: Resize frame for faster inference only
                if scale_factor < 1.0:
                    inference_frame = cv2.resize(frame, (inference_width, inference_height))
                else:
                    inference_frame = frame
                
                # Run AI prediction on this frame
                try:
                    result = current_model.predict(
                        inference_frame, 
                        conf=0.25,  # Standard confidence
                        iou=0.45,   # Standard IOU
                        verbose=False, 
                        device=device,
                        imgsz=(inference_height, inference_width)
                    )[0]  # Get first (and only) result
                except Exception as predict_error:
                    print(f"Prediction error at frame {frame_idx}, falling back to CPU: {predict_error}")
                    # Force CPU mode for compatibility
                    current_model.to('cpu')
                    device = 'cpu'
                    result = current_model.predict(
                        inference_frame, 
                        conf=0.25,
                        iou=0.45,
                        verbose=False, 
                        device='cpu',
                        imgsz=(inference_height, inference_width)
                    )[0]
                
                # Check for cancellation again
                with job_cancel_lock:
                    if job_cancel_flags.get(job_id):
                        job_status[job_id] = {"status": "cancelled"}
                        break
                
                # Process the result and draw on original full-resolution frame
                if is_yolo9_model:
                    frame_metrics, processed_frame = calculate_metrics_for_yolo9_fast(
                        result, frame, frame_idx, fps, scale_factor
                    )
                    all_metrics.append(frame_metrics)
                    out.write(processed_frame)
                else:
                    processed_frame = process_result_frame_fast(result, frame, scale_factor)
                    out.write(processed_frame)
                
                # Update progress based on TOTAL frames processed
                frames_processed = frame_idx + 1
                progress_percent = min(int((frames_processed / total_frames) * 100), 100)
                
                # Update status every 10 frames to reduce overhead
                if frame_idx % 10 == 0 or frame_idx == total_frames - 1:
                    job_status[job_id].update({
                        "frames_processed": frames_processed,
                        "total_frames": total_frames,
                        "progress_percent": progress_percent
                    })
                    print(f"Progress: {progress_percent}% ({frames_processed}/{total_frames} frames)")
                
                frame_idx += 1
                
                # Force garbage collection every 100 frames to prevent memory issues
                if frame_idx % 100 == 0:
                    gc.collect()
                    
            except Exception as frame_error:
                print(f"Error processing frame {frame_idx}: {frame_error}")
                # Write original frame on error to maintain video continuity
                out.write(frame)
                frame_idx += 1
                continue
        
        # Properly close video capture and writer before conversion
        cap.release()
        out.release()
        
        print(f"Video processing completed. Converting to web-compatible format...")
        
        # Convert to web-compatible H.264 MP4 using FFmpeg
        with job_cancel_lock:
            if not job_cancel_flags.get(job_id):
                # Use FFmpeg to convert to H.264 with web-compatible settings
                ffmpeg_cmd = [
                    'ffmpeg', '-i', temp_processed_path, 
                    '-c:v', 'libx264',           # Use H.264 codec
                    '-preset', 'fast',           # Faster encoding
                    '-crf', '23',                # Good quality
                    '-pix_fmt', 'yuv420p',       # Web-compatible pixel format
                    '-movflags', '+faststart',   # Enable streaming
                    '-y',                        # Overwrite output file
                    processed_path
                ]
                
                try:
                    print(f"Running FFmpeg conversion: {' '.join(ffmpeg_cmd)}")
                    result = subprocess.run(ffmpeg_cmd, check=True, capture_output=True, text=True)
                    print(f"FFmpeg conversion successful")
                    
                    # Verify output file was created
                    if not os.path.exists(processed_path):
                        raise Exception("FFmpeg output file was not created")
                    
                    # Check output file size
                    output_size = os.path.getsize(processed_path)
                    if output_size == 0:
                        raise Exception("FFmpeg output file is empty")
                    
                    print(f"Output video size: {output_size / (1024*1024):.2f} MB")
                    
                    # Remove temporary file
                    if os.path.exists(temp_processed_path):
                        os.remove(temp_processed_path)
                        print(f"Cleaned up temporary file: {temp_processed_path}")
                        
                except subprocess.CalledProcessError as e:
                    error_msg = f"FFmpeg conversion failed: {e.stderr if e.stderr else str(e)}"
                    print(error_msg)
                    job_status[job_id] = {"status": "error", "detail": error_msg}
                    return
                except Exception as e:
                    error_msg = f"Video conversion error: {str(e)}"
                    print(error_msg)
                    job_status[job_id] = {"status": "error", "detail": error_msg}
                    return
        
        # Generate reports for Yolo9 model
        report_paths = {}
        if is_yolo9_model and all_metrics:
            try:
                # Generate CSV report
                csv_path = generate_metrics_report(all_metrics, timeline_data, filename, 'csv')
                if csv_path:
                    report_paths['csv'] = f"/video/reports/{os.path.basename(csv_path)}"
                
                # Generate PDF report
                pdf_path = generate_metrics_report(all_metrics, timeline_data, filename, 'pdf')
                if pdf_path:
                    report_paths['pdf'] = f"/video/reports/{os.path.basename(pdf_path)}"
            except Exception as e:
                print(f"Error generating reports: {e}")
        
        with job_cancel_lock:
            if job_cancel_flags.get(job_id):
                job_status[job_id] = {"status": "cancelled"}
            else:
                with get_connection() as conn:
                    with conn.cursor() as cursor:
                        # Create table if not exists (PostgreSQL syntax)
                        cursor.execute("""
                            CREATE TABLE IF NOT EXISTS videos (
                                email TEXT REFERENCES users(email),
                                filename TEXT NOT NULL,
                                timeline_data JSONB,
                                upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                                model_used TEXT,
                                has_metrics BOOLEAN
                            );
                        """)

                        # Convert timeline to JSON for PostgreSQL
                        timeline_json = json.dumps(timeline_data) if timeline_data else None

                        # Insert data into PostgreSQL
                        cursor.execute("""
                            INSERT INTO videos (email, filename, timeline_data, upload_date, model_used, has_metrics)
                            VALUES (%s, %s, %s, CURRENT_TIMESTAMP, %s, %s)
                        """, (current_user, filename, timeline_json, model_file, is_yolo9_model))

                        conn.commit()

                
                job_result = {
                    "status": "done",
                    "processed_video_url": f"/video/processed/{filename}",
                    "timeline": timeline_data,
                    "model_used": model_file,
                    "has_metrics": is_yolo9_model
                }
                
                # Add report URLs if available
                if report_paths:
                    job_result["reports"] = report_paths
                
                job_status[job_id] = job_result
                
    except Exception as e:
        # Ensure proper cleanup in case of error
        error_msg = f"Video processing error: {str(e)}"
        print(error_msg)
        
        try:
            if 'cap' in locals() and cap is not None:
                cap.release()
            if 'out' in locals() and out is not None:
                out.release()
            
            # Clean up temporary file if it exists
            if 'temp_processed_path' in locals() and os.path.exists(temp_processed_path):
                os.remove(temp_processed_path)
                print(f"Cleaned up temporary file after error: {temp_processed_path}")
        except Exception as cleanup_error:
            print(f"Error during cleanup: {cleanup_error}")
        
        job_status[job_id] = {"status": "error", "detail": error_msg}
# Endpoint to cancel a running job
@router.post("/cancel/{job_id}")
def cancel_video_job(job_id: str):
    with job_cancel_lock:
        job_cancel_flags[job_id] = True
        job_status[job_id] = {"status": "cancelled"}
    return {"status": "cancelled"}

def parse_srt(srt_content: bytes):
    try:
        subs = pysrt.from_string(srt_content.decode('utf-8'))
        timeline = []
        for sub in subs:
            m = re.search(r"\[latitude\s*:\s*([\-\d\.]+)\].*?\[longtitude\s*:\s*([\-\d\.]+)\]", sub.text)
            if not m:
                continue
            lat, lon = float(m.group(1)), float(m.group(2))
            timeline.append({
                "start": sub.start.ordinal / 1000.0,
                "end":   sub.end.ordinal   / 1000.0,
                "lat": lat,
                "lon": lon
            })
        return timeline
    except Exception:
        return [] # Return empty list on parsing error


@router.post("/upload/")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model_file: str = Form(...),
    srt: Optional[UploadFile] = File(None), # SRT file is now optional
    current_user: str = Depends(get_current_user)
):
    sanitized_original_name = sanitize_filename(file.filename)
    filename = f"{uuid.uuid4()}_{sanitized_original_name}"
    upload_path = os.path.join(UPLOAD_DIR, filename)
    
    # Ensure processed file always has .mp4 extension for web compatibility
    processed_filename = os.path.splitext(filename)[0] + '.mp4'
    processed_path = os.path.join(PROCESSED_DIR, processed_filename)

    # Save the uploaded video file
    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Parse the SRT file if it exists
    timeline_data = []
    if srt:
        srt_content = await srt.read()
        timeline_data = parse_srt(srt_content)

    # Start the background video processing job
    job_id = str(uuid.uuid4())
    job_status[job_id] = {"status": "processing"}
    background_tasks.add_task(process_video_job, job_id, processed_filename, upload_path, processed_path, current_user, timeline_data, model_file)

    # Return job_id for polling AND the timeline data for the map
    return {
        "job_id": job_id,
        "status": "processing",
        "timeline": timeline_data
    }

@router.get("/status/{job_id}")
def get_job_status(job_id: str):
    status = job_status.get(job_id)
    if not status:
        return {"status": "not_found"}
    return status

@router.get("/processed/{filename}")
def get_processed_video(filename: str):
    path = os.path.join(PROCESSED_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Processed video not found.")
    return FileResponse(path, media_type="video/mp4")

@router.get("/reports/{filename}")
def get_report_file(filename: str):
    """Serve report files (CSV/PDF)."""
    path = os.path.join(REPORTS_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Report file not found.")
    
    if filename.endswith('.csv'):
        return FileResponse(path, media_type="text/csv", filename=filename)
    elif filename.endswith('.pdf'):
        return FileResponse(path, media_type="application/pdf", filename=filename)
    else:
        return FileResponse(path, filename=filename)

@router.get("/history")
def get_user_videos(current_user: str = Depends(get_current_user)):
    try:
        with get_connection() as conn:
            with conn.cursor() as cursor:
                # Query all video metadata for current user
                cursor.execute("""
                    SELECT filename, timeline_data, upload_date, model_used, has_metrics
                    FROM videos
                    WHERE email = %s
                    ORDER BY upload_date DESC
                """, (current_user,))
                rows = cursor.fetchall()

        videos = []
        for row in rows:
            filename = row[0]
            timeline_json = row[1]
            upload_date = row[2]
            model_used = row[3]
            has_metrics = row[4]

            # Parse timeline data if present
            timeline_data = None
            if timeline_json:
                try:
                    timeline_data = json.loads(timeline_json)
                except json.JSONDecodeError:
                    timeline_data = None

            video_info = {
                "filename": filename,
                "processed_url": f"/video/processed/{filename}",
                "timeline": timeline_data,
                "upload_date": upload_date,
                "model_used": model_used,
                "has_metrics": has_metrics
            }

            # Attach report links if metrics exist
            if has_metrics:
                base_filename = os.path.splitext(filename)[0]
                csv_path = os.path.join("static/reports", f"{base_filename}_metrics.csv")
                pdf_path = os.path.join("static/reports", f"{base_filename}_metrics.pdf")

                reports = {}
                if os.path.exists(csv_path):
                    reports['csv'] = f"/video/reports/{base_filename}_metrics.csv"
                if os.path.exists(pdf_path):
                    reports['pdf'] = f"/video/reports/{base_filename}_metrics.pdf"

                if reports:
                    video_info['reports'] = reports

            videos.append(video_info)

        return {"videos": videos}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@router.delete("/history/clear")
def clear_user_history(current_user: str = Depends(get_current_user)):
    try:
        with get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT filename FROM videos WHERE email = %s", (current_user,))
                filenames_to_delete = [row[0] for row in cursor.fetchall()]
                cursor.execute("DELETE FROM videos WHERE email = %s", (current_user,))
                conn.commit()

        for filename in filenames_to_delete:
            # Delete video files
            upload_file = os.path.join(UPLOAD_DIR, filename)
            processed_file = os.path.join(PROCESSED_DIR, filename)
            
            if os.path.exists(upload_file):
                os.remove(upload_file)
            if os.path.exists(processed_file):
                os.remove(processed_file)
            
            # Delete report files
            base_filename = os.path.splitext(filename)[0]
            csv_file = os.path.join(REPORTS_DIR, f"{base_filename}_metrics.csv")
            pdf_file = os.path.join(REPORTS_DIR, f"{base_filename}_metrics.pdf")
            
            if os.path.exists(csv_file):
                os.remove(csv_file)
            if os.path.exists(pdf_file):
                os.remove(pdf_file)
                
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {e}")

@router.get("/models")
def get_available_models():
    """Get list of available models and their capabilities."""
    models_dir = "models"
    available_models = []
    
    if os.path.exists(models_dir):
        for file in os.listdir(models_dir):
            if file.endswith('.pt'):
                model_info = {
                    "filename": file,
                    "name": os.path.splitext(file)[0],
                    "supports_metrics": 'yolo9' in file.lower(),
                    "description": "Advanced metrics model" if 'yolo9' in file.lower() else "Standard detection model"
                }
                available_models.append(model_info)
    
    return {"models": available_models}

@router.get("/stats")
def get_dashboard_stats(current_user: str = Depends(get_current_user)):
    """Get dashboard statistics for the current user"""
    try:
        # Get processed videos count
        with get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS videos (
                        email TEXT REFERENCES users(email),
                        filename TEXT NOT NULL,
                        timeline_data JSONB,
                        upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        model_used TEXT,
                        has_metrics BOOLEAN
                    );
                """)
                cursor.execute("SELECT COUNT(*) FROM videos WHERE email = %s", (current_user,))
                total_videos = cursor.fetchone()[0]

        # Count currently processing videos (jobs in progress)
        processing_count = sum(1 for status in job_status.values() 
                             if status.get("status") == "processing")

        # Calculate total duration of processed videos
        total_duration_seconds = 0
        try:
            with get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT filename FROM videos WHERE email = %s", (current_user,))
                    filenames = [row[0] for row in cursor.fetchall()]
                
            for filename in filenames:
                video_path = os.path.join(PROCESSED_DIR, filename)
                if os.path.exists(video_path):
                    try:
                        cap = cv2.VideoCapture(video_path)
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                        if fps > 0:
                            duration = frame_count / fps
                            total_duration_seconds += duration
                        cap.release()
                    except:
                        continue
        except Exception as e:
            print(f"Error calculating duration: {e}")

        # Format duration
        if total_duration_seconds < 60:
            duration_str = f"{int(total_duration_seconds)}s"
        elif total_duration_seconds < 3600:
            minutes = int(total_duration_seconds // 60)
            seconds = int(total_duration_seconds % 60)
            duration_str = f"{minutes}m {seconds}s" if seconds > 0 else f"{minutes}m"
        else:
            hours = int(total_duration_seconds // 3600)
            minutes = int((total_duration_seconds % 3600) // 60)
            duration_str = f"{hours}h {minutes}m" if minutes > 0 else f"{hours}h"

        return {
            "total_videos": total_videos,
            "processing": processing_count,
            "total_duration": duration_str
        }
    except Exception as e:
        return {
            "total_videos": 0,
            "processing": 0,
            "total_duration": "0s"
        }