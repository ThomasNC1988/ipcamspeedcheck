import cv2
import numpy as np
import math
import time
import torch

# Disable MKLDNN to prevent PyTorch from crashing on older CPUs
torch.backends.mkldnn.enabled = False

from ultralytics import YOLO

# --- 1. SET UP THE PERSPECTIVE MATRIX ---
pts_source = np.float32([[262, 132], [258, 145], [371, 137], [373, 145]])
scale = 10
distance_feet = 30
width_pixels = distance_feet * scale 
height_pixels = 150 
pts_target = np.float32([[0, 0], [0, height_pixels], [width_pixels, 0], [width_pixels, height_pixels]])
matrix = cv2.getPerspectiveTransform(pts_source, pts_target)

# --- 2. INITIALIZE YOLO TRACKER (This is the line that was missing!) ---
model = YOLO('yolov8n.pt') 

# --- 3. VIDEO PROCESSING SETUP ---
# Using your exact RTSP stream
rtsp_url = 'rtsp://USER:PASSWORD@192.168.1.122:554/cam/realmonitor?channel=1&subtype=0' 
cap = cv2.VideoCapture(rtsp_url)

# Optimize OpenCV for live streams to reduce buffer lag
cap.set(cv2.CAP_PROP_BUFFERSIZE, 2) 

vehicle_data = {} 
MOTION_THRESHOLD_PIXELS = 15 

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Stream disconnected. Attempting to reconnect...")
        time.sleep(5)
        cap = cv2.VideoCapture(rtsp_url)
        continue
    
    # Run YOLO tracking
    results = model.track(frame, persist=True, classes=[2, 3, 5, 7], verbose=False)
    
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().numpy()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            
            # Find the bottom center of the bounding box
            bottom_center_x = (x1 + x2) / 2
            bottom_center_y = y2
            
            if track_id not in vehicle_data:
                vehicle_data[track_id] = {
                    'raw_entry_x': bottom_center_x,
                    'raw_entry_y': bottom_center_y,
                    'is_moving': False,
                    'entry_time': None, 
                    'entry_x_transformed': None,
                    'latest_time': None, 
                    'latest_x_transformed': None,
                    'speed_calculated': False
                }
            
            data = vehicle_data[track_id]
            
            # Filter out parked cars
            if not data['is_moving']:
                distance_moved = math.sqrt((bottom_center_x - data['raw_entry_x'])**2 + (bottom_center_y - data['raw_entry_y'])**2)
                if distance_moved > MOTION_THRESHOLD_PIXELS:
                    data['is_moving'] = True
                else:
                    continue 
                    
            if data['is_moving']:
                point = np.array([[[bottom_center_x, bottom_center_y]]], dtype=np.float32)
                transformed_point = cv2.perspectiveTransform(point, matrix)
                tx, ty = transformed_point[0][0]
                
                current_time = time.time() 
                
                # Check if it is inside the measurement zone
                if 0 <= tx <= width_pixels and 0 <= ty <= height_pixels:
                    if data['entry_time'] is None:
                        data['entry_time'] = current_time
                        data['entry_x_transformed'] = tx
                        data['latest_time'] = current_time
                        data['latest_x_transformed'] = tx
                    else:
                        data['latest_time'] = current_time
                        data['latest_x_transformed'] = tx
                
                # Calculate Speed
                if data['entry_time'] is not None and not data['speed_calculated']:
                    distance_covered_pixels = abs(data['latest_x_transformed'] - data['entry_x_transformed'])
                    
                    if distance_covered_pixels >= 250:
                        distance_covered_feet = distance_covered_pixels / scale
                        time_seconds = data['latest_time'] - data['entry_time'] 
                        
                        if time_seconds > 0:
                            speed_fps = distance_covered_feet / time_seconds
                            speed_mph = speed_fps * 0.681818
                            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Vehicle {track_id} clocked at: {speed_mph:.2f} MPH")
                            data['speed_calculated'] = True

cap.release()